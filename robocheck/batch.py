"""Resumable, pauseable, read-only batch inspection queue manager.

Key safety guarantees:
  1. Source dataset folder is NEVER modified (100% read-only).
  2. Queue state & reports persist atomically under an external cache dir
     (`.robocheck_cache/<dir_hash>/state.json`) after every single episode.
  3. Default safety cap of 100 episodes per batch prevents OOM / runaway scans.
  4. Pause/stop takes effect immediately between episodes; already-checked
     items stay DONE and unchecked items remain PENDING for seamless resume.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from robocheck import __version__
from robocheck.analyzer import DiagnosticConfig, analyze_episode, compute_config_fingerprint
from robocheck.loaders.discovery import (
    DEFAULT_MAX_EPISODES,
    DiscoveredItem,
    discover_directory,
    load_discovered_episode,
)
from robocheck.loaders.parsers import MappingProfile
from robocheck.schema import WorkspaceSpec
from robocheck.video_qa import VideoQAConfig, analyze_video_episode, compute_video_qa_fingerprint


VALID_REVIEWS = {"unreviewed", "approved", "needs_repair", "rejected"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _dir_hash(root_dir: Path) -> str:
    norm = str(Path(root_dir).resolve()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _file_mtime_ns(path_str: Optional[str]) -> Optional[int]:
    if not path_str:
        return None
    try:
        return Path(path_str).stat().st_mtime_ns
    except OSError:
        return None


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class BatchQueueManager:
    """Thread-safe streaming batch inspection queue with atomic checkpointing."""

    def __init__(self, cache_root: Optional[Path] = None) -> None:
        self.cache_root = Path(cache_root or (Path.cwd() / ".robocheck_cache")).resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._scan_gen: int = 0

        self.root_dir: Optional[Path] = None
        self.max_episodes: int = DEFAULT_MAX_EPISODES
        self.total_found: int = 0
        self.truncated: bool = False
        self.profile: MappingProfile = MappingProfile()
        self.workspace: Optional[WorkspaceSpec] = None
        self.config: DiagnosticConfig = DiagnosticConfig()
        self.video_qa_config: VideoQAConfig = VideoQAConfig()
        self.enable_visual_verify: bool = True

        # Ordered list of episode IDs & state records
        self.order: List[str] = []
        self.records: Dict[str, Dict[str, Any]] = {}
        self.items_by_id: Dict[str, DiscoveredItem] = {}

        # Optional per-item slowdown (0.0 in production; tiny delay useful for tests)
        self.step_delay_s: float = 0.0

    def _batch_cache_dir(self) -> Path:
        if self.root_dir is None:
            return self.cache_root / "_empty"
        return self.cache_root / _dir_hash(self.root_dir)

    def _state_path(self) -> Path:
        return self._batch_cache_dir() / "state.json"

    def _report_path(self, episode_id: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in episode_id)
        return self._batch_cache_dir() / "reports" / f"{safe}.json"

    def video_cache_dir(self) -> Path:
        d = self._batch_cache_dir() / "videos"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def is_running(self) -> bool:
        with self._lock:
            return self._worker is not None and self._worker.is_alive()

    def scan_folder(
        self,
        root_dir: Path,
        max_episodes: int = DEFAULT_MAX_EPISODES,
        profile_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Scan a folder (read-only) and resume prior checkpoint state if available."""
        self.pause(wait=True)

        resolved = Path(root_dir).resolve()
        prof = MappingProfile.load(profile_path) if profile_path else None
        disc = discover_directory(resolved, max_episodes=max_episodes, profile=prof)

        with self._lock:
            self._scan_gen += 1
            self.root_dir = resolved
            self.max_episodes = disc.max_episodes
            self.total_found = disc.total_found
            self.truncated = disc.truncated
            self.profile = prof or (
                MappingProfile.load(resolved / "profile.local.json")
                if (resolved / "profile.local.json").exists()
                else MappingProfile()
            )
            cfg_fp = compute_config_fingerprint(
                self.workspace, self.config, enable_visual_verify=self.enable_visual_verify
            )
            vid_cfg_fp = compute_video_qa_fingerprint(self.video_qa_config)

            # Load existing persisted state if this folder was scanned before
            saved_records: Dict[str, Dict[str, Any]] = {}
            sp = self._state_path()
            if sp.exists():
                try:
                    raw = json.loads(sp.read_text(encoding="utf-8"))
                    for rec in raw.get("items", []):
                        ep_id = rec.get("episode_id")
                        if ep_id:
                            saved_records[ep_id] = rec
                except Exception:
                    saved_records = {}

            self.order = []
            self.records = {}
            self.items_by_id = {}

            for item in disc.items:
                self.order.append(item.episode_id)
                self.items_by_id[item.episode_id] = item
                prev = saved_records.get(item.episode_id)
                cur_mtime = _file_mtime_ns(item.pose_path)
                is_vid_only = item.media_type == "video_only" or item.format == "video"
                item_cfg_fp = vid_cfg_fp if is_vid_only else cfg_fp

                # Reuse completed DONE result only if source path, size, mtime, paired videos,
                # and active diagnostic config fingerprint all match (never reuse ERROR/SYSTEM)
                reuse = (
                    prev is not None
                    and prev.get("status") == "DONE"
                    and prev.get("pose_path") == item.pose_path
                    and prev.get("size_bytes") == item.size_bytes
                    and cur_mtime is not None
                    and prev.get("mtime_ns") == cur_mtime
                    and prev.get("video_path") == item.video_path
                    and prev.get("secondary_video_path") == item.secondary_video_path
                    and prev.get("config_fingerprint") == item_cfg_fp
                )
                if reuse:
                    rec = dict(prev)
                    rec["video_path"] = item.video_path
                    rec["secondary_video_path"] = item.secondary_video_path
                    rec["title"] = item.title
                    rec["rel_path"] = item.rel_path
                    rec["format"] = item.format
                    rec["media_type"] = "video_only" if is_vid_only else "pose"
                else:
                    rec = {
                        "episode_id": item.episode_id,
                        "title": item.title,
                        "rel_path": item.rel_path,
                        "format": item.format,
                        "media_type": "video_only" if is_vid_only else "pose",
                        "pose_path": item.pose_path,
                        "video_path": item.video_path,
                        "gripper_path": item.gripper_path,
                        "is_dual_arm": item.is_dual_arm,
                        "secondary_video_path": item.secondary_video_path,
                        "has_video": bool(item.video_path or item.secondary_video_path),
                        "video_count": int(bool(item.video_path)) + int(bool(item.secondary_video_path)),
                        "has_gripper": bool(item.gripper_path or item.secondary_gripper_path),
                        "size_bytes": item.size_bytes,
                        "mtime_ns": cur_mtime,
                        "config_fingerprint": None,
                        "status": "PENDING",
                        "verdict": None,
                        "health_score": None,
                        "error_count": 0,
                        "warn_count": 0,
                        "system_notice_count": 0,
                        "frame_count": 0,
                        "duration_s": 0.0,
                        "ate_rmse_mm": None,
                        "inspect_ms": None,
                        "top_issues": [],
                        "error_message": None,
                        "checked_at": None,
                        "review_status": prev.get("review_status", "unreviewed") if prev else "unreviewed",
                        "review_note": prev.get("review_note", "") if prev else "",
                    }
                self.records[item.episode_id] = rec

            self._persist_locked()
            return self.get_status()

    def _persist_locked(self) -> None:
        if self.root_dir is None:
            return
        payload = {
            "schema_version": "1.0",
            "root_dir": str(self.root_dir),
            "updated_at": _now_iso(),
            "max_episodes": self.max_episodes,
            "total_found": self.total_found,
            "truncated": self.truncated,
            "items": [self.records[eid] for eid in self.order],
        }
        _atomic_write_json(self._state_path(), payload)

    def _batch_expects_video_locked(self) -> bool:
        pose_items = [
            it for it in self.items_by_id.values()
            if it.media_type != "video_only" and it.format != "video"
        ]
        total = len(pose_items)
        if total < 2:
            return False
        with_vid = sum(
            1 for it in pose_items
            if it.video_path or it.secondary_video_path
        )
        return (with_vid / float(total)) >= 0.5

    def _inspect_single_item(self, episode_id: str) -> Dict[str, Any]:
        with self._lock:
            gen = self._scan_gen
            item = self.items_by_id.get(episode_id)
            rec = self.records.get(episode_id)
            if item is None or rec is None:
                raise KeyError(f"未知会话 ID: {episode_id}")
            rec["status"] = "RUNNING"
            rec["error_message"] = None
            ws = self.workspace
            cfg = self.config
            vcfg = self.video_qa_config
            prof = self.profile
            enable_vis = self.enable_visual_verify
            expect_video = self._batch_expects_video_locked()
            is_vid_only = item.media_type == "video_only" or item.format == "video"
            cfg_fp = compute_video_qa_fingerprint(vcfg) if is_vid_only else compute_config_fingerprint(
                ws, cfg, enable_visual_verify=enable_vis
            )
            report_path = self._report_path(episode_id)

        t0 = time.perf_counter()
        try:
            if is_vid_only:
                ep, report = analyze_video_episode(
                    Path(item.video_path or item.pose_path),
                    episode_id=item.episode_id,
                    title=item.title,
                    secondary_video_path=Path(item.secondary_video_path) if item.secondary_video_path else None,
                    config=vcfg,
                )
            else:
                ep = load_discovered_episode(item, profile=prof)
                report = analyze_episode(
                    ep,
                    workspace=ws,
                    config=cfg,
                    enable_visual_verify=enable_vis,
                    expect_video=expect_video,
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            unique_rules: List[str] = []
            for ev in report.events:
                if ev.rule not in unique_rules:
                    unique_rules.append(ev.rule)

            with self._lock:
                # Discard result cleanly if user switched folders while worker was busy
                if gen != self._scan_gen or episode_id not in self.records:
                    return {}
                # Persist lightweight video-QA series so opening review UI is instant (<10ms)
                report.save_json(report_path, include_series=is_vid_only)
                rec = self.records[episode_id]
                rec["status"] = "DONE"
                rec["verdict"] = report.verdict
                rec["health_score"] = report.health_score
                rec["error_count"] = report.error_count
                rec["warn_count"] = report.warn_count
                rec["system_notice_count"] = len(report.system_notices)
                rec["frame_count"] = report.frame_count
                rec["duration_s"] = round(report.duration_s, 3)
                rec["ate_rmse_mm"] = round(report.alignment.ate_rmse_mm, 3) if report.alignment else None
                rec["inspect_ms"] = elapsed_ms
                rec["mtime_ns"] = _file_mtime_ns(item.pose_path)
                rec["config_fingerprint"] = cfg_fp
                rec["top_issues"] = unique_rules[:5]
                rec["error_message"] = None
                rec["checked_at"] = _now_iso()
                self._persist_locked()
                return dict(rec)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            is_system_err = isinstance(exc, (OSError, TimeoutError, subprocess.SubprocessError))
            with self._lock:
                if gen != self._scan_gen or episode_id not in self.records:
                    return {}
                rec = self.records[episode_id]
                rec["status"] = "SYSTEM" if is_system_err else "ERROR"
                rec["verdict"] = None if is_system_err else "FAIL"
                rec["health_score"] = None if is_system_err else 0
                rec["inspect_ms"] = elapsed_ms
                rec["config_fingerprint"] = None
                rec["error_message"] = str(exc)
                rec["checked_at"] = _now_iso()
                self._persist_locked()
                return dict(rec)

    def inspect_one(self, episode_id: str) -> Dict[str, Any]:
        """Synchronously inspect (or re-inspect) one specific episode."""
        return self._inspect_single_item(episode_id)

    def start(self, recheck_errors: bool = False) -> Dict[str, Any]:
        """Start or resume streaming background inspection for all PENDING items."""
        with self._lock:
            if self.root_dir is None:
                raise RuntimeError("请先扫描一个数据文件夹")
            if self._worker is not None and self._worker.is_alive():
                return self.get_status()

            if recheck_errors:
                for eid in self.order:
                    if self.records[eid]["status"] in ("ERROR", "SYSTEM"):
                        self.records[eid]["status"] = "PENDING"
                self._persist_locked()

            self._stop_event.clear()
            self._worker = threading.Thread(target=self._run_loop, name="robocheck-batch-worker", daemon=True)
            self._worker.start()
            return self.get_status()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            next_id: Optional[str] = None
            with self._lock:
                for eid in self.order:
                    if self.records[eid]["status"] == "PENDING":
                        next_id = eid
                        break
            if next_id is None:
                break
            self._inspect_single_item(next_id)
            if self.step_delay_s > 0.0:
                if self._stop_event.wait(self.step_delay_s):
                    break

    def pause(self, wait: bool = True, timeout: float = 5.0) -> Dict[str, Any]:
        """Pause streaming queue cleanly; already-checked items remain persisted."""
        self._stop_event.set()
        worker = None
        with self._lock:
            worker = self._worker
        if wait and worker is not None and worker.is_alive():
            worker.join(timeout=timeout)
        return self.get_status()

    def reset_pending(self, clear_reviews: bool = False) -> Dict[str, Any]:
        """Reset all items back to PENDING so the batch can be re-inspected."""
        self.pause(wait=True)
        with self._lock:
            for eid in self.order:
                rec = self.records[eid]
                rec["status"] = "PENDING"
                rec["verdict"] = None
                rec["health_score"] = None
                rec["error_count"] = 0
                rec["warn_count"] = 0
                rec["system_notice_count"] = 0
                rec["frame_count"] = 0
                rec["duration_s"] = 0.0
                rec["ate_rmse_mm"] = None
                rec["inspect_ms"] = None
                rec["config_fingerprint"] = None
                rec["top_issues"] = []
                rec["error_message"] = None
                rec["checked_at"] = None
                if clear_reviews:
                    rec["review_status"] = "unreviewed"
                    rec["review_note"] = ""
            self._persist_locked()
            return self.get_status()

    def set_review(self, episode_id: str, review_status: str, note: str = "") -> Dict[str, Any]:
        """Record human operator review conclusion (saved outside source dir)."""
        if review_status not in VALID_REVIEWS:
            raise ValueError(f"无效复核状态: {review_status}")
        with self._lock:
            if episode_id not in self.records:
                raise KeyError(f"未知会话 ID: {episode_id}")
            self.records[episode_id]["review_status"] = review_status
            self.records[episode_id]["review_note"] = note.strip()
            self._persist_locked()
            return dict(self.records[episode_id])

    def load_episode_payload(self, episode_id: str, pose_source: str = "auto") -> Dict[str, Any]:
        """Load full normalized Episode dict + cached server diagnostic report (with visual_check)."""
        with self._lock:
            item = self.items_by_id.get(episode_id)
            prof = self.profile
            vcfg = self.video_qa_config
            expect_video = self._batch_expects_video_locked()
        if item is None:
            raise KeyError(f"未知会话 ID: {episode_id}")

        if item.media_type == "video_only" or item.format == "video":
            rp = self._report_path(episode_id)
            cached_report: Optional[Dict[str, Any]] = None
            if rp.exists():
                try:
                    cand = json.loads(rp.read_text(encoding="utf-8"))
                    if isinstance(cand, dict) and isinstance(cand.get("series"), dict) and "motion_mad" in cand["series"]:
                        cached_report = cand
                except Exception:
                    cached_report = None

            if cached_report is not None:
                vmeta = (cached_report.get("visual_summary") or {}).get("video_qa") or {}
                t_ser = cached_report["series"].get("t") or [0.0]
                sec_ser = (cached_report["series"].get("secondary") or {}).get("t") or []
                is_dual = bool(item.secondary_video_path)
                res_str = (
                    f"{vmeta.get('width', 0)}×{vmeta.get('height', 0)}"
                    if (vmeta.get("width") and vmeta.get("height"))
                    else "未知分辨率"
                )
                desc = (
                    f"{'双路纯视频第一级硬质检' if is_dual else '纯视频第一级硬质检'}"
                    f"（{res_str} · {vmeta.get('fps', 30)} FPS · {str(vmeta.get('codec', '')).upper()} · "
                    f"时长 {cached_report.get('duration_s', 0):.2f}s · 采样 {len(t_ser)} 帧）"
                )
                payload = {
                    "schema_version": "1.0",
                    "episode_id": item.episode_id,
                    "title": item.title,
                    "description": desc,
                    "source_format": "video-only",
                    "fps_pose": float(vmeta.get("sample_fps") or 4.0),
                    "fps_video": float(vmeta.get("fps") or 30.0),
                    "duration_s": float(cached_report.get("duration_s") or 0.0),
                    "video_file": item.video_path,
                    "workspace": cached_report.get("workspace") or {"name": "Pure-Video Level-1 QA", "workspace_check_enabled": False},
                    "frames": [{"t": float(t), "pos": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]} for t in t_ser],
                    "tags": ["video-only", "level1-qa"] + (["dual-camera"] if is_dual else []),
                    "is_dual_arm": is_dual,
                    "primary_label": "cam_left" if is_dual else "cam_main",
                    "secondary_label": "cam_right" if is_dual else "right_hand",
                    "secondary_video_file": item.secondary_video_path,
                    "secondary_fps_pose": float(vmeta.get("sample_fps") or 4.0),
                    "secondary_frames": [{"t": float(t), "pos": [0.0, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]} for t in sec_ser],
                    "device_mode": "video_only",
                    "has_gripper": False,
                    "media_type": "video_only",
                    "available_sources": ["video"],
                    "active_source": "video",
                    "recommended_world_up": "z_up",
                    "server_report": cached_report,
                }
                return payload

            ep, rep = analyze_video_episode(
                Path(item.video_path or item.pose_path),
                episode_id=item.episode_id,
                title=item.title,
                secondary_video_path=Path(item.secondary_video_path) if item.secondary_video_path else None,
                config=vcfg,
            )
            rep.save_json(rp, include_series=True)
            payload = ep.to_dict()
            payload["media_type"] = "video_only"
            payload["available_sources"] = ["video"]
            payload["active_source"] = "video"
            payload["recommended_world_up"] = "z_up"
            payload["server_report"] = rep.to_dict(include_series=True)
            return payload

        has_raw = bool(item.raw_pose_path)
        active_source = "raw" if ((pose_source in ("raw", "auto")) and has_raw) else "merged"
        ep = load_discovered_episode(item, profile=prof, pose_source=active_source)
        payload = ep.to_dict()
        payload["expect_video"] = expect_video
        payload["available_sources"] = ["raw", "merged"] if has_raw else ["merged"]
        payload["active_source"] = active_source
        if active_source == "raw":
            payload["recommended_world_up"] = "y_up"
        elif ep.device_mode == "ego_camera" and ep.frames:
            p0 = ep.frames[0].pos
            near_origin = (p0[0] * p0[0] + p0[1] * p0[1] + p0[2] * p0[2]) < 0.0025
            payload["recommended_world_up"] = "y_up" if (not near_origin and "vive" in item.rel_path.lower()) else "z_up"
        else:
            payload["recommended_world_up"] = "z_up"
        rp = self._report_path(episode_id)
        if rp.exists():
            try:
                payload["server_report"] = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                pass
        return payload

    def get_item(self, episode_id: str) -> Optional[DiscoveredItem]:
        with self._lock:
            return self.items_by_id.get(episode_id)

    def get_status(self) -> Dict[str, Any]:
        """Return live queue progress, triage counts, and sorted/ordered items."""
        with self._lock:
            items = [dict(self.records[eid]) for eid in self.order]
            total = len(items)
            done = sum(1 for x in items if x["status"] == "DONE")
            running = sum(1 for x in items if x["status"] == "RUNNING")
            pending = sum(1 for x in items if x["status"] == "PENDING")
            errors_io = sum(1 for x in items if x["status"] == "ERROR")
            system_err = sum(1 for x in items if x["status"] == "SYSTEM")
            pass_cnt = sum(1 for x in items if x["status"] == "DONE" and x["verdict"] == "PASS")
            warn_cnt = sum(1 for x in items if x["status"] == "DONE" and x["verdict"] == "WARN")
            fail_cnt = sum(1 for x in items if x["status"] == "DONE" and x["verdict"] == "FAIL")

            rule_counts: Dict[str, int] = {}
            for x in items:
                for r in x.get("top_issues") or []:
                    rule_counts[r] = rule_counts.get(r, 0) + 1

            reviewed = sum(1 for x in items if x.get("review_status") != "unreviewed")
            cfg_fp = compute_config_fingerprint(
                self.workspace, self.config, enable_visual_verify=self.enable_visual_verify
            )
            vid_cfg_fp = compute_video_qa_fingerprint(self.video_qa_config)

            return {
                "root_dir": str(self.root_dir) if self.root_dir else None,
                "running": self._worker is not None and self._worker.is_alive(),
                "max_episodes": self.max_episodes,
                "total_found": self.total_found,
                "truncated": self.truncated,
                "config_fingerprint": cfg_fp,
                "counts": {
                    "total": total,
                    "checked": done + errors_io + system_err,
                    "done": done,
                    "running": running,
                    "pending": pending,
                    "parse_error": errors_io,
                    "system_error": system_err,
                    "pass": pass_cnt,
                    "warn": warn_cnt,
                    "fail": fail_cnt,
                    "reviewed": reviewed,
                },
                "pass_rate": round((pass_cnt / done) * 100.0, 1) if done > 0 else None,
                "rule_breakdown": rule_counts,
                "items": items,
            }

    def export_manifest(self) -> Dict[str, Any]:
        """Build standalone batch QA manifest JSON (read-only export)."""
        status = self.get_status()
        status["exported_at"] = _now_iso()
        status["tool"] = "RoboCheck"
        return status

    def export_benchmark(self) -> Dict[str, Any]:
        """Export strictly desensitized aggregate QA & human-review benchmark metrics.

        Never includes file paths, folder names, episode IDs, titles, or media paths.
        """
        with self._lock:
            items = [dict(self.records[eid]) for eid in self.order]
            cfg_fp = compute_config_fingerprint(
                self.workspace, self.config, enable_visual_verify=self.enable_visual_verify
            )
            vid_cfg_fp = compute_video_qa_fingerprint(self.video_qa_config)

        done_items = [x for x in items if x.get("status") == "DONE"]
        err_items = [x for x in items if x.get("status") == "ERROR"]
        sys_items = [x for x in items if x.get("status") == "SYSTEM"]
        pend_items = [x for x in items if x.get("status") == "PENDING"]

        pass_cnt = sum(1 for x in done_items if x.get("verdict") == "PASS")
        warn_cnt = sum(1 for x in done_items if x.get("verdict") == "WARN")
        fail_cnt = sum(1 for x in done_items if x.get("verdict") == "FAIL")

        total_frames = sum(int(x.get("frame_count") or 0) for x in done_items)
        total_dur_s = round(sum(float(x.get("duration_s") or 0.0) for x in done_items), 2)
        latencies = sorted(
            float(x["inspect_ms"]) for x in done_items if x.get("inspect_ms") is not None
        )

        # Confusion matrix on completed + human-reviewed episodes:
        #   Machine positive (flagged) = verdict in ("FAIL", "WARN")
        #   Human positive (true defect) = review_status in ("rejected", "needs_repair")
        tp = fp = tn = fn = 0
        for x in done_items:
            rev = x.get("review_status")
            if rev not in ("approved", "needs_repair", "rejected"):
                continue
            pred_pos = x.get("verdict") in ("FAIL", "WARN")
            true_pos = rev in ("needs_repair", "rejected")
            if pred_pos and true_pos:
                tp += 1
            elif pred_pos and not true_pos:
                fp += 1
            elif not pred_pos and true_pos:
                fn += 1
            else:
                tn += 1

        reviewed_done = tp + fp + tn + fn
        precision = round((tp / (tp + fp)) * 100.0, 2) if (tp + fp) > 0 else None
        recall = round((tp / (tp + fn)) * 100.0, 2) if (tp + fn) > 0 else None
        fpr = round((fp / (fp + tn)) * 100.0, 2) if (fp + tn) > 0 else None
        agreement = round(((tp + tn) / reviewed_done) * 100.0, 2) if reviewed_done > 0 else None

        rule_counts: Dict[str, int] = {}
        for x in done_items:
            for r in x.get("top_issues") or []:
                rule_counts[r] = rule_counts.get(r, 0) + 1
        rule_sorted = dict(sorted(rule_counts.items(), key=lambda kv: (-kv[1], kv[0])))

        avg_ms = round(sum(latencies) / len(latencies), 2) if latencies else None
        med_ms = round(_percentile(latencies, 50.0), 2) if latencies else None
        p95_ms = round(_percentile(latencies, 95.0), 2) if latencies else None

        md_lines = [
            "### RoboCheck 脱敏质检评测汇总",
            "",
            "| 指标 | 数值 |",
            "| :--- | :--- |",
            f"| 样本统计（完成 / 解析失败 / 工具异常 / 待检） | {len(done_items)} / {len(err_items)} / {len(sys_items)} / {len(pend_items)} |",
            f"| 质检结果分布（PASS / WARN / FAIL） | {pass_cnt} / {warn_cnt} / {fail_cnt} |",
            f"| 总帧数 / 总轨迹时长 | {total_frames:,} 帧 / {total_dur_s:.1f} s |",
            f"| 单条平均 / 中位 / P95 耗时 | {avg_ms if avg_ms is not None else '-'} ms / {med_ms if med_ms is not None else '-'} ms / {p95_ms if p95_ms is not None else '-'} ms |",
            f"| 已人工复核样本（TP / FP / TN / FN） | {reviewed_done}（{tp} / {fp} / {tn} / {fn}） |",
            f"| 异常精确率 (Precision) / 召回率 (Recall) | {f'{precision}%' if precision is not None else 'N/A'} / {f'{recall}%' if recall is not None else 'N/A'} |",
            f"| 误报率 (FPR) / 人机一致率 | {f'{fpr}%' if fpr is not None else 'N/A'} / {f'{agreement}%' if agreement is not None else 'N/A'} |",
        ]

        return {
            "tool": "RoboCheck",
            "version": __version__,
            "desensitized": True,
            "exported_at": _now_iso(),
            "config_fingerprint": cfg_fp,
            "counts": {
                "total_in_queue": len(items),
                "completed": len(done_items),
                "parse_error": len(err_items),
                "system_error": len(sys_items),
                "pending": len(pend_items),
                "pass": pass_cnt,
                "warn": warn_cnt,
                "fail": fail_cnt,
                "reviewed_completed": reviewed_done,
            },
            "throughput": {
                "total_frames": total_frames,
                "total_duration_s": total_dur_s,
                "measured_items": len(latencies),
                "avg_inspect_ms": avg_ms,
                "median_inspect_ms": med_ms,
                "p95_inspect_ms": p95_ms,
            },
            "human_eval": {
                "reviewed_done_count": reviewed_done,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision_pct": precision,
                "recall_pct": recall,
                "false_positive_rate_pct": fpr,
                "agreement_rate_pct": agreement,
            },
            "rule_breakdown": rule_sorted,
            "markdown_table": "\n".join(md_lines),
        }
