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
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from robocheck.analyzer import DiagnosticConfig, analyze_episode
from robocheck.loaders.discovery import (
    DEFAULT_MAX_EPISODES,
    DiscoveredItem,
    discover_directory,
    load_discovered_episode,
)
from robocheck.loaders.parsers import MappingProfile
from robocheck.schema import WorkspaceSpec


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


class BatchQueueManager:
    """Thread-safe streaming batch inspection queue with atomic checkpointing."""

    def __init__(self, cache_root: Optional[Path] = None) -> None:
        self.cache_root = Path(cache_root or (Path.cwd() / ".robocheck_cache")).resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self.root_dir: Optional[Path] = None
        self.max_episodes: int = DEFAULT_MAX_EPISODES
        self.total_found: int = 0
        self.truncated: bool = False
        self.profile: MappingProfile = MappingProfile()
        self.workspace: Optional[WorkspaceSpec] = None
        self.config: DiagnosticConfig = DiagnosticConfig()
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
            self.root_dir = resolved
            self.max_episodes = disc.max_episodes
            self.total_found = disc.total_found
            self.truncated = disc.truncated
            self.profile = prof or (
                MappingProfile.load(resolved / "profile.local.json")
                if (resolved / "profile.local.json").exists()
                else MappingProfile()
            )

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

                # Reuse completed result only if source pose file path & size match
                reuse = (
                    prev is not None
                    and prev.get("pose_path") == item.pose_path
                    and prev.get("size_bytes") == item.size_bytes
                    and prev.get("status") in ("DONE", "ERROR")
                )
                if reuse:
                    rec = dict(prev)
                    rec["video_path"] = item.video_path
                    rec["title"] = item.title
                    rec["rel_path"] = item.rel_path
                    rec["format"] = item.format
                else:
                    rec = {
                        "episode_id": item.episode_id,
                        "title": item.title,
                        "rel_path": item.rel_path,
                        "format": item.format,
                        "pose_path": item.pose_path,
                        "video_path": item.video_path,
                        "gripper_path": item.gripper_path,
                        "is_dual_arm": item.is_dual_arm,
                        "secondary_video_path": item.secondary_video_path,
                        "has_video": bool(item.video_path or item.secondary_video_path),
                        "video_count": int(bool(item.video_path)) + int(bool(item.secondary_video_path)),
                        "has_gripper": bool(item.gripper_path or item.secondary_gripper_path),
                        "size_bytes": item.size_bytes,
                        "status": "PENDING",
                        "verdict": None,
                        "health_score": None,
                        "error_count": 0,
                        "warn_count": 0,
                        "frame_count": 0,
                        "duration_s": 0.0,
                        "ate_rmse_mm": None,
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
        total = len(self.items_by_id)
        if total < 2:
            return False
        with_vid = sum(
            1 for it in self.items_by_id.values()
            if it.video_path or it.secondary_video_path
        )
        return (with_vid / float(total)) >= 0.5

    def _inspect_single_item(self, episode_id: str) -> Dict[str, Any]:
        with self._lock:
            item = self.items_by_id.get(episode_id)
            rec = self.records.get(episode_id)
            if item is None or rec is None:
                raise KeyError(f"未知会话 ID: {episode_id}")
            rec["status"] = "RUNNING"
            rec["error_message"] = None
            ws = self.workspace
            cfg = self.config
            prof = self.profile
            expect_video = self._batch_expects_video_locked()

        try:
            ep = load_discovered_episode(item, profile=prof)
            report = analyze_episode(
                ep,
                workspace=ws,
                config=cfg,
                enable_visual_verify=self.enable_visual_verify,
                expect_video=expect_video,
            )
            report.save_json(self._report_path(episode_id), include_series=False)

            unique_rules: List[str] = []
            for ev in report.events:
                if ev.rule not in unique_rules:
                    unique_rules.append(ev.rule)

            with self._lock:
                rec = self.records[episode_id]
                rec["status"] = "DONE"
                rec["verdict"] = report.verdict
                rec["health_score"] = report.health_score
                rec["error_count"] = report.error_count
                rec["warn_count"] = report.warn_count
                rec["frame_count"] = report.frame_count
                rec["duration_s"] = round(report.duration_s, 3)
                rec["ate_rmse_mm"] = round(report.alignment.ate_rmse_mm, 3) if report.alignment else None
                rec["top_issues"] = unique_rules[:5]
                rec["error_message"] = None
                rec["checked_at"] = _now_iso()
                self._persist_locked()
                return dict(rec)
        except Exception as exc:
            with self._lock:
                rec = self.records[episode_id]
                rec["status"] = "ERROR"
                rec["verdict"] = "FAIL"
                rec["health_score"] = 0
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
                    if self.records[eid]["status"] == "ERROR":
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
            expect_video = self._batch_expects_video_locked()
        if item is None:
            raise KeyError(f"未知会话 ID: {episode_id}")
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
            pass_cnt = sum(1 for x in items if x["status"] == "DONE" and x["verdict"] == "PASS")
            warn_cnt = sum(1 for x in items if x["status"] == "DONE" and x["verdict"] == "WARN")
            fail_cnt = sum(1 for x in items if x["status"] == "DONE" and x["verdict"] == "FAIL")

            rule_counts: Dict[str, int] = {}
            for x in items:
                for r in x.get("top_issues") or []:
                    rule_counts[r] = rule_counts.get(r, 0) + 1

            reviewed = sum(1 for x in items if x.get("review_status") != "unreviewed")

            return {
                "root_dir": str(self.root_dir) if self.root_dir else None,
                "running": self._worker is not None and self._worker.is_alive(),
                "max_episodes": self.max_episodes,
                "total_found": self.total_found,
                "truncated": self.truncated,
                "counts": {
                    "total": total,
                    "checked": done + errors_io,
                    "done": done,
                    "running": running,
                    "pending": pending,
                    "parse_error": errors_io,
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
