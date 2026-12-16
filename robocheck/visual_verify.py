"""FFmpeg / FFprobe Visual-Pose Cross-Verification Engine (zero OpenCV/NumPy deps).

Features:
  1. Container & stream header verification via `ffprobe` (readability, duration,
     frame count vs optional sibling `timestamps.csv` consistency).
  2. Video-to-pose time-axis alignment:
       - Exact offset from sibling `timestamps.csv` when absolute Unix epochs exist
       - Lightweight coarse cross-correlation fallback between low-fps visual MAD
         motion energy and pose speed when no timestamp table is present
  3. Lightweight 64x36 grayscale snippet extraction around candidate pose events
     with configurable MAD/luminance thresholds, separating tool-level issues
     (`system_notices`) from data quality verdicts.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from robocheck.mock_gen import _find_ffmpeg


_SAMPLE_W = 64
_SAMPLE_H = 36
_FRAME_BYTES = _SAMPLE_W * _SAMPLE_H

_TS_FILE_CANDIDATES = ("timestamps.csv", "timestamp.csv", "frame_timestamps.csv")
_TS_COL_CANDIDATES = (
    "timestamp_ns",
    "timestamp_us",
    "timestamp_ms",
    "timestamp_s",
    "timestamp",
    "time_ns",
    "time_s",
    "ts",
    "t",
)


def _find_ffprobe() -> Optional[str]:
    """Locate ffprobe alongside ffmpeg or on PATH."""
    found = shutil.which("ffprobe")
    if found:
        return found
    ffmpeg_exe = _find_ffmpeg()
    if ffmpeg_exe:
        p = Path(ffmpeg_exe)
        cand = p.with_name("ffprobe" + p.suffix)
        if cand.exists():
            return str(cand)
    return None


def _parse_rate_fraction(raw: Any) -> Optional[float]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if "/" in s:
        a, _, b = s.partition("/")
        try:
            num, den = float(a), float(b)
            return num / den if den > 0 else None
        except ValueError:
            return None
    try:
        v = float(s)
        return v if math.isfinite(v) and v > 0 else None
    except ValueError:
        return None


def _safe_float(val: Any) -> Optional[float]:
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    v = _safe_float(val)
    return int(round(v)) if v is not None else None


def find_sibling_timestamps_csv(video_path: Path) -> Optional[Path]:
    """Locate an optional generic per-frame timestamp table next to a video file."""
    parent = Path(video_path).parent
    if not parent.is_dir():
        return None
    for name in _TS_FILE_CANDIDATES:
        cand = parent / name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def read_video_timestamps_csv(csv_path: Path) -> Optional[Dict[str, Any]]:
    """Parse a generic video timestamp CSV (s/ms/us/ns) into seconds and summary stats."""
    try:
        text = Path(csv_path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None

    reader = csv.DictReader(lines)
    if not reader.fieldnames:
        return None

    header_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    col_key: Optional[str] = None
    col_norm: str = ""
    for cand in _TS_COL_CANDIDATES:
        if cand in header_map:
            col_key = header_map[cand]
            col_norm = cand
            break
    if col_key is None:
        return None

    raw_vals: List[float] = []
    bad_rows = 0
    for row in reader:
        v = _safe_float(row.get(col_key))
        if v is None or v <= 0.0:
            bad_rows += 1
            continue
        raw_vals.append(v)

    if not raw_vals:
        return None

    # Determine scale from explicit column suffix or numeric magnitude
    scale = 1.0
    if col_norm.endswith("_ns"):
        scale = 1e-9
    elif col_norm.endswith("_us"):
        scale = 1e-6
    elif col_norm.endswith("_ms"):
        scale = 1e-3
    else:
        mag = abs(raw_vals[0])
        if mag > 1e16:
            scale = 1e-9
        elif mag > 1e13:
            scale = 1e-6
        elif mag > 1e11:
            scale = 1e-3

    ts_s = [v * scale for v in raw_vals]
    non_mono = 0
    pos_dts: List[float] = []
    for i in range(1, len(ts_s)):
        dt = ts_s[i] - ts_s[i - 1]
        if dt <= 0.0:
            non_mono += 1
        else:
            pos_dts.append(dt)

    duration_s = max(0.0, ts_s[-1] - ts_s[0]) if len(ts_s) >= 2 else 0.0
    avg_fps = ((len(ts_s) - 1) / duration_s) if duration_s > 0.0 else None

    return {
        "path": str(csv_path),
        "row_count": len(ts_s),
        "bad_rows": bad_rows,
        "monotonic_violations": non_mono,
        "first_s": ts_s[0],
        "last_s": ts_s[-1],
        "duration_s": duration_s,
        "avg_fps": round(avg_fps, 3) if avg_fps is not None else None,
        "max_gap_s": round(max(pos_dts), 4) if pos_dts else None,
    }


def probe_video_header(video_path: Path, timeout_s: float = 8.0) -> Dict[str, Any]:
    """Inspect video container & stream metadata via ffprobe without decoding full video."""
    ffprobe_exe = _find_ffprobe()
    if not ffprobe_exe:
        return {"ok": False, "available": False, "system_error": False, "reason": "ffprobe_not_found"}

    vp = Path(video_path)
    if not vp.is_file() or vp.stat().st_size < 128:
        return {"ok": False, "available": True, "system_error": False, "reason": "empty_or_missing"}

    cmd = [
        ffprobe_exe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration",
        "-of", "json",
        str(vp),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "available": True, "system_error": True, "reason": "ffprobe_timeout"}
    except OSError as exc:
        return {"ok": False, "available": True, "system_error": True, "reason": f"ffprobe_os_error: {exc}"}

    if proc.returncode != 0:
        err = (proc.stderr or "").strip()[:200] or f"exit={proc.returncode}"
        return {"ok": False, "available": True, "system_error": False, "reason": f"decode_header_failed: {err}"}

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return {"ok": False, "available": True, "system_error": True, "reason": "ffprobe_invalid_json"}

    streams = data.get("streams") or []
    if not streams or not isinstance(streams[0], dict):
        return {"ok": False, "available": True, "system_error": False, "reason": "no_video_stream"}

    st = streams[0]
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    dur = _safe_float(st.get("duration")) or _safe_float(fmt.get("duration"))
    fps = _parse_rate_fraction(st.get("avg_frame_rate")) or _parse_rate_fraction(st.get("r_frame_rate"))
    nb_frames = _safe_int(st.get("nb_frames"))

    return {
        "ok": True,
        "available": True,
        "system_error": False,
        "codec": st.get("codec_name"),
        "width": _safe_int(st.get("width")),
        "height": _safe_int(st.get("height")),
        "fps": round(fps, 3) if fps is not None else None,
        "duration_s": round(dur, 4) if dur is not None else None,
        "frame_count": nb_frames,
    }


def extract_gray_frames(
    video_path: Path,
    start_s: float,
    duration_s: float,
    fps: int = 15,
    timeout_s: float = 15.0,
) -> List[bytes]:
    """Extract lightweight 64x36 grayscale frames from a local video window via FFmpeg."""
    frames, _ = _extract_gray_frames_checked(video_path, start_s, duration_s, fps=fps, timeout_s=timeout_s)
    return frames


def _extract_gray_frames_checked(
    video_path: Path,
    start_s: float,
    duration_s: float,
    fps: int = 15,
    timeout_s: float = 15.0,
) -> Tuple[List[bytes], Optional[str]]:
    """Extract grayscale frames and distinguish tool timeouts/OS errors from empty data."""
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        return [], "ffmpeg_not_found"
    vp = Path(video_path)
    if not vp.exists() or vp.stat().st_size < 1024:
        return [], None

    t_start = max(0.0, float(start_s))
    dur = max(0.20, float(duration_s))

    cmd = [
        ffmpeg_exe,
        "-loglevel", "error",
        "-ss", f"{t_start:.3f}",
        "-i", str(vp),
        "-t", f"{dur:.3f}",
        "-vf", f"fps={fps},scale={_SAMPLE_W}:{_SAMPLE_H},format=gray",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout_s,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return [], "ffmpeg_timeout"
    except OSError as exc:
        return [], f"ffmpeg_os_error: {exc}"

    if proc.returncode != 0 or len(proc.stdout) < _FRAME_BYTES:
        return [], None

    raw = proc.stdout
    n_frames = len(raw) // _FRAME_BYTES
    return [raw[i * _FRAME_BYTES : (i + 1) * _FRAME_BYTES] for i in range(n_frames)], None


def compute_visual_stats(frames: Sequence[bytes]) -> Dict[str, float]:
    """Compute min/mean brightness (0..255) and peak/mean inter-frame MAD (0..255)."""
    if not frames:
        return {"frame_count": 0.0, "min_luma": 0.0, "mean_luma": 0.0, "peak_mad": 0.0, "mean_mad": 0.0}

    lumas = [sum(f) / float(len(f)) for f in frames]
    mads: List[float] = []
    for i in range(1, len(frames)):
        f1 = frames[i - 1]
        f2 = frames[i]
        diff = sum(abs(a - b) for a, b in zip(f1, f2)) / float(len(f1))
        mads.append(diff)

    return {
        "frame_count": float(len(frames)),
        "min_luma": min(lumas),
        "mean_luma": sum(lumas) / float(len(lumas)),
        "peak_mad": max(mads) if mads else 0.0,
        "mean_mad": (sum(mads) / float(len(mads))) if mads else 0.0,
    }


def _pearson_corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 6:
        return 0.0
    ma = sum(a[:n]) / n
    mb = sum(b[:n]) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for i in range(n):
        va = a[i] - ma
        vb = b[i] - mb
        num += va * vb
        da += va * va
        db += vb * vb
    denom = math.sqrt(da * db)
    return (num / denom) if denom > 1e-9 else 0.0


def estimate_time_offset_xcorr(
    video_path: Path,
    pose_ts: Sequence[float],
    pose_energy: Sequence[float],
    duration_s: float,
    sample_fps: int = 5,
    max_lag_s: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """Estimate video-pose time offset via coarse cross-correlation of visual MAD vs pose speed.

    Convention: `t_video = t_pose + offset_s`.
    Returns dict `{offset_s, correlation, r_zero}` only when correlation confidence is clear.
    """
    if duration_s < 2.5 or len(pose_ts) < 20 or len(pose_ts) != len(pose_energy):
        return None

    win_dur = min(duration_s, 12.0)
    frames, err = _extract_gray_frames_checked(video_path, 0.0, win_dur, fps=sample_fps, timeout_s=10.0)
    if err or len(frames) < 12:
        return None

    dt_grid = 1.0 / float(sample_fps)
    vid_mads: List[float] = []
    for i in range(1, len(frames)):
        f1, f2 = frames[i - 1], frames[i]
        vid_mads.append(sum(abs(a - b) for a, b in zip(f1, f2)) / float(len(f1)))

    n_bins = len(vid_mads)
    if n_bins < 10:
        return None

    # Bin pose motion energy onto the same uniform dt_grid
    pose_bins = [0.0] * n_bins
    pose_counts = [0] * n_bins
    t0 = pose_ts[0]
    for t, e in zip(pose_ts, pose_energy):
        if not (math.isfinite(t) and math.isfinite(e)):
            continue
        b = int((t - t0) / dt_grid)
        if 0 <= b < n_bins:
            pose_bins[b] += e
            pose_counts[b] += 1
    pose_grid = [pose_bins[k] / pose_counts[k] if pose_counts[k] > 0 else 0.0 for k in range(n_bins)]

    # Test integer bin shifts k: t_video = t_pose + k * dt_grid
    max_shift = min(int(round(max_lag_s * sample_fps)), n_bins // 3)
    best_k = 0
    best_r = -2.0
    r_zero = _pearson_corr(pose_grid, vid_mads)

    for k in range(-max_shift, max_shift + 1):
        if k >= 0:
            p_slice = pose_grid[: n_bins - k]
            v_slice = vid_mads[k:]
        else:
            p_slice = pose_grid[-k:]
            v_slice = vid_mads[: n_bins + k]
        r = _pearson_corr(p_slice, v_slice)
        if r > best_r:
            best_r = r
            best_k = k

    if best_r >= 0.45 and (best_r - r_zero) >= 0.12:
        return {
            "offset_s": round(best_k * dt_grid, 3),
            "correlation": round(best_r, 3),
            "r_zero": round(r_zero, 3),
        }
    return None


def cross_verify_arm_video(
    video_path: Path,
    events: List[Any],
    duration_s: float,
    arm: str = "main",
    trajectory_span_m: float = 0.0,
    max_event_checks: int = 8,
    epoch_t0_s: Optional[float] = None,
    pose_ts: Optional[Sequence[float]] = None,
    pose_energy: Optional[Sequence[float]] = None,
    static_mad: float = 2.2,
    motion_mad: float = 7.5,
    black_luma: float = 8.0,
    video_duration_tol_s: float = 0.75,
    video_frame_count_tol: int = 5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Cross-verify pose anomaly events against aligned video headers and frame snippets.

    Mutates matching events in-place to attach `.visual_check` metadata, and
    returns `(extra_video_events_dicts, visual_summary_dict)`.
    """
    vp = Path(video_path)
    prefix = "[左手] " if arm == "left" else ("[右手] " if arm == "right" else "")
    extra_events: List[Dict[str, Any]] = []
    system_notices: List[Dict[str, str]] = []

    if not vp.exists():
        return [], {"available": False, "arm": arm, "reason": "video_missing", "system_notices": []}

    # 1. Container & header inspection via ffprobe + optional sibling timestamps.csv
    probe = probe_video_header(vp)
    ts_csv_path = find_sibling_timestamps_csv(vp)
    ts_info = read_video_timestamps_csv(ts_csv_path) if ts_csv_path else None

    if probe.get("system_error"):
        system_notices.append({"code": "ffprobe_error", "arm": arm, "detail": str(probe.get("reason", ""))})
    elif not probe.get("available"):
        system_notices.append({"code": "ffprobe_unavailable", "arm": arm, "detail": "未检测到 ffprobe，跳过视频容器头与帧数核验"})
    elif not probe.get("ok"):
        extra_events.append(
            {
                "rule": "video_unreadable",
                "severity": "error",
                "arm": arm,
                "t_start": 0.0,
                "t_end": max(0.0, float(duration_s)),
                "frame_start": 0,
                "frame_end": 0,
                "peak_value": 1.0,
                "unit": "files",
                "message": f"{prefix}视频容器无法正常解码（ffprobe: {probe.get('reason')}）",
            }
        )
    else:
        vid_dur = probe.get("duration_s")
        vid_frames = probe.get("frame_count")
        if ts_info is not None:
            if vid_dur is not None and ts_info["duration_s"] > 0.0:
                diff_s = abs(vid_dur - ts_info["duration_s"])
                if diff_s > video_duration_tol_s:
                    extra_events.append(
                        {
                            "rule": "video_timestamp_mismatch",
                            "severity": "warn",
                            "arm": arm,
                            "t_start": 0.0,
                            "t_end": max(0.0, float(duration_s)),
                            "frame_start": 0,
                            "frame_end": 0,
                            "peak_value": round(diff_s, 3),
                            "unit": "s",
                            "message": (
                                f"{prefix}视频时长与 timestamps.csv 偏差 {diff_s:.2f}s"
                                f"（视频 {vid_dur:.2f}s vs 时间戳 {ts_info['duration_s']:.2f}s）"
                            ),
                        }
                    )
            if vid_frames is not None and ts_info["row_count"] > 0:
                f_diff = abs(vid_frames - ts_info["row_count"])
                if f_diff > video_frame_count_tol:
                    extra_events.append(
                        {
                            "rule": "video_frame_count_mismatch",
                            "severity": "warn",
                            "arm": arm,
                            "t_start": 0.0,
                            "t_end": max(0.0, float(duration_s)),
                            "frame_start": 0,
                            "frame_end": 0,
                            "peak_value": float(f_diff),
                            "unit": "frames",
                            "message": (
                                f"{prefix}视频总帧数与 timestamps.csv 行数不一致"
                                f"（视频 {vid_frames} 帧 vs 时间戳 {ts_info['row_count']} 行，差 {f_diff} 帧）"
                            ),
                        }
                    )
        elif vid_dur is not None and duration_s >= 2.0 and (duration_s - vid_dur) > max(2.0, 0.35 * duration_s):
            extra_events.append(
                {
                    "rule": "video_truncated",
                    "severity": "warn",
                    "arm": arm,
                    "t_start": vid_dur,
                    "t_end": float(duration_s),
                    "frame_start": 0,
                    "frame_end": 0,
                    "peak_value": round(duration_s - vid_dur, 2),
                    "unit": "s",
                    "message": f"{prefix}视频时长显著短于轨迹时长（视频 {vid_dur:.2f}s vs 轨迹 {duration_s:.2f}s，疑似截断）",
                }
            )

    if not _find_ffmpeg():
        system_notices.append({"code": "ffmpeg_unavailable", "arm": arm, "detail": "未检测到 FFmpeg，跳过像素帧差视位校验"})
        return extra_events, {
            "available": False,
            "arm": arm,
            "reason": "ffmpeg_not_found",
            "video_probe": probe if probe.get("ok") else None,
            "system_notices": system_notices,
        }

    # 2. Estimate video-to-pose time offset: t_video = t_pose + time_offset_s
    time_offset_s = 0.0
    offset_method = "assumed_zero"
    offset_meta: Dict[str, Any] = {}
    if (
        epoch_t0_s is not None
        and ts_info is not None
        and abs(ts_info["first_s"]) > 1e5
        and abs(epoch_t0_s - ts_info["first_s"]) <= 30.0
    ):
        time_offset_s = round(epoch_t0_s - ts_info["first_s"], 4)
        offset_method = "timestamps_csv"
        offset_meta = {"timestamps_file": Path(ts_info["path"]).name}
    elif pose_ts is not None and pose_energy is not None:
        xc = estimate_time_offset_xcorr(vp, pose_ts, pose_energy, duration_s=duration_s)
        if xc is not None:
            time_offset_s = xc["offset_s"]
            offset_method = "cross_correlation"
            offset_meta = xc

    # 3. Global quick video health check (3 short probes at 20%, 50%, 80%)
    probe_stats: List[Dict[str, float]] = []
    vid_dur_eff = float(probe["duration_s"]) if (probe.get("ok") and probe.get("duration_s")) else max(0.5, float(duration_s))
    dur = max(0.5, vid_dur_eff)
    tool_timeout_hit = False
    for frac in (0.20, 0.50, 0.80):
        t_probe = max(0.0, min(dur - 0.25, dur * frac))
        frames, err = _extract_gray_frames_checked(vp, t_probe, 0.28, fps=12)
        if err:
            tool_timeout_hit = True
            system_notices.append({"code": err, "arm": arm, "detail": f"FFmpeg 全局抽帧异常 ({err})"})
            break
        if frames:
            st = compute_visual_stats(frames)
            st["t"] = t_probe
            probe_stats.append(st)

    if not probe_stats:
        return extra_events, {
            "available": False,
            "arm": arm,
            "reason": "ffmpeg_timeout" if tool_timeout_hit else "unable_to_decode",
            "time_offset_s": time_offset_s,
            "offset_method": offset_method,
            "video_probe": probe if probe.get("ok") else None,
            "system_notices": system_notices,
        }

    min_global_luma = min(s["min_luma"] for s in probe_stats)
    max_global_mad = max(s["peak_mad"] for s in probe_stats)

    if min_global_luma < black_luma:
        bad_p = min(probe_stats, key=lambda s: s["min_luma"])
        extra_events.append(
            {
                "rule": "video_black_frame",
                "severity": "error",
                "arm": arm,
                "t_start": max(0.0, bad_p["t"] - time_offset_s),
                "t_end": max(0.0, bad_p["t"] - time_offset_s + 0.25),
                "frame_start": 0,
                "frame_end": 0,
                "peak_value": round(min_global_luma, 2),
                "unit": "luma",
                "message": f"{prefix}视频画面检测到黑帧（最低平均亮度 {min_global_luma:.1f} < {black_luma:.1f}）",
                "visual_check": {
                    "status": "video_black",
                    "badge": "🎬 视频黑帧",
                    "detail": f"亮度 {min_global_luma:.1f}",
                    "peak_mad": round(bad_p["peak_mad"], 2),
                    "min_luma": round(min_global_luma, 1),
                },
            }
        )
    elif max_global_mad < 0.15 and trajectory_span_m > 0.08:
        extra_events.append(
            {
                "rule": "video_frozen",
                "severity": "error",
                "arm": arm,
                "t_start": max(0.0, probe_stats[0]["t"] - time_offset_s),
                "t_end": max(0.0, probe_stats[-1]["t"] - time_offset_s),
                "frame_start": 0,
                "frame_end": 0,
                "peak_value": round(max_global_mad, 3),
                "unit": "mad",
                "message": f"{prefix}视频画面疑似全程冻结/重复帧（帧差 MAD={max_global_mad:.2f}，但轨迹实际移动 {trajectory_span_m*100:.1f}cm）",
                "visual_check": {
                    "status": "video_frozen",
                    "badge": "🎬 视频卡死",
                    "detail": f"全片帧差仅 {max_global_mad:.2f}",
                    "peak_mad": round(max_global_mad, 2),
                    "min_luma": round(min_global_luma, 1),
                },
            }
        )

    # 4. Targeted cross-check on candidate pose glitches/jumps/freezes using aligned video time
    checked_count = 0
    confirmed_glitches = 0
    motion_matches = 0
    static_pauses = 0

    freeze_motion_mad = max(static_mad + 1.3, 3.5)
    freeze_static_mad = min(static_mad * 0.7, 1.5)
    target_rules = {"position_jump", "micro_glitch", "tracking_freeze"}

    for ev in events:
        if checked_count >= max_event_checks:
            break
        if getattr(ev, "arm", "main") != arm:
            continue
        if ev.rule not in target_rules:
            continue

        t_vid_start = ev.t_start + time_offset_s
        t_vid_end = ev.t_end + time_offset_s
        if t_vid_end < -0.25 or t_vid_start > dur + 0.25:
            ev.visual_check = {
                "status": "out_of_video_range",
                "badge": "🎬 超出视频时间覆盖",
                "detail": f"对齐后事件时刻 {t_vid_start:.2f}s 超出视频时长 {dur:.2f}s（偏移 {time_offset_s:+.2f}s）",
                "time_offset_s": time_offset_s,
                "offset_method": offset_method,
            }
            continue

        win_start = max(0.0, t_vid_start - 0.18)
        win_dur = max(0.42, (t_vid_end - t_vid_start) + 0.36)
        frames, err = _extract_gray_frames_checked(vp, win_start, win_dur, fps=15)
        if err:
            system_notices.append({"code": err, "arm": arm, "detail": f"局部事件抽帧异常 ({err})"})
            continue
        if len(frames) < 2:
            continue

        st = compute_visual_stats(frames)
        peak_mad = st["peak_mad"]
        min_luma = st["min_luma"]
        checked_count += 1

        if min_luma < black_luma:
            vc = {
                "status": "video_black",
                "badge": "🎬 异常处黑帧",
                "detail": f"视频亮度 {min_luma:.1f}，疑似相机遮挡或黑帧",
                "peak_mad": round(peak_mad, 2),
                "min_luma": round(min_luma, 1),
                "time_offset_s": time_offset_s,
                "offset_method": offset_method,
            }
        elif ev.rule in ("position_jump", "micro_glitch"):
            if peak_mad < static_mad:
                confirmed_glitches += 1
                vc = {
                    "status": "confirmed_glitch",
                    "badge": "🔴 视位矛盾 · 疑似定位毛刺",
                    "detail": f"对齐视频画面近乎静止 (MAD={peak_mad:.1f} < {static_mad:.1f})，但位姿突变，建议复核",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                    "time_offset_s": time_offset_s,
                    "offset_method": offset_method,
                }
                if ev.rule == "micro_glitch":
                    ev.severity = "error"
            elif peak_mad >= motion_mad:
                motion_matches += 1
                vc = {
                    "status": "visual_motion_match",
                    "badge": "🟡 视位同步 · 疑似人手真实动作",
                    "detail": f"对齐视频画面同步剧烈运动 (MAD={peak_mad:.1f} >= {motion_mad:.1f})，请对照画面确认是否快挥/磕碰",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                    "time_offset_s": time_offset_s,
                    "offset_method": offset_method,
                }
            else:
                vc = {
                    "status": "uncertain_check",
                    "badge": "🟠 视位微动 · 建议复核",
                    "detail": f"视频画面有轻微运动 (MAD={peak_mad:.1f})，建议点开视频复核",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                    "time_offset_s": time_offset_s,
                    "offset_method": offset_method,
                }
        else:  # tracking_freeze
            if peak_mad >= freeze_motion_mad:
                confirmed_glitches += 1
                vc = {
                    "status": "confirmed_freeze",
                    "badge": "🔴 视位矛盾 · 疑似追踪冻结",
                    "detail": f"对齐视频画面在明显移动 (MAD={peak_mad:.1f})，但位姿坐标冻结不动",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                    "time_offset_s": time_offset_s,
                    "offset_method": offset_method,
                }
            elif peak_mad < freeze_static_mad:
                static_pauses += 1
                vc = {
                    "status": "static_pause",
                    "badge": "🟢 视位一致 · 疑似人手静止停顿",
                    "detail": f"视频与位姿同步静止 (MAD={peak_mad:.1f})，已降级为提示",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                    "time_offset_s": time_offset_s,
                    "offset_method": offset_method,
                }
                ev.severity = "warn"
            else:
                vc = {
                    "status": "uncertain_check",
                    "badge": "🟠 视位微动 · 建议复核",
                    "detail": f"冻结期间画面微动 (MAD={peak_mad:.1f})",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                    "time_offset_s": time_offset_s,
                    "offset_method": offset_method,
                }

        ev.visual_check = vc

    summary: Dict[str, Any] = {
        "available": True,
        "arm": arm,
        "probes_checked": len(probe_stats),
        "events_cross_checked": checked_count,
        "confirmed_glitches": confirmed_glitches,
        "motion_matches": motion_matches,
        "static_pauses": static_pauses,
        "min_luma": round(min_global_luma, 1),
        "max_probe_mad": round(max_global_mad, 2),
        "time_offset_s": time_offset_s,
        "offset_method": offset_method,
        "offset_meta": offset_meta,
        "video_probe": probe if probe.get("ok") else None,
        "system_notices": system_notices,
    }
    return extra_events, summary
