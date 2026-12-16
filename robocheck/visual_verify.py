"""FFmpeg-based Visual-Pose Cross-Verification Engine (zero OpenCV/NumPy deps).

Extracts tiny 64x36 grayscale frame snippets around candidate pose glitches
using fast FFmpeg keyframe seeking (`-ss` before `-i`), computes inter-frame
Visual Motion Energy (MAD) and luminance, and cross-checks:
  - Pose spike + Static video     -> confirmed_glitch (optical tracker fault!)
  - Pose spike + Strong video mv  -> visual_motion_match (likely real hand bump)
  - Pose freeze + Moving video    -> confirmed_freeze (tracker stuck!)
  - Pose freeze + Static video    -> static_pause (human held still, downgrade!)
  - Global black frame / frozen video checks
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from robocheck.mock_gen import _find_ffmpeg


_SAMPLE_W = 64
_SAMPLE_H = 36
_FRAME_BYTES = _SAMPLE_W * _SAMPLE_H


def extract_gray_frames(
    video_path: Path,
    start_s: float,
    duration_s: float,
    fps: int = 15,
    timeout_s: float = 15.0,
) -> List[bytes]:
    """Extract lightweight 64x36 grayscale frames from a local video window via FFmpeg."""
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        return []
    vp = Path(video_path)
    if not vp.exists() or vp.stat().st_size < 1024:
        return []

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
    except Exception:
        return []
    if proc.returncode != 0 or len(proc.stdout) < _FRAME_BYTES:
        return []

    raw = proc.stdout
    n_frames = len(raw) // _FRAME_BYTES
    return [raw[i * _FRAME_BYTES : (i + 1) * _FRAME_BYTES] for i in range(n_frames)]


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


def cross_verify_arm_video(
    video_path: Path,
    events: List[Any],
    duration_s: float,
    arm: str = "main",
    trajectory_span_m: float = 0.0,
    max_event_checks: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Cross-verify pose anomaly events against synchronized video motion.

    Mutates matching events in-place to attach `.visual_check` metadata, and
    returns `(extra_video_events_dicts, visual_summary_dict)`.
    """
    vp = Path(video_path)
    if not vp.exists() or not _find_ffmpeg():
        return [], {"available": False, "arm": arm}

    # 1. Global quick video health check (3 short probes at 20%, 50%, 80%)
    probe_stats: List[Dict[str, float]] = []
    dur = max(0.5, float(duration_s))
    for frac in (0.20, 0.50, 0.80):
        t_probe = max(0.0, min(dur - 0.25, dur * frac))
        frames = extract_gray_frames(vp, t_probe, 0.28, fps=12)
        if frames:
            st = compute_visual_stats(frames)
            st["t"] = t_probe
            probe_stats.append(st)

    extra_events: List[Dict[str, Any]] = []
    if not probe_stats:
        return [], {"available": False, "arm": arm, "reason": "unable_to_decode"}

    min_global_luma = min(s["min_luma"] for s in probe_stats)
    max_global_mad = max(s["peak_mad"] for s in probe_stats)
    prefix = "[左手] " if arm == "left" else ("[右手] " if arm == "right" else "")

    if min_global_luma < 8.0:
        bad_p = min(probe_stats, key=lambda s: s["min_luma"])
        extra_events.append(
            {
                "rule": "video_black_frame",
                "severity": "error",
                "arm": arm,
                "t_start": bad_p["t"],
                "t_end": bad_p["t"] + 0.25,
                "frame_start": 0,
                "frame_end": 0,
                "peak_value": round(min_global_luma, 2),
                "unit": "luma",
                "message": f"{prefix}视频画面检测到黑帧（最低平均亮度 {min_global_luma:.1f} < 8.0）",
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
                "t_start": probe_stats[0]["t"],
                "t_end": probe_stats[-1]["t"],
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

    # 2. Targeted cross-check on candidate pose glitches/jumps/freezes
    checked_count = 0
    confirmed_glitches = 0
    motion_matches = 0
    static_pauses = 0

    target_rules = {"position_jump", "micro_glitch", "tracking_freeze"}
    for ev in events:
        if checked_count >= max_event_checks:
            break
        if getattr(ev, "arm", "main") != arm:
            continue
        if ev.rule not in target_rules:
            continue

        win_start = max(0.0, ev.t_start - 0.18)
        win_dur = max(0.42, (ev.t_end - ev.t_start) + 0.36)
        frames = extract_gray_frames(vp, win_start, win_dur, fps=15)
        if len(frames) < 2:
            continue

        st = compute_visual_stats(frames)
        peak_mad = st["peak_mad"]
        min_luma = st["min_luma"]
        checked_count += 1

        if min_luma < 8.0:
            vc = {
                "status": "video_black",
                "badge": "🎬 异常处黑帧",
                "detail": f"视频亮度 {min_luma:.1f}，疑似相机遮挡或黑帧",
                "peak_mad": round(peak_mad, 2),
                "min_luma": round(min_luma, 1),
            }
        elif ev.rule in ("position_jump", "micro_glitch"):
            if peak_mad < 2.2:
                confirmed_glitches += 1
                vc = {
                    "status": "confirmed_glitch",
                    "badge": "🔴 视位矛盾 · 实锤定位毛刺",
                    "detail": f"视频画面近乎静止 (MAD={peak_mad:.1f})，但位姿突然跳变",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                }
                if ev.rule == "micro_glitch":
                    ev.severity = "error"
            elif peak_mad >= 7.5:
                motion_matches += 1
                vc = {
                    "status": "visual_motion_match",
                    "badge": "🟡 视位同步 · 疑似人手真实动作",
                    "detail": f"视频画面同步剧烈运动 (MAD={peak_mad:.1f})，请对照画面确认是否磕碰/快挥",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                }
            else:
                vc = {
                    "status": "uncertain_check",
                    "badge": "🟠 视位微动 · 建议复核",
                    "detail": f"视频画面有轻微运动 (MAD={peak_mad:.1f})，建议点开视频复核",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                }
        else:  # tracking_freeze
            if peak_mad >= 3.5:
                confirmed_glitches += 1
                vc = {
                    "status": "confirmed_freeze",
                    "badge": "🔴 视位矛盾 · 实锤追踪冻结",
                    "detail": f"视频画面在明显移动 (MAD={peak_mad:.1f})，但位姿坐标冻结不动",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                }
            elif peak_mad < 1.5:
                static_pauses += 1
                vc = {
                    "status": "static_pause",
                    "badge": "🟢 视位一致 · 人手静止停顿",
                    "detail": f"视频与位姿同步静止 (MAD={peak_mad:.1f})，已降级为提示",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                }
                ev.severity = "warn"
            else:
                vc = {
                    "status": "uncertain_check",
                    "badge": "🟠 视位微动 · 建议复核",
                    "detail": f"冻结期间画面微动 (MAD={peak_mad:.1f})",
                    "peak_mad": round(peak_mad, 2),
                    "min_luma": round(min_luma, 1),
                }

        ev.visual_check = vc

    summary = {
        "available": True,
        "arm": arm,
        "probes_checked": len(probe_stats),
        "events_cross_checked": checked_count,
        "confirmed_glitches": confirmed_glitches,
        "motion_matches": motion_matches,
        "static_pauses": static_pauses,
        "min_luma": round(min_global_luma, 1),
        "max_probe_mad": round(max_global_mad, 2),
    }
    return extra_events, summary
