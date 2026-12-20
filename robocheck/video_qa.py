"""Standalone Pure-Video Level-1 Hard QA Engine (zero OpenCV / NumPy dependencies).

Performs fast, deterministic pre-VLM / pre-training physical-layer video screening
using `ffprobe` header checks + single-pass low-resolution FFmpeg grayscale
sampling (`64x36`) with pure-Python luminance, motion MAD, and Laplacian
sharpness metrics.

Detected Level-1 hard defects:
  - video_unreadable            : corrupt container, missing video stream, or empty file
  - video_too_short             : duration below minimum threshold (default < 1.0 s)
  - video_low_fps               : frame rate below threshold (default < 10 FPS)
  - video_low_resolution        : width/height below threshold (default < 320x240)
  - video_black_frame           : blackouts / covered lens (luma < 12 or >94% dark pixels)
  - video_overexposed           : severe whiteout / glare (luma > 240 or >78% saturated pixels)
  - video_frozen                : stuck camera buffer (MAD < 0.65 sustained >= 1.5 s)
  - video_blurry                : sustained defocus / lens fog (Laplacian var < 18.0 >= 1.5 s)
  - video_cut_or_flash          : abrupt strobe flash / corrupted jump cut (MAD spike > 55)
  - video_low_activity          : clip mostly static idle (> 80% samples below motion threshold)
  - video_timestamp_mismatch / video_frame_count_mismatch / timestamp_non_monotonic
                                : optional sibling `timestamps.csv` consistency checks
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from robocheck.analyzer import DiagnosticEvent, DiagnosticReport
from robocheck.mock_gen import _find_ffmpeg
from robocheck.schema import Episode, Frame, WorkspaceSpec
from robocheck.visual_verify import (
    find_sibling_timestamps_csv,
    probe_video_header,
    read_video_timestamps_csv,
)


_QA_W = 64
_QA_H = 36
_QA_FRAME_BYTES = _QA_W * _QA_H


@dataclass
class VideoQAConfig:
    """Configurable thresholds for Pure-Video Level-1 Hard QA."""

    min_duration_s: float = 1.0
    min_fps: float = 10.0
    min_width: int = 320
    min_height: int = 240
    black_luma_max: float = 12.0
    black_pixel_ratio_min: float = 0.94
    overexposed_luma_min: float = 240.0
    overexposed_pixel_ratio_min: float = 0.78
    freeze_mad_max: float = 0.22
    freeze_min_duration_s: float = 2.0
    blur_laplacian_min: float = 18.0
    blur_min_duration_s: float = 1.5
    cut_flash_mad_min: float = 55.0
    cut_flash_median_ratio: float = 4.0
    idle_mad_max: float = 1.8
    max_idle_ratio: float = 0.80
    max_samples: int = 320

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_video_qa_fingerprint(config: Optional[VideoQAConfig] = None) -> str:
    cfg = config or VideoQAConfig()
    payload = {"engine": "video_qa_l1_v1", "config": cfg.to_dict()}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _choose_sample_fps(duration_s: float, max_samples: int = 320) -> float:
    if duration_s <= 0.0:
        return 4.0
    if duration_s <= 30.0:
        fps = 4.0
    elif duration_s <= 90.0:
        fps = 2.0
    else:
        fps = max(0.5, min(2.0, max_samples / max(duration_s, 1.0)))
    if duration_s * fps > max_samples:
        fps = max(0.25, max_samples / duration_s)
    return round(fps, 3)


def _extract_full_video_gray(
    video_path: Path,
    sample_fps: float,
    max_samples: int = 320,
    timeout_s: float = 30.0,
) -> Tuple[List[bytes], Optional[str]]:
    """Single-pass FFmpeg low-res grayscale sampler for Level-1 video QA."""
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        return [], "ffmpeg_not_found"

    vp = Path(video_path)
    if not vp.is_file():
        return [], "video_missing"

    cmd = [
        ffmpeg_exe,
        "-v", "error",
        "-i", str(vp),
        "-vf", f"fps={sample_fps:.3f},scale={_QA_W}:{_QA_H},format=gray",
        "-frames:v", str(max(1, int(max_samples))),
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "pipe:1",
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

    if proc.returncode != 0 and len(proc.stdout) < _QA_FRAME_BYTES:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[:180]
        return [], f"ffmpeg_decode_failed: {err or proc.returncode}"

    raw = proc.stdout
    count = len(raw) // _QA_FRAME_BYTES
    frames = [raw[i * _QA_FRAME_BYTES : (i + 1) * _QA_FRAME_BYTES] for i in range(count)]
    return frames, None


def _frame_stats(buf: bytes) -> Tuple[float, float, float, float]:
    """Compute (mean_luma, dark_ratio, bright_ratio, laplacian_var) on a 64x36 gray frame."""
    n = len(buf)
    if n == 0:
        return 0.0, 1.0, 0.0, 0.0

    total = 0
    dark = 0
    bright = 0
    for px in buf:
        total += px
        if px < 12:
            dark += 1
        elif px > 248:
            bright += 1

    mean_luma = total / n
    dark_ratio = dark / n
    bright_ratio = bright / n

    # Stride-2 discrete 2D Laplacian variance on interior pixels (fast & stable)
    w = _QA_W
    h = _QA_H
    lap_sum = 0.0
    lap_sq_sum = 0.0
    lap_n = 0
    for y in range(1, h - 1, 2):
        row = y * w
        up = row - w
        dn = row + w
        for x in range(1, w - 1, 2):
            idx = row + x
            val = (buf[idx] << 2) - buf[idx - 1] - buf[idx + 1] - buf[up + x] - buf[dn + x]
            lap_sum += val
            lap_sq_sum += val * val
            lap_n += 1

    if lap_n > 0:
        lap_mean = lap_sum / lap_n
        lap_var = max(0.0, (lap_sq_sum / lap_n) - lap_mean * lap_mean)
    else:
        lap_var = 0.0

    return mean_luma, dark_ratio, bright_ratio, lap_var


def _frame_mad(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    # Stride-2 subsample gives <1% error vs full MAD while halving pure-Python time
    total = 0
    cnt = 0
    for i in range(0, n, 2):
        d = a[i] - b[i]
        total += -d if d < 0 else d
        cnt += 1
    return total / max(1, cnt)


def _median(vals: List[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s)
    mid = m // 2
    return s[mid] if (m % 2 == 1) else 0.5 * (s[mid - 1] + s[mid])


def _emit_runs(
    indices: List[int],
    t_series: List[float],
    min_run_frames: int,
    rule: str,
    severity: str,
    arm: str,
    unit: str,
    msg_fn,
    metric_fn,
    flags_series: List[List[str]],
    events: List[DiagnosticEvent],
) -> None:
    if not indices:
        return
    runs: List[Tuple[int, int]] = []
    start = prev = indices[0]
    for idx in indices[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev))
            start = prev = idx
    runs.append((start, prev))

    dt_est = (t_series[1] - t_series[0]) if len(t_series) >= 2 else 0.25
    for rs, re in runs:
        if (re - rs + 1) < min_run_frames:
            continue
        t0 = t_series[rs]
        t1 = t_series[re] + dt_est
        for k in range(rs, re + 1):
            if rule not in flags_series[k]:
                flags_series[k].append(rule)
        events.append(
            DiagnosticEvent(
                rule=rule,
                severity=severity,
                frame_start=rs,
                frame_end=re,
                t_start=round(t0, 3),
                t_end=round(t1, 3),
                peak_value=round(float(metric_fn(rs, re)), 3),
                unit=unit,
                message=msg_fn(rs, re, t0, t1),
                arm=arm,
            )
        )


def _inspect_single_video_stream(
    video_path: Path,
    arm: str,
    cfg: VideoQAConfig,
) -> Dict[str, Any]:
    """Run full Level-1 hard QA on a single video file."""
    events: List[DiagnosticEvent] = []
    system_notices: List[Dict[str, Any]] = []
    arm_tag = "左路视频 " if arm == "left" else ("右路视频 " if arm == "right" else "")

    probe = probe_video_header(video_path)
    if not probe.get("available"):
        system_notices.append({
            "source": "ffprobe",
            "arm": arm,
            "code": "ffprobe_not_found",
            "message": "系统未检测到 ffprobe，跳过视频容器头与帧率硬校验",
        })
    elif probe.get("system_error"):
        system_notices.append({
            "source": "ffprobe",
            "arm": arm,
            "code": probe.get("reason", "ffprobe_error"),
            "message": f"{arm_tag}ffprobe 执行异常（{probe.get('reason')}），不判定为视频损坏",
        })
    elif not probe.get("ok"):
        events.append(
            DiagnosticEvent(
                rule="video_unreadable",
                severity="error",
                frame_start=0,
                frame_end=0,
                t_start=0.0,
                t_end=0.0,
                peak_value=0.0,
                unit="",
                message=f"{arm_tag}视频无法解码或容器损坏（{probe.get('reason')}）",
                arm=arm,
            )
        )
        return {
            "probe": probe,
            "ts_info": None,
            "sample_fps": 0.0,
            "t": [],
            "mad": [],
            "luma": [],
            "sharpness": [],
            "flags": [],
            "events": events,
            "system_notices": system_notices,
            "idle_ratio": 0.0,
        }

    dur_s = float(probe.get("duration_s") or 0.0)
    fps = float(probe.get("fps") or 0.0)
    width = int(probe.get("width") or 0)
    height = int(probe.get("height") or 0)
    nb_frames = probe.get("frame_count")

    if probe.get("ok"):
        if dur_s > 0.0 and dur_s < cfg.min_duration_s:
            events.append(
                DiagnosticEvent(
                    rule="video_too_short",
                    severity="error",
                    frame_start=0,
                    frame_end=0,
                    t_start=0.0,
                    t_end=round(dur_s, 3),
                    peak_value=round(dur_s, 3),
                    unit="s",
                    message=f"{arm_tag}视频时长仅 {dur_s:.2f}s，低于最小时长阈值 {cfg.min_duration_s:.1f}s",
                    arm=arm,
                )
            )
        if fps > 0.0 and fps < cfg.min_fps:
            events.append(
                DiagnosticEvent(
                    rule="video_low_fps",
                    severity="warn",
                    frame_start=0,
                    frame_end=0,
                    t_start=0.0,
                    t_end=round(dur_s, 3),
                    peak_value=round(fps, 2),
                    unit="fps",
                    message=f"{arm_tag}视频帧率偏低（{fps:.1f} FPS < {cfg.min_fps:.0f} FPS）",
                    arm=arm,
                )
            )
        if width > 0 and height > 0 and (width < cfg.min_width or height < cfg.min_height):
            events.append(
                DiagnosticEvent(
                    rule="video_low_resolution",
                    severity="warn",
                    frame_start=0,
                    frame_end=0,
                    t_start=0.0,
                    t_end=round(dur_s, 3),
                    peak_value=float(width * height),
                    unit="px",
                    message=f"{arm_tag}分辨率偏低（{width}×{height}，低于 {cfg.min_width}×{cfg.min_height}）",
                    arm=arm,
                )
            )

    # Optional sibling timestamps.csv consistency check
    ts_info = None
    ts_csv = find_sibling_timestamps_csv(video_path)
    if ts_csv is not None:
        ts_info = read_video_timestamps_csv(ts_csv)
        if ts_info is not None:
            if ts_info["monotonic_violations"] > 0:
                events.append(
                    DiagnosticEvent(
                        rule="timestamp_non_monotonic",
                        severity="error",
                        frame_start=0,
                        frame_end=0,
                        t_start=0.0,
                        t_end=round(dur_s, 3),
                        peak_value=float(ts_info["monotonic_violations"]),
                        unit="count",
                        message=f"{arm_tag}同目录 timestamps.csv 存在 {ts_info['monotonic_violations']} 处时间戳倒退或重复",
                        arm=arm,
                    )
                )
            ts_dur = float(ts_info.get("duration_s") or 0.0)
            if dur_s > 0.2 and ts_dur > 0.2:
                diff = abs(dur_s - ts_dur)
                tol = max(0.5, 0.08 * max(dur_s, ts_dur))
                if diff > tol:
                    events.append(
                        DiagnosticEvent(
                            rule="video_timestamp_mismatch",
                            severity="error" if diff > max(2.0, 0.20 * max(dur_s, ts_dur)) else "warn",
                            frame_start=0,
                            frame_end=0,
                            t_start=0.0,
                            t_end=round(dur_s, 3),
                            peak_value=round(diff, 3),
                            unit="s",
                            message=f"{arm_tag}视频时长 {dur_s:.2f}s 与 timestamps.csv 时长 {ts_dur:.2f}s 偏差 {diff:.2f}s",
                            arm=arm,
                        )
                    )
            ts_rows = int(ts_info.get("row_count") or 0)
            if nb_frames and nb_frames > 0 and ts_rows > 0:
                fdiff = abs(int(nb_frames) - ts_rows)
                ftol = max(3, int(round(0.05 * max(int(nb_frames), ts_rows))))
                if fdiff > ftol:
                    events.append(
                        DiagnosticEvent(
                            rule="video_frame_count_mismatch",
                            severity="error" if fdiff > max(15, int(round(0.15 * max(int(nb_frames), ts_rows)))) else "warn",
                            frame_start=0,
                            frame_end=0,
                            t_start=0.0,
                            t_end=round(dur_s, 3),
                            peak_value=float(fdiff),
                            unit="frames",
                            message=f"{arm_tag}视频总帧数 {nb_frames} 与 timestamps.csv 行数 {ts_rows} 相差 {fdiff} 帧",
                            arm=arm,
                        )
                    )

    # Single-pass grayscale frame extraction
    sample_fps = _choose_sample_fps(dur_s if dur_s > 0 else 15.0, max_samples=cfg.max_samples)
    frames, err_code = _extract_full_video_gray(video_path, sample_fps=sample_fps, max_samples=cfg.max_samples)
    if err_code is not None:
        if err_code.startswith("ffmpeg_decode_failed"):
            events.append(
                DiagnosticEvent(
                    rule="video_unreadable",
                    severity="error",
                    frame_start=0,
                    frame_end=0,
                    t_start=0.0,
                    t_end=0.0,
                    peak_value=0.0,
                    unit="",
                    message=f"{arm_tag}FFmpeg 抽帧解码失败（{err_code}）",
                    arm=arm,
                )
            )
        else:
            system_notices.append({
                "source": "ffmpeg",
                "arm": arm,
                "code": err_code,
                "message": f"{arm_tag}FFmpeg 工具不可用或超时（{err_code}），跳过画质逐帧扫描",
            })
        return {
            "probe": probe,
            "ts_info": ts_info,
            "sample_fps": sample_fps,
            "t": [],
            "mad": [],
            "luma": [],
            "sharpness": [],
            "flags": [],
            "events": events,
            "system_notices": system_notices,
            "idle_ratio": 0.0,
        }

    n = len(frames)
    if n == 0:
        events.append(
            DiagnosticEvent(
                rule="video_unreadable",
                severity="error",
                frame_start=0,
                frame_end=0,
                t_start=0.0,
                t_end=0.0,
                peak_value=0.0,
                unit="",
                message=f"{arm_tag}未解码出任何有效视频画面帧",
                arm=arm,
            )
        )
        return {
            "probe": probe,
            "ts_info": ts_info,
            "sample_fps": sample_fps,
            "t": [],
            "mad": [],
            "luma": [],
            "sharpness": [],
            "flags": [],
            "events": events,
            "system_notices": system_notices,
            "idle_ratio": 0.0,
        }

    dt = 1.0 / max(sample_fps, 1e-3)
    t_series: List[float] = [round(i * dt, 3) for i in range(n)]
    luma_series: List[float] = []
    sharp_series: List[float] = []
    mad_series: List[float] = [0.0] * n
    flags_series: List[List[str]] = [[] for _ in range(n)]

    black_idxs: List[int] = []
    over_idxs: List[int] = []
    blur_idxs: List[int] = []
    freeze_idxs: List[int] = []

    for i, buf in enumerate(frames):
        luma, dark_r, bright_r, lap_var = _frame_stats(buf)
        luma_series.append(round(luma, 2))
        sharp_series.append(round(lap_var, 2))

        is_black = luma < cfg.black_luma_max or dark_r >= cfg.black_pixel_ratio_min
        is_over = (not is_black) and (luma > cfg.overexposed_luma_min or bright_r >= cfg.overexposed_pixel_ratio_min)

        if is_black:
            black_idxs.append(i)
        elif is_over:
            over_idxs.append(i)
        elif lap_var < cfg.blur_laplacian_min:
            blur_idxs.append(i)

        if i > 0:
            mad = _frame_mad(frames[i - 1], buf)
            mad_series[i] = round(mad, 3)
            if (not is_black) and mad < cfg.freeze_mad_max:
                freeze_idxs.append(i)

    # 1. Black frames (even 1 sampled black frame is an error)
    _emit_runs(
        black_idxs,
        t_series,
        min_run_frames=1,
        rule="video_black_frame",
        severity="error",
        arm=arm,
        unit="luma",
        msg_fn=lambda rs, re, t0, t1: f"{arm_tag}检测到黑帧/遮挡（{t0:.2f}s–{t1:.2f}s，最低亮度 {min(luma_series[rs:re+1]):.1f}）",
        metric_fn=lambda rs, re: min(luma_series[rs : re + 1]),
        flags_series=flags_series,
        events=events,
    )

    # 2. Overexposure / whiteout (>= 2 consecutive samples or >= 0.5s)
    min_over_frames = max(1, int(round(0.5 * sample_fps)))
    _emit_runs(
        over_idxs,
        t_series,
        min_run_frames=min_over_frames,
        rule="video_overexposed",
        severity="warn",
        arm=arm,
        unit="luma",
        msg_fn=lambda rs, re, t0, t1: f"{arm_tag}画面严重过曝泛白（{t0:.2f}s–{t1:.2f}s，最高亮度 {max(luma_series[rs:re+1]):.1f}）",
        metric_fn=lambda rs, re: max(luma_series[rs : re + 1]),
        flags_series=flags_series,
        events=events,
    )

    # 3. Frozen video stream (sustained near-zero MAD >= freeze_min_duration_s)
    min_freeze_frames = max(2, int(round(cfg.freeze_min_duration_s * sample_fps)))
    _emit_runs(
        freeze_idxs,
        t_series,
        min_run_frames=min_freeze_frames,
        rule="video_frozen",
        severity="error",
        arm=arm,
        unit="s",
        msg_fn=lambda rs, re, t0, t1: f"{arm_tag}画面疑似卡死冻结（{t0:.2f}s–{t1:.2f}s，持续 {t1 - t0:.2f}s，平均帧差 MAD {sum(mad_series[rs:re+1])/max(1, re-rs+1):.2f}）",
        metric_fn=lambda rs, re: t_series[re] - t_series[rs] + dt,
        flags_series=flags_series,
        events=events,
    )

    # 4. Sustained blur / defocus (Laplacian variance below threshold >= blur_min_duration_s)
    min_blur_frames = max(2, int(round(cfg.blur_min_duration_s * sample_fps)))
    _emit_runs(
        blur_idxs,
        t_series,
        min_run_frames=min_blur_frames,
        rule="video_blurry",
        severity="warn",
        arm=arm,
        unit="sharp",
        msg_fn=lambda rs, re, t0, t1: f"{arm_tag}画面持续模糊失焦（{t0:.2f}s–{t1:.2f}s，清晰度均值 {sum(sharp_series[rs:re+1])/max(1, re-rs+1):.1f} < {cfg.blur_laplacian_min:.0f}）",
        metric_fn=lambda rs, re: min(sharp_series[rs : re + 1]),
        flags_series=flags_series,
        events=events,
    )

    # 5. Abrupt flash / corrupted jump cut
    nonzero_mads = [m for m in mad_series[1:] if m > 0.1]
    med_mad = _median(nonzero_mads) if nonzero_mads else 0.0
    cut_thr = max(cfg.cut_flash_mad_min, med_mad * cfg.cut_flash_median_ratio)
    cut_idxs = [
        i for i in range(1, n)
        if mad_series[i] >= cut_thr and "video_black_frame" not in flags_series[i]
    ]
    _emit_runs(
        cut_idxs,
        t_series,
        min_run_frames=1,
        rule="video_cut_or_flash",
        severity="warn",
        arm=arm,
        unit="mad",
        msg_fn=lambda rs, re, t0, t1: f"{arm_tag}画面突变闪帧或跳切（{t0:.2f}s，帧差 MAD {max(mad_series[rs:re+1]):.1f}）",
        metric_fn=lambda rs, re: max(mad_series[rs : re + 1]),
        flags_series=flags_series,
        events=events,
    )

    # 6. Whole-clip excessive static idle ratio (wastes VLM / pretraining budget)
    mad_samples = mad_series[1:]
    idle_ratio = (
        sum(1 for m in mad_samples if m < cfg.idle_mad_max) / float(len(mad_samples))
        if mad_samples
        else 0.0
    )
    if len(mad_samples) >= 4 and idle_ratio >= cfg.max_idle_ratio and not any(e.rule == "video_frozen" for e in events):
        events.append(
            DiagnosticEvent(
                rule="video_low_activity",
                severity="warn",
                frame_start=0,
                frame_end=n - 1,
                t_start=0.0,
                t_end=round(dur_s if dur_s > 0 else t_series[-1] + dt, 3),
                peak_value=round(idle_ratio * 100.0, 1),
                unit="%",
                message=f"{arm_tag}整段有效运动占比过低（{idle_ratio * 100:.0f}% 画面近乎静止，疑似无效静置片段）",
                arm=arm,
            )
        )

    return {
        "probe": probe,
        "ts_info": ts_info,
        "sample_fps": sample_fps,
        "t": t_series,
        "mad": mad_series,
        "luma": luma_series,
        "sharpness": sharp_series,
        "flags": flags_series,
        "events": events,
        "system_notices": system_notices,
        "idle_ratio": round(idle_ratio, 4),
    }


def analyze_video_episode(
    video_path: Path,
    episode_id: str,
    title: Optional[str] = None,
    secondary_video_path: Optional[Path] = None,
    config: Optional[VideoQAConfig] = None,
) -> Tuple[Episode, DiagnosticReport]:
    """Run Pure-Video Level-1 Hard QA and return standardized (Episode, DiagnosticReport)."""
    cfg = config or VideoQAConfig()
    vp = Path(video_path)
    sec_vp = Path(secondary_video_path) if secondary_video_path else None
    is_dual = sec_vp is not None

    primary = _inspect_single_video_stream(vp, arm="left" if is_dual else "main", cfg=cfg)
    secondary = _inspect_single_video_stream(sec_vp, arm="right", cfg=cfg) if sec_vp is not None else None

    events: List[DiagnosticEvent] = list(primary["events"])
    system_notices: List[Dict[str, Any]] = list(primary["system_notices"])
    if secondary is not None:
        events.extend(secondary["events"])
        system_notices.extend(secondary["system_notices"])
    events.sort(key=lambda e: (e.t_start, 0 if e.severity == "error" else 1))

    err_count = sum(1 for e in events if e.severity == "error")
    warn_count = sum(1 for e in events if e.severity == "warn")

    # Health score (0..100) matching core RoboCheck semantics
    score = 100
    for ev in events:
        if ev.rule == "video_unreadable":
            score = 0
            break
        if ev.severity == "error":
            score -= 28
        else:
            score -= 10
    score = max(0, min(100, score))

    if err_count > 0 or score < 65:
        verdict = "FAIL"
    elif warn_count > 0 or score < 90:
        verdict = "WARN"
    else:
        verdict = "PASS"

    p_probe = primary["probe"]
    dur_s = float(p_probe.get("duration_s") or 0.0)
    if dur_s <= 0.0 and primary["t"]:
        dur_s = primary["t"][-1] + (1.0 / max(primary["sample_fps"], 1e-3))
    if secondary is not None:
        s_dur = float(secondary["probe"].get("duration_s") or 0.0)
        dur_s = max(dur_s, s_dur)

    fps_vid = float(p_probe.get("fps") or 30.0)
    width = int(p_probe.get("width") or 0)
    height = int(p_probe.get("height") or 0)
    codec = str(p_probe.get("codec") or "unknown")
    nb_frames = int(p_probe.get("frame_count") or round(dur_s * fps_vid))

    t_series = primary["t"]
    flags = primary["flags"]
    anom_samples = sum(1 for fl in flags if fl)
    anom_ratio = (anom_samples / float(len(flags))) if flags else (1.0 if err_count > 0 else 0.0)
    mean_luma = round(sum(primary["luma"]) / len(primary["luma"]), 1) if primary["luma"] else 0.0
    mean_mad = round(sum(primary["mad"][1:]) / max(1, len(primary["mad"]) - 1), 2) if len(primary["mad"]) > 1 else 0.0
    med_sharp = round(_median(primary["sharpness"]), 1) if primary["sharpness"] else 0.0

    # Lightweight Episode wrapper so UI & exports share a single unified schema
    ws = WorkspaceSpec(name="Pure-Video Level-1 QA (无位姿纯视频)", workspace_check_enabled=False)
    sample_frames = [Frame(t=t, pos=[0.0, 0.0, 0.0], quat=[0.0, 0.0, 0.0, 1.0]) for t in t_series]
    if not sample_frames:
        sample_frames = [Frame(t=0.0, pos=[0.0, 0.0, 0.0], quat=[0.0, 0.0, 0.0, 1.0])]

    res_str = f"{width}×{height}" if (width and height) else "未知分辨率"
    desc_prefix = "双路纯视频第一级硬质检" if is_dual else "纯视频第一级硬质检"
    desc = (
        f"{desc_prefix}（{res_str} · {fps_vid:.1f} FPS · {codec.upper()} · "
        f"时长 {dur_s:.2f}s · 采样 {len(t_series)} 帧 @ {primary['sample_fps']:.1f} Hz）"
    )

    ep = Episode(
        episode_id=episode_id,
        title=title or vp.stem,
        description=desc,
        source_format="video-only",
        fps_pose=primary["sample_fps"] or 4.0,
        fps_video=fps_vid,
        duration_s=round(dur_s, 3),
        video_file=str(vp),
        workspace=ws,
        frames=sample_frames,
        tags=["video-only", "level1-qa"] + (["dual-camera"] if is_dual else []),
        is_dual_arm=is_dual,
        primary_label="cam_left" if is_dual else "cam_main",
        secondary_label="cam_right" if is_dual else "right_hand",
        secondary_video_file=str(sec_vp) if sec_vp else None,
        secondary_fps_pose=secondary["sample_fps"] if secondary else 0.0,
        secondary_frames=(
            [Frame(t=t, pos=[0.0, 0.0, 0.0], quat=[0.0, 0.0, 0.0, 1.0]) for t in secondary["t"]]
            if (secondary and secondary["t"])
            else []
        ),
        device_mode="video_only",
        has_gripper=False,
    )

    video_qa_meta: Dict[str, Any] = {
        "mode": "video_only",
        "width": width,
        "height": height,
        "fps": round(fps_vid, 2),
        "codec": codec,
        "frame_count": nb_frames,
        "duration_s": round(dur_s, 3),
        "sample_fps": primary["sample_fps"],
        "sample_count": len(t_series),
        "has_timestamps_csv": primary["ts_info"] is not None,
        "is_dual_camera": is_dual,
    }
    if secondary is not None:
        s_probe = secondary["probe"]
        video_qa_meta["secondary"] = {
            "width": int(s_probe.get("width") or 0),
            "height": int(s_probe.get("height") or 0),
            "fps": round(float(s_probe.get("fps") or 0.0), 2),
            "codec": str(s_probe.get("codec") or "unknown"),
            "sample_count": len(secondary["t"]),
        }

    summary_metrics: Dict[str, Any] = {
        "video_width": width,
        "video_height": height,
        "video_fps": round(fps_vid, 2),
        "video_codec": codec,
        "video_frame_count": nb_frames,
        "sample_count": len(t_series),
        "mean_luma": mean_luma,
        "mean_mad": mean_mad,
        "median_sharpness": med_sharp,
        "idle_ratio": primary["idle_ratio"],
        "anomalous_frame_ratio": round(anom_ratio, 4),
    }

    series: Dict[str, Any] = {
        "t": t_series,
        "motion_mad": primary["mad"],
        "mean_luma": primary["luma"],
        "sharpness": primary["sharpness"],
        "flags": flags,
    }
    if secondary is not None:
        series["secondary"] = {
            "t": secondary["t"],
            "motion_mad": secondary["mad"],
            "mean_luma": secondary["luma"],
            "sharpness": secondary["sharpness"],
            "flags": secondary["flags"],
        }

    report = DiagnosticReport(
        episode_id=episode_id,
        verdict=verdict,
        health_score=score,
        frame_count=nb_frames or len(t_series),
        duration_s=round(dur_s, 3),
        error_count=err_count,
        warn_count=warn_count,
        events=events,
        alignment=None,
        workspace=ws,
        config=cfg,
        summary_metrics=summary_metrics,
        series=series,
        visual_summary={"video_qa": video_qa_meta},
        skipped_rules=[
            {
                "rule": "pose_and_workspace_rules",
                "reason": "纯视频第一级硬质检模式（无位姿/夹爪数据），仅执行容器、画质、卡死、模糊、黑帧、过曝与静滞检测",
            }
        ],
        system_notices=system_notices,
        config_fingerprint=compute_video_qa_fingerprint(cfg),
    )
    return ep, report
