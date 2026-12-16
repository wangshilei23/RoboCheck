"""Pure-stdlib synthetic trajectory & synchronized H.264 test video generator.

Generates 3 self-contained demo episodes (JSON + browser-compatible MP4):
  1. demo_01_normal_pour     - Clean tabletop pick-and-pour manipulation baseline
  2. demo_02_tracking_faults - Episode with injected tracking jump, freeze/gap,
                               workspace/table breach, angular spike & gripper fault
  3. demo_03_dual_track      - Dual-track comparison (visual tracker vs MoCap GT)
                               with SE(3) frame offset, ~5mm baseline noise & drift
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from robocheck.schema import Episode, Frame, WorkspaceSpec


# Minimal 5x7 uppercase/digit bitmap font for HUD overlay in synthetic MP4s
_FONT_5X7: Dict[str, Tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10011", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10001", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


# ---------------------------------------------------------------------------
# Quaternion & geometry helpers (pure stdlib)
# ---------------------------------------------------------------------------

def smoothstep(u: float) -> float:
    """Quintic C2-continuous easing in [0, 1]."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


def euler_xyz_to_quat(roll: float, pitch: float, yaw: float) -> List[float]:
    """Convert intrinsic XYZ Euler angles (rad) to unit quaternion [qx, qy, qz, qw]."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    return [qx / norm, qy / norm, qz / norm, qw / norm]


def quat_mul(q1: Sequence[float], q2: Sequence[float]) -> List[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def quat_rotate_vec(q: Sequence[float], v: Sequence[float]) -> List[float]:
    """Rotate 3D vector v by unit quaternion q = [qx, qy, qz, qw]."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]


def _pick_and_pour_pose(t: float) -> Tuple[List[float], Tuple[float, float, float], float]:
    """Smooth 8.0s tabletop pick-lift-pour-return profile inside workspace."""
    if t < 1.5:
        u = smoothstep(t / 1.5)
        x = lerp(0.30, 0.42, u)
        y = lerp(0.00, -0.18, u)
        z = lerp(0.34, 0.14, u)
        roll, pitch, yaw = 0.0, lerp(0.10, 0.22, u), lerp(0.0, -0.30, u)
        grip = 72.0
    elif t < 2.3:
        u = smoothstep((t - 1.5) / 0.8)
        x, y, z = 0.42, -0.18, 0.14
        roll, pitch, yaw = 0.0, 0.22, -0.30
        grip = lerp(72.0, 34.0, u)
    elif t < 4.0:
        u = smoothstep((t - 2.3) / 1.7)
        x = lerp(0.42, 0.46, u)
        y = lerp(-0.18, 0.16, u)
        z = lerp(0.14, 0.30, u) + 0.06 * math.sin(math.pi * u)
        roll = 0.0
        pitch = lerp(0.22, 0.16, u)
        yaw = lerp(-0.30, 0.25, u)
        grip = 34.0
    elif t < 5.8:
        u = (t - 4.0) / 1.8
        pour = math.sin(math.pi * u)
        x = 0.46 + 0.02 * pour
        y = 0.16 - 0.02 * pour
        z = 0.30 - 0.03 * pour
        roll = 1.28 * pour  # ~73 deg smooth pour tilt
        pitch = 0.16 + 0.08 * pour
        yaw = 0.25
        grip = 34.0
    elif t < 7.0:
        u = smoothstep((t - 5.8) / 1.2)
        x = lerp(0.46, 0.42, u)
        y = lerp(0.16, -0.14, u)
        z = lerp(0.30, 0.15, u)
        roll = 0.0
        pitch = lerp(0.16, 0.20, u)
        yaw = lerp(0.25, -0.20, u)
        grip = 34.0 if u < 0.75 else lerp(34.0, 74.0, (u - 0.75) / 0.25)
    else:
        u = smoothstep((t - 7.0) / 1.0)
        x = lerp(0.42, 0.30, u)
        y = lerp(-0.14, 0.00, u)
        z = lerp(0.15, 0.34, u)
        roll = 0.0
        pitch = lerp(0.20, 0.10, u)
        yaw = lerp(-0.20, 0.0, u)
        grip = 74.0
    return [x, y, z], (roll, pitch, yaw), grip


# ---------------------------------------------------------------------------
# Three built-in synthetic demo episodes
# ---------------------------------------------------------------------------

def build_demo_normal_pour(seed: int = 101) -> Episode:
    """Demo 1: Clean 8.0s manipulation episode with zero anomalies."""
    rng = random.Random(seed)
    fps_pose = 60.0
    duration_s = 8.0
    n_frames = int(fps_pose * duration_s)
    frames: List[Frame] = []

    for i in range(n_frames):
        t = i / fps_pose
        pos, (r, p, y), grip = _pick_and_pour_pose(t)
        # Tiny realistic sensor micro-jitter (< 0.4 mm)
        pos = [
            pos[0] + rng.gauss(0.0, 0.00025),
            pos[1] + rng.gauss(0.0, 0.00025),
            pos[2] + rng.gauss(0.0, 0.00025),
        ]
        quat = euler_xyz_to_quat(r, p, y)
        frames.append(Frame(t=t, pos=pos, quat=quat, gripper_mm=grip))

    return Episode(
        episode_id="demo_01_normal_pour",
        title="正常抓取倾倒 · Tabletop Pick & Pour",
        description="平稳无异常的 6-DoF 抓取-搬运-倾倒-复位示范轨迹，全程位于工作空间安全包络内，可作为质检基线样例。",
        fps_pose=fps_pose,
        fps_video=30.0,
        duration_s=frames[-1].t,
        video_file="demo_01_normal_pour.mp4",
        source_format="robocheck-synthetic",
        has_reference_track=False,
        tags=["baseline", "clean", "6-dof", "tabletop"],
        injected_events=[],
        workspace=WorkspaceSpec(),
        frames=frames,
    )


def build_demo_tracking_faults(seed: int = 202) -> Episode:
    """Demo 2: Episode with 5 clearly labeled injected anomalies."""
    rng = random.Random(seed)
    fps_pose = 60.0
    duration_s = 8.0
    n_frames = int(fps_pose * duration_s)

    frames: List[Frame] = []
    frozen_pose: Optional[Tuple[List[float], List[float], float]] = None

    for i in range(n_frames):
        t = i / fps_pose

        # Fault 2a: Timestamp dropout gap (3.08s .. 3.26s skipped)
        if 3.08 < t < 3.26:
            continue

        pos, (r, p, y), grip = _pick_and_pour_pose(t)
        pos = [
            pos[0] + rng.gauss(0.0, 0.0003),
            pos[1] + rng.gauss(0.0, 0.0003),
            pos[2] + rng.gauss(0.0, 0.0003),
        ]
        quat = euler_xyz_to_quat(r, p, y)

        # Fault 0: Subtle 14mm 2-frame optical tracking micro-glitch (0.85s .. 0.87s)
        if 0.845 <= t <= 0.875:
            pos = [pos[0] + 0.011, pos[1] - 0.008, pos[2] + 0.005]

        # Fault 1: Sudden optical tracker blind-spot jump (1.60s .. 1.68s)
        if 1.60 <= t <= 1.68:
            pos = [pos[0] + 0.135, pos[1] - 0.085, pos[2] + 0.065]

        # Fault 2b: Frozen tracking right after dropout (3.26s .. 3.60s)
        if 3.26 <= t <= 3.60:
            if frozen_pose is None:
                frozen_pose = (list(pos), list(quat), grip)
            else:
                pos, quat, grip = list(frozen_pose[0]), list(frozen_pose[1]), frozen_pose[2]

        # Fault 3: Out-of-reach + below-table collision breach (4.50s .. 5.30s)
        if 4.50 <= t <= 5.30:
            u = math.sin(math.pi * (t - 4.50) / 0.80)
            pos = [
                pos[0] + 0.33 * u,   # stretches reach beyond 0.72m
                pos[1] + 0.12 * u,
                pos[2] - 0.34 * u,   # dips below 0.02m tabletop plane
            ]

        # Fault 4: Violent wrist angular velocity spike (6.08s .. 6.24s)
        if 6.08 <= t <= 6.24:
            u = (t - 6.08) / 0.16
            quat = euler_xyz_to_quat(r + 2.1 * math.sin(math.pi * u), p, y + 1.4 * math.sin(math.pi * u))

        # Fault 5: Second tracking jump + gripper encoder out-of-range spike (7.05s .. 7.18s)
        if 7.05 <= t <= 7.18:
            pos = [pos[0] - 0.095, pos[1] + 0.075, pos[2] + 0.04]
            grip = 96.5  # exceeds 85mm physical gripper stroke

        frames.append(Frame(t=t, pos=pos, quat=quat, gripper_mm=grip))

    injected_events = [
        {"type": "micro_glitch", "t_start": 0.85, "t_end": 0.87, "label": "定位小毛刺/微跳变 (~14mm 2帧尖刺)"},
        {"type": "position_jump", "t_start": 1.60, "t_end": 1.68, "label": "定位瞬移跳变 #1 (~17cm)"},
        {"type": "timestamp_gap", "t_start": 3.08, "t_end": 3.26, "label": "传感器丢包断档 (180ms)"},
        {"type": "tracking_freeze", "t_start": 3.26, "t_end": 3.60, "label": "追踪冻结卡死 (20帧无变化)"},
        {"type": "workspace_breach", "t_start": 4.50, "t_end": 5.30, "label": "超出臂展包络 + 穿透桌面红线"},
        {"type": "angular_spike", "t_start": 6.08, "t_end": 6.24, "label": "手腕角速度突变超限"},
        {"type": "gripper_out_of_range", "t_start": 7.05, "t_end": 7.18, "label": "二次定位跳变 + 夹爪超程(96.5mm)"},
    ]

    return Episode(
        episode_id="demo_02_tracking_faults",
        title="异常排雷样例 · Tracking Jumps & Workspace Breach",
        description="注入 7 类典型数采故障（14mm定位小毛刺、大跳变、丢包断档、追踪冻结、超臂展/撞桌面、角速度突变、夹爪超程），用于演示自动质检标红与时间轴定位。",
        fps_pose=fps_pose,
        fps_video=30.0,
        duration_s=frames[-1].t,
        video_file="demo_02_tracking_faults.mp4",
        source_format="robocheck-synthetic",
        has_reference_track=False,
        tags=["fault-injection", "tracking-jump", "workspace-breach", "diagnostics"],
        injected_events=injected_events,
        workspace=WorkspaceSpec(),
        frames=frames,
    )


def build_demo_dual_track(seed: int = 303) -> Episode:
    """Demo 3: Dual-track SE(3) accuracy comparison (visual tracker vs MoCap GT)."""
    rng = random.Random(seed)
    fps_pose = 60.0
    duration_s = 8.0
    n_frames = int(fps_pose * duration_s)

    # Known rigid frame misalignment between tracker world and MoCap world
    q_offset = euler_xyz_to_quat(math.radians(3.5), math.radians(-4.0), math.radians(14.0))
    t_offset = [0.085, -0.055, 0.032]

    frames: List[Frame] = []
    # Smoothly correlated low-frequency noise (AR(1)) for realistic ~5mm baseline ATE
    err = [0.0, 0.0, 0.0]

    for i in range(n_frames):
        t = i / fps_pose
        u = t / duration_s
        # Smooth 3D figure-8 + height wave inside workspace
        ref_x = 0.40 + 0.11 * math.sin(2.0 * math.pi * u)
        ref_y = 0.22 * math.sin(4.0 * math.pi * u)
        ref_z = 0.26 + 0.09 * math.cos(2.0 * math.pi * u)
        ref_pos = [ref_x, ref_y, ref_z]

        roll = 0.45 * math.sin(2.0 * math.pi * u)
        pitch = 0.18 + 0.12 * math.cos(4.0 * math.pi * u)
        yaw = 0.35 * math.sin(2.0 * math.pi * u)
        ref_quat = euler_xyz_to_quat(roll, pitch, yaw)
        grip = 45.0 + 25.0 * math.sin(3.0 * math.pi * u)

        # Correlated ~4.8mm RMS baseline error
        for axis in range(3):
            err[axis] = 0.88 * err[axis] + rng.gauss(0.0, 0.0014)

        # Localized visual-SLAM drift bump during 4.20s .. 5.60s (peaks around ~19mm)
        drift = [0.0, 0.0, 0.0]
        if 4.20 <= t <= 5.60:
            bump = math.sin(math.pi * (t - 4.20) / 1.40) ** 2
            drift = [0.015 * bump, -0.011 * bump, 0.007 * bump]

        noisy_ref = [
            ref_pos[0] + err[0] + drift[0],
            ref_pos[1] + err[1] + drift[1],
            ref_pos[2] + err[2] + drift[2],
        ]
        # Transform measured track into unaligned tracker world frame
        rot_p = quat_rotate_vec(q_offset, noisy_ref)
        meas_pos = [rot_p[0] + t_offset[0], rot_p[1] + t_offset[1], rot_p[2] + t_offset[2]]
        meas_quat = quat_mul(q_offset, ref_quat)

        frames.append(
            Frame(
                t=t,
                pos=meas_pos,
                quat=meas_quat,
                gripper_mm=grip,
                ref_pos=ref_pos,
                ref_quat=ref_quat,
            )
        )

    injected_events = [
        {
            "type": "se3_frame_offset",
            "t_start": 0.0,
            "t_end": 8.0,
            "label": "初始坐标系偏置 (14°偏航 + 10.6cm平移，供 Umeyama 自动配准)",
        },
        {
            "type": "tracking_drift",
            "t_start": 4.20,
            "t_end": 5.60,
            "label": "局部视觉定位漂移段 (误差由 ~5mm 飙升至 ~19mm)",
        },
    ]

    return Episode(
        episode_id="demo_03_dual_track",
        title="双轨精度对比 · Visual Tracker vs MoCap GT",
        description="模拟无基站视觉定位与光学动捕真值的双轨对比：自带坐标系偏置、~5mm 基线精度误差及 4.2~5.6s 局部漂移热区。",
        fps_pose=fps_pose,
        fps_video=30.0,
        duration_s=frames[-1].t,
        video_file="demo_03_dual_track.mp4",
        source_format="robocheck-synthetic",
        has_reference_track=True,
        tags=["dual-track", "umeyama", "ate-rpe", "mocap-eval"],
        injected_events=injected_events,
        workspace=WorkspaceSpec(),
        frames=frames,
    )


# ---------------------------------------------------------------------------
# Fast pure-Python RGB canvas + FFmpeg H.264 MP4 encoder
# ---------------------------------------------------------------------------

def _find_ffmpeg() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    # Fallback check for WinGet user install path when shell PATH wasn't refreshed
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        pkg_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if pkg_root.exists():
            for exe in pkg_root.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"):
                return str(exe)
    return None


def _fill_rect(buf: bytearray, w: int, h: int, x0: int, y0: int, x1: int, y1: int, rgb: Tuple[int, int, int]) -> None:
    x0 = max(0, min(w, x0))
    x1 = max(0, min(w, x1))
    y0 = max(0, min(h, y0))
    y1 = max(0, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        return
    row_bytes = bytes(rgb) * (x1 - x0)
    span = (x1 - x0) * 3
    for y in range(y0, y1):
        start = (y * w + x0) * 3
        buf[start : start + span] = row_bytes


def _draw_text(
    buf: bytearray, w: int, h: int, x: int, y: int, text: str, rgb: Tuple[int, int, int], scale: int = 1
) -> None:
    cursor = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    _fill_rect(
                        buf,
                        w,
                        h,
                        cursor + gx * scale,
                        y + gy * scale,
                        cursor + (gx + 1) * scale,
                        y + (gy + 1) * scale,
                        rgb,
                    )
        cursor += 6 * scale


def _sample_frame_at(frames: Sequence[Frame], t: float) -> Frame:
    """Binary search nearest frame at timestamp t."""
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid].t < t:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(frames[lo - 1].t - t) < abs(frames[lo].t - t):
        return frames[lo - 1]
    return frames[lo]


def _active_alert(episode: Episode, t: float) -> Optional[str]:
    for ev in episode.injected_events:
        if ev.get("type") == "se3_frame_offset":
            continue
        if float(ev["t_start"]) <= t <= float(ev["t_end"]):
            return str(ev["type"]).upper().replace("_", " ")
    return None


def render_demo_video(episode: Episode, out_mp4: Path, width: int = 320, height: int = 180) -> Path:
    """Render a crisp, synchronized synthetic first-person MP4 (H.264/yuv420p/faststart)."""
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg executable not found; cannot encode demo MP4.")

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = int(round(episode.fps_video))
    total_frames = max(1, int(round(episode.duration_s * fps)) + 1)

    # Pre-render static dark workbench background once
    bg = bytearray(bytes((15, 21, 32)) * (width * height))
    # Top HUD bar
    _fill_rect(bg, width, height, 0, 0, width, 24, (22, 31, 46))
    _fill_rect(bg, width, height, 0, 24, width, 25, (48, 66, 94))
    # Tabletop surface
    _fill_rect(bg, width, height, 0, 126, width, height, (23, 33, 48))
    _fill_rect(bg, width, height, 0, 126, width, 128, (56, 189, 248))
    # Subtle grid lines
    for gx in range(32, width, 32):
        _fill_rect(bg, width, height, gx, 26, gx + 1, 126, (24, 34, 50))
    for gy in range(46, 126, 20):
        _fill_rect(bg, width, height, 0, gy, width, gy + 1, (24, 34, 50))
    # Two stylized tabletop cups (left source, right target)
    _fill_rect(bg, width, height, 72, 108, 96, 128, (51, 65, 85))
    _fill_rect(bg, width, height, 74, 110, 94, 126, (71, 85, 105))
    _fill_rect(bg, width, height, 218, 108, 246, 128, (30, 64, 105))
    _fill_rect(bg, width, height, 220, 110, 244, 126, (56, 130, 195))

    short_tag = episode.episode_id.replace("demo_", "D").upper()[:15]

    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert proc.stdin is not None

    try:
        for fidx in range(total_frames):
            t = fidx / float(fps)
            sample = _sample_frame_at(episode.frames, t)
            alert = _active_alert(episode, t)

            buf = bytearray(bg)
            # Project 3D pose (y -> horizontal, z -> vertical, x -> depth scale)
            pos = sample.ref_pos if (sample.ref_pos is not None and not alert) else sample.pos
            cx = int(width * 0.5 + pos[1] * 310.0)
            cy = int(132.0 - pos[2] * 220.0)
            cx = max(24, min(width - 24, cx))
            cy = max(34, min(height - 20, cy))

            # Draw reference reticle if dual-track
            if sample.ref_pos is not None:
                rx = max(20, min(width - 20, int(width * 0.5 + sample.ref_pos[1] * 310.0)))
                ry = max(34, min(height - 20, int(132.0 - sample.ref_pos[2] * 220.0)))
                _fill_rect(buf, width, height, rx - 8, ry - 1, rx + 8, ry + 1, (34, 197, 94))
                _fill_rect(buf, width, height, rx - 1, ry - 8, rx + 1, ry + 8, (34, 197, 94))

            # Gripper jaws width mirrors gripper_mm
            jaw_half = max(6, min(32, int(6 + sample.gripper_mm * 0.28)))
            accent = (239, 68, 68) if alert else (56, 189, 248)

            # Vertical wrist stem + jaw crossbar + two jaws
            _fill_rect(buf, width, height, cx - 3, cy - 22, cx + 3, cy - 6, (148, 163, 184))
            _fill_rect(buf, width, height, cx - jaw_half, cy - 8, cx + jaw_half, cy - 3, accent)
            _fill_rect(buf, width, height, cx - jaw_half, cy - 3, cx - jaw_half + 4, cy + 12, accent)
            _fill_rect(buf, width, height, cx + jaw_half - 4, cy - 3, cx + jaw_half, cy + 12, accent)
            # Center TCP dot
            _fill_rect(buf, width, height, cx - 2, cy - 2, cx + 2, cy + 2, (250, 204, 21))

            # HUD header text
            _draw_text(buf, width, height, 8, 8, short_tag, (226, 232, 240), scale=1)
            _draw_text(buf, width, height, 152, 8, f"T={t:05.2f}S F={fidx:03d}", (148, 163, 184), scale=1)

            # Bottom telemetry strip
            _fill_rect(buf, width, height, 0, height - 18, width, height, (12, 18, 28))
            grip_bar = max(2, min(90, int(sample.gripper_mm)))
            _fill_rect(buf, width, height, 8, height - 12, 8 + grip_bar, height - 6, accent)
            _draw_text(
                buf,
                width,
                height,
                108,
                height - 13,
                f"G={sample.gripper_mm:04.1f}MM",
                (203, 213, 225),
                scale=1,
            )

            # Alert banner on injected anomaly frames
            if alert:
                _fill_rect(buf, width, height, 8, 30, width - 8, 46, (153, 27, 27))
                _draw_text(buf, width, height, 14, 35, f"ALERT: {alert[:24]}", (254, 226, 226), scale=1)
            else:
                _draw_text(buf, width, height, width - 58, height - 13, "SYNC OK", (34, 197, 94), scale=1)

            proc.stdin.write(buf)
    finally:
        proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_bytes.decode('utf-8', errors='replace')}")
    return out_mp4


def generate_all_demos(out_dir: Path, with_video: bool = True) -> List[Dict[str, object]]:
    """Generate all 3 synthetic demo episodes, MP4 videos, and manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = [
        build_demo_normal_pour(),
        build_demo_tracking_faults(),
        build_demo_dual_track(),
    ]

    manifest_entries: List[Dict[str, object]] = []
    for ep in episodes:
        json_name = f"{ep.episode_id}.json"
        mp4_name = f"{ep.episode_id}.mp4"
        ep.video_file = mp4_name if with_video else None
        ep.save_json(out_dir / json_name)

        if with_video:
            render_demo_video(ep, out_dir / mp4_name)

        manifest_entries.append(
            {
                "episode_id": ep.episode_id,
                "title": ep.title,
                "description": ep.description,
                "json_file": json_name,
                "video_file": ep.video_file,
                "duration_s": round(ep.duration_s, 3),
                "frame_count": len(ep.frames),
                "fps_pose": ep.fps_pose,
                "fps_video": ep.fps_video,
                "has_reference_track": ep.has_reference_track,
                "tags": ep.tags,
            }
        )

    manifest = {"schema_version": "1.0", "demos": manifest_entries}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest_entries


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate RoboCheck synthetic demo datasets.")
    parser.add_argument("--out", type=Path, default=Path("web/demos"), help="Output directory for demo files.")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 video rendering (JSON only).")
    args = parser.parse_args(argv)

    entries = generate_all_demos(args.out, with_video=not args.no_video)
    for item in entries:
        print(
            f"[OK] {item['episode_id']}: {item['frame_count']} pose frames, "
            f"{item['duration_s']}s -> {item['json_file']}"
            + (f" + {item['video_file']}" if item["video_file"] else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
