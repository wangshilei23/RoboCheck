"""Core tracking anomaly diagnostics & robot workspace safety fence pre-check.

Zero third-party dependencies. Operates strictly read-only on normalized
Episode objects and emits structured DiagnosticReport payloads shared across
CLI batch gating and the browser 3D workbench.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from robocheck.alignment import AlignmentResult, evaluate_dual_track
from robocheck.schema import Episode, Frame, WorkspaceSpec
from robocheck.visual_verify import cross_verify_arm_video


ENGINE_VERSION = "1.1.0"


@dataclass
class DiagnosticConfig:
    """Rule thresholds for tracking diagnostics, sampling stability, and visual-pose checks."""

    position_jump_m: float = 0.05          # single-step displacement jump (> 5 cm)
    jump_speed_mps: float = 3.0            # instantaneous speed treated as jump (> 3 m/s)
    jump_min_dist_m: float = 0.015         # minimum step distance (15 mm) for speed-triggered jump (dt-jitter guard)
    micro_glitch_min_m: float = 0.007      # 7 mm minimum residual vs local linear prediction
    micro_glitch_accel_mps2: float = 28.0  # ~2.85g non-physical impulse acceleration
    max_dt_s: Optional[float] = None       # auto: max(0.08, 3.0 / fps_pose)
    max_drop_rate_warn: float = 0.10       # >10% sustained frame drop -> warn
    max_drop_rate_error: float = 0.25      # >25% sustained frame drop -> error
    freeze_min_frames: int = 10            # consecutive static frames -> tracking freeze
    freeze_pos_eps_m: float = 0.00005      # 0.05 mm threshold for bit-identical freeze
    freeze_ang_eps_rad: float = 0.0005     # ~0.03 deg rotation threshold
    quat_norm_tol: float = 0.05            # tolerance around unit quaternion norm
    gripper_tol_mm: float = 0.5            # boundary margin for gripper stroke
    drift_threshold_mm: float = 10.0       # dual-track aligned error threshold (mm)
    drift_min_frames: int = 3              # require >=3 consecutive frames to filter noise blips
    rpe_delta_frames: int = 6              # ~0.1s window at 60Hz
    visual_static_mad: float = 2.2         # MAD below which video snippet is treated as nearly static
    visual_motion_mad: float = 7.5         # MAD above which video snippet shows strong synchronized motion
    visual_black_luma: float = 8.0         # mean grayscale brightness below which a frame is black/occluded
    video_duration_tol_s: float = 0.75     # container duration vs timestamps.csv tolerance
    video_frame_count_tol: int = 5         # container frame count vs timestamps.csv row count tolerance

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_config_fingerprint(
    workspace: Optional[WorkspaceSpec] = None,
    config: Optional[DiagnosticConfig] = None,
    enable_visual_verify: bool = False,
) -> str:
    """Deterministic short SHA-256 fingerprint for auditability and cache invalidation."""
    payload = {
        "engine": ENGINE_VERSION,
        "workspace": workspace.to_dict() if workspace is not None else None,
        "config": (config or DiagnosticConfig()).to_dict(),
        "enable_visual_verify": bool(enable_visual_verify),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


@dataclass
class DiagnosticEvent:
    """Merged contiguous anomaly interval for timeline markers and report cards."""

    rule: str
    severity: str  # "error" | "warn"
    t_start: float
    t_end: float
    frame_start: int
    frame_end: int
    peak_value: float
    unit: str
    message: str
    arm: str = "main"  # "main" | "left" | "right"
    visual_check: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "rule": self.rule,
            "severity": self.severity,
            "arm": self.arm,
            "t_start": round(self.t_start, 4),
            "t_end": round(self.t_end, 4),
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "peak_value": round(self.peak_value, 4),
            "unit": self.unit,
            "message": self.message,
        }
        if self.visual_check is not None:
            d["visual_check"] = self.visual_check
        return d


@dataclass
class DiagnosticReport:
    """Complete read-only diagnostic report for one episode."""

    episode_id: str
    verdict: str  # "PASS" | "WARN" | "FAIL"
    health_score: int  # 0..100
    frame_count: int
    duration_s: float
    error_count: int
    warn_count: int
    workspace: WorkspaceSpec
    config: DiagnosticConfig
    summary_metrics: Dict[str, Any]
    events: List[DiagnosticEvent] = field(default_factory=list)
    alignment: Optional[AlignmentResult] = None
    visual_summary: Optional[Dict[str, Any]] = None
    skipped_rules: List[Dict[str, str]] = field(default_factory=list)
    system_notices: List[Dict[str, str]] = field(default_factory=list)
    config_fingerprint: str = ""
    series: Dict[str, List[Any]] = field(default_factory=dict)

    def to_dict(self, include_series: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "episode_id": self.episode_id,
            "verdict": self.verdict,
            "health_score": self.health_score,
            "frame_count": self.frame_count,
            "duration_s": round(self.duration_s, 4),
            "error_count": self.error_count,
            "warn_count": self.warn_count,
            "config_fingerprint": self.config_fingerprint,
            "workspace": self.workspace.to_dict(),
            "config": self.config.to_dict(),
            "summary_metrics": self.summary_metrics,
            "events": [e.to_dict() for e in self.events],
            "skipped_rules": list(self.skipped_rules),
            "system_notices": list(self.system_notices),
            "alignment": self.alignment.to_dict() if self.alignment is not None else None,
            "visual_summary": self.visual_summary,
        }
        if include_series:
            payload["series"] = self.series
        return payload

    def save_json(self, path: Path, include_series: bool = False) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(include_series=include_series), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path


def _dist3(a: Sequence[float], b: Sequence[float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _quat_angle_rad(q1: Sequence[float], q2: Sequence[float]) -> float:
    """Shortest angular distance (rad) between two unit quaternions."""
    n1 = math.sqrt(sum(v * v for v in q1)) or 1.0
    n2 = math.sqrt(sum(v * v for v in q2)) or 1.0
    dot = abs(sum((a / n1) * (b / n2) for a, b in zip(q1, q2)))
    dot = max(0.0, min(1.0, dot))
    return 2.0 * math.acos(dot)


def _is_frame_finite(f: Frame) -> bool:
    return (
        math.isfinite(f.t)
        and len(f.pos) == 3
        and len(f.quat) == 4
        and all(math.isfinite(v) for v in f.pos)
        and all(math.isfinite(v) for v in f.quat)
        and math.isfinite(f.gripper_mm)
    )


def _merge_flagged_runs(
    frames: Sequence[Frame],
    flagged: List[Tuple[int, float]],
    rule: str,
    severity: str,
    unit: str,
    label_fn,
    max_index_gap: int = 2,
) -> List[DiagnosticEvent]:
    """Merge adjacent flagged frame indices into clean contiguous intervals."""
    if not flagged:
        return []
    flagged.sort(key=lambda x: x[0])
    events: List[DiagnosticEvent] = []

    run_start_idx, peak_val = flagged[0]
    run_end_idx = run_start_idx

    for idx, val in flagged[1:]:
        if idx - run_end_idx <= max_index_gap:
            run_end_idx = idx
            if abs(val) > abs(peak_val):
                peak_val = val
        else:
            events.append(
                DiagnosticEvent(
                    rule=rule,
                    severity=severity,
                    t_start=frames[run_start_idx].t,
                    t_end=frames[run_end_idx].t,
                    frame_start=run_start_idx,
                    frame_end=run_end_idx,
                    peak_value=peak_val,
                    unit=unit,
                    message=label_fn(run_start_idx, run_end_idx, peak_val),
                )
            )
            run_start_idx = run_end_idx = idx
            peak_val = val

    events.append(
        DiagnosticEvent(
            rule=rule,
            severity=severity,
            t_start=frames[run_start_idx].t,
            t_end=frames[run_end_idx].t,
            frame_start=run_start_idx,
            frame_end=run_end_idx,
            peak_value=peak_val,
            unit=unit,
            message=label_fn(run_start_idx, run_end_idx, peak_val),
        )
    )
    return events


def analyze_episode(
    episode: Episode,
    workspace: Optional[WorkspaceSpec] = None,
    config: Optional[DiagnosticConfig] = None,
    enable_visual_verify: bool = False,
    expect_video: bool = False,
) -> DiagnosticReport:
    """Run all tracking, kinematic, workspace safety, dual-track, dual-arm, and optional visual-pose checks."""
    ws = workspace or episode.workspace or WorkspaceSpec()
    cfg = config or DiagnosticConfig()
    frames = episode.frames
    n = len(frames)

    if n < 2:
        ev = DiagnosticEvent(
            rule="insufficient_frames",
            severity="error",
            t_start=frames[0].t if n == 1 else 0.0,
            t_end=frames[0].t if n == 1 else 0.0,
            frame_start=0,
            frame_end=max(0, n - 1),
            peak_value=float(n),
            unit="frames",
            message=f"轨迹帧数不足（仅 {n} 帧），无法完成运动学与连续性检测",
        )
        return DiagnosticReport(
            episode_id=episode.episode_id,
            verdict="FAIL",
            health_score=0,
            frame_count=n,
            duration_s=0.0,
            error_count=1,
            warn_count=0,
            workspace=ws,
            config=cfg,
            summary_metrics={"max_linear_speed_mps": 0.0, "max_angular_speed_rps": 0.0},
            events=[ev],
            alignment=None,
            series={},
        )

    expected_dt = 1.0 / max(1.0, episode.fps_pose)
    max_dt_s = cfg.max_dt_s if cfg.max_dt_s is not None else max(0.08, 3.0 * expected_dt)
    eff_freeze_frames = max(cfg.freeze_min_frames, int(round(0.18 * max(1.0, episode.fps_pose))))

    # Optional dual-track alignment first (so workspace check uses aligned pose when dual-track)
    alignment = evaluate_dual_track(episode, rpe_delta_frames=cfg.rpe_delta_frames)

    # Per-frame telemetry series
    t_series: List[float] = []
    lin_speed_series: List[float] = []
    ang_speed_series: List[float] = []
    reach_series: List[float] = []
    gripper_series: List[float] = []
    frame_flags: List[List[str]] = [[] for _ in range(n)]

    # Flag buckets: list of (frame_idx, measured_value)
    bad_numeric_flags: List[Tuple[int, float]] = []
    bad_quat_flags: List[Tuple[int, float]] = []
    non_mono_flags: List[Tuple[int, float]] = []
    gap_flags: List[Tuple[int, float]] = []
    jump_flags: List[Tuple[int, float]] = []
    glitch_flags: List[Tuple[int, float]] = []
    lin_speed_flags: List[Tuple[int, float]] = []
    ang_speed_flags: List[Tuple[int, float]] = []
    reach_flags: List[Tuple[int, float]] = []
    table_flags: List[Tuple[int, float]] = []
    gripper_flags: List[Tuple[int, float]] = []

    freeze_runs: List[Tuple[int, int]] = []
    freeze_start: Optional[int] = None

    def _effective_pos(idx: int) -> List[float]:
        if alignment is not None and idx < len(alignment.aligned_positions):
            ap = alignment.aligned_positions[idx]
            if ap is not None:
                return ap
        return frames[idx].pos

    pos_dts: List[float] = []
    min_speed_dt = min(0.002, 0.2 * expected_dt)

    for i, f in enumerate(frames):
        t_series.append(round(f.t, 4) if math.isfinite(f.t) else 0.0)
        gripper_series.append(round(f.gripper_mm, 3) if math.isfinite(f.gripper_mm) else 0.0)

        if not _is_frame_finite(f):
            bad_numeric_flags.append((i, 1.0))
            frame_flags[i].append("invalid_numeric")
            lin_speed_series.append(0.0)
            ang_speed_series.append(0.0)
            reach_series.append(0.0)
            freeze_start = None
            continue

        q_norm = math.sqrt(sum(v * v for v in f.quat))
        if abs(q_norm - 1.0) > cfg.quat_norm_tol:
            bad_quat_flags.append((i, abs(q_norm - 1.0)))
            frame_flags[i].append("quaternion_invalid")

        pos_eval = _effective_pos(i)
        reach = _dist3(pos_eval, ws.base_pos)
        reach_series.append(round(reach, 4))

        # Workspace reach & tabletop collision fence (skipped in relative-origin handheld mode unless enabled)
        if ws.workspace_check_enabled:
            if reach < ws.min_reach_m or reach > ws.max_reach_m:
                reach_flags.append((i, reach))
                frame_flags[i].append("workspace_reach_exceeded")

            if pos_eval[2] < ws.table_z_m or pos_eval[2] > ws.max_z_m:
                table_flags.append((i, pos_eval[2]))
                frame_flags[i].append("table_collision")

        if episode.has_gripper and (
            f.gripper_mm < ws.gripper_min_mm - cfg.gripper_tol_mm
            or f.gripper_mm > ws.gripper_max_mm + cfg.gripper_tol_mm
        ):
            gripper_flags.append((i, f.gripper_mm))
            frame_flags[i].append("gripper_out_of_range")

        if i == 0 or not _is_frame_finite(frames[i - 1]):
            lin_speed_series.append(0.0)
            ang_speed_series.append(0.0)
            continue

        prev = frames[i - 1]
        dt = f.t - prev.t
        if dt <= 0.0:
            non_mono_flags.append((i, dt * 1000.0))
            frame_flags[i].append("timestamp_non_monotonic")
            lin_speed_series.append(0.0)
            ang_speed_series.append(0.0)
            freeze_start = None
            continue

        if dt > max_dt_s:
            gap_flags.append((i, dt * 1000.0))
            frame_flags[i].append("timestamp_gap")
        pos_dts.append(dt)

        step_dist = _dist3(pos_eval, _effective_pos(i - 1))
        step_ang = _quat_angle_rad(f.quat, prev.quat)
        lin_speed = step_dist / dt
        ang_speed = step_ang / dt

        lin_speed_series.append(round(lin_speed, 4))
        ang_speed_series.append(round(ang_speed, 4))

        # Position jump vs normal speed overshoot (require jump_min_dist_m on speed
        # trigger so sub-ms timestamp jitter with tiny displacement never false-alarms)
        is_jump = (step_dist > cfg.position_jump_m and dt <= max_dt_s) or (
            lin_speed > cfg.jump_speed_mps and step_dist >= cfg.jump_min_dist_m
        )
        if is_jump:
            jump_flags.append((i, step_dist * 1000.0))
            frame_flags[i].append("position_jump")
        elif lin_speed > ws.max_linear_speed_mps and (dt >= min_speed_dt or step_dist >= 0.008):
            lin_speed_flags.append((i, lin_speed))
            frame_flags[i].append("linear_speed_exceeded")

        if ang_speed > ws.max_angular_speed_rps:
            ang_speed_flags.append((i, ang_speed))
            frame_flags[i].append("angular_spike")

        # Tracking freeze detection (exact/near-identical repeated pose)
        if step_dist <= cfg.freeze_pos_eps_m and step_ang <= cfg.freeze_ang_eps_rad and dt <= max_dt_s:
            if freeze_start is None:
                freeze_start = i - 1
        else:
            if freeze_start is not None:
                run_len = (i - 1) - freeze_start + 1
                if run_len >= eff_freeze_frames:
                    freeze_runs.append((freeze_start, i - 1))
                freeze_start = None

    if freeze_start is not None:
        run_len = (n - 1) - freeze_start + 1
        if run_len >= eff_freeze_frames:
            freeze_runs.append((freeze_start, n - 1))

    # Micro-glitch detection (7..50mm local spike residual + non-physical >28 m/s^2 impulse).
    # Smooth fast human hand sweeps have high velocity but tiny midpoint residual (<2mm),
    # whereas optical tracker micro-glitches deviate sharply from neighbors and snap back.
    jump_idx_set = {idx for idx, _ in jump_flags}
    for i in range(1, n - 1):
        if i in jump_idx_set or (i - 1) in jump_idx_set or (i + 1) in jump_idx_set:
            continue
        if not (_is_frame_finite(frames[i - 1]) and _is_frame_finite(frames[i]) and _is_frame_finite(frames[i + 1])):
            continue
        dt1 = frames[i].t - frames[i - 1].t
        dt2 = frames[i + 1].t - frames[i].t
        if dt1 <= 0.0 or dt2 <= 0.0 or dt1 > max_dt_s or dt2 > max_dt_s:
            continue

        p_prev = _effective_pos(i - 1)
        p_cur = _effective_pos(i)
        p_next = _effective_pos(i + 1)

        # 1-frame impulse residual & implied acceleration
        alpha1 = dt1 / (dt1 + dt2)
        pred1 = [p_prev[k] + alpha1 * (p_next[k] - p_prev[k]) for k in range(3)]
        res1 = _dist3(p_cur, pred1)
        v1 = [(p_cur[k] - p_prev[k]) / dt1 for k in range(3)]
        v2 = [(p_next[k] - p_cur[k]) / dt2 for k in range(3)]
        accel = _dist3(v2, v1) / (0.5 * (dt1 + dt2))

        best_res = res1
        # Also check 2-frame pulse using [i-2, i+2] neighbors when available
        if 2 <= i <= n - 3 and _is_frame_finite(frames[i - 2]) and _is_frame_finite(frames[i + 2]):
            dt_l = frames[i].t - frames[i - 2].t
            dt_r = frames[i + 2].t - frames[i].t
            if 0.0 < dt_l <= 2.2 * max_dt_s and 0.0 < dt_r <= 2.2 * max_dt_s:
                p_l2 = _effective_pos(i - 2)
                p_r2 = _effective_pos(i + 2)
                alpha2 = dt_l / (dt_l + dt_r)
                pred2 = [p_l2[k] + alpha2 * (p_r2[k] - p_l2[k]) for k in range(3)]
                res2 = _dist3(p_cur, pred2)
                if res2 > best_res and accel >= cfg.micro_glitch_accel_mps2:
                    best_res = res2

        if cfg.micro_glitch_min_m <= best_res < cfg.position_jump_m and accel >= cfg.micro_glitch_accel_mps2:
            glitch_flags.append((i, best_res * 1000.0))
            frame_flags[i].append("micro_glitch")

    events: List[DiagnosticEvent] = []

    events.extend(
        _merge_flagged_runs(
            frames,
            bad_numeric_flags,
            "invalid_numeric",
            "error",
            "frames",
            lambda a, b, v: f"存在 NaN/Inf 异常数值（帧 {a}~{b}）",
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            bad_quat_flags,
            "quaternion_invalid",
            "error",
            "norm_err",
            lambda a, b, v: f"四元数未归一化（模长偏差 {v:.3f}）",
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            non_mono_flags,
            "timestamp_non_monotonic",
            "error",
            "ms",
            lambda a, b, v: f"时间戳倒退或重复（dt={v:.1f}ms）",
            max_index_gap=1,
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            gap_flags,
            "timestamp_gap",
            "error",
            "ms",
            lambda a, b, v: f"传感器时间戳断档（最大间隔 {v:.0f}ms）",
            max_index_gap=1,
        )
    )
    for fs, fe in freeze_runs:
        for k in range(fs, fe + 1):
            frame_flags[k].append("tracking_freeze")
        span_ms = (frames[fe].t - frames[fs].t) * 1000.0
        events.append(
            DiagnosticEvent(
                rule="tracking_freeze",
                severity="error",
                t_start=frames[fs].t,
                t_end=frames[fe].t,
                frame_start=fs,
                frame_end=fe,
                peak_value=float(fe - fs + 1),
                unit="frames",
                message=f"追踪冻结卡死（连续 {fe - fs + 1} 帧 / {span_ms:.0f}ms 坐标静止）",
            )
        )

    events.extend(
        _merge_flagged_runs(
            frames,
            jump_flags,
            "position_jump",
            "error",
            "mm",
            lambda a, b, v: f"定位瞬移跳变（单步突变峰值 {v:.1f}mm）",
            max_index_gap=10,
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            glitch_flags,
            "micro_glitch",
            "warn",
            "mm",
            lambda a, b, v: f"疑似定位小毛刺/微跳变（偏离平滑轨迹 {v:.1f}mm，非人手惯性尖刺，建议复核）",
            max_index_gap=4,
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            lin_speed_flags,
            "linear_speed_exceeded",
            "warn",
            "m/s",
            lambda a, b, v: f"末端线速度超限（峰值 {v:.2f} m/s > {ws.max_linear_speed_mps:.2f} m/s）",
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            ang_speed_flags,
            "angular_spike",
            "error",
            "rad/s",
            lambda a, b, v: f"手腕角速度突变超限（峰值 {v:.2f} rad/s > {ws.max_angular_speed_rps:.2f} rad/s）",
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            reach_flags,
            "workspace_reach_exceeded",
            "error",
            "m",
            lambda a, b, v: f"超出机械臂可达工作空间（半径 {v:.3f}m，允许 {ws.min_reach_m:.2f}~{ws.max_reach_m:.2f}m）",
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            table_flags,
            "table_collision",
            "error",
            "m",
            lambda a, b, v: (
                f"穿透桌面安全红线（Z={v:.3f}m < {ws.table_z_m:.2f}m）"
                if v < ws.table_z_m
                else f"超过高度上限（Z={v:.3f}m > {ws.max_z_m:.2f}m）"
            ),
        )
    )
    events.extend(
        _merge_flagged_runs(
            frames,
            gripper_flags,
            "gripper_out_of_range",
            "warn",
            "mm",
            lambda a, b, v: f"夹爪读数超出行程（峰值 {v:.1f}mm，允许 {ws.gripper_min_mm:.0f}~{ws.gripper_max_mm:.0f}mm）",
        )
    )

    # Sampling rate stability & cumulative frame drop rate check
    finite_ts_list = [f.t for f in frames if _is_frame_finite(f)]
    actual_span_s = (
        max(0.0, finite_ts_list[-1] - finite_ts_list[0]) if len(finite_ts_list) >= 2 else 0.0
    )
    nominal_hz = episode.fps_pose
    actual_hz = 0.0
    drop_rate = 0.0
    if pos_dts and actual_span_s > 0.0:
        sorted_dts = sorted(pos_dts)
        med_dt = sorted_dts[len(sorted_dts) // 2]
        if med_dt > 1e-6:
            nominal_hz = 1.0 / med_dt
        actual_hz = len(pos_dts) / actual_span_s
        expected_intervals = max(1, int(round(actual_span_s * nominal_hz)))
        missing_intervals = max(0, expected_intervals - len(pos_dts))
        drop_rate = missing_intervals / float(expected_intervals)
        if actual_span_s >= 0.5 and len(pos_dts) >= 10:
            if drop_rate > cfg.max_drop_rate_error:
                events.append(
                    DiagnosticEvent(
                        rule="sampling_drop_rate",
                        severity="error",
                        t_start=finite_ts_list[0],
                        t_end=finite_ts_list[-1],
                        frame_start=0,
                        frame_end=max(0, n - 1),
                        peak_value=round(drop_rate * 100.0, 2),
                        unit="%",
                        message=(
                            f"位姿采样严重丢帧（丢帧率 {drop_rate * 100.0:.1f}% > {cfg.max_drop_rate_error * 100.0:.0f}%，"
                            f"实测 {actual_hz:.1f}Hz / 标称 {nominal_hz:.1f}Hz）"
                        ),
                    )
                )
            elif drop_rate > cfg.max_drop_rate_warn:
                events.append(
                    DiagnosticEvent(
                        rule="sampling_drop_rate",
                        severity="warn",
                        t_start=finite_ts_list[0],
                        t_end=finite_ts_list[-1],
                        frame_start=0,
                        frame_end=max(0, n - 1),
                        peak_value=round(drop_rate * 100.0, 2),
                        unit="%",
                        message=(
                            f"位姿采样丢帧偏高（丢帧率 {drop_rate * 100.0:.1f}% > {cfg.max_drop_rate_warn * 100.0:.0f}%，"
                            f"实测 {actual_hz:.1f}Hz / 标称 {nominal_hz:.1f}Hz）"
                        ),
                    )
                )

    # Dual-track drift alert spans (require >= drift_min_frames to ignore 1-frame noise blips)
    if alignment is not None:
        raw_drift = [
            (i, err_mm)
            for i, err_mm in enumerate(alignment.per_frame_error_mm)
            if err_mm is not None and err_mm > cfg.drift_threshold_mm
        ]
        candidate_events = _merge_flagged_runs(
            frames,
            raw_drift,
            "tracking_drift",
            "warn",
            "mm",
            lambda a, b, v: f"双轨定位漂移超阈值（峰值误差 {v:.1f}mm > {cfg.drift_threshold_mm:.1f}mm）",
            max_index_gap=3,
        )
        for ev in candidate_events:
            if (ev.frame_end - ev.frame_start + 1) >= cfg.drift_min_frames:
                events.append(ev)
                for k in range(ev.frame_start, ev.frame_end + 1):
                    frame_flags[k].append("tracking_drift")

    # Tag primary arm events if dual-arm
    primary_arm_key = "left" if episode.is_dual_arm else "main"
    if episode.is_dual_arm:
        for ev in events:
            ev.arm = "left"
            ev.message = f"[左手] {ev.message}"

    # Analyze secondary arm (right_hand) when dual-arm episode
    secondary_series: Optional[Dict[str, Any]] = None
    if episode.is_dual_arm and episode.secondary_frames:
        sec_ep = Episode(
            episode_id=f"{episode.episode_id}__right",
            title=episode.secondary_label or "right_hand",
            description="",
            fps_pose=episode.secondary_fps_pose or episode.fps_pose,
            fps_video=episode.fps_video,
            duration_s=episode.duration_s,
            workspace=ws,
            frames=episode.secondary_frames,
            device_mode=episode.device_mode,
            has_gripper=episode.has_gripper,
        )
        sec_rep = analyze_episode(sec_ep, workspace=ws, config=cfg, enable_visual_verify=False)
        for ev in sec_rep.events:
            ev.arm = "right"
            ev.message = f"[右手] {ev.message}"
            events.append(ev)
        secondary_series = sec_rep.series

    # Video file completeness check (always flag dual-arm single-side missing video;
    # also flag missing videos inside a video-paired batch when expect_video=True)
    t_first = frames[0].t if _is_frame_finite(frames[0]) else 0.0
    t_last = frames[-1].t if _is_frame_finite(frames[-1]) else t_first
    has_prim_vid = bool(episode.video_file)
    has_sec_vid = bool(episode.secondary_video_file)
    if episode.is_dual_arm:
        if has_prim_vid != has_sec_vid:
            miss_arm = "left" if not has_prim_vid else "right"
            miss_tag = "[左手]" if not has_prim_vid else "[右手]"
            other_zh = "右手" if not has_prim_vid else "左手"
            events.append(
                DiagnosticEvent(
                    rule="missing_video",
                    severity="error",
                    t_start=t_first,
                    t_end=t_last,
                    frame_start=0,
                    frame_end=max(0, n - 1),
                    peak_value=1.0,
                    unit="files",
                    message=f"{miss_tag} 视频文件缺失（仅{other_zh}存在视频，疑似采集或回传不完整）",
                    arm=miss_arm,
                )
            )
        elif expect_video and not has_prim_vid and not has_sec_vid:
            events.append(
                DiagnosticEvent(
                    rule="missing_video",
                    severity="error",
                    t_start=t_first,
                    t_end=t_last,
                    frame_start=0,
                    frame_end=max(0, n - 1),
                    peak_value=2.0,
                    unit="files",
                    message="视频文件缺失（双路视频均未找到，本批多数会话均含视频，疑似回传残缺）",
                    arm="main",
                )
            )
    elif expect_video and not has_prim_vid:
        events.append(
            DiagnosticEvent(
                rule="missing_video",
                severity="error",
                t_start=t_first,
                t_end=t_last,
                frame_start=0,
                frame_end=max(0, n - 1),
                peak_value=1.0,
                unit="files",
                message="视频文件缺失（未找到配对视频文件，本批多数会话均含视频，疑似回传残缺）",
                arm="main",
            )
        )

    # Optional FFmpeg / FFprobe Visual-Pose Cross-Verification on local videos
    visual_summary: Optional[Dict[str, Any]] = None
    skipped_rules: List[Dict[str, str]] = []
    system_notices: List[Dict[str, str]] = []

    if not ws.workspace_check_enabled:
        skipped_rules.append({"rule": "workspace_fence", "reason": "自由空间或相对原点模式，跳过固定机械臂底座围栏检查"})
    if not episode.has_gripper:
        skipped_rules.append({"rule": "gripper_out_of_range", "reason": "无夹爪设备形态，跳过夹爪行程检查"})
    if alignment is None:
        skipped_rules.append({"rule": "tracking_drift", "reason": "单轨无参考真值，跳过双轨 SE(3) 配准与漂移检查"})

    if enable_visual_verify:
        vs_parts: Dict[str, Any] = {}
        # Compute primary trajectory span (to distinguish frozen video from static scene)
        finite_pts = [_effective_pos(i) for i in range(n) if _is_frame_finite(frames[i])]
        prim_span = 0.0
        if finite_pts:
            xs = [p[0] for p in finite_pts]
            ys = [p[1] for p in finite_pts]
            zs = [p[2] for p in finite_pts]
            prim_span = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)

        prim_dur = actual_span_s if actual_span_s > 0.0 else 0.5
        prim_energy = [
            lin_speed_series[i] + 0.25 * ang_speed_series[i]
            for i in range(min(len(lin_speed_series), len(ang_speed_series)))
        ]

        if episode.video_file:
            extra_p, sum_p = cross_verify_arm_video(
                Path(episode.video_file),
                events,
                duration_s=max(0.5, prim_dur),
                arm=primary_arm_key,
                trajectory_span_m=prim_span,
                epoch_t0_s=episode.epoch_t0_s,
                pose_ts=t_series,
                pose_energy=prim_energy,
                static_mad=cfg.visual_static_mad,
                motion_mad=cfg.visual_motion_mad,
                black_luma=cfg.visual_black_luma,
                video_duration_tol_s=cfg.video_duration_tol_s,
                video_frame_count_tol=cfg.video_frame_count_tol,
            )
            vs_parts[primary_arm_key] = sum_p
            system_notices.extend(sum_p.get("system_notices", []))
            for ex in extra_p:
                events.append(DiagnosticEvent(**ex))

        if episode.is_dual_arm and episode.secondary_video_file and episode.secondary_frames:
            sec_pts = [f.pos for f in episode.secondary_frames if _is_frame_finite(f)]
            sec_ts_fin = [f.t for f in episode.secondary_frames if _is_frame_finite(f)]
            sec_span = 0.0
            if sec_pts:
                xs = [p[0] for p in sec_pts]
                ys = [p[1] for p in sec_pts]
                zs = [p[2] for p in sec_pts]
                sec_span = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
            sec_dur_eff = max(0.5, (sec_ts_fin[-1] - sec_ts_fin[0])) if len(sec_ts_fin) >= 2 else 0.5
            sec_t_series = secondary_series.get("t") if secondary_series else None
            sec_energy = None
            if secondary_series and secondary_series.get("linear_speed_mps") and secondary_series.get("angular_speed_rps"):
                ls = secondary_series["linear_speed_mps"]
                as_ = secondary_series["angular_speed_rps"]
                sec_energy = [ls[i] + 0.25 * as_[i] for i in range(min(len(ls), len(as_)))]
            extra_s, sum_s = cross_verify_arm_video(
                Path(episode.secondary_video_file),
                events,
                duration_s=sec_dur_eff,
                arm="right",
                trajectory_span_m=sec_span,
                epoch_t0_s=episode.secondary_epoch_t0_s or episode.epoch_t0_s,
                pose_ts=sec_t_series,
                pose_energy=sec_energy,
                static_mad=cfg.visual_static_mad,
                motion_mad=cfg.visual_motion_mad,
                black_luma=cfg.visual_black_luma,
                video_duration_tol_s=cfg.video_duration_tol_s,
                video_frame_count_tol=cfg.video_frame_count_tol,
            )
            vs_parts["right"] = sum_s
            system_notices.extend(sum_s.get("system_notices", []))
            for ex in extra_s:
                events.append(DiagnosticEvent(**ex))

        if vs_parts:
            visual_summary = vs_parts
    else:
        skipped_rules.append({"rule": "visual_verify", "reason": "未启用视频抽帧交叉验证"})

    events.sort(key=lambda e: (e.t_start, 0 if e.severity == "error" else 1))

    error_count = sum(1 for e in events if e.severity == "error")
    warn_count = sum(1 for e in events if e.severity == "warn")
    if error_count > 0:
        verdict = "FAIL"
    elif warn_count > 0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    health_score = max(0, 100 - error_count * 16 - warn_count * 7)
    duration_s = actual_span_s
    if episode.is_dual_arm and episode.secondary_frames and len(episode.secondary_frames) >= 2:
        sec_fin_ts = [f.t for f in episode.secondary_frames if _is_frame_finite(f)]
        if len(sec_fin_ts) >= 2:
            duration_s = max(duration_s, max(0.0, sec_fin_ts[-1] - sec_fin_ts[0]))

    summary_metrics: Dict[str, Any] = {
        "max_linear_speed_mps": round(max(lin_speed_series) if lin_speed_series else 0.0, 3),
        "max_angular_speed_rps": round(max(ang_speed_series) if ang_speed_series else 0.0, 3),
        "min_reach_m": round(min(reach_series) if reach_series else 0.0, 4),
        "max_reach_m": round(max(reach_series) if reach_series else 0.0, 4),
        "min_z_m": round(
            min((_effective_pos(i)[2] for i in range(n) if _is_frame_finite(frames[i])), default=0.0),
            4,
        ),
        "max_gripper_mm": round(max(gripper_series) if gripper_series else 0.0, 2),
        "anomalous_frame_ratio": round(sum(1 for fl in frame_flags if fl) / float(n), 4),
        "nominal_hz": round(nominal_hz, 2),
        "actual_hz": round(actual_hz, 2),
        "drop_rate": round(drop_rate, 4),
    }
    if alignment is not None:
        summary_metrics["ate_rmse_mm"] = round(alignment.ate_rmse_mm, 3)
        summary_metrics["ate_p95_mm"] = round(alignment.ate_p95_mm, 3)
        summary_metrics["ate_max_mm"] = round(alignment.ate_max_mm, 3)
        summary_metrics["rpe_rmse_mm"] = round(alignment.rpe_rmse_mm, 3)

    series: Dict[str, Any] = {
        "t": t_series,
        "linear_speed_mps": lin_speed_series,
        "angular_speed_rps": ang_speed_series,
        "reach_m": reach_series,
        "gripper_mm": gripper_series,
        "flags": frame_flags,
    }
    if alignment is not None:
        series["error_mm"] = [round(v, 3) if v is not None else None for v in alignment.per_frame_error_mm]
    if secondary_series is not None:
        series["secondary"] = secondary_series

    cfg_fp = compute_config_fingerprint(ws, cfg, enable_visual_verify=enable_visual_verify)

    return DiagnosticReport(
        episode_id=episode.episode_id,
        verdict=verdict,
        health_score=health_score,
        frame_count=n,
        duration_s=duration_s,
        error_count=error_count,
        warn_count=warn_count,
        workspace=ws,
        config=cfg,
        summary_metrics=summary_metrics,
        events=events,
        alignment=alignment,
        visual_summary=visual_summary,
        skipped_rules=skipped_rules,
        system_notices=system_notices,
        config_fingerprint=cfg_fp,
        series=series,
    )
