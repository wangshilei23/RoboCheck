"""Flexible multi-format parsers (CSV, JSON, JSONL, HDF5, LeRobot Parquet).

Supports automatic column/field sniffing, automatic timestamp unit scaling
(s / ms / us / ns -> relative seconds), automatic mm -> m position scaling,
and optional local MappingProfile overrides without mutating source files.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from robocheck.schema import Episode, Frame, WorkspaceSpec


# Common column alias lists for zero-config auto-sniffing
_TIME_ALIASES = (
    "t", "time", "time_s", "timestamp", "timestamp_s", "timestamp_sec",
    "timestamp_ms", "timestamp_us", "timestamp_ns", "ts", "ts_s", "ts_ms", "ts_us", "ts_ns",
    "sec", "secs", "frame_time",
)
_X_ALIASES = ("x", "pos_x", "px", "tx", "position_x", "eef_x", "eef_pos_x", "tcp_x", "pose_x")
_Y_ALIASES = ("y", "pos_y", "py", "ty", "position_y", "eef_y", "eef_pos_y", "tcp_y", "pose_y")
_Z_ALIASES = ("z", "pos_z", "pz", "tz", "position_z", "eef_z", "eef_pos_z", "tcp_z", "pose_z")
_QX_ALIASES = ("qx", "quat_x", "ori_x", "rot_x", "rx", "orientation_x", "q_x")
_QY_ALIASES = ("qy", "quat_y", "ori_y", "rot_y", "ry", "orientation_y", "q_y")
_QZ_ALIASES = ("qz", "quat_z", "ori_z", "rot_z", "rz", "orientation_z", "q_z")
_QW_ALIASES = ("qw", "quat_w", "ori_w", "rot_w", "rw", "orientation_w", "q_w")
_GRIP_ALIASES = ("gripper_mm", "gripper", "gripper_width", "width_mm", "jaw_mm", "jaw", "finger_width")
_REF_X_ALIASES = ("ref_x", "gt_x", "mocap_x", "true_x")
_REF_Y_ALIASES = ("ref_y", "gt_y", "mocap_y", "true_y")
_REF_Z_ALIASES = ("ref_z", "gt_z", "mocap_z", "true_z")


@dataclass
class MappingProfile:
    """Optional user-provided mapping configuration (can live in profile.local.json)."""

    columns: Dict[str, str] = field(default_factory=dict)
    time_unit: str = "auto"      # auto | s | ms | us | ns
    pos_unit: str = "auto"       # auto | m | mm | cm
    gripper_unit: str = "auto"   # auto | mm | m | norm
    coord_mode: str = "auto"     # auto | robot_base | relative_origin
    fps_fallback: float = 60.0
    video_name_hint: Optional[str] = None
    pose_name_hint: Optional[str] = None
    gripper_name_hint: Optional[str] = None

    @classmethod
    def load(cls, path: Optional[Path]) -> "MappingProfile":
        if path is None or not Path(path).exists():
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
        return v
    except (TypeError, ValueError):
        return None


def _normalize_timestamps(
    raw_ts: List[float],
    unit: str = "auto",
    fps_fallback: float = 60.0,
    shared_t0: Optional[float] = None,
) -> List[float]:
    """Convert timestamps (s/ms/us/ns or Unix epoch) into clean relative seconds."""
    if not raw_ts:
        return []
    finite_ts = [t for t in raw_ts if math.isfinite(t)]
    if not finite_ts:
        return [i / fps_fallback for i in range(len(raw_ts))]

    scale = 1.0
    if unit == "ms":
        scale = 1e-3
    elif unit == "us":
        scale = 1e-6
    elif unit == "ns":
        scale = 1e-9
    elif unit == "auto":
        diffs = sorted(abs(finite_ts[i] - finite_ts[i - 1]) for i in range(1, len(finite_ts)) if finite_ts[i] != finite_ts[i - 1])
        med_dt = diffs[len(diffs) // 2] if diffs else 0.0
        mag = abs(finite_ts[0])
        if mag > 1e16 or med_dt > 1e5:
            scale = 1e-9
        elif mag > 1e13 or med_dt > 1e2:
            scale = 1e-6
        elif mag > 1e11 or med_dt > 5.0:
            scale = 1e-3

    scaled = [t * scale for t in raw_ts]
    # Shift large absolute Unix epochs to start at 0.0 (or shared dual-arm t0)
    t0 = shared_t0 if shared_t0 is not None else (scaled[0] if math.isfinite(scaled[0]) else 0.0)
    if abs(t0) > 1e5 or shared_t0 is not None:
        scaled = [t - t0 for t in scaled]
    return scaled


def _detect_epoch_t0(
    raw_ts: List[float],
    unit: str = "auto",
    shared_t0: Optional[float] = None,
) -> Optional[float]:
    """Return the absolute Unix epoch (seconds) subtracted as t=0, or None if relative."""
    if not raw_ts:
        return None
    if shared_t0 is not None and abs(shared_t0) > 1e5:
        return float(shared_t0)
    scaled = _scale_raw_timestamps_no_shift(raw_ts, unit=unit)
    first_fin = next((t for t in scaled if math.isfinite(t)), None)
    if first_fin is not None and abs(first_fin) > 1e5:
        return float(first_fin)
    return None


def _normalize_positions(raw_pos: List[List[float]], unit: str = "auto") -> List[List[float]]:
    if not raw_pos:
        return []
    scale = 1.0
    if unit == "mm":
        scale = 1e-3
    elif unit == "cm":
        scale = 1e-2
    elif unit == "auto":
        max_mag = max(
            (abs(v) for p in raw_pos for v in p if math.isfinite(v)),
            default=0.0,
        )
        if max_mag > 25.0:
            scale = 1e-3
    if scale == 1.0:
        return raw_pos
    return [[v * scale for v in p] for p in raw_pos]


def _normalize_grippers(raw_grips: List[float], unit: str = "auto") -> List[float]:
    if not raw_grips:
        return []
    finite_g = [g for g in raw_grips if math.isfinite(g)]
    if not finite_g:
        return [40.0 for _ in raw_grips]
    if unit == "m":
        return [g * 1000.0 for g in raw_grips]
    if unit == "norm":
        return [g * 85.0 for g in raw_grips]
    if unit == "auto":
        max_g = max(abs(g) for g in finite_g)
        if 0.0 < max_g <= 0.15:
            return [g * 1000.0 for g in raw_grips]
        if 0.15 < max_g <= 1.05:
            return [g * 85.0 for g in raw_grips]
    return raw_grips


def _estimate_fps(ts: Sequence[float], fallback: float = 60.0) -> float:
    if len(ts) < 2:
        return fallback
    dts = sorted(ts[i] - ts[i - 1] for i in range(1, len(ts)) if ts[i] > ts[i - 1])
    if not dts:
        return fallback
    med = dts[len(dts) // 2]
    if med <= 1e-6:
        return fallback
    return round(1.0 / med, 2)


def _resolve_col(header_map: Dict[str, str], override: Optional[str], aliases: Sequence[str]) -> Optional[str]:
    if override:
        key = override.strip().lower()
        if key in header_map:
            return header_map[key]
    for alias in aliases:
        if alias in header_map:
            return header_map[alias]
    # Substring fallback (e.g. "vive_pos_x" matches "pos_x")
    for alias in aliases:
        if len(alias) >= 4:
            for norm_name, orig_name in header_map.items():
                if norm_name.endswith(alias):
                    return orig_name
    return None


def _build_episode_from_arrays(
    episode_id: str,
    title: str,
    source_format: str,
    raw_ts: List[float],
    raw_pos: List[List[float]],
    raw_quat: List[List[float]],
    raw_grip: List[float],
    raw_ref: Optional[List[Optional[List[float]]]],
    profile: MappingProfile,
    video_path: Optional[Path] = None,
    shared_t0: Optional[float] = None,
    has_gripper: bool = True,
    device_mode: Optional[str] = None,
    force_free_space: bool = False,
) -> Episode:
    if not raw_pos:
        raise ValueError(f"未解析到有效位姿帧: {episode_id}")

    ts = _normalize_timestamps(raw_ts, unit=profile.time_unit, fps_fallback=profile.fps_fallback, shared_t0=shared_t0)
    epoch_t0_s = _detect_epoch_t0(raw_ts, unit=profile.time_unit, shared_t0=shared_t0)
    pos = _normalize_positions(raw_pos, unit=profile.pos_unit)
    grip = _normalize_grippers(raw_grip, unit=profile.gripper_unit) if has_gripper else [0.0 for _ in pos]

    ref_norm: Optional[List[Optional[List[float]]]] = None
    has_ref = False
    if raw_ref and any(r is not None for r in raw_ref):
        valid_refs = [r for r in raw_ref if r is not None]
        scaled_valid = _normalize_positions(valid_refs, unit=profile.pos_unit)
        it = iter(scaled_valid)
        ref_norm = [next(it) if r is not None else None for r in raw_ref]
        has_ref = True

    frames: List[Frame] = []
    for i in range(len(pos)):
        frames.append(
            Frame(
                t=ts[i],
                pos=pos[i],
                quat=raw_quat[i] if i < len(raw_quat) else [0.0, 0.0, 0.0, 1.0],
                gripper_mm=(grip[i] if i < len(grip) else 40.0) if has_gripper else 0.0,
                ref_pos=ref_norm[i] if ref_norm is not None else None,
            )
        )

    fps_pose = _estimate_fps(ts, fallback=profile.fps_fallback)
    duration_s = max(0.0, ts[-1] - ts[0]) if len(ts) >= 2 else 0.0

    # Auto-detect coordinate frame and device morphology (fixed robot arm vs handheld UMI vs gripperless Ego camera)
    ws = WorkspaceSpec()
    p0 = pos[0]
    starts_near_origin = math.sqrt(p0[0] ** 2 + p0[1] ** 2 + p0[2] ** 2) < 0.05
    is_relative = (
        profile.coord_mode == "relative_origin"
        or (profile.coord_mode == "auto" and starts_near_origin)
    )
    free_space = (
        profile.coord_mode != "robot_base"
        and (is_relative or force_free_space or not has_gripper)
    )

    if device_mode:
        eff_mode = device_mode
    elif not has_gripper:
        eff_mode = "ego_camera"
    elif free_space:
        eff_mode = "handheld_umi"
    else:
        eff_mode = "robot_arm"

    if eff_mode == "ego_camera":
        ws.name = "Ego / 自由空间无夹爪相机 (6DoF)"
        ws.workspace_check_enabled = False
        ws.max_angular_speed_rps = 6.5
    elif free_space:
        ws.name = "Handheld Relative Frame (原点归零)" if is_relative else "Handheld Free-Space UMI (无固定底座)"
        ws.workspace_check_enabled = False
        ws.gripper_max_mm = 115.0

    if eff_mode == "ego_camera":
        mode_note = "无夹爪自由空间 6DoF 相机"
    elif is_relative:
        mode_note = "相对归零坐标"
    elif free_space:
        mode_note = "自由空间绝对坐标"
    else:
        mode_note = "绝对底座坐标"

    extra_tags: List[str] = []
    if is_relative:
        extra_tags.append("relative-origin")
    if eff_mode == "ego_camera":
        extra_tags.append("ego-camera")
    elif eff_mode == "handheld_umi":
        extra_tags.append("handheld-umi")

    return Episode(
        episode_id=episode_id,
        title=title,
        description=f"只读加载自 {source_format}（{len(frames)} 帧 @ {fps_pose:.1f} Hz · {mode_note}）",
        fps_pose=fps_pose,
        fps_video=30.0,
        duration_s=duration_s,
        video_file=str(video_path) if video_path else None,
        source_format=source_format,
        has_reference_track=has_ref,
        tags=[source_format] + extra_tags,
        workspace=ws,
        frames=frames,
        device_mode=eff_mode,
        has_gripper=has_gripper,
        epoch_t0_s=epoch_t0_s,
    )


def load_csv_episode(
    path: Path,
    video_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
) -> Episode:
    """Load any trajectory CSV with automatic header sniffing."""
    path = Path(path)
    prof = profile or MappingProfile()
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError(f"CSV 文件行数不足: {path.name}")

    # Detect delimiter cleanly
    sample = "\n".join(lines[:5])
    delimiter = ","
    for cand in (",", "\t", ";"):
        if sample.count(cand) >= 3:
            delimiter = cand
            break

    reader = csv.DictReader(lines, delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"CSV 缺少表头: {path.name}")

    header_map = {h.strip().lower(): h for h in reader.fieldnames if h}
    cols = prof.columns

    c_t = _resolve_col(header_map, cols.get("t"), _TIME_ALIASES)
    c_x = _resolve_col(header_map, cols.get("x"), _X_ALIASES)
    c_y = _resolve_col(header_map, cols.get("y"), _Y_ALIASES)
    c_z = _resolve_col(header_map, cols.get("z"), _Z_ALIASES)
    if not (c_x and c_y and c_z):
        raise ValueError(f"CSV {path.name} 未识别到 x/y/z 坐标列（表头: {list(header_map.keys())[:10]}）")

    c_qx = _resolve_col(header_map, cols.get("qx"), _QX_ALIASES)
    c_qy = _resolve_col(header_map, cols.get("qy"), _QY_ALIASES)
    c_qz = _resolve_col(header_map, cols.get("qz"), _QZ_ALIASES)
    c_qw = _resolve_col(header_map, cols.get("qw"), _QW_ALIASES)
    c_grip = _resolve_col(header_map, cols.get("gripper"), _GRIP_ALIASES)
    c_rx = _resolve_col(header_map, cols.get("ref_x"), _REF_X_ALIASES)
    c_ry = _resolve_col(header_map, cols.get("ref_y"), _REF_Y_ALIASES)
    c_rz = _resolve_col(header_map, cols.get("ref_z"), _REF_Z_ALIASES)

    raw_ts: List[float] = []
    raw_pos: List[List[float]] = []
    raw_quat: List[List[float]] = []
    raw_grip: List[float] = []
    raw_ref: List[Optional[List[float]]] = []

    for idx, row in enumerate(reader):
        x = _to_float(row.get(c_x))
        y = _to_float(row.get(c_y))
        z = _to_float(row.get(c_z))
        if x is None or y is None or z is None:
            continue
        t_val = _to_float(row.get(c_t)) if c_t else None
        raw_ts.append(t_val if t_val is not None else idx / prof.fps_fallback)
        raw_pos.append([x, y, z])

        if c_qx and c_qy and c_qz and c_qw:
            qx = _to_float(row.get(c_qx))
            qy = _to_float(row.get(c_qy))
            qz = _to_float(row.get(c_qz))
            qw = _to_float(row.get(c_qw))
            if None not in (qx, qy, qz, qw):
                raw_quat.append([qx, qy, qz, qw])  # type: ignore[list-item]
            else:
                raw_quat.append([0.0, 0.0, 0.0, 1.0])
        else:
            raw_quat.append([0.0, 0.0, 0.0, 1.0])

        g_val = _to_float(row.get(c_grip)) if c_grip else None
        raw_grip.append(g_val if g_val is not None else 40.0)

        if c_rx and c_ry and c_rz:
            rx, ry, rz = _to_float(row.get(c_rx)), _to_float(row.get(c_ry)), _to_float(row.get(c_rz))
            raw_ref.append([rx, ry, rz] if None not in (rx, ry, rz) else None)  # type: ignore[list-item]
        else:
            raw_ref.append(None)

    ep_id = episode_id or path.stem
    return _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · CSV",
        source_format="csv",
        raw_ts=raw_ts,
        raw_pos=raw_pos,
        raw_quat=raw_quat,
        raw_grip=raw_grip,
        raw_ref=raw_ref if any(r is not None for r in raw_ref) else None,
        profile=prof,
        video_path=video_path,
    )


def _extract_vec3(item: Dict[str, Any], key_list: Sequence[str], flat_keys: Tuple[Sequence[str], Sequence[str], Sequence[str]]) -> Optional[List[float]]:
    for k in key_list:
        val = item.get(k)
        if isinstance(val, (list, tuple)) and len(val) >= 3:
            nums = [_to_float(val[0]), _to_float(val[1]), _to_float(val[2])]
            if None not in nums:
                return nums  # type: ignore[return-value]
        elif isinstance(val, dict):
            x = _to_float(val.get("x"))
            y = _to_float(val.get("y"))
            z = _to_float(val.get("z"))
            if None not in (x, y, z):
                return [x, y, z]  # type: ignore[list-item]
    lower_map = {str(k).lower(): v for k, v in item.items()}
    vals = []
    for aliases in flat_keys:
        found = None
        for a in aliases:
            if a in lower_map:
                found = _to_float(lower_map[a])
                if found is not None:
                    break
        vals.append(found)
    if None not in vals:
        return vals  # type: ignore[return-value]
    return None


def _extract_quat(item: Dict[str, Any]) -> List[float]:
    for k in ("quat", "quaternion", "orientation", "rot", "quat_xyzw"):
        val = item.get(k)
        if isinstance(val, (list, tuple)) and len(val) >= 4:
            nums = [_to_float(val[0]), _to_float(val[1]), _to_float(val[2]), _to_float(val[3])]
            if None not in nums:
                return nums  # type: ignore[return-value]
        elif isinstance(val, dict):
            nums = [_to_float(val.get("x")), _to_float(val.get("y")), _to_float(val.get("z")), _to_float(val.get("w"))]
            if None not in nums:
                return nums  # type: ignore[return-value]
    lower_map = {str(k).lower(): v for k, v in item.items()}
    q = []
    for aliases in (_QX_ALIASES, _QY_ALIASES, _QZ_ALIASES, _QW_ALIASES):
        found = None
        for a in aliases:
            if a in lower_map:
                found = _to_float(lower_map[a])
                if found is not None:
                    break
        q.append(found)
    if None not in q:
        return q  # type: ignore[return-value]
    return [0.0, 0.0, 0.0, 1.0]


def load_json_episode(
    path: Path,
    video_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
) -> Episode:
    """Load RoboCheck native JSON, generic pose JSON, or JSONL stream."""
    path = Path(path)
    prof = profile or MappingProfile()
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not text:
        raise ValueError(f"JSON 文件为空: {path.name}")

    records: Optional[List[Dict[str, Any]]] = None
    if path.suffix.lower() in (".jsonl", ".ndjson"):
        records = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    else:
        data = json.loads(text)
        # Native RoboCheck Episode JSON
        if isinstance(data, dict) and "frames" in data and isinstance(data["frames"], list):
            if data["frames"] and isinstance(data["frames"][0], dict) and "pos" in data["frames"][0] and "t" in data["frames"][0]:
                ep = Episode.from_dict(data)
                if episode_id:
                    ep.episode_id = episode_id
                if video_path:
                    ep.video_file = str(video_path)
                elif ep.video_file and not Path(ep.video_file).is_absolute():
                    cand = path.parent / ep.video_file
                    if cand.exists():
                        ep.video_file = str(cand)
                return ep
            records = data["frames"]
        elif isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            for key in ("poses", "trajectory", "samples", "data", "records", "track"):
                if isinstance(data.get(key), list):
                    records = data[key]
                    break

    if not records or not isinstance(records, list):
        raise ValueError(f"JSON {path.name} 不包含可解析的轨迹数组")

    raw_ts: List[float] = []
    raw_pos: List[List[float]] = []
    raw_quat: List[List[float]] = []
    raw_grip: List[float] = []
    raw_ref: List[Optional[List[float]]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        # Flatten optional nested `pose` sub-dict
        src = {**rec, **(rec["pose"] if isinstance(rec.get("pose"), dict) else {})}
        pos = _extract_vec3(src, ("pos", "position", "xyz", "translation", "tcp"), (_X_ALIASES, _Y_ALIASES, _Z_ALIASES))
        if pos is None:
            continue

        lower_map = {str(k).lower(): v for k, v in src.items()}
        t_val = None
        for a in _TIME_ALIASES:
            if a in lower_map:
                t_val = _to_float(lower_map[a])
                if t_val is not None:
                    break
        raw_ts.append(t_val if t_val is not None else idx / prof.fps_fallback)
        raw_pos.append(pos)
        raw_quat.append(_extract_quat(src))

        g_val = None
        for a in _GRIP_ALIASES:
            if a in lower_map:
                g_val = _to_float(lower_map[a])
                if g_val is not None:
                    break
        raw_grip.append(g_val if g_val is not None else 40.0)

        ref = _extract_vec3(src, ("ref_pos", "gt_pos", "mocap_pos"), (_REF_X_ALIASES, _REF_Y_ALIASES, _REF_Z_ALIASES))
        raw_ref.append(ref)

    ep_id = episode_id or path.stem
    fmt = "jsonl" if path.suffix.lower() in (".jsonl", ".ndjson") else "json"
    return _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · {fmt.upper()}",
        source_format=fmt,
        raw_ts=raw_ts,
        raw_pos=raw_pos,
        raw_quat=raw_quat,
        raw_grip=raw_grip,
        raw_ref=raw_ref if any(r is not None for r in raw_ref) else None,
        profile=prof,
        video_path=video_path,
    )


def load_hdf5_episode(
    path: Path,
    video_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
) -> Episode:
    """Load standard robotics HDF5 episode (requires optional h5py)."""
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise RuntimeError("读取 HDF5 需要安装可选依赖：pip install h5py") from exc

    path = Path(path)
    prof = profile or MappingProfile()
    datasets: Dict[str, Any] = {}

    with h5py.File(path, "r") as f:
        def _visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                datasets[name.lower()] = obj[()]
        f.visititems(_visit)

    pos_arr = None
    for cand in ("pose", "eef_pose", "observations/eef_pose", "observations/pos", "action", "observations/qpos"):
        for k, arr in datasets.items():
            if k.endswith(cand) and getattr(arr, "ndim", 0) == 2 and arr.shape[1] >= 3:
                pos_arr = arr
                break
        if pos_arr is not None:
            break

    if pos_arr is None:
        raise ValueError(f"HDF5 {path.name} 中未找到 2D 位姿/动作数据集")

    n = int(pos_arr.shape[0])
    raw_pos = [[float(pos_arr[i, 0]), float(pos_arr[i, 1]), float(pos_arr[i, 2])] for i in range(n)]
    if pos_arr.shape[1] >= 7:
        raw_quat = [[float(pos_arr[i, 3]), float(pos_arr[i, 4]), float(pos_arr[i, 5]), float(pos_arr[i, 6])] for i in range(n)]
    else:
        raw_quat = [[0.0, 0.0, 0.0, 1.0] for _ in range(n)]

    raw_grip = [float(pos_arr[i, 7]) for i in range(n)] if pos_arr.shape[1] >= 8 else [40.0 for _ in range(n)]

    raw_ts = [i / prof.fps_fallback for i in range(n)]
    for k, arr in datasets.items():
        if any(tok in k for tok in ("timestamp", "time")) and getattr(arr, "ndim", 0) == 1 and len(arr) == n:
            raw_ts = [float(v) for v in arr]
            break

    ep_id = episode_id or path.stem
    return _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · HDF5",
        source_format="hdf5",
        raw_ts=raw_ts,
        raw_pos=raw_pos,
        raw_quat=raw_quat,
        raw_grip=raw_grip,
        raw_ref=None,
        profile=prof,
        video_path=video_path,
    )


def load_lerobot_episode(
    path: Path,
    video_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
) -> Episode:
    """Load LeRobot Parquet episode (requires optional pyarrow)."""
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise RuntimeError("读取 LeRobot Parquet 需要安装可选依赖：pip install pyarrow") from exc

    path = Path(path)
    prof = profile or MappingProfile()
    table = pq.read_table(path)
    cols = set(table.column_names)

    vec_col = None
    for cand in ("observation.state", "action", "observation.eef_pose"):
        if cand in cols:
            vec_col = cand
            break
    if vec_col is None:
        raise ValueError(f"LeRobot Parquet {path.name} 缺少 observation.state 或 action 列")

    rows = table[vec_col].to_pylist()
    ts_col = table["timestamp"].to_pylist() if "timestamp" in cols else [i / prof.fps_fallback for i in range(len(rows))]

    raw_ts: List[float] = []
    raw_pos: List[List[float]] = []
    raw_quat: List[List[float]] = []
    raw_grip: List[float] = []

    for i, vec in enumerate(rows):
        if not isinstance(vec, (list, tuple)) or len(vec) < 3:
            continue
        raw_ts.append(float(ts_col[i]))
        raw_pos.append([float(vec[0]), float(vec[1]), float(vec[2])])
        if len(vec) >= 7:
            raw_quat.append([float(vec[3]), float(vec[4]), float(vec[5]), float(vec[6])])
        else:
            raw_quat.append([0.0, 0.0, 0.0, 1.0])
        raw_grip.append(float(vec[7]) if len(vec) >= 8 else 40.0)

    ep_id = episode_id or path.stem
    return _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · LeRobot",
        source_format="lerobot",
        raw_ts=raw_ts,
        raw_pos=raw_pos,
        raw_quat=raw_quat,
        raw_grip=raw_grip,
        raw_ref=None,
        profile=prof,
        video_path=video_path,
    )


def _scale_raw_timestamps_no_shift(raw_ts: List[float], unit: str = "auto") -> List[float]:
    """Scale raw timestamps to seconds while preserving absolute epoch alignment."""
    if not raw_ts:
        return []
    finite = [t for t in raw_ts if math.isfinite(t)]
    if not finite:
        return raw_ts
    scale = 1.0
    if unit == "ms":
        scale = 1e-3
    elif unit == "us":
        scale = 1e-6
    elif unit == "ns":
        scale = 1e-9
    elif unit == "auto":
        diffs = sorted(abs(finite[i] - finite[i - 1]) for i in range(1, len(finite)) if finite[i] != finite[i - 1])
        med_dt = diffs[len(diffs) // 2] if diffs else 0.0
        mag = abs(finite[0])
        if mag > 1e16 or med_dt > 1e5:
            scale = 1e-9
        elif mag > 1e13 or med_dt > 1e2:
            scale = 1e-6
        elif mag > 1e11 or med_dt > 5.0:
            scale = 1e-3
    return [t * scale for t in raw_ts]


def load_gripper_series(path: Path, time_unit: str = "auto") -> List[Tuple[float, float]]:
    """Load auxiliary 2-column TUM `.txt` (`t value`) or CSV (`timestamp, value`) gripper stream."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return []

    raw_ts: List[float] = []
    vals: List[float] = []

    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(lines)
        if not reader.fieldnames:
            return []
        hmap = {h.strip().lower(): h for h in reader.fieldnames if h}
        c_t = _resolve_col(hmap, None, _TIME_ALIASES)
        c_v = _resolve_col(hmap, None, ("value",) + _GRIP_ALIASES)
        if not (c_t and c_v):
            return []
        for row in reader:
            tv = _to_float(row.get(c_t))
            vv = _to_float(row.get(c_v))
            if tv is not None and vv is not None:
                raw_ts.append(tv)
                vals.append(vv)
    else:
        for ln in lines:
            parts = ln.replace(",", " ").split()
            if len(parts) < 2:
                continue
            tv = _to_float(parts[0])
            vv = _to_float(parts[1])
            if tv is not None and vv is not None:
                raw_ts.append(tv)
                vals.append(vv)

    if not raw_ts:
        return []
    scaled_ts = _scale_raw_timestamps_no_shift(raw_ts, unit=time_unit)
    pairs = sorted(zip(scaled_ts, vals), key=lambda x: x[0])
    return pairs


def _interpolate_gripper_onto_poses(pose_ts_sec: Sequence[float], grip_pairs: Sequence[Tuple[float, float]]) -> List[float]:
    """Linearly interpolate auxiliary gripper readings onto pose timestamps in O(N + M)."""
    if not grip_pairs:
        return [40.0 for _ in pose_ts_sec]
    m = len(grip_pairs)
    out: List[float] = []
    j = 0
    for t in pose_ts_sec:
        while j + 1 < m and grip_pairs[j + 1][0] < t:
            j += 1
        if t <= grip_pairs[0][0]:
            out.append(grip_pairs[0][1])
        elif j + 1 >= m:
            out.append(grip_pairs[-1][1])
        else:
            t0, v0 = grip_pairs[j]
            t1, v1 = grip_pairs[j + 1]
            span = t1 - t0
            if span <= 1e-9:
                out.append(v0)
            else:
                frac = max(0.0, min(1.0, (t - t0) / span))
                out.append(v0 + frac * (v1 - v0))
    return out


def peek_tum_first_timestamp(path: Path, time_unit: str = "auto") -> Optional[float]:
    """Quickly read the first absolute timestamp (in seconds) of a TUM pose file."""
    try:
        with Path(path).open("r", encoding="utf-8-sig", errors="replace") as f:
            vals: List[float] = []
            for _ in range(10):
                ln = f.readline()
                if not ln:
                    break
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.replace(",", " ").split()
                if len(parts) >= 8:
                    tv = _to_float(parts[0])
                    if tv is not None:
                        vals.append(tv)
            if vals:
                return _scale_raw_timestamps_no_shift(vals, unit=time_unit)[0]
    except OSError:
        pass
    return None


def load_tum_episode(
    path: Path,
    video_path: Optional[Path] = None,
    gripper_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
    shared_t0: Optional[float] = None,
) -> Episode:
    """Load standard TUM whitespace-separated 8-col pose file (`t x y z qx qy qz qw`).

    Optionally fuses an auxiliary gripper stream (e.g. 2-col `clamp_data_tum.txt`)
    using shared absolute timestamps before shifting to relative playback seconds.
    """
    path = Path(path)
    prof = profile or MappingProfile()
    text = path.read_text(encoding="utf-8-sig", errors="replace")

    raw_ts: List[float] = []
    raw_pos: List[List[float]] = []
    raw_quat: List[List[float]] = []
    inline_grip: List[float] = []
    has_inline_grip = False

    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.replace(",", " ").split()
        if len(parts) < 8:
            continue
        nums = [_to_float(parts[k]) for k in range(8)]
        if any(v is None for v in nums):
            continue
        raw_ts.append(nums[0])  # type: ignore[arg-type]
        raw_pos.append([nums[1], nums[2], nums[3]])  # type: ignore[list-item]
        raw_quat.append([nums[4], nums[5], nums[6], nums[7]])  # type: ignore[list-item]
        if len(parts) >= 9:
            gv = _to_float(parts[8])
            if gv is not None:
                has_inline_grip = True
                inline_grip.append(gv)
            else:
                inline_grip.append(40.0)
        else:
            inline_grip.append(40.0)

    if not raw_pos:
        raise ValueError(f"TUM 文件 {path.name} 未解析到有效 8 列位姿数据 (t x y z qx qy qz qw)")

    # Fuse auxiliary gripper stream on absolute seconds BEFORE relative shift
    has_real_gripper = False
    if gripper_path is not None and Path(gripper_path).exists():
        grip_pairs = load_gripper_series(Path(gripper_path), time_unit=prof.time_unit)
        if grip_pairs:
            abs_ts = _scale_raw_timestamps_no_shift(raw_ts, unit=prof.time_unit)
            raw_grip = _interpolate_gripper_onto_poses(abs_ts, grip_pairs)
            has_real_gripper = True
        else:
            raw_grip = inline_grip
            has_real_gripper = has_inline_grip
    elif has_inline_grip:
        raw_grip = inline_grip
        has_real_gripper = True
    else:
        raw_grip = [0.0 for _ in raw_pos]

    path_low = path.as_posix().lower()
    ego_hint = any(tok in path_low for tok in ("ego", "head", "fisheye", "cam_pose", "camera_pose"))
    inferred_mode = "ego_camera" if (ego_hint or not has_real_gripper) else "handheld_umi"

    ep_id = episode_id or path.stem
    return _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · TUM",
        source_format="tum",
        raw_ts=raw_ts,
        raw_pos=raw_pos,
        raw_quat=raw_quat,
        raw_grip=raw_grip,
        raw_ref=None,
        profile=prof,
        video_path=video_path,
        shared_t0=shared_t0,
        has_gripper=has_real_gripper,
        device_mode=inferred_mode,
        force_free_space=True,
    )
