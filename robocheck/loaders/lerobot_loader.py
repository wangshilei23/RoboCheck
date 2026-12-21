"""Complete LeRobot v2 & v3 dataset discovery and episode loader.

Understands official HuggingFace LeRobot directory layouts:
  - `meta/info.json` (codebase_version `v2.0` / `v2.1` / `v3.0`, `fps`, `features`,
    `robot_type`, `chunks_size`, `data_path`, `video_path`)
  - `meta/episodes.jsonl` (v2) and `meta/episodes/**/*.parquet` or `.jsonl` (v3)
  - v2 per-episode data files: `data/chunk-000/episode_000000.parquet`
  - v3 sharded multi-episode data files: `data/chunk-000/file-000.parquet`
    (automatically sliced by `episode_index`)
  - Automatic multi-camera video pairing under `videos/` (primary + secondary L/R)

Uses optional `pyarrow` for `.parquet` files (with clear install hint if missing)
and pure stdlib JSON/JSONL fallback for lightweight zero-dep datasets & tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from robocheck.loaders.parsers import MappingProfile, _build_episode_from_arrays
from robocheck.schema import Episode


def is_lerobot_dataset_root(directory: Path) -> bool:
    """Return True if `directory` is a LeRobot v2/v3 dataset root containing `meta/info.json`."""
    info_path = Path(directory) / "meta" / "info.json"
    if not info_path.is_file():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return False
    if not isinstance(info, dict):
        return False
    return bool(
        info.get("codebase_version")
        or ("features" in info and ("data_path" in info or "fps" in info or "total_episodes" in info))
    )


def _read_info_json(dataset_root: Path) -> Dict[str, Any]:
    info_path = Path(dataset_root) / "meta" / "info.json"
    return json.loads(info_path.read_text(encoding="utf-8-sig"))


def _lerobot_version_major(info: Dict[str, Any]) -> int:
    ver = str(info.get("codebase_version") or "v2.0").strip().lower().lstrip("v")
    try:
        return int(ver.split(".")[0])
    except (ValueError, IndexError):
        return 2


def _read_table_rows(path: Path) -> List[Dict[str, Any]]:
    """Read a Parquet (via optional pyarrow) or JSONL table into a list of row dicts."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".jsonl", ".ndjson"):
        rows: List[Dict[str, Any]] = []
        for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        return rows
    if ext == ".json":
        obj = json.loads(p.read_text(encoding="utf-8-sig", errors="replace"))
        if isinstance(obj, list):
            return [r for r in obj if isinstance(r, dict)]
        return []
    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"读取 LeRobot Parquet 文件 {p.name} 需要可选依赖：pip install pyarrow"
            ) from exc
        table = pq.read_table(str(p))
        return table.to_pylist()
    raise ValueError(f"不支持的 LeRobot 数据文件扩展名: {p.suffix}")


def _read_episodes_meta(dataset_root: Path) -> List[Dict[str, Any]]:
    """Load per-episode metadata from v2 `meta/episodes.jsonl` or v3 `meta/episodes/`."""
    meta_dir = Path(dataset_root) / "meta"
    ep_jsonl = meta_dir / "episodes.jsonl"
    if ep_jsonl.is_file():
        try:
            return _read_table_rows(ep_jsonl)
        except Exception:
            pass

    ep_sub = meta_dir / "episodes"
    if ep_sub.is_dir():
        rows: List[Dict[str, Any]] = []
        for f in sorted(ep_sub.rglob("*")):
            if f.is_file() and f.suffix.lower() in (".parquet", ".jsonl", ".json"):
                try:
                    rows.extend(_read_table_rows(f))
                except Exception:
                    continue
        if rows:
            return rows
    return []


def _extract_video_keys(info: Dict[str, Any]) -> List[str]:
    feats = info.get("features") or {}
    vkeys: List[str] = []
    if isinstance(feats, dict):
        for k, spec in feats.items():
            if not isinstance(spec, dict):
                continue
            if spec.get("dtype") == "video" or k.startswith("observation.images."):
                vkeys.append(k)

    def _cam_rank(k: str) -> Tuple[int, str]:
        low = k.lower()
        if any(tok in low for tok in ("left", "cam_l", "wrist_l")):
            return (0, low)
        if any(tok in low for tok in ("right", "cam_r", "wrist_r")):
            return (1, low)
        if any(tok in low for tok in ("top", "front", "head", "main", "high")):
            return (2, low)
        return (3, low)

    vkeys.sort(key=_cam_rank)
    return vkeys


def _resolve_video_for_episode(
    dataset_root: Path,
    info: Dict[str, Any],
    video_key: str,
    ep_idx: int,
    ep_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Locate the MP4 file for a specific (video_key, episode_index) across v2 & v3 templates."""
    chunks_size = max(1, int(info.get("chunks_size") or 1000))
    ep_chunk = ep_idx // chunks_size

    # v3 metadata may carry explicit video chunk_index / file_index
    v_chunk = ep_chunk
    v_file = 0
    if isinstance(ep_meta, dict):
        vc = ep_meta.get(f"videos/{video_key}/chunk_index")
        vf = ep_meta.get(f"videos/{video_key}/file_index")
        if vc is not None:
            v_chunk = int(vc)
        if vf is not None:
            v_file = int(vf)

    tmpl = str(info.get("video_path") or "")
    cands: List[Path] = []
    if tmpl:
        try:
            rel = tmpl.format(
                episode_chunk=ep_chunk,
                chunk_index=v_chunk,
                video_key=video_key,
                episode_index=ep_idx,
                file_index=v_file,
            )
            cands.append(dataset_root / rel)
        except Exception:
            pass

    # Standard v2 & v3 fallback paths
    cands.extend([
        dataset_root / "videos" / f"chunk-{ep_chunk:03d}" / video_key / f"episode_{ep_idx:06d}.mp4",
        dataset_root / "videos" / video_key / f"chunk-{v_chunk:03d}" / f"file-{v_file:03d}.mp4",
        dataset_root / "videos" / video_key / f"episode_{ep_idx:06d}.mp4",
    ])

    for c in cands:
        if c.is_file() and c.stat().st_size > 0:
            return c
    return None


def _resolve_data_file_for_episode(
    dataset_root: Path,
    info: Dict[str, Any],
    ep_idx: int,
    ep_meta: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    chunks_size = max(1, int(info.get("chunks_size") or 1000))
    ep_chunk = ep_idx // chunks_size
    d_chunk = int(ep_meta["data/chunk_index"]) if (ep_meta and ep_meta.get("data/chunk_index") is not None) else ep_chunk
    d_file = int(ep_meta["data/file_index"]) if (ep_meta and ep_meta.get("data/file_index") is not None) else 0

    tmpl = str(info.get("data_path") or "")
    cands: List[Path] = []
    if tmpl:
        try:
            rel = tmpl.format(
                episode_chunk=ep_chunk,
                chunk_index=d_chunk,
                episode_index=ep_idx,
                file_index=d_file,
            )
            cands.append(dataset_root / rel)
        except Exception:
            pass

    cands.extend([
        dataset_root / "data" / f"chunk-{ep_chunk:03d}" / f"episode_{ep_idx:06d}.parquet",
        dataset_root / "data" / f"chunk-{ep_chunk:03d}" / f"episode_{ep_idx:06d}.jsonl",
        dataset_root / "data" / f"chunk-{d_chunk:03d}" / f"file-{d_file:03d}.parquet",
        dataset_root / "data" / f"chunk-{d_chunk:03d}" / f"file-{d_file:03d}.jsonl",
    ])
    for c in cands:
        if c.is_file():
            return c
    return None


def discover_lerobot_dataset(
    dataset_root: Path,
    scan_root: Path,
    max_episodes: int = 100,
) -> List[Dict[str, Any]]:
    """Discover all episodes in a LeRobot v2 or v3 dataset root with matched camera videos."""
    root = Path(dataset_root).resolve()
    info = _read_info_json(root)
    ver_major = _lerobot_version_major(info)
    vkeys = _extract_video_keys(info)
    ep_metas = _read_episodes_meta(root)

    try:
        rel_ds = root.relative_to(Path(scan_root).resolve()).as_posix()
    except ValueError:
        rel_ds = root.name
    ds_prefix = "" if rel_ds in (".", "") else f"{rel_ds}/"

    entries: List[Dict[str, Any]] = []

    if ep_metas:
        for meta in ep_metas[:max_episodes]:
            ep_idx = int(meta.get("episode_index", len(entries)))
            data_file = _resolve_data_file_for_episode(root, info, ep_idx, meta)
            if data_file is None:
                continue
            vid1 = _resolve_video_for_episode(root, info, vkeys[0], ep_idx, meta) if len(vkeys) >= 1 else None
            vid2 = _resolve_video_for_episode(root, info, vkeys[1], ep_idx, meta) if len(vkeys) >= 2 else None
            tasks = meta.get("tasks")
            task_note = tasks[0] if isinstance(tasks, list) and tasks else (str(tasks) if tasks else "")
            entries.append({
                "episode_index": ep_idx,
                "data_path": str(data_file),
                "dataset_root": str(root),
                "video_path": str(vid1) if vid1 else None,
                "secondary_video_path": str(vid2) if vid2 else None,
                "rel_path": f"{ds_prefix}episode_{ep_idx:06d} (LeRobot v{ver_major})",
                "raw_id": f"{ds_prefix}ep_{ep_idx:06d}",
                "title": f"{root.name} / ep_{ep_idx:06d}" + (f" · {task_note[:28]}" if task_note else f" · LeRobot v{ver_major}"),
                "size_bytes": data_file.stat().st_size,
                "lerobot_version": ver_major,
            })
        return entries

    # Fallback when meta/episodes.jsonl is absent: scan data/chunk-*/episode_*.parquet or *.jsonl
    data_dir = root / "data"
    if not data_dir.is_dir():
        return []
    data_files = sorted(
        f for f in data_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in (".parquet", ".jsonl")
    )
    for df in data_files:
        if len(entries) >= max_episodes:
            break
        stem = df.stem.lower()
        if stem.startswith("episode_"):
            try:
                ep_idx = int(stem.split("_")[-1])
            except ValueError:
                ep_idx = len(entries)
            vid1 = _resolve_video_for_episode(root, info, vkeys[0], ep_idx) if len(vkeys) >= 1 else None
            vid2 = _resolve_video_for_episode(root, info, vkeys[1], ep_idx) if len(vkeys) >= 2 else None
            entries.append({
                "episode_index": ep_idx,
                "data_path": str(df),
                "dataset_root": str(root),
                "video_path": str(vid1) if vid1 else None,
                "secondary_video_path": str(vid2) if vid2 else None,
                "rel_path": df.relative_to(Path(scan_root).resolve()).as_posix(),
                "raw_id": f"{ds_prefix}ep_{ep_idx:06d}",
                "title": f"{root.name} / ep_{ep_idx:06d} · LeRobot v{ver_major}",
                "size_bytes": df.stat().st_size,
                "lerobot_version": ver_major,
            })
        else:
            # v3 sharded file without episodes metadata: peek distinct episode_index values
            try:
                rows = _read_table_rows(df)
            except Exception:
                continue
            seen_eps: List[int] = []
            seen_set = set()
            for r in rows:
                ei = int(r.get("episode_index", 0))
                if ei not in seen_set:
                    seen_set.add(ei)
                    seen_eps.append(ei)
            for ep_idx in seen_eps:
                if len(entries) >= max_episodes:
                    break
                vid1 = _resolve_video_for_episode(root, info, vkeys[0], ep_idx) if len(vkeys) >= 1 else None
                vid2 = _resolve_video_for_episode(root, info, vkeys[1], ep_idx) if len(vkeys) >= 2 else None
                entries.append({
                    "episode_index": ep_idx,
                    "data_path": str(df),
                    "dataset_root": str(root),
                    "video_path": str(vid1) if vid1 else None,
                    "secondary_video_path": str(vid2) if vid2 else None,
                    "rel_path": f"{ds_prefix}episode_{ep_idx:06d} (LeRobot v{ver_major})",
                    "raw_id": f"{ds_prefix}ep_{ep_idx:06d}",
                    "title": f"{root.name} / ep_{ep_idx:06d} · LeRobot v{ver_major}",
                    "size_bytes": df.stat().st_size,
                    "lerobot_version": ver_major,
                })
    return entries


def _extract_state_vec(row: Dict[str, Any]) -> Optional[List[float]]:
    for k in ("observation.state", "observation_state", "state", "action", "actions"):
        v = row.get(k)
        if isinstance(v, (list, tuple)) and len(v) >= 3:
            try:
                nums = [float(x) for x in v]
                if all(math.isfinite(x) for x in nums[:3]):
                    return nums
            except (TypeError, ValueError):
                continue
    return None


def _euler_to_quat_xyzw(rx: float, ry: float, rz: float) -> List[float]:
    cr, sr = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cp, sp = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cy, sy = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sy * cp,
        cr * cp * cy + sr * sp * sy,
    ]


def _slice_arm_from_state(
    vec: Sequence[float],
    offset: int,
    dim: int,
) -> Tuple[List[float], List[float], float, bool]:
    """Decode one arm's (pos3, quat4, gripper, has_gripper) from a LeRobot state vector slice."""
    seg = list(vec[offset : offset + dim])
    pos = [seg[0], seg[1], seg[2]] if len(seg) >= 3 else [0.0, 0.0, 0.0]
    quat = [0.0, 0.0, 0.0, 1.0]
    grip = 40.0
    has_grip = False

    if len(seg) >= 8:
        # [x, y, z, qx, qy, qz, qw, gripper]
        q_cand = seg[3:7]
        qn = math.sqrt(sum(v * v for v in q_cand))
        if 0.5 <= qn <= 1.5:
            quat = [v / qn for v in q_cand]
        grip = seg[7]
        has_grip = True
    elif len(seg) == 7:
        # Either [x, y, z, rx, ry, rz, gripper] OR [x, y, z, qx, qy, qz, qw]
        q_cand = seg[3:7]
        qn = math.sqrt(sum(v * v for v in q_cand))
        if 0.85 <= qn <= 1.15:
            quat = [v / qn for v in q_cand]
        else:
            quat = _euler_to_quat_xyzw(seg[3], seg[4], seg[5])
            grip = seg[6]
            has_grip = True
    elif len(seg) >= 6:
        quat = _euler_to_quat_xyzw(seg[3], seg[4], seg[5])
    return pos, quat, grip, has_grip


def load_lerobot_dataset_episode(
    data_path: Path,
    dataset_root: Optional[Path] = None,
    episode_index: Optional[int] = None,
    video_path: Optional[Path] = None,
    secondary_video_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
) -> Episode:
    """Load one episode from a LeRobot v2 or v3 dataset (supports single-arm and dual-arm 14/16-DoF)."""
    prof = profile or MappingProfile()
    info: Dict[str, Any] = {}
    ver_major = 2
    fps = prof.fps_fallback
    robot_type = ""

    if dataset_root is not None and is_lerobot_dataset_root(Path(dataset_root)):
        info = _read_info_json(Path(dataset_root))
        ver_major = _lerobot_version_major(info)
        if info.get("fps"):
            fps = float(info["fps"])
        robot_type = str(info.get("robot_type") or "")

    rows = _read_table_rows(Path(data_path))
    if episode_index is not None:
        filtered = [r for r in rows if int(r.get("episode_index", episode_index)) == int(episode_index)]
        if filtered:
            rows = filtered

    if not rows:
        raise ValueError(f"LeRobot 数据文件 {Path(data_path).name} 中未找到 episode_index={episode_index} 的帧数据")

    # Detect dual-arm state vectors (e.g. 14-DoF or 16-DoF with left + right arms)
    first_vec = None
    for r in rows:
        first_vec = _extract_state_vec(r)
        if first_vec is not None:
            break
    if first_vec is None:
        raise ValueError(f"LeRobot 数据文件 {Path(data_path).name} 缺少有效的 observation.state / action 数值向量")

    dim = len(first_vec)
    is_dual = dim >= 14 and dim % 2 == 0
    arm_dim = dim // 2 if is_dual else dim

    raw_ts: List[float] = []
    pos_l: List[List[float]] = []
    quat_l: List[List[float]] = []
    grip_l: List[float] = []
    pos_r: List[List[float]] = []
    quat_r: List[List[float]] = []
    grip_r: List[float] = []
    has_grip = False

    for idx, r in enumerate(rows):
        vec = _extract_state_vec(r)
        if vec is None:
            continue
        t_raw = r.get("timestamp")
        if t_raw is None:
            t_raw = r.get("frame_index", idx) / max(fps, 1.0)
        raw_ts.append(float(t_raw))

        pl, ql, gl, hgl = _slice_arm_from_state(vec, 0, arm_dim)
        pos_l.append(pl)
        quat_l.append(ql)
        grip_l.append(gl)
        has_grip = has_grip or hgl

        if is_dual:
            pr, qr, gr, hgr = _slice_arm_from_state(vec, arm_dim, arm_dim)
            pos_r.append(pr)
            quat_r.append(qr)
            grip_r.append(gr)
            has_grip = has_grip or hgr

    ep_id = episode_id or (f"ep_{episode_index:06d}" if episode_index is not None else Path(data_path).stem)
    ep_l = _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · LeRobot v{ver_major}" + (" 双臂 (L+R)" if is_dual else ""),
        source_format=f"lerobot-v{ver_major}",
        raw_ts=raw_ts,
        raw_pos=pos_l,
        raw_quat=quat_l,
        raw_grip=grip_l,
        raw_ref=None,
        profile=prof,
        video_path=video_path,
        has_gripper=has_grip,
        device_mode="handheld_umi" if is_dual else "robot_arm",
    )

    if is_dual and pos_r:
        ep_r = _build_episode_from_arrays(
            episode_id=f"{ep_id}_right",
            title=f"{ep_id}_right",
            source_format=f"lerobot-v{ver_major}",
            raw_ts=raw_ts,
            raw_pos=pos_r,
            raw_quat=quat_r,
            raw_grip=grip_r,
            raw_ref=None,
            profile=prof,
            video_path=secondary_video_path,
            has_gripper=has_grip,
            device_mode="handheld_umi",
        )
        ep_l.is_dual_arm = True
        ep_l.primary_label = "left_arm"
        ep_l.secondary_label = "right_arm"
        ep_l.secondary_video_file = str(secondary_video_path) if secondary_video_path else None
        ep_l.secondary_fps_pose = ep_r.fps_pose
        ep_l.secondary_frames = ep_r.frames
        ep_l.duration_s = max(ep_l.duration_s, ep_r.duration_s)

    rt_str = f" · {robot_type}" if robot_type else ""
    ep_l.description = (
        f"LeRobot v{ver_major} 数据集{rt_str}（{'双臂 ' if is_dual else ''}"
        f"{len(ep_l.frames)} 帧 @ {ep_l.fps_pose:.0f} Hz · {dim}D 状态向量）"
    )
    tag = f"lerobot-v{ver_major}"
    if tag not in ep_l.tags:
        ep_l.tags.append(tag)
    return ep_l
