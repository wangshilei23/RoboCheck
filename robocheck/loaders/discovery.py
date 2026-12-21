"""Extensible read-only directory discovery & multi-modal asset pairing.

Implements a prioritized, non-hardcoded adapter pipeline:
  1. Auxiliary/metadata filtering (Metadata/, timestamps, timebase, clamp, imu)
  2. Layered multi-modal session assembly (trajectory subfolder + sibling video
     subfolder + sibling gripper/clamp stream, deduplicating primary vs raw pose)
  3. Standard LeRobot Parquet, HDF5, and flat CSV/JSON/JSONL/TUM `.txt` fallback
  4. Configurable `MappingProfile` overrides + default 100-episode safety cap
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from robocheck.alignment import quat_mul_xyzw, solve_hand_eye_extrinsic
from robocheck.loaders.lerobot_loader import (
    discover_lerobot_dataset,
    is_lerobot_dataset_root,
    load_lerobot_dataset_episode,
)
from robocheck.loaders.mcap_loader import is_mcap_file, load_mcap_episode
from robocheck.loaders.parsers import (
    MappingProfile,
    load_csv_episode,
    load_hdf5_episode,
    load_json_episode,
    load_lerobot_episode,
    load_tum_episode,
    peek_tum_first_timestamp,
)
from robocheck.schema import Episode


DEFAULT_MAX_EPISODES = 100

_SKIP_DIRS_LOWER: Set[str] = {
    ".git",
    ".robocheck_cache",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    ".pytest_cache",
    "metadata",
    "meta",
    "logs",
    "log",
}

_SKIP_JSON_NAMES: Set[str] = {
    "manifest.json",
    "info.json",
    "meta.json",
    "metadata.json",
    "stats.json",
    "episodes.json",
    "tasks.json",
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "config.json",
    "settings.json",
}

_SKIP_NAME_TOKENS = (
    "metadata",
    "timebase",
    "timestamps",
    "timestamp",
    "clamp",
    "gripper",
    "imu",
    "calib",
    "report",
    "batch_state",
    "batch_manifest",
    "profile",
    "readme",
    "license",
)

_VIDEO_EXTS: Set[str] = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
_POSE_EXTS: Set[str] = {".csv", ".json", ".jsonl", ".ndjson", ".txt", ".h5", ".hdf5", ".parquet", ".mcap"}

_TRAJ_DIR_TOKENS = ("traj", "pose", "vive", "track", "odom", "slam", "kinematics")
_VIDEO_DIR_CANDIDATES = ("rgb_images", "rgb", "video", "videos", "camera", "images")
_GRIPPER_DIR_CANDIDATES = ("clamp_data", "clamp", "gripper", "gripper_data", "jaw", "hand_data")

_PRIMARY_POSE_KEYWORDS = ("merged", "fused", "aligned", "refined", "trajectory", "traj", "pose", "eef", "tcp")


@dataclass
class DiscoveredItem:
    """Lightweight metadata entry for one discovered episode (single or dual-arm)."""

    episode_id: str
    title: str
    rel_path: str
    format: str
    pose_path: str
    video_path: Optional[str]
    size_bytes: int
    gripper_path: Optional[str] = None
    raw_pose_path: Optional[str] = None
    is_dual_arm: bool = False
    secondary_pose_path: Optional[str] = None
    secondary_raw_pose_path: Optional[str] = None
    secondary_video_path: Optional[str] = None
    secondary_gripper_path: Optional[str] = None
    media_type: str = "pose"  # "pose" | "video_only"
    lerobot_root: Optional[str] = None
    lerobot_episode_index: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiscoveryResult:
    """Summary of scanning a root folder with safety cap enforcement."""

    root_dir: str
    total_found: int
    loaded_count: int
    truncated: bool
    max_episodes: int
    items: List[DiscoveredItem]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "total_found": self.total_found,
            "loaded_count": self.loaded_count,
            "truncated": self.truncated,
            "max_episodes": self.max_episodes,
            "items": [it.to_dict() for it in self.items],
        }


def _is_valid_tum_txt(head: str) -> bool:
    """Return True if text starts with >= 2 valid 8-column TUM float rows (`t x y z qx qy qz qw`)."""
    valid_rows = 0
    checked = 0
    for ln in head.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        checked += 1
        parts = s.replace(",", " ").split()
        if len(parts) >= 8:
            try:
                vals = [float(parts[k]) for k in range(8)]
                if all(math.isfinite(v) for v in vals):
                    valid_rows += 1
            except ValueError:
                pass
        if valid_rows >= 2:
            return True
        if checked >= 12:
            break
    return False


def _looks_like_trajectory_file(path: Path) -> bool:
    """Fast header peek (<4KB) to filter out non-trajectory auxiliary files."""
    name_low = path.name.lower()
    ext = path.suffix.lower()

    if name_low in _SKIP_JSON_NAMES or name_low.endswith(".local.json"):
        return False
    if any(tok in name_low for tok in _SKIP_NAME_TOKENS):
        return False

    if ext == ".mcap":
        return is_mcap_file(path)

    if ext in (".h5", ".hdf5", ".parquet"):
        return True

    try:
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            head = f.read(4096)
    except OSError:
        return False

    if not head.strip():
        return False

    if ext == ".txt":
        return _is_valid_tum_txt(head)

    head_low = head.lower()
    if ext == ".csv":
        first_line = head_low.splitlines()[0] if head_low.splitlines() else ""
        has_x = any(tok in first_line for tok in ("x,", "x\t", "x;", "_x", ",x"))
        has_y = any(tok in first_line for tok in ("y,", "y\t", "y;", "_y", ",y"))
        has_z = any(tok in first_line for tok in ("z", "_z"))
        return has_x and has_y and has_z

    if ext in (".json", ".jsonl", ".ndjson"):
        hints = ('"frames"', '"pos"', '"position"', '"poses"', '"trajectory"', '"quat"', '"tx"', '"pos_x"', '"xyz"')
        return any(h in head_low for h in hints)

    return False


def _is_modality_subfolder(dir_path: Path) -> bool:
    name = dir_path.name.lower()
    return any(tok in name for tok in _TRAJ_DIR_TOKENS)


def _pose_priority(path: Path, profile: MappingProfile) -> Tuple[int, int, int, str]:
    """Rank primary trajectories ahead of raw/unfused variants."""
    name = path.name.lower()
    hint_r = 0 if (profile.pose_name_hint and profile.pose_name_hint.lower() in name) else 1
    raw_penalty = 1 if ("raw" in name or "backup" in name) else 0
    kw_r = 0 if any(kw in name for kw in _PRIMARY_POSE_KEYWORDS) else 1
    return (hint_r, raw_penalty, kw_r, name)


def _iter_subdir_by_names(base_dir: Path, names: Tuple[str, ...]) -> List[Path]:
    """Case-insensitively find matching direct child directories."""
    found: List[Path] = []
    try:
        children = sorted(base_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return found
    for child in children:
        if child.is_dir():
            low = child.name.lower()
            if low in names or any(low.startswith(n) for n in names):
                found.append(child)
    return found


def _is_valid_video_file(path: Path) -> bool:
    """Return True if path is a real playable video file (skipping hidden and .tmp. transcode artifacts)."""
    if not path.is_file():
        return False
    nm = path.name.lower()
    if nm.startswith(".") or ".tmp." in nm or nm.endswith(".tmp") or ".part." in nm:
        return False
    return path.suffix.lower() in _VIDEO_EXTS


def _rank_video_candidates(candidates: List[Path], stem: str, profile: MappingProfile) -> Optional[Path]:
    if not candidates:
        return None

    def _vid_rank(p: Path) -> Tuple[int, int, int, str]:
        nm = p.name.lower()
        hint_r = 0 if (profile.video_name_hint and profile.video_name_hint.lower() in nm) else 1
        exact_r = 0 if p.stem.lower() == stem else (1 if p.stem.lower() in ("video", "rgb", "camera") else 2)
        mp4_r = 0 if p.suffix.lower() == ".mp4" else 1
        return (hint_r, exact_r, mp4_r, nm)

    candidates.sort(key=_vid_rank)
    return candidates[0]


def _find_matching_video(pose_path: Path, session_root: Path, root: Path, profile: MappingProfile) -> Optional[Path]:
    """Pair a trajectory file with its best matching video across same or sibling modality dirs."""
    parent = pose_path.parent
    stem = pose_path.stem.lower()
    sess_name = session_root.name.lower()
    candidates: List[Path] = []

    # 1. Same directory as pose file
    try:
        for child in sorted(parent.iterdir()):
            if _is_valid_video_file(child):
                candidates.append(child)
    except OSError:
        pass

    # 2. Sibling / child video modality folders under session_root (e.g. RGB_Images/video.mp4)
    search_bases = [parent]
    if session_root != parent:
        search_bases.append(session_root)
    for base in search_bases:
        for sub in _iter_subdir_by_names(base, _VIDEO_DIR_CANDIDATES):
            try:
                for child in sorted(sub.iterdir()):
                    if _is_valid_video_file(child):
                        candidates.append(child)
            except OSError:
                pass
        if base == session_root:
            try:
                for child in sorted(base.iterdir()):
                    if _is_valid_video_file(child):
                        candidates.append(child)
            except OSError:
                pass

    # 3. Root/parent `videos/` tree (e.g. LeRobot dataset layout)
    if not candidates:
        for anc in (session_root.parent, root):
            vid_root = anc / "videos"
            if vid_root.is_dir() and vid_root != parent:
                for p in vid_root.rglob("*"):
                    if _is_valid_video_file(p):
                        p_low = p.stem.lower()
                        if stem == p_low or stem in p_low or sess_name in p_low:
                            candidates.append(p)
                            break

    return _rank_video_candidates(candidates, stem, profile)


def _pair_sibling_sensor_videos(
    items: List[DiscoveredItem],
    root: Path,
    profile: MappingProfile,
) -> None:
    """Pair pose nodes with videos stored in a sibling camera-only node of the same session.

    Example: `session_demo/tracker_node/Merged_Trajectory/ego_pose.txt` paired with
    `session_demo/camera_node/RGB_Center/video.mp4`. Strictly refuses to cross-pair across
    left/right arms or across separate sessions under a multi-session parent.
    """
    branches_by_parent: Dict[Path, Set[Path]] = {}
    for it in items:
        p = Path(it.pose_path)
        branch = p.parent.parent if _is_modality_subfolder(p.parent) else p.parent
        branches_by_parent.setdefault(branch.parent, set()).add(branch)

    for it in items:
        if it.video_path is not None:
            continue
        p = Path(it.pose_path)
        branch = p.parent.parent if _is_modality_subfolder(p.parent) else p.parent
        if branch == root or _classify_hand_branch(branch.name) is not None:
            continue
        sess_parent = branch.parent
        if sess_parent != root and root not in sess_parent.parents:
            continue
        # Only climb into sibling nodes when this pose branch is the SOLE pose branch in sess_parent
        if len(branches_by_parent.get(sess_parent, set())) != 1:
            continue

        cands: List[Path] = []
        try:
            parent_children = sorted(sess_parent.iterdir(), key=lambda x: x.name.lower())
        except OSError:
            continue

        for child in parent_children:
            if _is_valid_video_file(child):
                cands.append(child)
                continue
            if not child.is_dir() or child == branch:
                continue
            low = child.name.lower()
            if low in _SKIP_DIRS_LOWER or low.startswith(".") or _classify_hand_branch(child.name) is not None:
                continue
            # Direct video files inside sibling sensor folder (e.g. RGB_Center/ or camera_node/)
            try:
                for sub_item in sorted(child.iterdir(), key=lambda x: x.name.lower()):
                    if _is_valid_video_file(sub_item):
                        cands.append(sub_item)
            except OSError:
                pass
            # Video modality subfolders inside sibling sensor folder (e.g. camera_node/RGB_Center/video.mp4)
            for vsub in _iter_subdir_by_names(child, _VIDEO_DIR_CANDIDATES):
                try:
                    for vf in sorted(vsub.iterdir(), key=lambda x: x.name.lower()):
                        if _is_valid_video_file(vf):
                            cands.append(vf)
                except OSError:
                    pass

        best = _rank_video_candidates(cands, p.stem.lower(), profile)
        if best is not None:
            it.video_path = str(best)


def _find_matching_gripper(session_root: Path, profile: MappingProfile) -> Optional[Path]:
    """Find optional sibling gripper/clamp stream (e.g. Clamp_Data/clamp_data_tum.txt)."""
    candidates: List[Path] = []
    for sub in _iter_subdir_by_names(session_root, _GRIPPER_DIR_CANDIDATES):
        try:
            for child in sorted(sub.iterdir()):
                if child.is_file() and child.suffix.lower() in (".txt", ".csv"):
                    candidates.append(child)
        except OSError:
            pass
    if not candidates:
        return None

    def _grip_rank(p: Path) -> Tuple[int, int, int, str]:
        nm = p.name.lower()
        hint_r = 0 if (profile.gripper_name_hint and profile.gripper_name_hint.lower() in nm) else 1
        tum_r = 0 if ("tum" in nm and p.suffix.lower() == ".txt") else (1 if p.suffix.lower() == ".txt" else 2)
        tb_penalty = 1 if "timebase" in nm else 0
        return (hint_r, tum_r, tb_penalty, nm)

    candidates.sort(key=_grip_rank)
    return candidates[0]


def _make_unique_id(raw_id: str, used: Set[str]) -> str:
    clean = raw_id.replace("\\", "/").replace("/", "__").strip("_") or "episode"
    if clean not in used:
        used.add(clean)
        return clean
    suffix = 2
    while f"{clean}_{suffix}" in used:
        suffix += 1
    out = f"{clean}_{suffix}"
    used.add(out)
    return out


def discover_directory(
    root_dir: Path,
    max_episodes: int = DEFAULT_MAX_EPISODES,
    profile: Optional[MappingProfile] = None,
) -> DiscoveryResult:
    """Recursively discover episodes inside root_dir without modifying any files."""
    root = Path(root_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在或不是文件夹: {root}")

    prof = profile
    if prof is None:
        local_prof = root / "profile.local.json"
        prof = MappingProfile.load(local_prof) if local_prof.exists() else MappingProfile()

    cap = max(1, int(max_episodes))
    discovered_all: List[DiscoveredItem] = []
    used_ids: Set[str] = set()
    lerobot_roots: Set[Path] = set()

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d.lower() not in _SKIP_DIRS_LOWER and not d.startswith(".")
        )
        cur_dir = Path(dirpath)

        # Native LeRobot v2 / v3 dataset root detection (meta/info.json + data/ + videos/)
        if is_lerobot_dataset_root(cur_dir):
            lerobot_roots.add(cur_dir.resolve())
            lr_entries = discover_lerobot_dataset(cur_dir, root, max_episodes=cap)
            for entry in lr_entries:
                ep_id = _make_unique_id(entry["raw_id"], used_ids)
                discovered_all.append(
                    DiscoveredItem(
                        episode_id=ep_id,
                        title=entry["title"],
                        rel_path=entry["rel_path"],
                        format="lerobot",
                        pose_path=entry["data_path"],
                        video_path=entry["video_path"],
                        secondary_video_path=entry["secondary_video_path"],
                        size_bytes=int(entry["size_bytes"]),
                        media_type="pose",
                        lerobot_root=entry["dataset_root"],
                        lerobot_episode_index=int(entry["episode_index"]),
                    )
                )
            # Do not descend into data/ or videos/ inside a LeRobot dataset root
            dirnames[:] = []
            continue

        pose_files = [
            cur_dir / fn
            for fn in sorted(filenames)
            if Path(fn).suffix.lower() in _POSE_EXTS and _looks_like_trajectory_file(cur_dir / fn)
        ]
        if not pose_files:
            continue

        if prof.pose_name_hint:
            hinted = [p for p in pose_files if prof.pose_name_hint.lower() in p.name.lower()]
            if hinted:
                pose_files = hinted

        pose_files.sort(key=lambda p: _pose_priority(p, prof))

        # Adapter rule: if cur_dir is a modality trajectory subfolder (e.g. Merged_Trajectory/)
        # containing primary + raw variants (like merged_trajectory.txt + raw_vive_pose.txt),
        # keep primary as `pose_path` AND preserve raw variant as `raw_pose_path` so user can
        # inspect true absolute initial poses without losing relative merged trajectories.
        in_modality_sub = cur_dir != root and _is_modality_subfolder(cur_dir)
        paired_raw_pose: Optional[Path] = None
        if in_modality_sub and len(pose_files) > 1:
            names_low = [p.name.lower() for p in pose_files]
            has_primary_and_raw = any("raw" in n for n in names_low) or any("merged" in n for n in names_low)
            if has_primary_and_raw:
                raw_cands = [p for p in pose_files if "raw" in p.name.lower()]
                if raw_cands and raw_cands[0] != pose_files[0]:
                    paired_raw_pose = raw_cands[0]
                pose_files = [pose_files[0]]

        session_root = cur_dir.parent if in_modality_sub else cur_dir

        for pf in pose_files:
            ext = pf.suffix.lower()
            fmt = (
                "mcap" if ext == ".mcap"
                else "lerobot" if ext == ".parquet"
                else "hdf5" if ext in (".h5", ".hdf5")
                else "tum" if ext == ".txt"
                else "jsonl" if ext in (".jsonl", ".ndjson")
                else ext.lstrip(".")
            )
            rel = pf.relative_to(root).as_posix()

            generic_names = {
                "pose", "poses", "trajectory", "traj", "merged_trajectory",
                "raw_vive_pose", "data", "track", "vive", "eef",
            }
            if in_modality_sub and session_root != root:
                raw_id = session_root.relative_to(root).as_posix()
            elif pf.stem.lower() in generic_names and pf.parent != root:
                raw_id = pf.parent.relative_to(root).as_posix()
            else:
                raw_id = pf.relative_to(root).with_suffix("").as_posix()

            ep_id = _make_unique_id(raw_id, used_ids)
            vid = _find_matching_video(pf, session_root, root, prof)
            grip = _find_matching_gripper(session_root, prof)
            try:
                size_bytes = pf.stat().st_size
            except OSError:
                size_bytes = 0

            discovered_all.append(
                DiscoveredItem(
                    episode_id=ep_id,
                    title=ep_id.replace("__", " / "),
                    rel_path=rel,
                    format=fmt,
                    pose_path=str(pf),
                    video_path=str(vid) if vid else None,
                    size_bytes=size_bytes,
                    gripper_path=str(grip) if grip else None,
                    raw_pose_path=str(paired_raw_pose) if paired_raw_pose else None,
                )
            )

    _pair_sibling_sensor_videos(discovered_all, root, prof)

    # Second pass: discover standalone pure-video files (not already paired to any pose session)
    claimed_videos: Set[Path] = set()
    claimed_video_dirs: Set[Path] = set()
    pose_session_dirs: Set[Path] = set(lerobot_roots)
    for it in discovered_all:
        if it.video_path:
            try:
                vp_res = Path(it.video_path).resolve()
                claimed_videos.add(vp_res)
                claimed_video_dirs.add(vp_res.parent)
            except OSError:
                pass
        try:
            pf = Path(it.pose_path).resolve()
            sroot = pf.parent.parent if _is_modality_subfolder(pf.parent) else pf.parent
            pose_session_dirs.add(sroot)
        except OSError:
            pass

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if d.lower() not in _SKIP_DIRS_LOWER and not d.startswith(".")
        )
        cur_dir = Path(dirpath)
        cur_res = cur_dir.resolve()
        # Skip directories already owned by a pose session or a claimed sibling camera dir
        if cur_res in claimed_video_dirs or any(cur_res == psd or psd in cur_res.parents for psd in pose_session_dirs):
            continue

        vid_files = [
            cur_dir / fn
            for fn in sorted(filenames)
            if _is_valid_video_file(cur_dir / fn)
        ]
        if not vid_files:
            continue

        in_vid_sub = cur_dir != root and cur_dir.name.lower() in _VIDEO_DIR_CANDIDATES
        v_session_root = cur_dir.parent if in_vid_sub else cur_dir
        generic_vid_names = {"video", "rgb", "camera", "cam", "color", "image", "stream", "front", "center"}

        for vf in vid_files:
            try:
                vf_res = vf.resolve()
            except OSError:
                continue
            if vf_res in claimed_videos:
                continue
            claimed_videos.add(vf_res)

            rel = vf.relative_to(root).as_posix()
            if in_vid_sub and v_session_root != root and len(vid_files) == 1:
                raw_id = v_session_root.relative_to(root).as_posix()
            elif vf.stem.lower() in generic_vid_names and vf.parent != root and len(vid_files) == 1:
                raw_id = vf.parent.relative_to(root).as_posix()
            else:
                raw_id = vf.relative_to(root).with_suffix("").as_posix()

            ep_id = _make_unique_id(raw_id, used_ids)
            try:
                size_bytes = vf.stat().st_size
            except OSError:
                size_bytes = 0

            discovered_all.append(
                DiscoveredItem(
                    episode_id=ep_id,
                    title=ep_id.replace("__", " / "),
                    rel_path=rel,
                    format="video",
                    pose_path=str(vf),
                    video_path=str(vf),
                    size_bytes=size_bytes,
                    media_type="video_only",
                )
            )

    discovered_merged = _merge_dual_arm_items(discovered_all, root)
    total_found = len(discovered_merged)
    truncated = total_found > cap
    kept = discovered_merged[:cap]

    return DiscoveryResult(
        root_dir=str(root),
        total_found=total_found,
        loaded_count=len(kept),
        truncated=truncated,
        max_episodes=cap,
        items=kept,
    )


def _classify_hand_branch(name: str) -> Optional[str]:
    low = name.lower()
    if low in ("left", "left_hand", "l_hand", "arm_l", "arm_left", "hand_left"):
        return "left"
    if low in ("right", "right_hand", "r_hand", "arm_r", "arm_right", "hand_right"):
        return "right"
    return None


def _merge_dual_arm_items(items: List[DiscoveredItem], root: Path) -> List[DiscoveredItem]:
    """Pair sibling left_hand + right_hand tracks under the same session into 1 dual-arm item."""
    groups: Dict[Path, Dict[str, DiscoveredItem]] = {}
    passthrough: List[Tuple[int, DiscoveredItem]] = []
    group_first_idx: Dict[Path, int] = {}

    for idx, it in enumerate(items):
        p = Path(it.pose_path)
        in_sub = _is_modality_subfolder(p.parent) or (p.parent.name.lower() in _VIDEO_DIR_CANDIDATES)
        sess_branch = p.parent.parent if in_sub else p.parent
        side = _classify_hand_branch(sess_branch.name)
        if side is not None:
            session_parent = sess_branch.parent
            if session_parent not in groups:
                groups[session_parent] = {}
                group_first_idx[session_parent] = idx
            if side not in groups[session_parent]:
                groups[session_parent][side] = it
                continue
        passthrough.append((idx, it))

    merged_with_idx: List[Tuple[int, DiscoveredItem]] = list(passthrough)
    used_ids: Set[str] = {it.episode_id for _, it in passthrough}

    for sess_parent, pair in groups.items():
        first_idx = group_first_idx[sess_parent]
        if "left" in pair and "right" in pair:
            left = pair["left"]
            right = pair["right"]
            try:
                rel_sess = sess_parent.relative_to(root).as_posix()
            except ValueError:
                rel_sess = sess_parent.name
            raw_id = sess_parent.name if rel_sess in (".", "") else rel_sess
            ep_id = _make_unique_id(raw_id, used_ids)
            is_vid_only = left.media_type == "video_only" and right.media_type == "video_only"
            title_suffix = "双路纯视频 (L+R)" if is_vid_only else "双臂 (L+R)"
            title = f"{ep_id.replace('__', ' / ')} · {title_suffix}"
            merged_with_idx.append(
                (
                    first_idx,
                    DiscoveredItem(
                        episode_id=ep_id,
                        title=title,
                        rel_path=f"{rel_sess}/(left+right)" if rel_sess not in (".", "") else "left_hand + right_hand",
                        format=left.format,
                        pose_path=left.pose_path,
                        video_path=left.video_path,
                        size_bytes=left.size_bytes + right.size_bytes,
                        gripper_path=left.gripper_path,
                        raw_pose_path=left.raw_pose_path,
                        is_dual_arm=True,
                        secondary_pose_path=right.pose_path,
                        secondary_raw_pose_path=right.raw_pose_path,
                        secondary_video_path=right.video_path,
                        secondary_gripper_path=right.gripper_path,
                        media_type="video_only" if is_vid_only else "pose",
                    ),
                )
            )
        else:
            for side_item in pair.values():
                merged_with_idx.append((first_idx, side_item))

    merged_with_idx.sort(key=lambda pair: pair[0])
    return [it for _, it in merged_with_idx]


def _load_single_arm(
    pose_path: Path,
    fmt: str,
    video_path: Optional[Path],
    gripper_path: Optional[Path],
    profile: Optional[MappingProfile],
    episode_id: str,
    shared_t0: Optional[float] = None,
) -> Episode:
    if fmt == "tum":
        return load_tum_episode(
            pose_path,
            video_path=video_path,
            gripper_path=gripper_path,
            profile=profile,
            episode_id=episode_id,
            shared_t0=shared_t0,
        )
    if fmt == "csv":
        return load_csv_episode(pose_path, video_path=video_path, profile=profile, episode_id=episode_id)
    if fmt in ("json", "jsonl"):
        return load_json_episode(pose_path, video_path=video_path, profile=profile, episode_id=episode_id)
    if fmt == "mcap":
        return load_mcap_episode(pose_path, video_path=video_path, profile=profile, episode_id=episode_id)
    if fmt == "hdf5":
        return load_hdf5_episode(pose_path, video_path=video_path, profile=profile, episode_id=episode_id)
    if fmt == "lerobot":
        return load_lerobot_episode(pose_path, video_path=video_path, profile=profile, episode_id=episode_id)
    raise ValueError(f"不支持的轨迹格式: {fmt}")


def _pair_quats_by_timestamp(
    raw_frames: List[Any],
    merged_frames: List[Any],
    max_dt_s: float = 0.015,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Match raw and merged quaternions by nearest relative timestamp in O(N + M)."""
    rq: List[List[float]] = []
    mq: List[List[float]] = []
    j = 0
    m = len(merged_frames)
    if m == 0:
        return rq, mq
    for rf in raw_frames:
        while j + 1 < m and abs(merged_frames[j + 1].t - rf.t) <= abs(merged_frames[j].t - rf.t):
            j += 1
        if j < m and abs(merged_frames[j].t - rf.t) <= max_dt_s:
            rq.append(rf.quat)
            mq.append(merged_frames[j].quat)
    return rq, mq


_SIBLING_EXTRINSIC_LOCK = threading.Lock()
_SIBLING_EXTRINSIC_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}


def _resolve_sibling_extrinsic_template(
    raw_pose_path: Path,
    merged_pose_path: Path,
) -> Optional[Tuple[Path, Path, Path, Path, List[Path]]]:
    """Locate session-level collection dir & sibling session dirs sharing the same (raw, merged) rel paths."""
    try:
        raw_abs = raw_pose_path.resolve()
        mrg_abs = merged_pose_path.resolve()
    except OSError:
        return None

    best: Optional[Tuple[int, Path, Path, Path, Path, List[Path]]] = None
    cur = raw_abs.parent
    for _depth in range(4):
        parent = cur.parent
        if parent == cur or not parent.is_dir():
            break
        if _is_modality_subfolder(cur) or _classify_hand_branch(cur.name) is not None:
            cur = parent
            continue
        try:
            rel_raw = raw_abs.relative_to(cur)
            rel_mrg = mrg_abs.relative_to(cur)
        except ValueError:
            cur = parent
            continue

        siblings: List[Path] = []
        try:
            for sib in sorted(parent.iterdir()):
                if sib == cur or not sib.is_dir() or sib.name.startswith("."):
                    continue
                if (sib / rel_raw).is_file() and (sib / rel_mrg).is_file():
                    siblings.append(sib)
        except OSError:
            siblings = []

        if siblings:
            cand = (len(siblings), parent, cur, rel_raw, rel_mrg, siblings)
            if best is None or cand[0] > best[0]:
                best = cand
        cur = parent

    if best is None:
        return None
    _, collection_dir, session_dir, rel_raw, rel_mrg, siblings = best
    return collection_dir, session_dir, rel_raw, rel_mrg, siblings


def _sibling_cache_key(collection_dir: Path, rel_raw: Path, rel_mrg: Path) -> Tuple[str, str, str]:
    return (str(collection_dir.resolve()), rel_raw.as_posix(), rel_mrg.as_posix())


def _find_sibling_extrinsic(
    raw_pose_path: Path,
    merged_pose_path: Path,
    fmt: str,
    profile: Optional[MappingProfile],
    max_siblings: int = 12,
) -> Optional[Dict[str, Any]]:
    """Reuse cached or newly-solved fixed hardware mounting extrinsic from a dynamic sibling session."""
    tpl = _resolve_sibling_extrinsic_template(raw_pose_path, merged_pose_path)
    if tpl is None:
        return None
    collection_dir, _session_dir, rel_raw, rel_mrg, siblings = tpl
    key = _sibling_cache_key(collection_dir, rel_raw, rel_mrg)

    with _SIBLING_EXTRINSIC_LOCK:
        cached = _SIBLING_EXTRINSIC_CACHE.get(key)
        if cached is not None:
            return dict(cached)

    if len(siblings) <= max_siblings:
        probe_list = siblings
    else:
        idxs = sorted({int(round(i * (len(siblings) - 1) / (max_siblings - 1))) for i in range(max_siblings)})
        probe_list = [siblings[i] for i in idxs]

    for sib in probe_list:
        sib_raw = sib / rel_raw
        sib_mrg = sib / rel_mrg
        try:
            t0: Optional[float] = None
            if fmt == "tum":
                t_unit = profile.time_unit if profile else "auto"
                tr = peek_tum_first_timestamp(sib_raw, time_unit=t_unit)
                tm = peek_tum_first_timestamp(sib_mrg, time_unit=t_unit)
                if tr is not None and tm is not None and abs(tr - tm) < 60.0:
                    t0 = min(tr, tm)
            ep_r = _load_single_arm(sib_raw, fmt, None, None, profile, "_sib_raw", shared_t0=t0)
            ep_m = _load_single_arm(sib_mrg, fmt, None, None, profile, "_sib_mrg", shared_t0=t0)
            rq, mq = _pair_quats_by_timestamp(ep_r.frames, ep_m.frames)
            sol = solve_hand_eye_extrinsic(rq, mq)
            if sol is not None and float(sol.get("residual_deg", 999.0)) <= 2.0:
                entry = {
                    "quat_xyzw": list(sol["quat_xyzw"]),
                    "residual_deg": float(sol["residual_deg"]),
                    "pairs_used": int(sol.get("pairs_used", 0)),
                    "source": "sibling",
                    "sibling_name": sib.name,
                }
                with _SIBLING_EXTRINSIC_LOCK:
                    _SIBLING_EXTRINSIC_CACHE[key] = dict(entry)
                return entry
        except Exception:
            continue
    return None


def _apply_auto_hand_eye(
    raw_ep: Episode,
    merged_pose_path: Optional[Path],
    fmt: str,
    profile: Optional[MappingProfile],
    fallback_quat: Optional[List[float]] = None,
    shared_t0: Optional[float] = None,
    raw_pose_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Solve & apply fixed hardware extrinsic R_ext (Tracker -> UMI) to raw_ep in-place."""
    solved: Optional[Dict[str, Any]] = None
    if merged_pose_path is not None and merged_pose_path.exists():
        try:
            merged_ep = _load_single_arm(
                merged_pose_path,
                fmt,
                None,
                None,
                profile,
                f"{raw_ep.episode_id}_m",
                shared_t0=shared_t0,
            )
            rq, mq = _pair_quats_by_timestamp(raw_ep.frames, merged_ep.frames)
            solved = solve_hand_eye_extrinsic(rq, mq)
        except Exception:
            solved = None

        if solved is not None and raw_pose_path is not None and float(solved.get("residual_deg", 999.0)) <= 2.0:
            tpl = _resolve_sibling_extrinsic_template(raw_pose_path, merged_pose_path)
            if tpl is not None:
                cdir, _sdir, r_raw, r_mrg, _sibs = tpl
                key = _sibling_cache_key(cdir, r_raw, r_mrg)
                with _SIBLING_EXTRINSIC_LOCK:
                    _SIBLING_EXTRINSIC_CACHE[key] = {
                        "quat_xyzw": list(solved["quat_xyzw"]),
                        "residual_deg": float(solved["residual_deg"]),
                        "pairs_used": int(solved.get("pairs_used", 0)),
                        "source": "sibling",
                    }
        elif solved is None and raw_pose_path is not None:
            solved = _find_sibling_extrinsic(raw_pose_path, merged_pose_path, fmt, profile)

    q_ext = solved["quat_xyzw"] if solved is not None else fallback_quat
    if q_ext is not None:
        for f in raw_ep.frames:
            q_new = quat_mul_xyzw(f.quat, q_ext)
            n = math.sqrt(sum(v * v for v in q_new)) or 1.0
            f.quat = [round(v / n, 6) for v in q_new]
    return solved


def load_discovered_episode(
    item: DiscoveredItem,
    profile: Optional[MappingProfile] = None,
    pose_source: str = "auto",
) -> Episode:
    """Load full trajectory Episode (single or synchronized dual-arm) read-only.

    `pose_source`:
      - "raw": load `raw_vive_pose` (true world initial position) + auto AX=XB hardware extrinsic
      - "merged": load primary `merged_trajectory` (origin-zeroed calibrated track)
      - "auto": prefer `raw` with auto AX=XB extrinsic when available, else `merged`
    """
    use_raw = (
        pose_source == "raw" or (pose_source == "auto" and bool(item.raw_pose_path))
    ) and bool(item.raw_pose_path)

    pose_path = Path(item.raw_pose_path) if (use_raw and item.raw_pose_path) else Path(item.pose_path)
    video_path = Path(item.video_path) if item.video_path else None
    gripper_path = Path(item.gripper_path) if item.gripper_path else None
    fmt = item.format.lower()

    # For handheld raw VIVE poses (world coordinates, not a fixed tabletop robot pedestal),
    # disable fixed robot pedestal collision checks by default unless explicitly configured.
    eff_profile = profile
    if use_raw:
        eff_profile = MappingProfile(
            columns=dict(profile.columns) if profile else {},
            time_unit=profile.time_unit if profile else "auto",
            pos_unit=profile.pos_unit if profile else "auto",
            gripper_unit=profile.gripper_unit if profile else "auto",
            coord_mode="relative_origin",
            fps_fallback=profile.fps_fallback if profile else 60.0,
            video_name_hint=profile.video_name_hint if profile else None,
            pose_name_hint=profile.pose_name_hint if profile else None,
            gripper_name_hint=profile.gripper_name_hint if profile else None,
        )

    if fmt == "lerobot" and item.lerobot_root:
        return load_lerobot_dataset_episode(
            data_path=pose_path,
            dataset_root=Path(item.lerobot_root),
            episode_index=item.lerobot_episode_index,
            video_path=video_path,
            secondary_video_path=Path(item.secondary_video_path) if item.secondary_video_path else None,
            profile=eff_profile,
            episode_id=item.episode_id,
        )

    if not item.is_dual_arm or not item.secondary_pose_path:
        single_t0: Optional[float] = None
        if use_raw and fmt == "tum":
            t_unit = eff_profile.time_unit if eff_profile else "auto"
            t_raw = peek_tum_first_timestamp(pose_path, time_unit=t_unit)
            t_mrg = peek_tum_first_timestamp(Path(item.pose_path), time_unit=t_unit)
            if t_raw is not None and t_mrg is not None and abs(t_raw - t_mrg) < 60.0:
                single_t0 = min(t_raw, t_mrg)
        ep = _load_single_arm(pose_path, fmt, video_path, gripper_path, eff_profile, item.episode_id, shared_t0=single_t0)
        if use_raw:
            ext = _apply_auto_hand_eye(
                ep,
                Path(item.pose_path),
                fmt,
                profile,
                shared_t0=single_t0,
                raw_pose_path=pose_path,
            )
            if ep.device_mode != "ego_camera":
                ep.workspace.name = "Handheld World Pose (裸轨 + 旋转朝向对齐)" if ext else "Handheld World Pose (原始裸轨)"
            if ext:
                tag_lbl = "同目录安装朝向已复用" if ext.get("source") == "sibling" else "AX=XB 旋转朝向已对齐"
                ep.description += f" · {tag_lbl}(残差 {ext['residual_deg']:.2f}°)"
            if "raw-world-pose" not in ep.tags:
                ep.tags.append("raw-world-pose")
        return ep

    sec_pose = (
        Path(item.secondary_raw_pose_path)
        if (use_raw and item.secondary_raw_pose_path)
        else Path(item.secondary_pose_path)
    )
    sec_video = Path(item.secondary_video_path) if item.secondary_video_path else None
    sec_grip = Path(item.secondary_gripper_path) if item.secondary_gripper_path else None

    # Align left & right arms onto their shared earliest Unix epoch t0 when TUM
    shared_t0: Optional[float] = None
    if fmt == "tum":
        t_unit = eff_profile.time_unit if eff_profile else "auto"
        t_l = peek_tum_first_timestamp(pose_path, time_unit=t_unit)
        t_r = peek_tum_first_timestamp(sec_pose, time_unit=t_unit)
        if t_l is not None and t_r is not None and abs(t_l - t_r) < 60.0:
            shared_t0 = min(t_l, t_r)

    left_ep = _load_single_arm(pose_path, fmt, video_path, gripper_path, eff_profile, item.episode_id, shared_t0=shared_t0)
    right_ep = _load_single_arm(sec_pose, fmt, sec_video, sec_grip, eff_profile, f"{item.episode_id}_right", shared_t0=shared_t0)

    ext_note = ""
    if use_raw:
        # Solve independent hardware extrinsic for left & right (sibling-dir cache + cross-arm fallback)
        ext_l = _apply_auto_hand_eye(
            left_ep,
            Path(item.pose_path),
            fmt,
            profile,
            shared_t0=shared_t0,
            raw_pose_path=pose_path,
        )
        ext_r = _apply_auto_hand_eye(
            right_ep,
            Path(item.secondary_pose_path),
            fmt,
            profile,
            fallback_quat=ext_l["quat_xyzw"] if ext_l else None,
            shared_t0=shared_t0,
            raw_pose_path=sec_pose,
        )
        if ext_l is None and ext_r is not None:
            _apply_auto_hand_eye(left_ep, None, fmt, profile, fallback_quat=ext_r["quat_xyzw"])
            ext_l = ext_r
        if ext_l or ext_r:
            res_l = f"L:{ext_l['residual_deg']:.2f}°" if ext_l else "L:--"
            res_r = f"R:{ext_r['residual_deg']:.2f}°" if ext_r else "R:--"
            used_sib = (ext_l and ext_l.get("source") == "sibling") or (ext_r and ext_r.get("source") == "sibling")
            tag_lbl = "同目录安装朝向已复用" if used_sib else "AX=XB 旋转朝向已对齐"
            ext_note = f" · {tag_lbl}({res_l}, {res_r})"

    left_ep.is_dual_arm = True
    left_ep.device_mode = "handheld_umi"
    left_ep.has_gripper = bool(left_ep.has_gripper or right_ep.has_gripper)
    left_ep.primary_label = "left_hand"
    left_ep.secondary_label = "right_hand"
    left_ep.secondary_video_file = str(sec_video) if sec_video else None
    left_ep.secondary_fps_pose = right_ep.fps_pose
    left_ep.secondary_frames = right_ep.frames
    left_ep.secondary_epoch_t0_s = right_ep.epoch_t0_s
    left_ep.title = item.title
    left_ep.duration_s = max(left_ep.duration_s, right_ep.duration_s)
    src_note = f"真实空间裸轨 raw_vive{ext_note}" if use_raw else "归零标准轨 merged"
    left_ep.description = (
        f"双臂协同会话（左手 {len(left_ep.frames)} 帧 + 右手 {len(right_ep.frames)} 帧 @ "
        f"{left_ep.fps_pose:.0f} Hz · {src_note}）"
    )
    if "dual-arm" not in left_ep.tags:
        left_ep.tags.append("dual-arm")
    if use_raw:
        left_ep.workspace.name = "Handheld World Pose (裸轨 + 旋转朝向对齐)"
        if "raw-world-pose" not in left_ep.tags:
            left_ep.tags.append("raw-world-pose")
    return left_ep
