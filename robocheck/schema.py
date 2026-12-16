"""Unified internal trajectory episode schema for RoboCheck.

All external formats (JSON, CSV, HDF5, LeRobot Parquet) are normalized into
this lightweight, read-only schema before diagnostics, alignment, or 3D replay.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "1.0"


@dataclass
class WorkspaceSpec:
    """Configurable robot workspace safety fence (meters / rad/s / m/s)."""

    name: str = "6-DoF Tabletop Arm"
    workspace_check_enabled: bool = True
    base_pos: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    min_reach_m: float = 0.14
    max_reach_m: float = 0.72
    table_z_m: float = 0.02
    max_z_m: float = 0.65
    max_linear_speed_mps: float = 1.25
    max_angular_speed_rps: float = 4.5
    gripper_min_mm: float = 0.0
    gripper_max_mm: float = 85.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkspaceSpec":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class Frame:
    """Single 6-DoF end-effector sample with optional reference track."""

    t: float
    pos: List[float]  # [x, y, z] in meters
    quat: List[float]  # [qx, qy, qz, qw] unit quaternion
    gripper_mm: float = 0.0
    ref_pos: Optional[List[float]] = None  # optional ground-truth [x, y, z] in meters
    ref_quat: Optional[List[float]] = None  # optional ground-truth [qx, qy, qz, qw]

    def to_dict(self) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "t": round(float(self.t), 6),
            "pos": [round(float(v), 6) for v in self.pos],
            "quat": [round(float(v), 6) for v in self.quat],
            "gripper_mm": round(float(self.gripper_mm), 3),
        }
        if self.ref_pos is not None:
            item["ref_pos"] = [round(float(v), 6) for v in self.ref_pos]
        if self.ref_quat is not None:
            item["ref_quat"] = [round(float(v), 6) for v in self.ref_quat]
        return item

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Frame":
        return cls(
            t=float(data["t"]),
            pos=[float(v) for v in data["pos"]],
            quat=[float(v) for v in data["quat"]],
            gripper_mm=float(data.get("gripper_mm", 0.0)),
            ref_pos=[float(v) for v in data["ref_pos"]] if data.get("ref_pos") is not None else None,
            ref_quat=[float(v) for v in data["ref_quat"]] if data.get("ref_quat") is not None else None,
        )


@dataclass
class Episode:
    """Normalized episode container shared between Python CLI and Web 3D viewer."""

    episode_id: str
    title: str
    description: str
    fps_pose: float
    fps_video: float = 30.0
    duration_s: float = 0.0
    video_file: Optional[str] = None
    source_format: str = "robocheck-json"
    has_reference_track: bool = False
    tags: List[str] = field(default_factory=list)
    injected_events: List[Dict[str, Any]] = field(default_factory=list)
    workspace: WorkspaceSpec = field(default_factory=WorkspaceSpec)
    frames: List[Frame] = field(default_factory=list)
    is_dual_arm: bool = False
    device_mode: str = "robot_arm"  # "robot_arm" | "handheld_umi" | "ego_camera"
    has_gripper: bool = True
    primary_label: str = "main"
    secondary_label: Optional[str] = None
    secondary_video_file: Optional[str] = None
    secondary_fps_pose: Optional[float] = None
    secondary_frames: Optional[List[Frame]] = None
    epoch_t0_s: Optional[float] = None
    secondary_epoch_t0_s: Optional[float] = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "title": self.title,
            "description": self.description,
            "source_format": self.source_format,
            "fps_pose": self.fps_pose,
            "fps_video": self.fps_video,
            "duration_s": round(float(self.duration_s), 4),
            "frame_count": len(self.frames),
            "video_file": self.video_file,
            "has_reference_track": self.has_reference_track,
            "is_dual_arm": self.is_dual_arm,
            "device_mode": self.device_mode,
            "has_gripper": self.has_gripper,
            "primary_label": self.primary_label,
            "tags": list(self.tags),
            "injected_events": list(self.injected_events),
            "workspace": self.workspace.to_dict(),
            "frames": [f.to_dict() for f in self.frames],
        }
        if self.epoch_t0_s is not None:
            payload["epoch_t0_s"] = round(float(self.epoch_t0_s), 6)
        if self.is_dual_arm and self.secondary_frames is not None:
            payload["secondary_label"] = self.secondary_label or "right_hand"
            payload["secondary_video_file"] = self.secondary_video_file
            payload["secondary_fps_pose"] = self.secondary_fps_pose or self.fps_pose
            payload["secondary_frame_count"] = len(self.secondary_frames)
            payload["secondary_frames"] = [f.to_dict() for f in self.secondary_frames]
            if self.secondary_epoch_t0_s is not None:
                payload["secondary_epoch_t0_s"] = round(float(self.secondary_epoch_t0_s), 6)
        return payload

    def save_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        return path

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Episode":
        frames = [Frame.from_dict(f) for f in data.get("frames", [])]
        sec_raw = data.get("secondary_frames")
        sec_frames = [Frame.from_dict(f) for f in sec_raw] if isinstance(sec_raw, list) else None
        ws_raw = data.get("workspace")
        ws = WorkspaceSpec.from_dict(ws_raw) if isinstance(ws_raw, dict) else WorkspaceSpec()
        duration = float(data.get("duration_s", 0.0))
        if duration <= 0.0 and len(frames) >= 2:
            duration = frames[-1].t - frames[0].t
        return cls(
            episode_id=str(data.get("episode_id", "unknown")),
            title=str(data.get("title", "Untitled Episode")),
            description=str(data.get("description", "")),
            fps_pose=float(data.get("fps_pose", 60.0)),
            fps_video=float(data.get("fps_video", 30.0)),
            duration_s=duration,
            video_file=data.get("video_file"),
            source_format=str(data.get("source_format", "robocheck-json")),
            has_reference_track=bool(data.get("has_reference_track", False)),
            tags=list(data.get("tags", [])),
            injected_events=list(data.get("injected_events", [])),
            workspace=ws,
            frames=frames,
            is_dual_arm=bool(data.get("is_dual_arm", sec_frames is not None)),
            device_mode=str(data.get("device_mode", "robot_arm")),
            has_gripper=bool(data.get("has_gripper", True)),
            primary_label=str(data.get("primary_label", "main")),
            secondary_label=data.get("secondary_label"),
            secondary_video_file=data.get("secondary_video_file"),
            secondary_fps_pose=float(data["secondary_fps_pose"]) if data.get("secondary_fps_pose") is not None else None,
            secondary_frames=sec_frames,
            epoch_t0_s=float(data["epoch_t0_s"]) if data.get("epoch_t0_s") is not None else None,
            secondary_epoch_t0_s=float(data["secondary_epoch_t0_s"]) if data.get("secondary_epoch_t0_s") is not None else None,
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        )

    @classmethod
    def load_json(cls, path: Path) -> "Episode":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
