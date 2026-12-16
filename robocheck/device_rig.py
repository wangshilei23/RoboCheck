"""Persistent Device 3D Rig & Orientation Store for RoboCheck.

Stores the active handheld UMI / gripper 3D model preference, custom uploaded
`.glb / .gltf / .stl / .obj` mesh, up to 2 reference photos, mounting rotation
(`rot_deg`), VIVE-to-TCP offset (`offset_m`), world up-axis (`z_up` / `y_up`),
and default pose source (`raw` / `merged`) under `.robocheck_cache/device_rig/`.

Persists across backend restarts until the user explicitly imports a new model
or resets to the built-in handheld UMI model.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


ALLOWED_MODEL_EXTS = {".glb", ".gltf", ".stl", ".obj"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def default_rig_config() -> Dict[str, Any]:
    return {
        "schema_version": "1.0",
        "model_type": "builtin_umi",  # "builtin_umi" | "custom_mesh"
        "custom_model_file": None,
        "custom_model_name": None,
        "ref_images": [],  # list of persisted filenames (up to 2)
        "world_up": "z_up",  # "z_up" (UMI/ROS) | "y_up" (SteamVR raw)
        "pose_source": "raw",  # "raw" (true world pose + auto AX=XB extrinsic) | "merged" (zeroed track)
        "rot_deg": [0.0, 0.0, 0.0],  # [roll, pitch, yaw] fixed hardware mounting trim (deg)
        "offset_m": [0.0, 0.0, 0.0],  # [dx, dy, dz] VIVE mount -> model pivot offset (m)
        "scale": 1.0,
    }


def _safe_ext(filename: str, allowed: set) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in allowed:
        raise ValueError(f"不支持的文件类型 {ext}，仅支持：{', '.join(sorted(allowed))}")
    return ext


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class DeviceRigStore:
    """Disk-backed persistent store for the user's active 3D handheld device model."""

    def __init__(self, cache_root: Path) -> None:
        self.rig_dir = (Path(cache_root).resolve() / "device_rig")
        self.rig_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.rig_dir / "config.json"

    def get_config(self) -> Dict[str, Any]:
        cfg = default_rig_config()
        if self.config_path.exists():
            try:
                saved = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    cfg.update({k: v for k, v in saved.items() if k in cfg})
            except Exception:
                pass

        # Validate persisted files still exist
        cm = cfg.get("custom_model_file")
        if cm and not (self.rig_dir / cm).exists():
            cfg["custom_model_file"] = None
            cfg["custom_model_name"] = None
            if cfg["model_type"] == "custom_mesh":
                cfg["model_type"] = "builtin_umi"

        valid_refs = [fn for fn in (cfg.get("ref_images") or []) if (self.rig_dir / fn).exists()]
        cfg["ref_images"] = valid_refs[:2]
        return cfg

    def to_public_payload(self) -> Dict[str, Any]:
        cfg = self.get_config()
        cm = cfg.get("custom_model_file")
        cfg["custom_model_url"] = f"/api/device_rig/asset?name={cm}" if cm else None
        cfg["ref_image_urls"] = [f"/api/device_rig/asset?name={fn}" for fn in cfg["ref_images"]]
        return cfg

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.get_config()
        if "model_type" in patch and patch["model_type"] in ("builtin_umi", "builtin_ego_camera", "custom_mesh"):
            if patch["model_type"] == "custom_mesh" and not cfg.get("custom_model_file"):
                raise ValueError("尚未导入自定义 3D 模型文件，无法切换到自定义网格模式")
            cfg["model_type"] = patch["model_type"]
        if "world_up" in patch and patch["world_up"] in ("z_up", "y_up"):
            cfg["world_up"] = patch["world_up"]
        if "pose_source" in patch and patch["pose_source"] in ("raw", "merged"):
            cfg["pose_source"] = patch["pose_source"]
        if "rot_deg" in patch and isinstance(patch["rot_deg"], list) and len(patch["rot_deg"]) == 3:
            cfg["rot_deg"] = [round(float(v), 2) for v in patch["rot_deg"]]
        if "offset_m" in patch and isinstance(patch["offset_m"], list) and len(patch["offset_m"]) == 3:
            cfg["offset_m"] = [round(float(v), 4) for v in patch["offset_m"]]
        if "scale" in patch:
            cfg["scale"] = round(max(0.05, min(10.0, float(patch["scale"]))), 3)

        _atomic_write_json(self.config_path, cfg)
        return self.to_public_payload()

    def save_custom_model(self, filename: str, data_b64: str) -> Dict[str, Any]:
        ext = _safe_ext(filename, ALLOWED_MODEL_EXTS)
        raw = base64.b64decode(data_b64)
        if not raw:
            raise ValueError("模型文件内容为空")
        if len(raw) > 50 * 1024 * 1024:
            raise ValueError("自定义 3D 模型不能超过 50MB")

        # Remove older custom_model.* so disk stays tidy
        for old in self.rig_dir.glob("custom_model.*"):
            old.unlink(missing_ok=True)

        target_name = f"custom_model{ext}"
        (self.rig_dir / target_name).write_bytes(raw)

        cfg = self.get_config()
        cfg["custom_model_file"] = target_name
        cfg["custom_model_name"] = Path(filename).name
        cfg["model_type"] = "custom_mesh"
        _atomic_write_json(self.config_path, cfg)
        return self.to_public_payload()

    def save_ref_image(self, slot: int, filename: str, data_b64: str) -> Dict[str, Any]:
        ext = _safe_ext(filename, ALLOWED_IMAGE_EXTS)
        idx = 0 if int(slot) <= 0 else 1
        raw = base64.b64decode(data_b64)
        if not raw or len(raw) > 15 * 1024 * 1024:
            raise ValueError("参考图为空或超过 15MB")

        for old in self.rig_dir.glob(f"ref_{idx}.*"):
            old.unlink(missing_ok=True)

        target_name = f"ref_{idx}{ext}"
        (self.rig_dir / target_name).write_bytes(raw)

        cfg = self.get_config()
        refs = [fn for fn in cfg["ref_images"] if not fn.startswith(f"ref_{idx}.")]
        refs.append(target_name)
        refs.sort()
        cfg["ref_images"] = refs[:2]
        _atomic_write_json(self.config_path, cfg)
        return self.to_public_payload()

    def reset_to_default(self, keep_refs: bool = True) -> Dict[str, Any]:
        old_cfg = self.get_config()
        for old in self.rig_dir.glob("custom_model.*"):
            old.unlink(missing_ok=True)
        cfg = default_rig_config()
        if keep_refs:
            cfg["ref_images"] = old_cfg.get("ref_images", [])
        else:
            for old in self.rig_dir.glob("ref_*.*"):
                old.unlink(missing_ok=True)
        _atomic_write_json(self.config_path, cfg)
        return self.to_public_payload()

    def resolve_asset(self, name: str) -> Path:
        if not name or not re.match(r"^[A-Za-z0-9_.-]+$", name):
            raise ValueError("非法资源文件名")
        p = (self.rig_dir / name).resolve()
        try:
            p.relative_to(self.rig_dir)
        except ValueError as exc:
            raise ValueError("非法资源路径") from exc
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"资源不存在: {name}")
        return p
