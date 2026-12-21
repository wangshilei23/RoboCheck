"""Pure-Python stdlib ROS2 `.mcap` trajectory loader (MCAP v0 spec).

Supports zero-dependency reading of MCAP v0 files (uncompressed & `zlib` chunks;
optional `zstandard` if installed for `zstd` chunks) with built-in CDR1 decoders
for standard ROS2 robotics topics:
  - `geometry_msgs/msg/PoseStamped` & `geometry_msgs/msg/Pose`
  - `nav_msgs/msg/Odometry`
  - `tf2_msgs/msg/TFMessage` & `geometry_msgs/msg/TransformStamped`
  - `sensor_msgs/msg/JointState` / `std_msgs/msg/Float64` / `Float32` (gripper)
  - JSON-encoded MCAP channels (`message_encoding == "json"`)

Automatically detects single-arm and dual-arm (`left` + `right`) pose topics and
interpolates optional gripper topics onto pose timestamps.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from robocheck.loaders.parsers import (
    MappingProfile,
    _build_episode_from_arrays,
    _interpolate_gripper_onto_poses,
)
from robocheck.schema import Episode


MCAP_MAGIC = b"\x89MCAP0\r\n"

_OP_HEADER = 0x01
_OP_FOOTER = 0x02
_OP_SCHEMA = 0x03
_OP_CHANNEL = 0x04
_OP_MESSAGE = 0x05
_OP_CHUNK = 0x06
_OP_DATA_END = 0x0C


def is_mcap_file(path: Path) -> bool:
    """Quick magic-byte check for MCAP v0 files."""
    try:
        with Path(path).open("rb") as f:
            return f.read(8) == MCAP_MAGIC
    except OSError:
        return False


def _read_str(buf: bytes, off: int) -> Tuple[str, int]:
    if off + 4 > len(buf):
        raise ValueError("Truncated MCAP string length")
    ln = struct.unpack_from("<I", buf, off)[0]
    off += 4
    if off + ln > len(buf):
        raise ValueError("Truncated MCAP string payload")
    return buf[off : off + ln].decode("utf-8", errors="replace"), off + ln


def _read_bytes(buf: bytes, off: int) -> Tuple[bytes, int]:
    if off + 4 > len(buf):
        raise ValueError("Truncated MCAP bytes length")
    ln = struct.unpack_from("<I", buf, off)[0]
    off += 4
    if off + ln > len(buf):
        raise ValueError("Truncated MCAP bytes payload")
    return buf[off : off + ln], off + ln


def _align(off: int, alignment: int) -> int:
    rem = off % alignment
    return off if rem == 0 else off + (alignment - rem)


class _CDRReader:
    """Minimal ROS2 CDR1 little/big-endian binary reader."""

    def __init__(self, data: bytes) -> None:
        if len(data) < 4:
            raise ValueError("CDR payload shorter than 4-byte encapsulation header")
        # Byte 1 == 1 => CDR_LE (0x00 0x01 or 0x00 0x03); 0 => CDR_BE
        self.endian = "<" if (data[1] & 1) == 1 else ">"
        self.buf = memoryview(data)[4:]
        self.off = 0

    def read_int32(self) -> int:
        self.off = _align(self.off, 4)
        val = struct.unpack_from(f"{self.endian}i", self.buf, self.off)[0]
        self.off += 4
        return int(val)

    def read_uint32(self) -> int:
        self.off = _align(self.off, 4)
        val = struct.unpack_from(f"{self.endian}I", self.buf, self.off)[0]
        self.off += 4
        return int(val)

    def read_float32(self) -> float:
        self.off = _align(self.off, 4)
        val = struct.unpack_from(f"{self.endian}f", self.buf, self.off)[0]
        self.off += 4
        return float(val)

    def read_float64(self) -> float:
        self.off = _align(self.off, 8)
        val = struct.unpack_from(f"{self.endian}d", self.buf, self.off)[0]
        self.off += 8
        return float(val)

    def read_string(self) -> str:
        ln = self.read_uint32()
        if ln == 0:
            return ""
        if self.off + ln > len(self.buf):
            raise ValueError("Truncated CDR string")
        raw = bytes(self.buf[self.off : self.off + ln])
        self.off += ln
        return raw.rstrip(b"\x00").decode("utf-8", errors="replace")

    def read_header(self) -> Tuple[float, str]:
        sec = self.read_int32()
        nsec = self.read_uint32()
        frame_id = self.read_string()
        return float(sec) + float(nsec) * 1e-9, frame_id

    def read_pose7(self) -> Tuple[List[float], List[float]]:
        vals = [self.read_float64() for _ in range(7)]
        return vals[:3], vals[3:7]


def _normalize_schema_name(name: str) -> str:
    return (name or "").strip().lower().replace("::", "/")


def _is_pose_schema(schema_name: str, encoding: str) -> bool:
    enc = (encoding or "").lower()
    if enc == "json":
        return True
    s = _normalize_schema_name(schema_name)
    return any(
        tok in s
        for tok in (
            "posestamped",
            "posewithcovariancestamped",
            "/pose",
            "odometry",
            "transformstamped",
            "tfmessage",
        )
    )


def _is_gripper_schema(schema_name: str, topic: str) -> bool:
    s = _normalize_schema_name(schema_name)
    t = (topic or "").lower()
    if "jointstate" in s:
        return True
    if ("float64" in s or "float32" in s) and any(k in t for k in ("grip", "jaw", "clamp", "finger", "hand")):
        return True
    return False


def _decode_pose_message(
    data: bytes,
    schema_name: str,
    encoding: str,
    log_time_ns: int,
) -> Optional[Tuple[float, List[float], List[float], Optional[float]]]:
    """Decode one pose message into (t_sec, pos3, quat4, optional_gripper)."""
    t_fallback = log_time_ns * 1e-9
    enc = (encoding or "").lower()

    if enc == "json":
        try:
            obj = json.loads(data.decode("utf-8", errors="replace"))
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        t_val = t_fallback
        hdr = obj.get("header")
        if isinstance(hdr, dict) and isinstance(hdr.get("stamp"), dict):
            st = hdr["stamp"]
            sec = st.get("sec", st.get("secs"))
            nsec = st.get("nanosec", st.get("nsecs", 0))
            if sec is not None:
                t_val = float(sec) + float(nsec or 0) * 1e-9
        elif "t" in obj and isinstance(obj["t"], (int, float)):
            t_val = float(obj["t"])

        pose = obj.get("pose", obj)
        if isinstance(pose, dict) and isinstance(pose.get("pose"), dict):
            pose = pose["pose"]
        pos_raw = pose.get("position", pose.get("pos", pose.get("translation"))) if isinstance(pose, dict) else None
        ori_raw = pose.get("orientation", pose.get("quat", pose.get("rotation"))) if isinstance(pose, dict) else None

        pos: Optional[List[float]] = None
        if isinstance(pos_raw, dict):
            pos = [float(pos_raw.get("x", 0.0)), float(pos_raw.get("y", 0.0)), float(pos_raw.get("z", 0.0))]
        elif isinstance(pos_raw, (list, tuple)) and len(pos_raw) >= 3:
            pos = [float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2])]
        if pos is None or not all(math.isfinite(v) for v in pos):
            return None

        quat = [0.0, 0.0, 0.0, 1.0]
        if isinstance(ori_raw, dict):
            quat = [
                float(ori_raw.get("x", 0.0)),
                float(ori_raw.get("y", 0.0)),
                float(ori_raw.get("z", 0.0)),
                float(ori_raw.get("w", 1.0)),
            ]
        elif isinstance(ori_raw, (list, tuple)) and len(ori_raw) >= 4:
            quat = [float(ori_raw[0]), float(ori_raw[1]), float(ori_raw[2]), float(ori_raw[3])]
        grip = obj.get("gripper_mm", obj.get("gripper"))
        grip_f = float(grip) if isinstance(grip, (int, float)) and math.isfinite(float(grip)) else None
        return t_val, pos, quat, grip_f

    # ROS2 CDR binary decode
    s = _normalize_schema_name(schema_name)
    try:
        r = _CDRReader(data)
        if "tfmessage" in s:
            cnt = r.read_uint32()
            if cnt == 0:
                return None
            t_hdr, _ = r.read_header()
            _child = r.read_string()
            pos, quat = r.read_pose7()
            t_use = t_hdr if t_hdr > 0 else t_fallback
            return t_use, pos, quat, None
        if "transformstamped" in s or "odometry" in s:
            t_hdr, _ = r.read_header()
            _child = r.read_string()
            pos, quat = r.read_pose7()
            t_use = t_hdr if t_hdr > 0 else t_fallback
            return t_use, pos, quat, None
        if "posestamped" in s or "posewithcovariancestamped" in s:
            t_hdr, _ = r.read_header()
            pos, quat = r.read_pose7()
            t_use = t_hdr if t_hdr > 0 else t_fallback
            return t_use, pos, quat, None
        if s.endswith("/pose") or s == "pose":
            pos, quat = r.read_pose7()
            return t_fallback, pos, quat, None
    except Exception:
        return None
    return None


def _decode_gripper_message(
    data: bytes,
    schema_name: str,
    encoding: str,
    log_time_ns: int,
) -> Optional[Tuple[float, float]]:
    t_fallback = log_time_ns * 1e-9
    enc = (encoding or "").lower()
    s = _normalize_schema_name(schema_name)
    if enc == "json":
        try:
            obj = json.loads(data.decode("utf-8", errors="replace"))
            if isinstance(obj, dict):
                v = obj.get("data", obj.get("gripper", obj.get("width")))
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    return t_fallback, float(v)
        except Exception:
            return None
        return None

    try:
        r = _CDRReader(data)
        if "float64" in s:
            return t_fallback, r.read_float64()
        if "float32" in s:
            return t_fallback, r.read_float32()
        if "jointstate" in s:
            t_hdr, _ = r.read_header()
            n_names = r.read_uint32()
            names = [r.read_string() for _ in range(min(n_names, 128))]
            n_pos = r.read_uint32()
            positions = [r.read_float64() for _ in range(min(n_pos, 128))]
            if not positions:
                return None
            # Prefer a joint explicitly named gripper/finger/jaw/clamp, else last joint
            pick_idx = len(positions) - 1
            for i, nm in enumerate(names):
                low = nm.lower()
                if any(k in low for k in ("grip", "finger", "jaw", "clamp")) and i < len(positions):
                    pick_idx = i
                    break
            val = positions[pick_idx]
            if math.isfinite(val):
                return (t_hdr if t_hdr > 0 else t_fallback), val
    except Exception:
        return None
    return None


def _iter_mcap_records(buf: bytes, start: int = 0, end: Optional[int] = None):
    pos = start
    limit = len(buf) if end is None else min(len(buf), end)
    while pos + 9 <= limit:
        opcode = buf[pos]
        rec_len = struct.unpack_from("<Q", buf, pos + 1)[0]
        body_start = pos + 9
        body_end = body_start + rec_len
        if body_end > limit:
            break
        yield opcode, buf[body_start:body_end]
        pos = body_end
        if opcode in (_OP_DATA_END, _OP_FOOTER):
            break


def _parse_mcap_channels_and_messages(path: Path) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, List[Tuple[int, bytes]]]]:
    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:8] != MCAP_MAGIC:
        raise ValueError(f"{path.name} 不是有效的 MCAP v0 文件（魔数不匹配）")

    schemas: Dict[int, Dict[str, str]] = {}
    channels: Dict[int, Dict[str, Any]] = {}
    messages: Dict[int, List[Tuple[int, bytes]]] = {}

    def _consume_record(opcode: int, body: bytes) -> None:
        if opcode == _OP_SCHEMA:
            if len(body) < 2:
                return
            sid = struct.unpack_from("<H", body, 0)[0]
            name, off = _read_str(body, 2)
            enc, _ = _read_str(body, off)
            schemas[sid] = {"name": name, "encoding": enc}
        elif opcode == _OP_CHANNEL:
            if len(body) < 4:
                return
            cid, sid = struct.unpack_from("<HH", body, 0)
            topic, off = _read_str(body, 4)
            msg_enc, _ = _read_str(body, off)
            channels[cid] = {
                "id": cid,
                "schema_id": sid,
                "topic": topic,
                "message_encoding": msg_enc,
                "schema_name": schemas.get(sid, {}).get("name", ""),
            }
            messages.setdefault(cid, [])
        elif opcode == _OP_MESSAGE:
            if len(body) < 22:
                return
            cid, _seq, log_time, _pub_time = struct.unpack_from("<HIQQ", body, 0)
            messages.setdefault(cid, []).append((int(log_time), body[22:]))
        elif opcode == _OP_CHUNK:
            if len(body) < 28:
                return
            comp, off = _read_str(body, 28)
            rec_bytes, _ = _read_bytes(body, off)
            comp_low = comp.strip().lower()
            if comp_low in ("", "none"):
                unpacked = rec_bytes
            elif comp_low == "zlib":
                unpacked = zlib.decompress(rec_bytes)
            elif comp_low == "zstd":
                try:
                    import zstandard as zstd  # type: ignore
                except ImportError as exc:
                    raise RuntimeError(
                        f"MCAP 文件 {path.name} 使用了 zstd 压缩，请安装可选依赖：pip install zstandard"
                    ) from exc
                dctx = zstd.ZstdDecompressor()
                unpacked = dctx.decompress(rec_bytes)
            else:
                raise RuntimeError(f"不支持的 MCAP Chunk 压缩格式: {comp}")
            for sub_op, sub_body in _iter_mcap_records(unpacked):
                _consume_record(sub_op, sub_body)

    for op, body in _iter_mcap_records(raw, start=8, end=len(raw) - 8):
        _consume_record(op, body)

    # Backfill schema_name in case Schema appeared inside chunk after Channel reference
    for ch in channels.values():
        if not ch.get("schema_name") and ch["schema_id"] in schemas:
            ch["schema_name"] = schemas[ch["schema_id"]]["name"]

    return channels, messages


def _pose_topic_rank(topic: str, schema_name: str, count: int) -> Tuple[int, int, int, str]:
    t = topic.lower()
    s = _normalize_schema_name(schema_name)
    pref = 0 if any(k in t for k in ("eef", "tcp", "ee_pose", "end_effector", "hand", "vive", "pose")) else 1
    schema_pref = 0 if "posestamped" in s else (1 if "odometry" in s else (2 if "/pose" in s else 3))
    return (pref, schema_pref, -count, t)


def _side_of_topic(topic: str) -> Optional[str]:
    t = topic.lower()
    if any(tok in t for tok in ("/left", "left_", "_left", "/arm_l", "/l_")):
        return "left"
    if any(tok in t for tok in ("/right", "right_", "_right", "/arm_r", "/r_")):
        return "right"
    return None


def _decode_channel_to_arrays(
    ch: Dict[str, Any],
    raw_msgs: List[Tuple[int, bytes]],
) -> Tuple[List[float], List[List[float]], List[List[float]], List[float], bool]:
    ts: List[float] = []
    pos: List[List[float]] = []
    quat: List[List[float]] = []
    grip: List[float] = []
    has_inline_grip = False

    for log_ns, payload in raw_msgs:
        dec = _decode_pose_message(payload, ch["schema_name"], ch["message_encoding"], log_ns)
        if dec is None:
            continue
        t_s, p, q, g = dec
        ts.append(t_s)
        pos.append(p)
        quat.append(q)
        if g is not None:
            has_inline_grip = True
            grip.append(g)
        else:
            grip.append(40.0)
    return ts, pos, quat, grip, has_inline_grip


def load_mcap_episode(
    path: Path,
    video_path: Optional[Path] = None,
    profile: Optional[MappingProfile] = None,
    episode_id: Optional[str] = None,
) -> Episode:
    """Load a ROS2 `.mcap` recording into a normalized RoboCheck Episode (single or dual-arm)."""
    path = Path(path)
    prof = profile or MappingProfile()
    channels, messages = _parse_mcap_channels_and_messages(path)

    pose_cands: List[Tuple[Dict[str, Any], List[float], List[List[float]], List[List[float]], List[float], bool]] = []
    grip_channels: List[Tuple[str, List[Tuple[float, float]]]] = []

    for cid, ch in channels.items():
        raw_msgs = messages.get(cid) or []
        if not raw_msgs:
            continue
        if _is_pose_schema(ch["schema_name"], ch["message_encoding"]):
            ts, pos, quat, grip, has_ig = _decode_channel_to_arrays(ch, raw_msgs)
            if len(pos) >= 2:
                pose_cands.append((ch, ts, pos, quat, grip, has_ig))
                continue
        if _is_gripper_schema(ch["schema_name"], ch["topic"]):
            pairs: List[Tuple[float, float]] = []
            for log_ns, payload in raw_msgs:
                gp = _decode_gripper_message(payload, ch["schema_name"], ch["message_encoding"], log_ns)
                if gp is not None:
                    pairs.append(gp)
            if pairs:
                pairs.sort(key=lambda x: x[0])
                grip_channels.append((ch["topic"], pairs))

    if not pose_cands:
        found_topics = [f"{c['topic']} ({c['schema_name'] or c['message_encoding']})" for c in channels.values()]
        raise ValueError(
            f"MCAP 文件 {path.name} 中未找到可解析的位姿通道 (PoseStamped/Pose/Odometry/TF/JSON)；"
            f"已发现通道: {', '.join(found_topics[:6]) or '无'}"
        )

    pose_cands.sort(key=lambda item: _pose_topic_rank(item[0]["topic"], item[0]["schema_name"], len(item[2])))

    # Detect dual-arm (left + right) pose topics automatically
    left_cand = next((c for c in pose_cands if _side_of_topic(c[0]["topic"]) == "left"), None)
    right_cand = next((c for c in pose_cands if _side_of_topic(c[0]["topic"]) == "right"), None)

    def _pick_gripper_for(side: Optional[str]) -> Optional[List[Tuple[float, float]]]:
        if not grip_channels:
            return None
        if side is not None:
            for tname, pairs in grip_channels:
                if _side_of_topic(tname) == side:
                    return pairs
        return grip_channels[0][1]

    ep_id = episode_id or path.stem

    if left_cand is not None and right_cand is not None:
        ch_l, ts_l, pos_l, quat_l, grip_l, has_igl = left_cand
        ch_r, ts_r, pos_r, quat_r, grip_r, has_igr = right_cand
        shared_t0 = min(ts_l[0], ts_r[0])

        gp_l = _pick_gripper_for("left")
        gp_r = _pick_gripper_for("right")
        if gp_l:
            grip_l = _interpolate_gripper_onto_poses(ts_l, gp_l)
            has_igl = True
        if gp_r:
            grip_r = _interpolate_gripper_onto_poses(ts_r, gp_r)
            has_igr = True

        ep_l = _build_episode_from_arrays(
            episode_id=ep_id,
            title=f"{ep_id} · ROS2 MCAP 双臂 (L+R)",
            source_format="mcap",
            raw_ts=ts_l,
            raw_pos=pos_l,
            raw_quat=quat_l,
            raw_grip=grip_l,
            raw_ref=None,
            profile=prof,
            video_path=video_path,
            shared_t0=shared_t0,
            has_gripper=has_igl or has_igr,
            device_mode="handheld_umi",
        )
        ep_r = _build_episode_from_arrays(
            episode_id=f"{ep_id}_right",
            title=f"{ep_id}_right",
            source_format="mcap",
            raw_ts=ts_r,
            raw_pos=pos_r,
            raw_quat=quat_r,
            raw_grip=grip_r,
            raw_ref=None,
            profile=prof,
            video_path=None,
            shared_t0=shared_t0,
            has_gripper=has_igl or has_igr,
            device_mode="handheld_umi",
        )
        ep_l.is_dual_arm = True
        ep_l.primary_label = ch_l["topic"]
        ep_l.secondary_label = ch_r["topic"]
        ep_l.secondary_fps_pose = ep_r.fps_pose
        ep_l.secondary_frames = ep_r.frames
        ep_l.duration_s = max(ep_l.duration_s, ep_r.duration_s)
        ep_l.description = (
            f"ROS2 MCAP 双臂轨迹（L: {ch_l['topic']} {len(ep_l.frames)} 帧 + "
            f"R: {ch_r['topic']} {len(ep_r.frames)} 帧 @ {ep_l.fps_pose:.0f} Hz）"
        )
        if "mcap" not in ep_l.tags:
            ep_l.tags.append("mcap")
        return ep_l

    ch, ts, pos, quat, grip, has_ig = pose_cands[0]
    gp = _pick_gripper_for(None)
    if gp:
        grip = _interpolate_gripper_onto_poses(ts, gp)
        has_ig = True

    ep = _build_episode_from_arrays(
        episode_id=ep_id,
        title=f"{ep_id} · ROS2 MCAP",
        source_format="mcap",
        raw_ts=ts,
        raw_pos=pos,
        raw_quat=quat,
        raw_grip=grip,
        raw_ref=None,
        profile=prof,
        video_path=video_path,
        has_gripper=has_ig,
        device_mode="robot_arm" if has_ig else "ego_camera",
    )
    ep.description = (
        f"ROS2 MCAP 轨迹（Topic: {ch['topic']} · {ch['schema_name'] or ch['message_encoding']} · "
        f"{len(ep.frames)} 帧 @ {ep.fps_pose:.0f} Hz）"
    )
    if "mcap" not in ep.tags:
        ep.tags.append("mcap")
    return ep
