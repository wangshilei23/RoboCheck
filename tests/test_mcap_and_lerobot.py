"""Tests for pure-stdlib ROS2 `.mcap` loader and complete LeRobot v2/v3 dataset loader."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import List, Tuple

from robocheck.analyzer import analyze_episode
from robocheck.batch import BatchQueueManager
from robocheck.loaders.discovery import discover_directory, load_discovered_episode
from robocheck.loaders.mcap_loader import MCAP_MAGIC, is_mcap_file, load_mcap_episode


def _mcap_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _mcap_rec(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def _cdr_pose_stamped(t_sec: float, pos: List[float], quat: List[float], frame_id: str = "base_link") -> bytes:
    sec = int(t_sec)
    nsec = int(round((t_sec - sec) * 1e9))
    fb = frame_id.encode("utf-8") + b"\x00"
    payload = bytearray()
    payload.extend(struct.pack("<iII", sec, nsec, len(fb)))
    payload.extend(fb)
    # CDR1 8-byte alignment for float64 relative to payload start
    rem = len(payload) % 8
    if rem:
        payload.extend(b"\x00" * (8 - rem))
    payload.extend(struct.pack("<7d", pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]))
    return b"\x00\x01\x00\x00" + bytes(payload)


def _cdr_float64(val: float) -> bytes:
    return b"\x00\x01\x00\x00" + struct.pack("<d", val)


def _write_test_mcap(
    path: Path,
    schemas: List[Tuple[int, str, str]],
    channels: List[Tuple[int, int, str, str]],
    messages: List[Tuple[int, int, bytes]],
    compress: str = "",
) -> None:
    """Write a spec-compliant MCAP v0 file (uncompressed or zlib chunked)."""
    inner = bytearray()
    for sid, name, enc in schemas:
        body = struct.pack("<H", sid) + _mcap_str(name) + _mcap_str(enc) + struct.pack("<I", 0)
        inner.extend(_mcap_rec(0x03, body))
    for cid, sid, topic, menc in channels:
        body = struct.pack("<HH", cid, sid) + _mcap_str(topic) + _mcap_str(menc) + struct.pack("<I", 0)
        inner.extend(_mcap_rec(0x04, body))
    for seq, (cid, log_ns, data) in enumerate(messages):
        body = struct.pack("<HIQQ", cid, seq, log_ns, log_ns) + data
        inner.extend(_mcap_rec(0x05, body))

    out = bytearray(MCAP_MAGIC)
    out.extend(_mcap_rec(0x01, _mcap_str("ros2") + _mcap_str("robocheck-test")))
    if compress == "zlib":
        comp_bytes = zlib.compress(bytes(inner))
        chunk_body = (
            struct.pack("<QQQI", 0, 0, len(inner), 0)
            + _mcap_str("zlib")
            + struct.pack("<I", len(comp_bytes))
            + comp_bytes
        )
        out.extend(_mcap_rec(0x06, chunk_body))
    else:
        out.extend(inner)
    out.extend(_mcap_rec(0x0C, struct.pack("<I", 0)))
    out.extend(_mcap_rec(0x02, struct.pack("<QQI", 0, 0, 0)))
    out.extend(MCAP_MAGIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


class TestROS2McapLoader(unittest.TestCase):
    def test_single_arm_cdr_zlib_mcap_with_gripper_and_jump(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcap_path = root / "ros_ep_01" / "recording.mcap"
            schemas = [
                (1, "geometry_msgs/msg/PoseStamped", "ros2msg"),
                (2, "std_msgs/msg/Float64", "ros2msg"),
            ]
            channels = [
                (1, 1, "/robot/eef_pose", "cdr"),
                (2, 2, "/robot/gripper_width", "cdr"),
            ]
            msgs = []
            t0 = 1700000000.0
            for i in range(60):
                t = t0 + i / 60.0
                ns = int(t * 1e9)
                x = 0.35 + 0.06 * math.sin(i * 0.1) + (0.18 if i == 30 else 0.0)
                y = 0.05 * math.cos(i * 0.1)
                z = 0.25
                msgs.append((1, ns, _cdr_pose_stamped(t, [x, y, z], [0.0, 0.0, 0.0, 1.0])))
                if i % 2 == 0:
                    msgs.append((2, ns, _cdr_float64(0.05)))  # 50mm in meters

            _write_test_mcap(mcap_path, schemas, channels, msgs, compress="zlib")
            self.assertTrue(is_mcap_file(mcap_path))

            disc = discover_directory(root)
            self.assertEqual(disc.total_found, 1)
            self.assertEqual(disc.items[0].format, "mcap")

            ep = load_discovered_episode(disc.items[0])
            self.assertEqual(ep.source_format, "mcap")
            self.assertEqual(len(ep.frames), 60)
            self.assertTrue(ep.has_gripper)
            self.assertAlmostEqual(ep.frames[10].gripper_mm, 50.0, places=1)

            rep = analyze_episode(ep, enable_visual_verify=False)
            self.assertEqual(rep.verdict, "FAIL")
            self.assertIn("position_jump", {e.rule for e in rep.events})

    def test_dual_arm_cdr_mcap_auto_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mcap_path = Path(td) / "dual_arms.mcap"
            schemas = [(1, "geometry_msgs/msg/PoseStamped", "ros2msg")]
            channels = [
                (1, 1, "/left_arm/ee_pose", "cdr"),
                (2, 1, "/right_arm/ee_pose", "cdr"),
            ]
            msgs = []
            t0 = 1700000100.0
            for i in range(40):
                t = t0 + i / 50.0
                ns = int(t * 1e9)
                msgs.append((1, ns, _cdr_pose_stamped(t, [0.3, 0.2, 0.25], [0.0, 0.0, 0.0, 1.0])))
                msgs.append((2, ns, _cdr_pose_stamped(t, [0.3, -0.2, 0.25], [0.0, 0.0, 0.0, 1.0])))
            _write_test_mcap(mcap_path, schemas, channels, msgs, compress="")

            ep = load_mcap_episode(mcap_path)
            self.assertTrue(ep.is_dual_arm)
            self.assertEqual(len(ep.frames), 40)
            self.assertEqual(len(ep.secondary_frames), 40)
            self.assertEqual(ep.primary_label, "/left_arm/ee_pose")
            self.assertEqual(ep.secondary_label, "/right_arm/ee_pose")


class TestLeRobotV2V3Loader(unittest.TestCase):
    def test_lerobot_v2_dataset_discovery_dual_camera_and_batch_qa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "aloha_demo_v2"
            (ds / "meta").mkdir(parents=True)
            (ds / "data" / "chunk-000").mkdir(parents=True)
            (ds / "videos" / "chunk-000" / "observation.images.left").mkdir(parents=True)
            (ds / "videos" / "chunk-000" / "observation.images.right").mkdir(parents=True)

            info = {
                "codebase_version": "v2.1",
                "robot_type": "aloha_bimanual",
                "fps": 30,
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.jsonl",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [14]},
                    "observation.images.left": {"dtype": "video"},
                    "observation.images.right": {"dtype": "video"},
                },
            }
            (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
            ep_meta_lines = [
                json.dumps({"episode_index": 0, "tasks": ["pick cup"], "length": 45}),
                json.dumps({"episode_index": 1, "tasks": ["pour water"], "length": 45}),
            ]
            (ds / "meta" / "episodes.jsonl").write_text("\n".join(ep_meta_lines), encoding="utf-8")

            for ep_idx in (0, 1):
                rows = []
                for i in range(45):
                    t = i / 30.0
                    st = [
                        0.30 + 0.04 * math.sin(i * 0.1), 0.15, 0.25, 0.0, 0.0, 0.0, 0.04,
                        0.30 + 0.04 * math.cos(i * 0.1), -0.15, 0.25, 0.0, 0.0, 0.0, 0.04,
                    ]
                    rows.append(json.dumps({"episode_index": ep_idx, "frame_index": i, "timestamp": t, "observation.state": st}))
                (ds / "data" / "chunk-000" / f"episode_{ep_idx:06d}.jsonl").write_text("\n".join(rows), encoding="utf-8")
                (ds / "videos" / "chunk-000" / "observation.images.left" / f"episode_{ep_idx:06d}.mp4").write_bytes(b"fake-left-mp4")
                (ds / "videos" / "chunk-000" / "observation.images.right" / f"episode_{ep_idx:06d}.mp4").write_bytes(b"fake-right-mp4")

            disc = discover_directory(root)
            # Must discover exactly 2 LeRobot episodes and ZERO duplicate pure-video items
            self.assertEqual(disc.total_found, 2)
            for it in disc.items:
                self.assertEqual(it.format, "lerobot")
                self.assertEqual(it.media_type, "pose")
                self.assertIsNotNone(it.video_path)
                self.assertIsNotNone(it.secondary_video_path)

            ep0 = load_discovered_episode(disc.items[0])
            self.assertEqual(ep0.source_format, "lerobot-v2")
            self.assertTrue(ep0.is_dual_arm)
            self.assertEqual(len(ep0.frames), 45)
            self.assertEqual(len(ep0.secondary_frames), 45)

            qm = BatchQueueManager(cache_root=root / "cache")
            qm.enable_visual_verify = False
            qm.scan_folder(root)
            for eid in list(qm.order):
                rec = qm.inspect_one(eid)
                self.assertEqual(rec["status"], "DONE")
                self.assertEqual(rec["verdict"], "PASS")

    def test_lerobot_v3_sharded_multi_episode_slicing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "pusht_v3"
            (ds / "meta").mkdir(parents=True)
            (ds / "data" / "chunk-000").mkdir(parents=True)
            (ds / "videos" / "observation.images.top" / "chunk-000").mkdir(parents=True)

            info = {
                "codebase_version": "v3.0",
                "robot_type": "franka",
                "fps": 20,
                "chunks_size": 1000,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.jsonl",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
                "features": {
                    "observation.state": {"dtype": "float32", "shape": [8]},
                    "observation.images.top": {"dtype": "video"},
                },
            }
            (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

            # Single sharded file holding 3 distinct episodes (episode_index = 0, 1, 2)
            all_rows = []
            ep_metas = []
            for ep_idx, n_fr in ((0, 25), (1, 30), (2, 35)):
                ep_metas.append(json.dumps({
                    "episode_index": ep_idx,
                    "length": n_fr,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    "videos/observation.images.top/chunk_index": 0,
                    "videos/observation.images.top/file_index": 0,
                }))
                for i in range(n_fr):
                    all_rows.append(json.dumps({
                        "episode_index": ep_idx,
                        "frame_index": i,
                        "timestamp": i / 20.0,
                        "observation.state": [0.35 + 0.01 * ep_idx, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0, 0.04],
                    }))
            (ds / "meta" / "episodes.jsonl").write_text("\n".join(ep_metas), encoding="utf-8")
            (ds / "data" / "chunk-000" / "file-000.jsonl").write_text("\n".join(all_rows), encoding="utf-8")
            (ds / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4").write_bytes(b"fake-v3-mp4")

            disc = discover_directory(ds)
            self.assertEqual(disc.total_found, 3)
            lengths = [len(load_discovered_episode(it).frames) for it in disc.items]
            self.assertEqual(lengths, [25, 30, 35])
            self.assertEqual(load_discovered_episode(disc.items[0]).source_format, "lerobot-v3")


if __name__ == "__main__":
    unittest.main()
