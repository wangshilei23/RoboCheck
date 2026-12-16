"""End-to-end tests for micro-glitch detection, universal folder loaders,
100-episode safety cap, resumable pause/resume batch queue, and local HTTP API.
"""

from __future__ import annotations

import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from robocheck.alignment import quat_mul_xyzw, solve_hand_eye_extrinsic
from robocheck.analyzer import analyze_episode
from robocheck.batch import BatchQueueManager
from robocheck.loaders.discovery import DEFAULT_MAX_EPISODES, discover_directory, load_discovered_episode
from robocheck.mock_gen import build_demo_tracking_faults
from robocheck.schema import Episode, Frame
from robocheck.server import create_server


REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_clean_csv(path: Path, n: int = 40, time_scale: float = 1.0, pos_scale: float = 1.0, glitch: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["timestamp,pos_x,pos_y,pos_z,qx,qy,qz,qw,gripper_mm"]
    for i in range(n):
        t = (i / 60.0) * time_scale
        x = (0.35 + 0.08 * math.sin(i * 0.1)) * pos_scale
        y = (0.08 * math.cos(i * 0.1)) * pos_scale
        z = 0.25 * pos_scale
        if glitch and i in (18, 19):
            x += 0.015 * pos_scale
        lines.append(f"{t:.6f},{x:.6f},{y:.6f},{z:.6f},0,0,0,1,42.0")
    path.write_text("\n".join(lines), encoding="utf-8")


def _euler_deg_to_quat_xyzw(rx_deg: float, ry_deg: float, rz_deg: float):
    r = math.radians(rx_deg) * 0.5
    p = math.radians(ry_deg) * 0.5
    y = math.radians(rz_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    return [qx / n, qy / n, qz / n, qw / n]


def _quat_angle_deg(q1, q2) -> float:
    dot = abs(sum(a * b for a, b in zip(q1, q2)))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, dot))))


class TestHandEyeExtrinsicCalibration(unittest.TestCase):
    def test_ax_xb_hand_eye_extrinsic_recovery(self):
        """Verify AX=XB recovers arbitrary 3D hardware extrinsic independent of room yaw or frame-0 hand tilt."""
        q_world = _euler_deg_to_quat_xyzw(35.0, -70.0, 125.0)
        q_ext_true = _euler_deg_to_quat_xyzw(90.0, -45.0, 130.0)
        q_ext_inv = [-q_ext_true[0], -q_ext_true[1], -q_ext_true[2], q_ext_true[3]]

        q_umi_list = [
            _euler_deg_to_quat_xyzw(
                38.0 * math.sin(i * 0.09) + 12.0,
                32.0 * math.cos(i * 0.07) - 18.0,
                48.0 * math.sin(i * 0.05 + 0.4),
            )
            for i in range(160)
        ]
        q0_inv = [-q_umi_list[0][0], -q_umi_list[0][1], -q_umi_list[0][2], q_umi_list[0][3]]

        raw_quats = [quat_mul_xyzw(quat_mul_xyzw(q_world, qu), q_ext_inv) for qu in q_umi_list]
        merged_quats = [quat_mul_xyzw(q0_inv, qu) for qu in q_umi_list]

        solved = solve_hand_eye_extrinsic(raw_quats, merged_quats)
        self.assertIsNotNone(solved)
        self.assertLess(solved["residual_deg"], 0.05)
        self.assertLess(_quat_angle_deg(solved["quat_xyzw"], q_ext_true), 0.05)

        # Applying q_ext to raw_quats must exactly recover world-space UMI gripper orientation
        for qr, qu in zip(raw_quats[::20], q_umi_list[::20]):
            expected_world_umi = quat_mul_xyzw(q_world, qu)
            recovered = quat_mul_xyzw(qr, solved["quat_xyzw"])
            self.assertLess(_quat_angle_deg(recovered, expected_world_umi), 0.05)


class TestMicroGlitchDetection(unittest.TestCase):
    def test_fast_smooth_human_motion_does_not_false_alarm_glitch(self):
        # Fast smooth human sweep (~1.05 m/s peak, smooth cosine profile, zero micro-glitch)
        frames = []
        for i in range(180):
            t = i / 60.0
            u = t / 3.0
            x = 0.36 + 0.12 * math.sin(math.pi * u)
            y = -0.22 + 0.44 * (0.5 - 0.5 * math.cos(math.pi * u))
            z = 0.24 + 0.08 * math.sin(2.0 * math.pi * u)
            frames.append(Frame(t=t, pos=[x, y, z], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=45.0))
        ep = Episode(episode_id="fast_human", title="Fast Human", description="", fps_pose=60.0, frames=frames)
        report = analyze_episode(ep)
        rules = {e.rule for e in report.events}
        self.assertNotIn("micro_glitch", rules)
        self.assertNotIn("position_jump", rules)
        self.assertEqual(report.verdict, "PASS")

    def test_14mm_two_frame_micro_glitch_detected_cleanly(self):
        ep = build_demo_tracking_faults()
        report = analyze_episode(ep)
        glitches = [e for e in report.events if e.rule == "micro_glitch"]
        self.assertGreaterEqual(len(glitches), 1)
        self.assertTrue(any(0.80 <= e.t_start <= 0.92 for e in glitches))


class TestUniversalLoadersAndCap(unittest.TestCase):
    def test_recursive_discovery_pairs_mixed_formats_and_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Session 1: CSV with microsecond timestamps & millimeter coords + MP4
            s1 = root / "task_a" / "session_001"
            _write_clean_csv(s1 / "pose.csv", n=45, time_scale=1e6, pos_scale=1000.0)
            (s1 / "camera.mp4").write_bytes(b"fake-mp4-bytes")

            # Session 2: Generic JSONL + sibling video
            s2 = root / "task_a" / "session_002"
            s2.mkdir(parents=True)
            jsonl_lines = [
                json.dumps({"timestamp_ms": i * 16.6667, "pose": {"position": [0.35 + 0.002 * i, 0.0, 0.25], "orientation": [0, 0, 0, 1]}, "gripper": 0.5})
                for i in range(35)
            ]
            (s2 / "track.jsonl").write_text("\n".join(jsonl_lines), encoding="utf-8")
            (s2 / "rgb.avi").write_bytes(b"fake-avi-bytes")

            # Non-trajectory JSON must be skipped
            (root / "manifest.json").write_text('{"info": "skip me"}', encoding="utf-8")

            disc = discover_directory(root)
            self.assertEqual(disc.total_found, 2)
            self.assertFalse(disc.truncated)
            self.assertEqual(len(disc.items), 2)

            # Both should pair videos and auto-normalize timestamps/positions/gripper
            for it in disc.items:
                self.assertIsNotNone(it.video_path)
                ep = load_discovered_episode(it)
                self.assertGreaterEqual(len(ep.frames), 35)
                # Normalized to seconds (< 2s) and meters (< 2m)
                self.assertLess(ep.duration_s, 2.0)
                self.assertLess(ep.frames[0].pos[0], 2.0)

    def test_custom_local_profile_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "profile.local.json").write_text(
                json.dumps({
                    "columns": {"t": "stamp_us", "x": "arm_tx", "y": "arm_ty", "z": "arm_tz"},
                    "time_unit": "us",
                    "pos_unit": "mm",
                }),
                encoding="utf-8",
            )
            csv_path = root / "custom_session" / "pose.csv"
            csv_path.parent.mkdir(parents=True)
            rows = ["stamp_us,arm_tx,arm_ty,arm_tz"] + [
                f"{1700000000000000 + i * 20000},{350 + i},{10},{240}" for i in range(25)
            ]
            csv_path.write_text("\n".join(rows), encoding="utf-8")

            disc = discover_directory(root)
            self.assertEqual(len(disc.items), 1)
            from robocheck.loaders.parsers import MappingProfile
            prof = MappingProfile.load(root / "profile.local.json")
            ep = load_discovered_episode(disc.items[0], profile=prof)
            self.assertAlmostEqual(ep.frames[0].t, 0.0, places=4)
            self.assertAlmostEqual(ep.frames[0].pos[0], 0.35, places=3)

    def test_safety_cap_100_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(115):
                _write_clean_csv(root / f"ep_{i:03d}.csv", n=10)
            disc = discover_directory(root, max_episodes=DEFAULT_MAX_EPISODES)
            self.assertEqual(disc.total_found, 115)
            self.assertEqual(disc.loaded_count, 100)
            self.assertTrue(disc.truncated)

    def test_dual_hand_multimodal_tum_session_assembly(self):
        """Verify layered dual-hand TUM session collapses into 2 clean episodes (not 27 junk files)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess = root / "dual_demo_001"
            (sess / "Metadata").mkdir(parents=True)
            (sess / "Metadata" / "ui_backend_metadata.json").write_text('{"id": 1}', encoding="utf-8")

            t0 = 1796210817.709812
            for hand, inject_glitch in (("left_hand", False), ("right_hand", True)):
                hdir = sess / hand
                (hdir / "Metadata").mkdir(parents=True)
                (hdir / "Metadata" / "metadata.json").write_text('{"hand": "' + hand + '"}', encoding="utf-8")
                (hdir / "Metadata" / "pc_metadata.json").write_text('{"pc": true}', encoding="utf-8")
                (hdir / "Metadata" / "pc_joint_metadata.json").write_text('{"joint": true}', encoding="utf-8")

                # RGB_Images with video.mp4 + timestamps.csv
                (hdir / "RGB_Images").mkdir(parents=True)
                (hdir / "RGB_Images" / "video.mp4").write_bytes(b"mp4-placeholder")
                (hdir / "RGB_Images" / "timestamps.csv").write_text("frame,ts\n0,1796210817.71\n", encoding="utf-8")

                # Clamp_Data with clamp_data_tum.txt (50Hz, 91.7mm) + clamp_timebase.csv
                (hdir / "Clamp_Data").mkdir(parents=True)
                clamp_lines = [f"{t0 + i * 0.02:.9f} {91.7 - 0.5 * math.sin(i * 0.2):.4f}" for i in range(100)]
                (hdir / "Clamp_Data" / "clamp_data_tum.txt").write_text("\n".join(clamp_lines), encoding="utf-8")
                (hdir / "Clamp_Data" / "clamp_timebase.csv").write_text(
                    "sample_id,timestamp_ns,monotonic_ns,value\n0,1796210817710000000,1000,91.7\n",
                    encoding="utf-8",
                )

                # Merged_Trajectory with BOTH merged_trajectory.txt (200Hz origin-zeroed) AND raw_vive_pose.txt
                (hdir / "Merged_Trajectory").mkdir(parents=True)
                q_ext_true = _euler_deg_to_quat_xyzw(-90.0, 0.0, -90.0)
                q_ext_inv = [-q_ext_true[0], -q_ext_true[1], -q_ext_true[2], q_ext_true[3]]
                q_world = _euler_deg_to_quat_xyzw(-90.0, 0.0, 25.0)
                q_umi_0 = _euler_deg_to_quat_xyzw(15.0, -10.0, 5.0)
                q_umi_0_inv = [-q_umi_0[0], -q_umi_0[1], -q_umi_0[2], q_umi_0[3]]

                tum_lines = []
                raw_lines = []
                for i in range(400):  # 2.0s @ 200Hz
                    t = t0 + i * 0.005
                    x = -0.001 + 0.12 * math.sin(i * 0.015)
                    y = -0.001 + 0.08 * (1.0 - math.cos(i * 0.015))
                    z = 0.0009 + 0.05 * math.sin(i * 0.02)
                    if inject_glitch and i in (160, 161):
                        x += 0.014  # 14mm optical tracking micro-glitch
                    q_umi = _euler_deg_to_quat_xyzw(
                        15.0 + 25.0 * math.sin(i * 0.02),
                        -10.0 + 20.0 * math.sin(i * 0.017),
                        5.0 + 30.0 * math.sin(i * 0.013),
                    )
                    qm = quat_mul_xyzw(q_umi_0_inv, q_umi)
                    qr = quat_mul_xyzw(quat_mul_xyzw(q_world, q_umi), q_ext_inv)
                    tum_lines.append(
                        f"{t:.9f} {x:.9f} {y:.9f} {z:.9f} {qm[0]:.6f} {qm[1]:.6f} {qm[2]:.6f} {qm[3]:.6f}"
                    )
                    raw_lines.append(
                        f"{t:.9f} {x + 0.5:.9f} {y - 0.8:.9f} {z - 1.2:.9f} {qr[0]:.6f} {qr[1]:.6f} {qr[2]:.6f} {qr[3]:.6f}"
                    )
                (hdir / "Merged_Trajectory" / "merged_trajectory.txt").write_text("\n".join(tum_lines), encoding="utf-8")
                (hdir / "Merged_Trajectory" / "raw_vive_pose.txt").write_text("\n".join(raw_lines), encoding="utf-8")

            disc = discover_directory(root)
            # Must merge sibling left_hand + right_hand into EXACTLY 1 dual-arm episode (zero junk!)
            self.assertEqual(disc.total_found, 1)
            self.assertEqual(len(disc.items), 1)

            dual_item = disc.items[0]
            self.assertTrue(dual_item.is_dual_arm)
            self.assertEqual(dual_item.format, "tum")
            self.assertTrue(dual_item.pose_path.endswith("merged_trajectory.txt"))
            self.assertIsNotNone(dual_item.raw_pose_path)
            self.assertTrue(dual_item.raw_pose_path.endswith("raw_vive_pose.txt"))
            self.assertIsNotNone(dual_item.secondary_pose_path)
            self.assertIsNotNone(dual_item.secondary_raw_pose_path)
            self.assertTrue(dual_item.video_path.endswith("video.mp4"))
            self.assertTrue(dual_item.secondary_video_path.endswith("video.mp4"))
            self.assertTrue(dual_item.gripper_path.endswith("clamp_data_tum.txt"))
            self.assertTrue(dual_item.secondary_gripper_path.endswith("clamp_data_tum.txt"))

            # Verify raw pose source loads true non-zero world initial coordinates + auto AX=XB extrinsic
            ep_raw = load_discovered_episode(dual_item, pose_source="raw")
            self.assertGreater(abs(ep_raw.frames[0].pos[2]), 0.5)
            self.assertFalse(ep_raw.workspace.workspace_check_enabled)
            self.assertIn("AX=XB", ep_raw.description)
            expected_q0 = quat_mul_xyzw(
                _euler_deg_to_quat_xyzw(-90.0, 0.0, 25.0),
                _euler_deg_to_quat_xyzw(15.0, -10.0, 5.0),
            )
            self.assertLess(_quat_angle_deg(ep_raw.frames[0].quat, expected_q0), 0.1)
            self.assertLess(_quat_angle_deg(ep_raw.secondary_frames[0].quat, expected_q0), 0.1)

            ep_dual = load_discovered_episode(dual_item, pose_source="merged")
            self.assertTrue(ep_dual.is_dual_arm)
            self.assertEqual(len(ep_dual.frames), 400)
            self.assertEqual(len(ep_dual.secondary_frames), 400)
            self.assertAlmostEqual(ep_dual.fps_pose, 200.0, delta=2.0)
            self.assertAlmostEqual(ep_dual.frames[0].gripper_mm, 91.7, delta=0.5)
            self.assertFalse(ep_dual.workspace.workspace_check_enabled)

            rep = analyze_episode(ep_dual, enable_visual_verify=False)
            # Left arm is clean; right arm has the injected 14mm micro-glitch tagged [右手]
            glitches = [e for e in rep.events if e.rule == "micro_glitch"]
            self.assertEqual(len(glitches), 1)
            self.assertEqual(glitches[0].arm, "right")
            self.assertIn("[右手]", glitches[0].message)

    def test_ego_camera_free_space_no_workspace_or_gripper_false_alarms(self):
        """Gripperless world-coord tracker_node/Merged_Trajectory/ego_pose.txt pairs sibling camera_node/RGB_Center/video.mp4 cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sess_dir = root / "demo_batch" / "ego_demo_001"
            ego_dir = sess_dir / "tracker_node"
            cam_dir = sess_dir / "camera_node" / "RGB_Center"
            (ego_dir / "Merged_Trajectory").mkdir(parents=True)
            cam_dir.mkdir(parents=True)
            # Place .tmp.mp4, raw .avi, and clean video.mp4 in sibling camera node
            (cam_dir / "video.5045.h264.tmp.mp4").write_bytes(b"tmp-incomplete")
            (cam_dir / "video.mjpg.avi").write_bytes(b"raw-mjpg-avi")
            (cam_dir / "video.mp4").write_bytes(b"merged-dual-fisheye-mp4")

            t0 = 1796210817.0
            clean_lines = []
            glitch_lines = []
            for i in range(240):  # 2.0s @ 120Hz walking in world coords far outside 0.72m robot dome
                t = t0 + i / 120.0
                x = 1.40 + 0.45 * math.sin(i * 0.015)
                y = 1.55 + 0.08 * math.sin(i * 0.02)
                z = -1.85 + 0.35 * math.cos(i * 0.012)
                q = _euler_deg_to_quat_xyzw(5.0 * math.sin(i * 0.02), 18.0 * math.sin(i * 0.015), 2.0)
                clean_lines.append(f"{t:.6f} {x:.6f} {y:.6f} {z:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
                gx = x + (0.015 if i in (100, 101) else 0.0)
                glitch_lines.append(f"{t:.6f} {gx:.6f} {y:.6f} {z:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")

            pose_file = ego_dir / "Merged_Trajectory" / "ego_pose.txt"
            pose_file.write_text("\n".join(clean_lines), encoding="utf-8")

            disc = discover_directory(root)
            self.assertEqual(len(disc.items), 1)
            item = disc.items[0]
            self.assertIsNotNone(item.video_path)
            self.assertTrue(item.video_path.replace("\\", "/").endswith("camera_node/RGB_Center/video.mp4"))
            self.assertIsNone(item.gripper_path)

            ep = load_discovered_episode(item)
            self.assertEqual(ep.device_mode, "ego_camera")
            self.assertFalse(ep.has_gripper)
            self.assertFalse(ep.workspace.workspace_check_enabled)

            rep_clean = analyze_episode(ep, enable_visual_verify=False)
            self.assertEqual(rep_clean.verdict, "PASS")
            self.assertEqual(len(rep_clean.events), 0)

            # Now inject a 15mm tracking micro-glitch -> must be caught with zero fence/gripper false alarms
            pose_file.write_text("\n".join(glitch_lines), encoding="utf-8")
            ep_glitch = load_discovered_episode(item)
            rep_glitch = analyze_episode(ep_glitch, enable_visual_verify=False)
            rules = {e.rule for e in rep_glitch.events}
            self.assertIn("micro_glitch", rules)
            self.assertNotIn("workspace_reach_exceeded", rules)
            self.assertNotIn("table_collision", rules)
            self.assertNotIn("gripper_out_of_range", rules)

            # Negative safety check: multi-session parent must NEVER cross-pair session A with session B's video
            root2 = Path(tmp) / "multi"
            _write_clean_csv(root2 / "sess_a" / "pose.csv", n=20)
            _write_clean_csv(root2 / "sess_b" / "pose.csv", n=20)
            (root2 / "sess_b" / "video.mp4").write_bytes(b"sess-b-vid")
            disc2 = discover_directory(root2)
            by_name = {Path(it.pose_path).parent.name: it for it in disc2.items}
            self.assertIsNone(by_name["sess_a"].video_path)
            self.assertIsNotNone(by_name["sess_b"].video_path)

    def test_ffmpeg_visual_pose_cross_verification(self):
        """Real FFmpeg visual cross-check: static video + pose glitch -> confirmed_glitch; black video -> video_black_frame."""
        import subprocess
        from robocheck.mock_gen import _find_ffmpeg
        ffmpeg_exe = _find_ffmpeg()
        if not ffmpeg_exe:
            self.skipTest("ffmpeg unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            static_mp4 = tmp_dir / "static.mp4"
            black_mp4 = tmp_dir / "black.mp4"
            subprocess.run(
                [ffmpeg_exe, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x667788:s=160x90:d=2:r=15",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(static_mp4)],
                check=True,
            )
            subprocess.run(
                [ffmpeg_exe, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:d=2:r=15",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", str(black_mp4)],
                check=True,
            )

            # Build 2s @ 60Hz trajectory with 14mm micro-glitch at t=1.0s
            frames = []
            for i in range(120):
                t = i / 60.0
                x = 0.35 + 0.06 * math.sin(i * 0.08)
                y = 0.05 * math.cos(i * 0.08)
                z = 0.25
                if i in (60, 61):
                    x += 0.014
                frames.append(Frame(t=t, pos=[x, y, z], quat=[0, 0, 0, 1], gripper_mm=45.0))

            ep_static = Episode(
                episode_id="vis_static", title="Static", description="",
                fps_pose=60.0, video_file=str(static_mp4), frames=frames,
            )
            rep_s = analyze_episode(ep_static, enable_visual_verify=True)
            glitches = [e for e in rep_s.events if e.rule == "micro_glitch"]
            self.assertEqual(len(glitches), 1)
            self.assertIsNotNone(glitches[0].visual_check)
            self.assertEqual(glitches[0].visual_check["status"], "confirmed_glitch")
            self.assertEqual(glitches[0].severity, "error")

            ep_black = Episode(
                episode_id="vis_black", title="Black", description="",
                fps_pose=60.0, video_file=str(black_mp4), frames=frames,
            )
            rep_b = analyze_episode(ep_black, enable_visual_verify=True)
            self.assertTrue(any(e.rule == "video_black_frame" for e in rep_b.events))


class TestResumableBatchQueue(unittest.TestCase):
    def test_pause_resume_and_strict_readonly_source_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "raw_dataset"
            cache_dir = Path(tmp) / "cache"
            for i in range(8):
                _write_clean_csv(src_dir / f"sess_{i:02d}" / "pose.csv", n=40, glitch=(i % 3 == 0))

            before_files = sorted(p.relative_to(src_dir).as_posix() for p in src_dir.rglob("*"))

            qm = BatchQueueManager(cache_root=cache_dir)
            qm.step_delay_s = 0.04
            st0 = qm.scan_folder(src_dir, max_episodes=100)
            self.assertEqual(st0["counts"]["pending"], 8)
            self.assertEqual(st0["counts"]["checked"], 0)

            # Start then pause midway
            qm.start()
            time.sleep(0.12)
            st_mid = qm.pause(wait=True)
            self.assertGreater(st_mid["counts"]["checked"], 0)
            self.assertLess(st_mid["counts"]["checked"], 8)
            self.assertEqual(st_mid["counts"]["checked"] + st_mid["counts"]["pending"], 8)

            # Simulate restart with a brand-new BatchQueueManager -> must resume checkpoint!
            qm2 = BatchQueueManager(cache_root=cache_dir)
            st_resumed = qm2.scan_folder(src_dir, max_episodes=100)
            self.assertEqual(st_resumed["counts"]["checked"], st_mid["counts"]["checked"])
            self.assertEqual(st_resumed["counts"]["pending"], st_mid["counts"]["pending"])

            # Finish remaining unchecked items
            qm2.start()
            while qm2.is_running():
                time.sleep(0.02)
            st_done = qm2.get_status()
            self.assertEqual(st_done["counts"]["checked"], 8)
            self.assertEqual(st_done["counts"]["pending"], 0)
            self.assertGreaterEqual(st_done["counts"]["warn"], 2)

            # Verify human review persists
            ep0 = st_done["items"][0]["episode_id"]
            qm2.set_review(ep0, "approved", note="looks good")
            self.assertEqual(qm2.get_status()["counts"]["reviewed"], 1)

            # CRITICAL: verify source directory was NOT touched at all
            after_files = sorted(p.relative_to(src_dir).as_posix() for p in src_dir.rglob("*"))
            self.assertEqual(before_files, after_files)

    def test_dual_arm_single_side_missing_video_flagged_fail(self):
        """Dual-arm session with right video present and left RGB_Images empty must FAIL with missing_video."""
        frames = [
            Frame(t=i / 60.0, pos=[0.0, 0.0, 0.0], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=50.0)
            for i in range(30)
        ]
        ep = Episode(
            episode_id="dual_miss_left_vid",
            title="Dual Miss Left Video",
            description="",
            fps_pose=60.0,
            video_file=None,
            secondary_video_file="right_hand/RGB_Images/video.mp4",
            is_dual_arm=True,
            device_mode="handheld_umi",
            frames=frames,
            secondary_frames=frames,
        )
        ep.workspace.workspace_check_enabled = False
        rep = analyze_episode(ep, enable_visual_verify=False)
        self.assertEqual(rep.verdict, "FAIL")
        mv = [e for e in rep.events if e.rule == "missing_video"]
        self.assertEqual(len(mv), 1)
        self.assertEqual(mv[0].arm, "left")
        self.assertIn("视频文件缺失", mv[0].message)

    def test_batch_video_completeness_flags_outlier_without_false_alarm_on_pose_only(self):
        """In a video-paired batch (3/4 have videos), the 1 session missing video must FAIL with missing_video."""
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "video_batch"
            cache_dir = Path(tmp) / "cache"
            for i in range(4):
                sdir = src_dir / f"sess_{i:02d}"
                _write_clean_csv(sdir / "pose.csv", n=30)
                if i < 3:
                    (sdir / "video.mp4").write_bytes(b"mp4-stub")

            qm = BatchQueueManager(cache_root=cache_dir)
            qm.enable_visual_verify = False
            qm.scan_folder(src_dir, max_episodes=100)
            qm.start()
            while qm.is_running():
                time.sleep(0.02)
            st = qm.get_status()
            by_id = {it["episode_id"]: it for it in st["items"]}
            self.assertEqual(by_id["sess_03"]["verdict"], "FAIL")
            self.assertIn("missing_video", by_id["sess_03"]["top_issues"])
            self.assertEqual(by_id["sess_00"]["verdict"], "PASS")


class TestLocalHttpServer(unittest.TestCase):
    def test_end_to_end_server_api_and_video_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_server(
                host="127.0.0.1",
                port=0,
                root_dir=REPO_ROOT / "web" / "demos",
                max_episodes=100,
                cache_root=Path(tmp) / "cache",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Health & static JS no-store header
                with urlopen(f"{base}/api/health") as r:
                    health = json.loads(r.read().decode("utf-8"))
                self.assertTrue(health["ok"])
                self.assertEqual(health["mode"], "local")
                with urlopen(f"{base}/js/app.js") as r:
                    self.assertIn("no-store", r.headers.get("Cache-Control", ""))

                # 2. Start batch on pre-scanned demos & wait
                req = Request(f"{base}/api/batch/start", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(req) as r:
                    json.loads(r.read().decode("utf-8"))
                for _ in range(160):
                    with urlopen(f"{base}/api/batch/status") as r:
                        st = json.loads(r.read().decode("utf-8"))
                    if not st["running"] and st["counts"]["pending"] == 0:
                        break
                    time.sleep(0.05)
                self.assertEqual(st["counts"]["total"], 3, msg=str(st["counts"]))
                self.assertEqual(st["counts"]["done"], 3, msg=str(st["counts"]))

                # 3. Load full episode via API
                with urlopen(f"{base}/api/episode?id=demo_02_tracking_faults") as r:
                    ep = json.loads(r.read().decode("utf-8"))
                self.assertEqual(ep["episode_id"], "demo_02_tracking_faults")
                self.assertIn("/api/video?id=demo_02_tracking_faults", ep["video_url"])

                # 4. Byte-range video streaming (206 Partial Content)
                vreq = Request(f"{base}{ep['video_url']}", headers={"Range": "bytes=0-1023"})
                with urlopen(vreq) as r:
                    self.assertEqual(r.status, 206)
                    chunk = r.read()
                self.assertEqual(len(chunk), 1024)

                # 5. Persistent Device Rig API (config + model upload + asset fetch)
                import base64
                cfg_req = Request(
                    f"{base}/api/device_rig/config",
                    data=json.dumps({
                        "world_up": "y_up",
                        "rot_deg": [0, 90, 180],
                        "scale": 1.25,
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(cfg_req) as r:
                    saved = json.loads(r.read().decode("utf-8"))
                self.assertEqual(saved["world_up"], "y_up")
                self.assertEqual(saved["pose_source"], "raw")
                self.assertEqual(saved["rot_deg"], [0.0, 90.0, 180.0])

                stl_b64 = base64.b64encode(b"solid test\nendsolid test\n").decode("ascii")
                up_req = Request(
                    f"{base}/api/device_rig/upload_model",
                    data=json.dumps({"filename": "umi_custom.stl", "data_b64": stl_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(up_req) as r:
                    up_res = json.loads(r.read().decode("utf-8"))
                self.assertEqual(up_res["model_type"], "custom_mesh")
                self.assertEqual(up_res["custom_model_name"], "umi_custom.stl")

                with urlopen(f"{base}{up_res['custom_model_url']}") as r:
                    self.assertIn(b"solid test", r.read())

                # Simulate server restart: brand-new DeviceRigStore on same cache dir must keep everything!
                from robocheck.device_rig import DeviceRigStore
                restarted = DeviceRigStore(Path(tmp) / "cache").to_public_payload()
                self.assertEqual(restarted["model_type"], "custom_mesh")
                self.assertEqual(restarted["world_up"], "y_up")
                self.assertEqual(restarted["rot_deg"], [0.0, 90.0, 180.0])
                self.assertEqual(restarted["pose_source"], "raw")
                self.assertEqual(restarted["custom_model_name"], "umi_custom.stl")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
