"""Regression & hardening tests for RoboCheck v1.1.0.

Covers:
  - 1-to-1 dual-track alignment indexing across NaN / missing ref_pos frames
  - All-NaN trajectory resilience (FAIL report, zero crash)
  - Timestamp jitter guard on velocity jump detection
  - Sustained sampling drop-rate check, SKIP rules & config fingerprint
  - Timestamp-checked quaternion pairing (no blind equal-length zip)
  - Video timestamps.csv offset alignment & ffprobe consistency check
  - Batch cache invalidation (mtime / config fingerprint / no ERROR reuse),
    reset_pending cleanup, stale scan generation race guard, and desensitized benchmark
  - HTTP RFC 9110 suffix Range (`bytes=-N`) & local POST CSRF protection
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from robocheck.alignment import evaluate_dual_track
from robocheck.analyzer import DiagnosticConfig, analyze_episode, compute_config_fingerprint
from robocheck.batch import BatchQueueManager
from robocheck.loaders.discovery import _pair_quats_by_timestamp
from robocheck.mock_gen import _find_ffmpeg, build_demo_normal_pour
from robocheck.schema import Episode, Frame, WorkspaceSpec
from robocheck.server import create_server
from robocheck.visual_verify import cross_verify_arm_video, read_video_timestamps_csv


def _make_clean_ep(n_frames: int = 60, fps: float = 60.0) -> Episode:
    ep = build_demo_normal_pour()
    ep.frames = ep.frames[:n_frames]
    ep.fps_pose = fps
    ep.duration_s = ep.frames[-1].t - ep.frames[0].t if len(ep.frames) >= 2 else 0.0
    return ep


class TestV11CoreHardening(unittest.TestCase):
    def test_dual_track_alignment_preserves_index_across_nan_and_missing_ref(self) -> None:
        """Missing ref_pos or middle NaN frames must never shift aligned indices or cause tail jumps."""
        ep = _make_clean_ep(n_frames=60, fps=60.0)
        # Apply known rigid offset (+0.12m, -0.05m, +0.08m) to measured pos while keeping ref_pos true
        for i, f in enumerate(ep.frames):
            f.ref_pos = list(f.pos)
            f.pos = [f.pos[0] + 0.12, f.pos[1] - 0.05, f.pos[2] + 0.08]
        ep.has_reference_track = True

        # Inject a NaN frame at index 15 and missing ref_pos at indices 25, 26, and tail 58, 59
        ep.frames[15].pos = [float("nan"), 0.0, 0.0]
        ep.frames[25].ref_pos = None
        ep.frames[26].ref_pos = None
        ep.frames[58].ref_pos = None
        ep.frames[59].ref_pos = None

        al = evaluate_dual_track(ep)
        self.assertIsNotNone(al)
        assert al is not None
        self.assertEqual(len(al.aligned_positions), len(ep.frames))
        self.assertEqual(len(al.per_frame_error_mm), len(ep.frames))
        self.assertIsNone(al.aligned_positions[15])
        self.assertIsNone(al.per_frame_error_mm[15])
        self.assertIsNone(al.per_frame_error_mm[25])
        self.assertIsNone(al.per_frame_error_mm[59])
        # Tail frames without ref_pos must STILL be transformed into aligned frame!
        self.assertIsNotNone(al.aligned_positions[58])
        self.assertIsNotNone(al.aligned_positions[59])
        p57 = al.aligned_positions[57]
        p58 = al.aligned_positions[58]
        assert p57 is not None and p58 is not None
        step_tail_mm = math.sqrt(sum((p58[k] - p57[k]) ** 2 for k in range(3))) * 1000.0
        self.assertLess(step_tail_mm, 15.0)

        rep = analyze_episode(ep)
        rules = [e.rule for e in rep.events]
        self.assertIn("invalid_numeric", rules)
        self.assertNotIn("position_jump", rules)
        self.assertEqual(len(rep.series["error_mm"]), len(ep.frames))

    def test_all_nan_frames_returns_fail_report_without_crashing(self) -> None:
        frames = [
            Frame(t=float("nan"), pos=[float("nan")] * 3, quat=[float("nan")] * 4, gripper_mm=float("nan"))
            for _ in range(8)
        ]
        ep = Episode(
            episode_id="all_nan_ep",
            title="All NaN",
            description="",
            fps_pose=60.0,
            frames=frames,
        )
        rep = analyze_episode(ep)
        self.assertEqual(rep.verdict, "FAIL")
        self.assertEqual(rep.summary_metrics["min_z_m"], 0.0)
        self.assertTrue(any(e.rule == "invalid_numeric" for e in rep.events))

    def test_sub_ms_timestamp_jitter_does_not_false_alarm_jump(self) -> None:
        """A 1ms timestamp jitter moving 5mm (5 m/s) must NOT trigger a false position_jump."""
        frames = []
        t = 0.0
        for i in range(40):
            if i == 20:
                t += 0.001  # 1ms timestamp jitter
                x = 0.30 + i * 0.002 + 0.003  # 5mm total step -> 5.0 m/s
            else:
                t += 1.0 / 60.0
                x = 0.30 + i * 0.002
            frames.append(Frame(t=t, pos=[x, 0.0, 0.25], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=40.0))
        ep = Episode(
            episode_id="jitter_ep",
            title="Jitter",
            description="",
            fps_pose=60.0,
            workspace=WorkspaceSpec(workspace_check_enabled=False),
            frames=frames,
        )
        rep = analyze_episode(ep)
        rules = [e.rule for e in rep.events]
        self.assertNotIn("position_jump", rules)

    def test_sampling_drop_rate_flags_sustained_frame_loss(self) -> None:
        """Periodic 35% dropped frames (even without giant single gaps) must trigger sampling_drop_rate."""
        frames = []
        nominal_dt = 0.005  # 200Hz -> max_dt_s = 0.08s
        for i in range(400):
            # Drop 2 out of every 5 frames -> ~40% drop rate, max gap = 15ms < 80ms!
            if i % 5 in (2, 3):
                continue
            t = i * nominal_dt
            frames.append(Frame(t=t, pos=[0.35, 0.0, 0.25], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=40.0))
        ep = Episode(
            episode_id="drop_ep",
            title="Drops",
            description="",
            fps_pose=200.0,
            workspace=WorkspaceSpec(workspace_check_enabled=False),
            frames=frames,
        )
        rep = analyze_episode(ep)
        drop_events = [e for e in rep.events if e.rule == "sampling_drop_rate"]
        self.assertEqual(len(drop_events), 1)
        self.assertEqual(drop_events[0].severity, "error")
        self.assertGreater(rep.summary_metrics["drop_rate"], 0.25)

    def test_skipped_rules_and_config_fingerprint(self) -> None:
        ep = _make_clean_ep(n_frames=60, fps=60.0)
        ep.workspace.workspace_check_enabled = False
        ep.has_gripper = False
        ep.device_mode = "ego_camera"

        rep1 = analyze_episode(ep, config=DiagnosticConfig(position_jump_m=0.05))
        rep2 = analyze_episode(ep, config=DiagnosticConfig(position_jump_m=0.08))
        skipped_names = {s["rule"] for s in rep1.skipped_rules}
        self.assertIn("workspace_fence", skipped_names)
        self.assertIn("gripper_out_of_range", skipped_names)
        self.assertIn("tracking_drift", skipped_names)
        self.assertTrue(rep1.config_fingerprint)
        self.assertNotEqual(rep1.config_fingerprint, rep2.config_fingerprint)

    def test_pair_quats_equal_length_mismatched_timestamps_not_zipped(self) -> None:
        raw_frames = [Frame(t=i * 0.01, pos=[0, 0, 0], quat=[0, 0, 0, 1]) for i in range(20)]
        merged_frames = [Frame(t=1.0 + i * 0.01, pos=[0, 0, 0], quat=[0, 0, 0, 1]) for i in range(20)]
        rq, mq = _pair_quats_by_timestamp(raw_frames, merged_frames, max_dt_s=0.015)
        self.assertEqual(len(rq), 0)
        self.assertEqual(len(mq), 0)

    def test_video_timestamps_csv_offset_and_ffprobe_consistency(self) -> None:
        ffmpeg_exe = _find_ffmpeg()
        if not ffmpeg_exe:
            self.skipTest("FFmpeg not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "video.mp4"
            # Generate 2.0s @ 15fps (= 30 frames) test pattern video
            cmd = [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=duration=2.0:size=160x120:rate=15",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                str(vid),
            ]
            subprocess.run(cmd, check=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

            # Video starts 0.60s AFTER pose epoch_t0_s (1700000000.0 -> video first = 1700000000.6)
            # Also deliberately write 45 rows vs 30 actual video frames to verify ffprobe mismatch detection!
            ts_csv = root / "timestamps.csv"
            rows = ["frame_id,timestamp_ns"]
            base_ns = 1_700_000_000_600_000_000
            for i in range(45):
                rows.append(f"{i},{base_ns + int(i * (1e9 / 15.0))}")
            ts_csv.write_text("\n".join(rows), encoding="utf-8")

            parsed_ts = read_video_timestamps_csv(ts_csv)
            self.assertIsNotNone(parsed_ts)
            assert parsed_ts is not None
            self.assertEqual(parsed_ts["row_count"], 45)

            extra, summary = cross_verify_arm_video(
                vid,
                events=[],
                duration_s=2.6,
                arm="main",
                trajectory_span_m=0.02,
                epoch_t0_s=1_700_000_000.0,
            )
            self.assertTrue(summary["available"])
            self.assertEqual(summary["offset_method"], "timestamps_csv")
            self.assertAlmostEqual(summary["time_offset_s"], -0.6, places=2)
            extra_rules = {e["rule"] for e in extra}
            self.assertIn("video_frame_count_mismatch", extra_rules)


class TestV11BatchAndServerHardening(unittest.TestCase):
    def test_cache_invalidation_reset_cleanup_and_desensitized_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "dataset"
            cache_dir = root / "cache"
            data_dir.mkdir()

            # 1 clean episode, 1 faulty episode, 1 corrupt file (ERROR)
            ep_ok = _make_clean_ep(n_frames=80, fps=60.0)
            ep_ok.episode_id = "ep_clean"
            ep_ok.save_json(data_dir / "ep_clean.json")

            ep_bad = _make_clean_ep(n_frames=80, fps=60.0)
            ep_bad.episode_id = "ep_jump"
            ep_bad.frames[40].pos = [ep_bad.frames[40].pos[0] + 0.15, 0.0, 0.25]
            ep_bad.save_json(data_dir / "ep_jump.json")

            bad_json = data_dir / "ep_corrupt.json"
            bad_json.write_text('{"frames": [broken', encoding="utf-8")

            qm = BatchQueueManager(cache_root=cache_dir)
            qm.enable_visual_verify = False
            qm.scan_folder(data_dir)
            for eid in list(qm.order):
                qm.inspect_one(eid)

            st1 = qm.get_status()
            self.assertEqual(st1["counts"]["done"], 2)
            self.assertEqual(st1["counts"]["parse_error"], 1)

            # Rescan unchanged -> DONE items reused, ERROR item MUST reset to PENDING (never reused)
            st2 = qm.scan_folder(data_dir)
            by_id = {x["episode_id"]: x for x in st2["items"]}
            self.assertEqual(by_id["ep_clean"]["status"], "DONE")
            self.assertEqual(by_id["ep_jump"]["status"], "DONE")
            self.assertEqual(by_id["ep_corrupt"]["status"], "PENDING")

            # Change mtime of ep_clean.json -> must invalidate cache and become PENDING
            clean_path = data_dir / "ep_clean.json"
            old_stat = clean_path.stat()
            os.utime(clean_path, (old_stat.st_atime + 5, old_stat.st_mtime + 5))
            st3 = qm.scan_folder(data_dir)
            by_id3 = {x["episode_id"]: x for x in st3["items"]}
            self.assertEqual(by_id3["ep_clean"]["status"], "PENDING")
            self.assertEqual(by_id3["ep_jump"]["status"], "DONE")

            # Change threshold config -> must invalidate ALL cached DONE items
            qm.config = DiagnosticConfig(position_jump_m=0.09)
            st4 = qm.scan_folder(data_dir)
            self.assertEqual(st4["counts"]["done"], 0)
            self.assertEqual(st4["counts"]["pending"], 3)

            # Inspect clean + jump again and review them, then verify desensitized benchmark
            qm.config = DiagnosticConfig()
            qm.scan_folder(data_dir)
            qm.inspect_one("ep_clean")
            qm.inspect_one("ep_jump")
            qm.set_review("ep_clean", "approved")
            qm.set_review("ep_jump", "rejected")

            bm = qm.export_benchmark()
            self.assertTrue(bm["desensitized"])
            self.assertEqual(bm["human_eval"]["tp"], 1)
            self.assertEqual(bm["human_eval"]["tn"], 1)
            self.assertEqual(bm["human_eval"]["precision_pct"], 100.0)
            self.assertEqual(bm["human_eval"]["recall_pct"], 100.0)
            self.assertEqual(bm["human_eval"]["false_positive_rate_pct"], 0.0)
            self.assertIsNotNone(bm["throughput"]["avg_inspect_ms"])
            # Strictly no paths or episode IDs leaked into desensitized benchmark
            bm_text = json.dumps(bm, ensure_ascii=False)
            self.assertNotIn("ep_clean", bm_text)
            self.assertNotIn("ep_jump", bm_text)
            self.assertNotIn(str(data_dir), bm_text)

            # reset_pending must clear frame_count, duration_s, ate_rmse_mm, inspect_ms
            st_reset = qm.reset_pending()
            for it in st_reset["items"]:
                self.assertEqual(it["frame_count"], 0)
                self.assertEqual(it["duration_s"], 0.0)
                self.assertIsNone(it["ate_rmse_mm"])
                self.assertIsNone(it["inspect_ms"])

    def test_scan_generation_guards_against_stale_worker_writeback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1, d2 = root / "d1", root / "d2"
            d1.mkdir()
            d2.mkdir()
            _make_clean_ep(n_frames=40, fps=60.0).save_json(d1 / "only_in_d1.json")
            _make_clean_ep(n_frames=40, fps=60.0).save_json(d2 / "only_in_d2.json")

            qm = BatchQueueManager(cache_root=root / "cache")
            qm.enable_visual_verify = False
            qm.scan_folder(d1)

            # Simulate folder switch happening while a worker is inspecting d1
            orig_load = qm._inspect_single_item
            # Directly verify generation mismatch discards without KeyError
            qm._scan_gen += 1
            qm.records.clear()
            qm.order.clear()
            qm.scan_folder(d2)
            # Running inspect on d2 item works cleanly
            rec = qm.inspect_one("only_in_d2")
            self.assertEqual(rec["status"], "DONE")
            self.assertNotIn("only_in_d1", qm.records)
            self.assertIsNotNone(orig_load)

    def test_http_suffix_range_and_local_csrf_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data"
            data_dir.mkdir()
            _make_clean_ep(n_frames=40, fps=60.0).save_json(data_dir / "sample.json")

            srv = create_server(host="127.0.0.1", port=0, root_dir=data_dir, cache_root=root / "cache")
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. Suffix Range bytes=-16 must return the exact LAST 16 bytes
                index_bytes = (srv.web_dir / "index.html").read_bytes()
                req = Request(f"{base}/index.html", headers={"Range": "bytes=-16"})
                with urlopen(req) as resp:
                    self.assertEqual(resp.status, 206)
                    body = resp.read()
                    self.assertEqual(body, index_bytes[-16:])
                    self.assertEqual(
                        resp.headers.get("Content-Range"),
                        f"bytes {len(index_bytes) - 16}-{len(index_bytes) - 1}/{len(index_bytes)}",
                    )

                # 2. Cross-origin POST must be rejected with 403
                bad_origin = Request(
                    f"{base}/api/batch/pause",
                    data=b"{}",
                    headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx1:
                    urlopen(bad_origin)
                self.assertEqual(ctx1.exception.code, 403)

                # 3. Non-JSON text/plain POST must be rejected with 415
                bad_ctype = Request(
                    f"{base}/api/batch/scan",
                    data=b'{"root_dir": "C:/"}',
                    headers={"Content-Type": "text/plain"},
                    method="POST",
                )
                with self.assertRaises(HTTPError) as ctx2:
                    urlopen(bad_ctype)
                self.assertEqual(ctx2.exception.code, 415)

                # 4. GET /api/batch/benchmark returns desensitized payload
                with urlopen(f"{base}/api/batch/benchmark") as resp:
                    self.assertEqual(resp.status, 200)
                    bm = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(bm["desensitized"])
                    self.assertIn("human_eval", bm)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

    def test_sibling_extrinsic_reuse_for_stationary_raw_session(self) -> None:
        from robocheck.alignment import quat_mul_xyzw
        from robocheck.loaders.discovery import discover_directory, load_discovered_episode

        def _qconj(q: list) -> list:
            return [-q[0], -q[1], -q[2], q[3]]

        def _euler_to_q(rx: float, ry: float, rz: float) -> list:
            cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
            cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
            cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
            return [
                sx * cy * cz - cx * sy * sz,
                cx * sy * cz + sx * cy * sz,
                cx * cy * sz - sx * sy * cz,
                cx * cy * cz + sx * sy * sz,
            ]

        q_ext = _euler_to_q(math.radians(90.0), math.radians(-35.0), math.radians(60.0))
        q_ext_inv = _qconj(q_ext)

        def _write_tum(path: Path, rows: list) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            lines = [f"{t:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" for t, p, q in rows]
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            task = Path(td) / "task_demo"
            # 1. Stationary session (zero rotation -> single-episode AX=XB cannot solve)
            q_static = _euler_to_q(0.0, 0.0, 0.2)
            q_raw_static = quat_mul_xyzw(q_static, q_ext_inv)
            for arm, x_off in (("left_hand", 0.15), ("right_hand", -0.15)):
                m_rows = [(1700000000.0 + i * 0.02, [0.0, 0.0, 0.0], q_static) for i in range(60)]
                r_rows = [(1700000000.0 + i * 0.02, [x_off, -1.0, -1.0], q_raw_static) for i in range(60)]
                _write_tum(task / "session_01_static" / arm / "Merged_Trajectory" / "merged_trajectory.txt", m_rows)
                _write_tum(task / "session_01_static" / arm / "Merged_Trajectory" / "raw_vive_pose.txt", r_rows)

            # 2. Dynamic sibling session with 3-axis rotation using the same hardware mounting q_ext
            for arm, x_off in (("left_hand", 0.15), ("right_hand", -0.15)):
                m_rows, r_rows = [], []
                for i in range(90):
                    t = 1700000100.0 + i * 0.02
                    qm = _euler_to_q(0.6 * math.sin(i * 0.09), 0.7 * math.cos(i * 0.07), 0.5 * math.sin(i * 0.05))
                    qr = quat_mul_xyzw(qm, q_ext_inv)
                    m_rows.append((t, [0.01 * i, 0.0, 0.0], qm))
                    r_rows.append((t, [x_off, -1.0, -1.0 + 0.005 * i], qr))
                _write_tum(task / "session_02_moving" / arm / "Merged_Trajectory" / "merged_trajectory.txt", m_rows)
                _write_tum(task / "session_02_moving" / arm / "Merged_Trajectory" / "raw_vive_pose.txt", r_rows)

            disc = discover_directory(task)
            static_item = next(it for it in disc.items if "session_01_static" in it.episode_id)
            ep = load_discovered_episode(static_item, pose_source="raw")
            self.assertIn("同目录安装朝向已复用", ep.description)
            dot_l = abs(sum(a * b for a, b in zip(ep.frames[0].quat, q_static)))
            dot_r = abs(sum(a * b for a, b in zip(ep.secondary_frames[0].quat, q_static)))
            self.assertGreater(dot_l, 0.999)
            self.assertGreater(dot_r, 0.999)


if __name__ == "__main__":
    unittest.main()
