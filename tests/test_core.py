"""Automated unit tests for RoboCheck schema, SE(3) alignment, and diagnostics.

Compatible with both pure-stdlib `python -m unittest` and `pytest`.
"""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path

from robocheck.alignment import align_se3_rigid, evaluate_dual_track
from robocheck.analyzer import DiagnosticConfig, analyze_episode
from robocheck.mock_gen import (
    build_demo_dual_track,
    build_demo_normal_pour,
    build_demo_tracking_faults,
    euler_xyz_to_quat,
    quat_rotate_vec,
)
from robocheck.schema import Episode, Frame, WorkspaceSpec


REPO_ROOT = Path(__file__).resolve().parent.parent


def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


class TestSchemaAndDemos(unittest.TestCase):
    def test_episode_roundtrip_json(self):
        ep = build_demo_normal_pour()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ep.json"
            ep.save_json(out)
            loaded = Episode.load_json(out)
        self.assertEqual(loaded.episode_id, ep.episode_id)
        self.assertEqual(len(loaded.frames), len(ep.frames))
        self.assertAlmostEqual(loaded.duration_s, ep.duration_s, places=3)
        self.assertEqual(loaded.workspace.max_reach_m, ep.workspace.max_reach_m)

    def test_generated_web_demos_loadable(self):
        demos_dir = REPO_ROOT / "web" / "demos"
        for name in ("demo_01_normal_pour.json", "demo_02_tracking_faults.json", "demo_03_dual_track.json"):
            ep = Episode.load_json(demos_dir / name)
            self.assertGreater(len(ep.frames), 400)


class TestSE3Alignment(unittest.TestCase):
    def test_exact_rigid_recovery_noiseless(self):
        # 3D non-coplanar helix points
        target = [
            [0.3 + 0.2 * math.cos(i * 0.2), 0.25 * math.sin(i * 0.2), 0.1 + 0.015 * i]
            for i in range(40)
        ]
        q_true = euler_xyz_to_quat(math.radians(23.0), math.radians(-17.0), math.radians(41.0))
        t_true = [0.25, -0.18, 0.12]
        # Construct source such that R_true * source + t_true = target => source = R^T (target - t)
        q_inv = [-q_true[0], -q_true[1], -q_true[2], q_true[3]]
        source = [
            quat_rotate_vec(q_inv, [p[0] - t_true[0], p[1] - t_true[1], p[2] - t_true[2]])
            for p in target
        ]

        rot, trans, _ = align_se3_rigid(source, target)
        # Verify proper rotation det(R) = +1
        self.assertAlmostEqual(_det3(rot), 1.0, places=6)
        # Verify exact translation recovery
        for k in range(3):
            self.assertAlmostEqual(trans[k], t_true[k], places=6)
        # Verify sub-micrometer residual error
        max_err_mm = 0.0
        for s, tgt in zip(source, target):
            rp = [
                rot[0][0] * s[0] + rot[0][1] * s[1] + rot[0][2] * s[2] + trans[0],
                rot[1][0] * s[0] + rot[1][1] * s[1] + rot[1][2] * s[2] + trans[1],
                rot[2][0] * s[0] + rot[2][1] * s[1] + rot[2][2] * s[2] + trans[2],
            ]
            err_mm = math.sqrt(sum((a - b) ** 2 for a, b in zip(rp, tgt))) * 1000.0
            max_err_mm = max(max_err_mm, err_mm)
        self.assertLess(max_err_mm, 1e-4)

    def test_large_rotation_175_degrees(self):
        target = [[math.sin(i * 0.3), math.cos(i * 0.5), 0.1 * i] for i in range(25)]
        q_true = euler_xyz_to_quat(0.0, 0.0, math.radians(175.0))
        q_inv = [-q_true[0], -q_true[1], -q_true[2], q_true[3]]
        source = [quat_rotate_vec(q_inv, p) for p in target]
        rot, trans, _ = align_se3_rigid(source, target)
        self.assertAlmostEqual(_det3(rot), 1.0, places=6)
        for s, tgt in zip(source, target):
            rp = [
                rot[0][0] * s[0] + rot[0][1] * s[1] + rot[0][2] * s[2] + trans[0],
                rot[1][0] * s[0] + rot[1][1] * s[1] + rot[1][2] * s[2] + trans[1],
                rot[2][0] * s[0] + rot[2][1] * s[1] + rot[2][2] * s[2] + trans[2],
            ]
            for a, b in zip(rp, tgt):
                self.assertAlmostEqual(a, b, places=5)

    def test_degenerate_identical_points_safe(self):
        pts = [[0.5, 0.5, 0.5]] * 10
        tgt = [[1.0, 2.0, 3.0]] * 10
        rot, trans, _ = align_se3_rigid(pts, tgt)
        self.assertAlmostEqual(_det3(rot), 1.0, places=6)
        self.assertAlmostEqual(trans[0], 0.5, places=6)
        self.assertAlmostEqual(trans[1], 1.5, places=6)
        self.assertAlmostEqual(trans[2], 2.5, places=6)

    def test_dual_track_demo_metrics(self):
        ep = build_demo_dual_track()
        res = evaluate_dual_track(ep)
        self.assertIsNotNone(res)
        assert res is not None
        # Raw unaligned error should be > 80mm; aligned RMSE should drop below 10mm
        self.assertGreater(res.raw_ate_rmse_mm, 80.0)
        self.assertLess(res.ate_rmse_mm, 10.0)
        self.assertGreater(res.ate_median_mm, 2.0)
        self.assertLess(res.ate_median_mm, 8.0)
        # Drift bump should produce peak error > 14mm
        self.assertGreater(res.ate_max_mm, 14.0)
        # Recovered rotation angle should be near ~15 deg
        self.assertGreater(res.rotation_angle_deg, 12.0)
        self.assertLess(res.rotation_angle_deg, 18.0)

    def test_dual_track_returns_none_without_reference(self):
        ep = build_demo_normal_pour()
        self.assertIsNone(evaluate_dual_track(ep))

    def test_rpe_near_zero_for_exact_rigid_transform(self):
        q_off = euler_xyz_to_quat(0.1, -0.2, 0.5)
        t_off = [0.2, -0.1, 0.05]
        frames = []
        for i in range(30):
            ref = [0.35 + 0.1 * math.sin(i * 0.2), 0.1 * math.cos(i * 0.2), 0.25 + 0.02 * math.sin(i * 0.3)]
            rot_p = quat_rotate_vec(q_off, ref)
            meas = [rot_p[k] + t_off[k] for k in range(3)]
            frames.append(Frame(t=i / 60.0, pos=meas, quat=[0.0, 0.0, 0.0, 1.0], ref_pos=ref))
        ep = Episode(episode_id="rigid", title="Rigid", description="", fps_pose=60.0, has_reference_track=True, frames=frames)
        res = evaluate_dual_track(ep)
        assert res is not None
        self.assertLess(res.ate_rmse_mm, 1e-4)
        self.assertLess(res.rpe_rmse_mm, 1e-4)


class TestAnalyzer(unittest.TestCase):
    def test_normal_demo_passes_cleanly(self):
        ep = build_demo_normal_pour()
        report = analyze_episode(ep)
        self.assertEqual(report.verdict, "PASS")
        self.assertEqual(report.health_score, 100)
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warn_count, 0)
        self.assertEqual(len(report.events), 0)

    def test_faults_demo_catches_all_injected_faults(self):
        ep = build_demo_tracking_faults()
        report = analyze_episode(ep)
        self.assertEqual(report.verdict, "FAIL")
        self.assertLess(report.health_score, 50)

        rules = {e.rule for e in report.events}
        expected_rules = {
            "position_jump",
            "timestamp_gap",
            "tracking_freeze",
            "workspace_reach_exceeded",
            "table_collision",
            "angular_spike",
            "gripper_out_of_range",
        }
        self.assertTrue(expected_rules.issubset(rules), f"Missing rules: {expected_rules - rules}")

        # Verify at least 2 distinct jump events detected (around 1.6s and 7.05s)
        jump_events = [e for e in report.events if e.rule == "position_jump"]
        self.assertGreaterEqual(len(jump_events), 2)
        self.assertTrue(any(1.50 <= e.t_start <= 1.75 for e in jump_events))
        self.assertTrue(any(6.95 <= e.t_start <= 7.25 for e in jump_events))

        # Verify gap around 3.08..3.26s and freeze around 3.26..3.60s
        gaps = [e for e in report.events if e.rule == "timestamp_gap"]
        self.assertTrue(any(3.05 <= e.t_start <= 3.35 and e.peak_value >= 150.0 for e in gaps))
        freezes = [e for e in report.events if e.rule == "tracking_freeze"]
        self.assertTrue(any(3.20 <= e.t_start <= 3.35 and e.peak_value >= 15 for e in freezes))

    def test_dual_track_demo_flags_drift_only(self):
        ep = build_demo_dual_track()
        report = analyze_episode(ep)
        self.assertIsNotNone(report.alignment)
        self.assertEqual(report.verdict, "WARN")
        self.assertEqual(report.error_count, 0)
        drift_events = [e for e in report.events if e.rule == "tracking_drift"]
        # Single-frame noise blip filtered; exactly 1 clean drift segment detected
        self.assertEqual(len(drift_events), 1)
        self.assertTrue(4.1 <= drift_events[0].t_start <= 5.0)
        self.assertTrue(4.8 <= drift_events[0].t_end <= 5.7)

    def test_custom_drift_threshold_clears_warning(self):
        ep = build_demo_dual_track()
        relaxed = DiagnosticConfig(drift_threshold_mm=25.0)
        report = analyze_episode(ep, config=relaxed)
        self.assertEqual(report.verdict, "PASS")
        self.assertEqual(len(report.events), 0)

    def test_single_frame_drift_blip_filtered(self):
        frames = []
        for i in range(40):
            ref = [0.40 + 0.05 * math.sin(i * 0.1), 0.05 * math.cos(i * 0.1), 0.25]
            meas = list(ref)
            if i == 20:
                meas[0] += 0.015  # 15mm single-frame blip (< 3 frames)
            frames.append(Frame(t=i / 60.0, pos=meas, quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=40.0, ref_pos=ref))
        ep = Episode(episode_id="blip", title="Blip", description="", fps_pose=60.0, has_reference_track=True, frames=frames)
        report = analyze_episode(ep)
        self.assertFalse(any(e.rule == "tracking_drift" for e in report.events))

    def test_report_series_lengths_match_frame_count(self):
        ep = build_demo_dual_track()
        report = analyze_episode(ep)
        n = len(ep.frames)
        for key in ("t", "linear_speed_mps", "angular_speed_rps", "reach_m", "gripper_mm", "flags", "error_mm"):
            self.assertEqual(len(report.series[key]), n, f"Series length mismatch for {key}")

    def test_config_and_workspace_serialization(self):
        cfg = DiagnosticConfig(position_jump_m=0.06, drift_threshold_mm=12.0)
        ws = WorkspaceSpec(max_reach_m=0.80, table_z_m=0.05)
        self.assertEqual(cfg.to_dict()["position_jump_m"], 0.06)
        self.assertEqual(WorkspaceSpec.from_dict(ws.to_dict()).max_reach_m, 0.80)

    def test_workspace_slider_overrides_dynamically(self):
        ep = build_demo_normal_pour()
        # Tightening reach & raising tabletop must immediately flag normal demo
        tight_ws = WorkspaceSpec(max_reach_m=0.40, table_z_m=0.22)
        report = analyze_episode(ep, workspace=tight_ws)
        rules = {e.rule for e in report.events}
        self.assertIn("workspace_reach_exceeded", rules)
        self.assertIn("table_collision", rules)
        self.assertEqual(report.verdict, "FAIL")

    def test_nan_and_non_monotonic_timestamps(self):
        frames = [
            Frame(t=0.0, pos=[0.35, 0.0, 0.25], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=40.0),
            Frame(t=0.02, pos=[float("nan"), 0.0, 0.25], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=40.0),
            Frame(t=0.04, pos=[0.36, 0.0, 0.25], quat=[0.0, 0.0, 0.0, 2.5], gripper_mm=40.0),
            Frame(t=0.03, pos=[0.36, 0.0, 0.25], quat=[0.0, 0.0, 0.0, 1.0], gripper_mm=40.0),
        ]
        ep = Episode(
            episode_id="edge_case",
            title="Edge",
            description="Edge",
            fps_pose=50.0,
            frames=frames,
        )
        report = analyze_episode(ep)
        rules = {e.rule for e in report.events}
        self.assertIn("invalid_numeric", rules)
        self.assertIn("quaternion_invalid", rules)
        self.assertIn("timestamp_non_monotonic", rules)

    def test_insufficient_frames_handled(self):
        ep = Episode(
            episode_id="tiny",
            title="Tiny",
            description="Tiny",
            fps_pose=60.0,
            frames=[Frame(t=0.0, pos=[0.3, 0.0, 0.2], quat=[0.0, 0.0, 0.0, 1.0])],
        )
        report = analyze_episode(ep)
        self.assertEqual(report.verdict, "FAIL")
        self.assertEqual(report.events[0].rule, "insufficient_frames")

    def test_report_export_readonly(self):
        ep = build_demo_tracking_faults()
        report = analyze_episode(ep)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.json"
            report.save_json(out, include_series=False)
            self.assertTrue(out.exists())
            text = out.read_text(encoding="utf-8")
            self.assertIn('"verdict": "FAIL"', text)
            self.assertNotIn('"series"', text)

    def test_performance_10k_frames_under_one_second(self):
        frames = [
            Frame(
                t=i / 60.0,
                pos=[0.40 + 0.05 * math.sin(i * 0.01), 0.05 * math.cos(i * 0.01), 0.25],
                quat=[0.0, 0.0, 0.0, 1.0],
                gripper_mm=45.0,
            )
            for i in range(10000)
        ]
        ep = Episode(
            episode_id="bench_10k",
            title="Benchmark",
            description="10k frames",
            fps_pose=60.0,
            frames=frames,
        )
        t0 = time.perf_counter()
        report = analyze_episode(ep)
        elapsed = time.perf_counter() - t0
        self.assertEqual(report.verdict, "PASS")
        self.assertLess(elapsed, 1.0, f"10k frames took {elapsed:.3f}s")


if __name__ == "__main__":
    unittest.main()
