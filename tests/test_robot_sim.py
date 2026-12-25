"""End-to-end tests for pure-stdlib URDF parser, DLS-IK simulator, and robot HTTP API."""

from __future__ import annotations

import base64
import json
import math
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from robocheck.robot_sim import (
    RobotLibrary,
    forward_kinematics,
    parse_urdf_xml,
    simulate_episode_robots,
    solve_ik_frame,
)
from robocheck.server import create_server


_MINI_CUSTOM_URDF = """<?xml version="1.0" encoding="utf-8"?>
<robot name="mini_arm_6dof">
  <link name="base_link"><visual><geometry><mesh filename="package://mini/meshes/base.stl"/></geometry></visual></link>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/><link name="l6"/>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="l1"/><origin xyz="0 0 0.15" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3.0" upper="3.0" velocity="3.14" effort="50"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0" rpy="1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-2.0" upper="2.0" velocity="3.14" effort="50"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0.25 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" velocity="3.14" effort="30"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/><origin xyz="0.22 0 0" rpy="1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-3.0" upper="3.0" velocity="3.14" effort="20"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/><origin xyz="0 0 0" rpy="-1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-2.0" upper="2.0" velocity="3.14" effort="20"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/><origin xyz="0 -0.10 0" rpy="1.5708 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14" velocity="3.14" effort="10"/></joint>
</robot>
"""


class TestRobotSim(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.lib = RobotLibrary(custom_root=self.cache_dir / "custom_robots")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_builtin_piper_and_rm65_urdf_and_stls_exist(self) -> None:
        robots = self.lib.list_robots()
        ids = {r["robot_id"] for r in robots}
        self.assertIn("agilex_piper", ids)
        self.assertIn("realman_rm65", ids)

        web_root = Path(__file__).resolve().parent.parent / "web"
        for r in robots:
            self.assertEqual(r["dof"], 6)
            model = r["model"]
            self.assertGreater(model["approx_reach_m"], 0.55)
            for lspec in model["links"].values():
                for vis in lspec["visuals"]:
                    if vis.get("mesh_url"):
                        self.assertTrue((web_root / vis["mesh_url"]).is_file(), f"Missing STL: {vis['mesh_url']}")

        piper = self.lib.get_robot("agilex_piper")
        self.assertEqual(len(piper["gripper_joints"]), 2)

    def test_fk_ik_roundtrip_both_official_arms(self) -> None:
        for rid in ("agilex_piper", "realman_rm65"):
            model = self.lib.get_robot(rid)
            self.assertIsNotNone(model)
            q_true = [v + 0.14 * ((-1) ** i) for i, v in enumerate(model["home_q_rad"])]
            T, _, _ = forward_kinematics(model, q_true)
            p_tgt = (T[0][3], T[1][3], T[2][3])
            R_tgt = [[T[r][c] for c in range(3)] for r in range(3)]
            _, pos_err_mm, rot_err_deg, manip, _ = solve_ik_frame(
                model, p_tgt, R_tgt, model["home_q_rad"], max_iters=45
            )
            self.assertLess(pos_err_mm, 2.5, f"{rid} pos_err={pos_err_mm}mm")
            self.assertLess(rot_err_deg, 1.5, f"{rid} rot_err={rot_err_deg}deg")
            self.assertGreater(manip, 0.001)

    def test_dual_arm_simulation_zup_and_yup(self) -> None:
        model = self.lib.get_robot("agilex_piper")
        # Generate smooth synthetic dual-arm trajectory in Y-up (SteamVR raw) space
        left_frames = []
        right_frames = []
        for i in range(45):
            t = i / 30.0
            left_frames.append(
                {
                    "t": t,
                    "pos": [0.35 + 0.05 * math.sin(t * 2.0), 0.30 + 0.04 * math.cos(t * 2.0), -0.25],
                    "quat": [0.0, 0.0, 0.0, 1.0],
                    "gripper_mm": 30.0 + 25.0 * math.sin(t),
                }
            )
            right_frames.append(
                {
                    "t": t,
                    "pos": [0.35 + 0.05 * math.cos(t * 2.0), 0.30 + 0.04 * math.sin(t * 2.0), 0.25],
                    "quat": [0.0, 0.0, 0.0, 1.0],
                    "gripper_mm": 50.0,
                }
            )
        sim = simulate_episode_robots(model, left_frames, right_frames, world_up="y_up")
        self.assertTrue(sim["is_dual_arm"])
        self.assertEqual(sim["dof"], 6)
        self.assertGreater(len(sim["left"]["keyframes"]), 10)
        self.assertGreater(len(sim["right"]["keyframes"]), 10)
        self.assertGreater(sim["left"]["summary"]["reachable_ratio"], 0.85)
        self.assertGreater(sim["right"]["summary"]["reachable_ratio"], 0.85)

    def test_dual_spacing_never_swaps_or_crosses_bases(self) -> None:
        model = self.lib.get_robot("agilex_piper")
        # Hands facing opposite yaw (-X) so naive (-sin(yaw), cos(yaw)) would invert L/R
        left_frames = [{"t": i * 0.05, "pos": [1.89, -1.72, -1.35], "quat": [0, 0, 1, 0]} for i in range(15)]
        right_frames = [{"t": i * 0.05, "pos": [1.72, -1.72, -1.23], "quat": [0, 0, 1, 0]} for i in range(15)]
        sim_auto = simulate_episode_robots(model, left_frames, right_frames, world_up="y_up")
        sim_wide = simulate_episode_robots(model, left_frames, right_frames, world_up="y_up", dual_spacing_m=0.80)
        # Direction vector (L_base - R_base) must keep positive dot product (never flipped!)
        d_auto = (
            sim_auto["left"]["base_pos"][0] - sim_auto["right"]["base_pos"][0],
            sim_auto["left"]["base_pos"][1] - sim_auto["right"]["base_pos"][1],
        )
        d_wide = (
            sim_wide["left"]["base_pos"][0] - sim_wide["right"]["base_pos"][0],
            sim_wide["left"]["base_pos"][1] - sim_wide["right"]["base_pos"][1],
        )
        dot = d_auto[0] * d_wide[0] + d_auto[1] * d_wide[1]
        self.assertGreater(dot, 0.0, f"Dual bases crossed/flipped! auto={d_auto} wide={d_wide}")
        self.assertAlmostEqual(math.hypot(*d_wide), 0.80, places=2)

    def test_custom_urdf_import_and_path_traversal_guard(self) -> None:
        fake_stl = b"solid empty\nendsolid empty\n"
        entry = self.lib.import_custom_urdf(
            urdf_filename="mini_arm.urdf",
            urdf_xml=_MINI_CUSTOM_URDF,
            mesh_files=[{"name": "base.stl", "content_base64": base64.b64encode(fake_stl).decode("ascii")}],
        )
        self.assertEqual(entry["dof"], 6)
        self.assertFalse(entry["builtin"])
        resolved = self.lib.resolve_custom_asset(entry["robot_id"], "base.stl")
        self.assertIsNotNone(resolved)
        self.assertTrue(resolved.is_file())
        # Path traversal attempt must fail cleanly
        self.assertIsNone(self.lib.resolve_custom_asset(entry["robot_id"], "../meta.json"))

    def test_server_robot_endpoints(self) -> None:
        srv = create_server(host="127.0.0.1", port=0, cache_root=self.cache_dir)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/api/robots", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
            self.assertGreaterEqual(len(data["robots"]), 2)

            # Static official STL serving
            with urllib.request.urlopen(f"{base}/assets/robots/realman_rm65/meshes/base_link.STL", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertGreater(len(r.read()), 10000)

            # On-demand IK simulation endpoint
            sim_req = urllib.request.Request(
                f"{base}/api/robot/simulate",
                data=json.dumps(
                    {
                        "robot_id": "realman_rm65",
                        "world_up": "z_up",
                        "frames": [
                            {"t": i * 0.05, "pos": [0.42 + 0.03 * math.sin(i * 0.2), 0.0, 0.35], "quat": [0, 0, 0, 1]}
                            for i in range(20)
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(sim_req, timeout=10) as r:
                sim_res = json.loads(r.read().decode("utf-8"))
            self.assertEqual(sim_res["robot_id"], "realman_rm65")
            self.assertGreater(sim_res["left"]["summary"]["reachable_ratio"], 0.9)

            # Custom URDF import endpoint
            imp_req = urllib.request.Request(
                f"{base}/api/robot/import_urdf",
                data=json.dumps({"urdf_filename": "mini.urdf", "urdf_xml": _MINI_CUSTOM_URDF}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(imp_req, timeout=5) as r:
                imp_res = json.loads(r.read().decode("utf-8"))
            self.assertEqual(imp_res["robot"]["dof"], 6)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
