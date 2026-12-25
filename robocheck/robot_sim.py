"""Pure-stdlib URDF parser and Damped Least-Squares (DLS) Inverse Kinematics simulator.

Designed specifically for on-demand UMI kinematic retargeting preview in RoboCheck:
  - Parses standard ROS / SolidWorks URDF XML files with ZERO third-party dependencies.
  - Supports built-in official models (AgileX Piper 6-DoF, RealMan RM65-B 6-DoF) and
    user-imported custom URDF (+ optional STL meshes) stored under `.robocheck_cache/custom_robots/`.
  - Computes reference-only kinematic telemetry (joint angles vs limits, joint angular
    velocities vs nominal limits, TCP tracking error, manipulability/singularity index,
    and link clearance) without mutating QA pass/fail verdicts.
"""

from __future__ import annotations

import base64
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pure-Python 3D Rigid-Body / Matrix Math Helpers
# ---------------------------------------------------------------------------

def _mat4_identity() -> List[List[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        ai0, ai1, ai2, ai3 = a[i]
        out[i][0] = ai0 * b[0][0] + ai1 * b[1][0] + ai2 * b[2][0] + ai3 * b[3][0]
        out[i][1] = ai0 * b[0][1] + ai1 * b[1][1] + ai2 * b[2][1] + ai3 * b[3][1]
        out[i][2] = ai0 * b[0][2] + ai1 * b[1][2] + ai2 * b[2][2] + ai3 * b[3][2]
        out[i][3] = ai0 * b[0][3] + ai1 * b[1][3] + ai2 * b[2][3] + ai3 * b[3][3]
    return out


def _rpy_to_mat3(roll: float, pitch: float, yaw: float) -> List[List[float]]:
    """URDF standard extrinsic XYZ (= intrinsic ZYX): Rz(yaw) * Ry(pitch) * Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _axis_angle_to_mat3(axis: Tuple[float, float, float], angle: float) -> List[List[float]]:
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-12 or abs(angle) < 1e-15:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    ux, uy, uz = ax / norm, ay / norm, az / norm
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return [
        [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
        [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
        [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
    ]


def _quat_xyzw_to_mat3(q: List[float]) -> List[List[float]]:
    if not q or len(q) != 4:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = x / n, y / n, z / n, w / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _mat3_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [
            a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
            for j in range(3)
        ]
        for i in range(3)
    ]


def _mat3_mul_vec(m: List[List[float]], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_transpose(m: List[List[float]]) -> List[List[float]]:
    return [[m[j][i] for j in range(3)] for i in range(3)]


def _mat4_from_rt(r: List[List[float]], t: Tuple[float, float, float]) -> List[List[float]]:
    return [
        [r[0][0], r[0][1], r[0][2], t[0]],
        [r[1][0], r[1][1], r[1][2], t[1]],
        [r[2][0], r[2][1], r[2][2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_inv_rigid(m: List[List[float]]) -> List[List[float]]:
    rt = [[m[j][i] for j in range(3)] for i in range(3)]
    tx, ty, tz = m[0][3], m[1][3], m[2][3]
    it = (
        -(rt[0][0] * tx + rt[0][1] * ty + rt[0][2] * tz),
        -(rt[1][0] * tx + rt[1][1] * ty + rt[1][2] * tz),
        -(rt[2][0] * tx + rt[2][1] * ty + rt[2][2] * tz),
    )
    return _mat4_from_rt(rt, it)


def _so3_log(r: List[List[float]]) -> Tuple[float, float, float]:
    """Exact SO(3) rotation vector log(R) in radians."""
    trace = r[0][0] + r[1][1] + r[2][2]
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-6:
        return (
            0.5 * (r[2][1] - r[1][2]),
            0.5 * (r[0][2] - r[2][0]),
            0.5 * (r[1][0] - r[0][1]),
        )
    if math.pi - theta < 1e-4:
        # Near 180 deg: extract unit axis from diagonal
        ax = math.sqrt(max(0.0, 0.5 * (r[0][0] + 1.0)))
        ay = math.sqrt(max(0.0, 0.5 * (r[1][1] + 1.0)))
        az = math.sqrt(max(0.0, 0.5 * (r[2][2] + 1.0)))
        if r[2][1] - r[1][2] < 0:
            ax = -ax
        if r[0][2] - r[2][0] < 0:
            ay = -ay
        if r[1][0] - r[0][1] < 0:
            az = -az
        n = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        return (theta * ax / n, theta * ay / n, theta * az / n)
    scale = theta / (2.0 * math.sin(theta))
    return (
        scale * (r[2][1] - r[1][2]),
        scale * (r[0][2] - r[2][0]),
        scale * (r[1][0] - r[0][1]),
    )


def _solve_linear_system(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Gaussian elimination with partial pivoting for small NxN linear systems."""
    n = len(b)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            fac = aug[r][col]
            if fac == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _det_6x6(m: List[List[float]]) -> float:
    """Determinant of 6x6 matrix via Gaussian elimination."""
    n = len(m)
    a = [row[:] for row in m]
    det = 1.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            return 0.0
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            det = -det
        diag = a[col][col]
        det *= diag
        for r in range(col + 1, n):
            fac = a[r][col] / diag
            for j in range(col + 1, n):
                a[r][j] -= fac * a[col][j]
    return det


def _parse_floats(text: Optional[str], expected: int, default: Tuple[float, ...]) -> List[float]:
    if not text:
        return list(default)
    parts = text.strip().split()
    if len(parts) < expected:
        return list(default)
    try:
        return [float(parts[i]) for i in range(expected)]
    except ValueError:
        return list(default)


# ---------------------------------------------------------------------------
# Pure-Stdlib URDF XML Parser
# ---------------------------------------------------------------------------

def parse_urdf_xml(
    xml_text: str,
    robot_id: str,
    display_name: Optional[str] = None,
    mesh_base_url: str = "",
    tcp_offset_xyz: Optional[List[float]] = None,
    tcp_offset_rpy: Optional[List[float]] = None,
    home_q_rad: Optional[List[float]] = None,
    source_label: str = "Official URDF",
) -> Dict[str, Any]:
    """Parse a standard URDF XML string into RoboCheck's canonical kinematic model JSON.

    Extracts:
      - Full link visual geometry (STL/mesh filename + origin + RGBA color)
      - Primary kinematic serial chain of revolute/continuous joints (6-DoF / 7-DoF / N-DoF)
      - Auxiliary prismatic gripper joints attached to the end effector (e.g. Piper link7/link8)
      - Exact joint angle limits (`lower`, `upper`) and nominal angular velocity limits (`velocity`)
    """
    root = ET.fromstring(xml_text)
    if root.tag != "robot":
        raise ValueError("Invalid URDF XML: root element must be <robot>")

    urdf_name = root.attrib.get("name") or robot_id

    links: Dict[str, Dict[str, Any]] = {}
    for link_el in root.findall("link"):
        lname = link_el.attrib.get("name", "").strip()
        if not lname:
            continue
        visuals: List[Dict[str, Any]] = []
        for vis_el in link_el.findall("visual"):
            orig_el = vis_el.find("origin")
            xyz = _parse_floats(orig_el.attrib.get("xyz") if orig_el is not None else None, 3, (0.0, 0.0, 0.0))
            rpy = _parse_floats(orig_el.attrib.get("rpy") if orig_el is not None else None, 3, (0.0, 0.0, 0.0))
            geom_el = vis_el.find("geometry")
            mesh_file = None
            mesh_scale = [1.0, 1.0, 1.0]
            if geom_el is not None:
                mesh_el = geom_el.find("mesh")
                if mesh_el is not None and mesh_el.attrib.get("filename"):
                    raw_fn = mesh_el.attrib["filename"].strip()
                    mesh_file = Path(raw_fn.replace("\\", "/")).name
                    mesh_scale = _parse_floats(mesh_el.attrib.get("scale"), 3, (1.0, 1.0, 1.0))
            color = [0.82, 0.85, 0.92, 1.0]
            mat_el = vis_el.find("material")
            if mat_el is not None:
                col_el = mat_el.find("color")
                if col_el is not None and col_el.attrib.get("rgba"):
                    color = _parse_floats(col_el.attrib.get("rgba"), 4, (0.82, 0.85, 0.92, 1.0))
            visuals.append(
                {
                    "origin_xyz": xyz,
                    "origin_rpy": rpy,
                    "mesh_file": mesh_file,
                    "mesh_url": f"{mesh_base_url.rstrip('/')}/{mesh_file}" if (mesh_file and mesh_base_url) else None,
                    "scale": mesh_scale,
                    "rgba": color,
                }
            )
        links[lname] = {"name": lname, "visuals": visuals}

    joints: List[Dict[str, Any]] = []
    children_map: Dict[str, List[Dict[str, Any]]] = {}
    child_links = set()

    for j_el in root.findall("joint"):
        jname = j_el.attrib.get("name", "").strip()
        jtype = j_el.attrib.get("type", "fixed").strip().lower()
        p_el = j_el.find("parent")
        c_el = j_el.find("child")
        if not jname or p_el is None or c_el is None:
            continue
        parent = p_el.attrib.get("link", "").strip()
        child = c_el.attrib.get("link", "").strip()
        orig_el = j_el.find("origin")
        xyz = _parse_floats(orig_el.attrib.get("xyz") if orig_el is not None else None, 3, (0.0, 0.0, 0.0))
        rpy = _parse_floats(orig_el.attrib.get("rpy") if orig_el is not None else None, 3, (0.0, 0.0, 0.0))
        axis_el = j_el.find("axis")
        axis = _parse_floats(axis_el.attrib.get("xyz") if axis_el is not None else None, 3, (0.0, 0.0, 1.0))
        lim_el = j_el.find("limit")
        lower = float(lim_el.attrib["lower"]) if (lim_el is not None and "lower" in lim_el.attrib) else (-math.pi)
        upper = float(lim_el.attrib["upper"]) if (lim_el is not None and "upper" in lim_el.attrib) else (math.pi)
        velocity = float(lim_el.attrib["velocity"]) if (lim_el is not None and "velocity" in lim_el.attrib) else 3.14
        effort = float(lim_el.attrib["effort"]) if (lim_el is not None and "effort" in lim_el.attrib) else 50.0
        if jtype == "continuous":
            lower, upper = -2.0 * math.pi, 2.0 * math.pi

        jrec = {
            "name": jname,
            "type": jtype,
            "parent": parent,
            "child": child,
            "origin_xyz": xyz,
            "origin_rpy": rpy,
            "axis": axis,
            "lower": lower,
            "upper": upper,
            "velocity": max(0.1, abs(velocity)),
            "effort": effort,
        }
        joints.append(jrec)
        children_map.setdefault(parent, []).append(jrec)
        child_links.add(child)

    root_links = [ln for ln in links if ln not in child_links]
    if not root_links:
        raise ValueError("URDF has no root link")
    root_link = root_links[0]

    # Find longest chain of revolute/continuous arm joints from root_link
    def dfs_arm_paths(curr_link: str) -> List[List[Dict[str, Any]]]:
        outgoing = children_map.get(curr_link, [])
        if not outgoing:
            return [[]]
        best_paths: List[List[Dict[str, Any]]] = []
        for j in outgoing:
            if j["type"] == "prismatic":
                continue
            for sub in dfs_arm_paths(j["child"]):
                best_paths.append([j] + sub)
        return best_paths or [[]]

    all_paths = dfs_arm_paths(root_link)
    main_path = max(
        all_paths,
        key=lambda p: (
            sum(1 for j in p if j["type"] in ("revolute", "continuous")),
            len(p),
        ),
    )

    active_joints = [j for j in main_path if j["type"] in ("revolute", "continuous")]
    if not active_joints:
        raise ValueError("URDF contains no revolute/continuous arm joints")

    ee_link = main_path[-1]["child"] if main_path else root_link

    # Collect prismatic gripper joints hanging off end-effector subtree
    gripper_joints: List[Dict[str, Any]] = []
    visited_ee = {ee_link}
    stack = [ee_link]
    while stack:
        ln = stack.pop()
        for j in children_map.get(ln, []):
            if j["type"] == "prismatic":
                gripper_joints.append(j)
            elif j["type"] == "fixed" and j["child"] not in visited_ee:
                visited_ee.add(j["child"])
                stack.append(j["child"])

    # Compute approximate horizontal reach from shoulder (after first revolute joint) to TCP
    first_rev_seen = False
    approx_reach = 0.0
    for j in main_path:
        if not first_rev_seen:
            if j["type"] in ("revolute", "continuous"):
                first_rev_seen = True
            continue
        approx_reach += math.sqrt(j["origin_xyz"][0] ** 2 + j["origin_xyz"][1] ** 2 + j["origin_xyz"][2] ** 2)
    if tcp_offset_xyz is None:
        # Align robot wrist flange (z=0) directly with UMI wrist/camera hub (x=0) so the
        # gripper extends forward in front of the camera instead of poking behind it.
        tcp_offset_xyz = [0.0, 0.0, 0.0]
    if tcp_offset_rpy is None:
        # Align flange +Z outward with UMI gripper +X forward, flange +Y with UMI +Y jaw axis
        tcp_offset_rpy = [0.0, -math.pi / 2.0, 0.0]

    approx_reach = max(0.35, approx_reach + math.sqrt(sum(v * v for v in tcp_offset_xyz)))

    if home_q_rad is None or len(home_q_rad) != len(active_joints):
        home_q_rad = [
            round(0.5 * (j["lower"] + j["upper"]), 4)
            for j in active_joints
        ]

    # Collect full tree joints for visual rendering (main_path + fixed ee children + gripper_joints)
    render_joints: List[Dict[str, Any]] = []
    seen_j = set()
    def collect_tree(curr_link: str) -> None:
        for j in children_map.get(curr_link, []):
            if j["name"] in seen_j:
                continue
            seen_j.add(j["name"])
            render_joints.append(j)
            collect_tree(j["child"])
    collect_tree(root_link)

    return {
        "robot_id": robot_id,
        "name": display_name or urdf_name,
        "urdf_name": urdf_name,
        "dof": len(active_joints),
        "source": source_label,
        "root_link": root_link,
        "ee_link": ee_link,
        "approx_reach_m": round(approx_reach, 3),
        "tcp_offset_xyz": [float(v) for v in tcp_offset_xyz],
        "tcp_offset_rpy": [float(v) for v in tcp_offset_rpy],
        "home_q_rad": [float(v) for v in home_q_rad],
        "links": links,
        "chain_joints": main_path,
        "active_joints": active_joints,
        "gripper_joints": gripper_joints,
        "render_joints": render_joints,
    }


# ---------------------------------------------------------------------------
# Built-in Robot Registry & Custom URDF Store
# ---------------------------------------------------------------------------

BUILTIN_ROBOT_SPECS = [
    {
        "robot_id": "agilex_piper",
        "name": "松灵 AgileX Piper (6轴 + 夹爪)",
        "dir_name": "agilex_piper",
        "urdf_file": "piper_description.urdf",
        "source": "Official agilexrobotics/piper_ros URDF + STL",
        "tcp_offset_xyz": [0.0, 0.0, 0.0],
        "tcp_offset_rpy": [0.0, -math.pi / 2.0, 0.0],
        # Comfortable elbow-up forward-reaching home pose inside Piper's limits
        "home_q_rad": [0.0, 1.35, -1.15, 0.0, 0.45, 0.0],
    },
    {
        "robot_id": "realman_rm65",
        "name": "睿尔曼 RM65-B (6轴协作臂)",
        "dir_name": "realman_rm65",
        "urdf_file": "RM65-B.urdf",
        "source": "Official RealManRobot/rm_models URDF + STL",
        "tcp_offset_xyz": [0.0, 0.0, 0.0],
        "tcp_offset_rpy": [0.0, -math.pi / 2.0, 0.0],
        # Comfortable elbow-up forward-reaching home pose inside RM65-B's limits
        "home_q_rad": [0.0, -0.45, -1.15, 0.0, -0.55, 0.0],
    },
]


def _web_robots_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "web" / "assets" / "robots"


def _custom_robots_dir() -> Path:
    d = Path.home() / ".robocheck_cache" / "custom_robots"
    d.mkdir(parents=True, exist_ok=True)
    return d


class RobotLibrary:
    """Manages built-in official robots + user-imported custom URDF robots."""

    def __init__(self, builtin_root: Optional[Path] = None, custom_root: Optional[Path] = None):
        self.builtin_root = Path(builtin_root) if builtin_root else _web_robots_dir()
        self.custom_root = Path(custom_root) if custom_root else _custom_robots_dir()
        self.custom_root.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def list_robots(self) -> List[Dict[str, Any]]:
        models: List[Dict[str, Any]] = []
        for spec in BUILTIN_ROBOT_SPECS:
            m = self.get_robot(spec["robot_id"])
            if m:
                models.append(self._summary(m, builtin=True))
        for sub in sorted(self.custom_root.iterdir()):
            if not sub.is_dir():
                continue
            rid = sub.name
            m = self.get_robot(rid)
            if m:
                models.append(self._summary(m, builtin=False))
        return models

    def _summary(self, model: Dict[str, Any], builtin: bool) -> Dict[str, Any]:
        return {
            "robot_id": model["robot_id"],
            "name": model["name"],
            "dof": model["dof"],
            "builtin": builtin,
            "source": model["source"],
            "approx_reach_m": model["approx_reach_m"],
            "joint_names": [j["name"] for j in model["active_joints"]],
            "has_gripper": bool(model.get("gripper_joints")),
            "model": model,
        }

    def get_robot(self, robot_id: str) -> Optional[Dict[str, Any]]:
        if robot_id in self._cache:
            return self._cache[robot_id]

        # 1. Built-in official models
        for spec in BUILTIN_ROBOT_SPECS:
            if spec["robot_id"] == robot_id:
                urdf_path = self.builtin_root / spec["dir_name"] / spec["urdf_file"]
                if not urdf_path.is_file():
                    return None
                xml_text = urdf_path.read_text(encoding="utf-8", errors="replace")
                model = parse_urdf_xml(
                    xml_text=xml_text,
                    robot_id=robot_id,
                    display_name=spec["name"],
                    mesh_base_url=f"assets/robots/{spec['dir_name']}/meshes",
                    tcp_offset_xyz=spec["tcp_offset_xyz"],
                    tcp_offset_rpy=spec["tcp_offset_rpy"],
                    home_q_rad=spec["home_q_rad"],
                    source_label=spec["source"],
                )
                self._cache[robot_id] = model
                return model

        # 2. Custom user-imported URDF models
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", robot_id)
        if not safe_id:
            return None
        cdir = self.custom_root / safe_id
        meta_path = cdir / "meta.json"
        if not cdir.is_dir():
            return None
        urdf_files = sorted(cdir.glob("*.urdf"))
        if not urdf_files:
            return None
        meta = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        xml_text = urdf_files[0].read_text(encoding="utf-8", errors="replace")
        mesh_dir = cdir / "meshes"
        has_meshes = mesh_dir.is_dir() and any(mesh_dir.iterdir())
        model = parse_urdf_xml(
            xml_text=xml_text,
            robot_id=safe_id,
            display_name=meta.get("name") or f"自定义 · {urdf_files[0].stem}",
            mesh_base_url=f"/api/robot/asset?robot_id={safe_id}&file=" if has_meshes else "",
            source_label="用户导入 URDF",
        )
        # Fix query-param URL join if custom asset route uses `file=`
        if has_meshes:
            for lk in model["links"].values():
                for v in lk["visuals"]:
                    if v.get("mesh_file"):
                        target_f = mesh_dir / v["mesh_file"]
                        if not target_f.is_file():
                            # Case-insensitive fallback match
                            low = v["mesh_file"].lower()
                            matched = next((p.name for p in mesh_dir.iterdir() if p.name.lower() == low), None)
                            if matched:
                                v["mesh_file"] = matched
                                target_f = mesh_dir / matched
                        v["mesh_url"] = (
                            f"/api/robot/asset?robot_id={safe_id}&file={v['mesh_file']}"
                            if target_f.is_file()
                            else None
                        )
        self._cache[safe_id] = model
        return model

    def import_custom_urdf(
        self,
        urdf_filename: str,
        urdf_xml: str,
        display_name: Optional[str] = None,
        mesh_files: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Persist a user-uploaded URDF (+ optional base64 STL meshes) and return parsed model."""
        stem = Path(urdf_filename or "custom_arm.urdf").stem
        safe_id = "custom_" + re.sub(r"[^a-zA-Z0-9_\-]", "_", stem).strip("_").lower()[:40]
        if safe_id == "custom_":
            safe_id = "custom_robot"

        # Validate XML before writing to disk
        parsed_check = parse_urdf_xml(urdf_xml, robot_id=safe_id, display_name=display_name or f"自定义 · {stem}")

        cdir = self.custom_root / safe_id
        mesh_dir = cdir / "meshes"
        cdir.mkdir(parents=True, exist_ok=True)
        mesh_dir.mkdir(parents=True, exist_ok=True)

        (cdir / f"{stem}.urdf").write_text(urdf_xml, encoding="utf-8")
        (cdir / "meta.json").write_text(
            json.dumps({"name": display_name or f"自定义 · {parsed_check['urdf_name']}"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if mesh_files:
            for item in mesh_files:
                fname = Path(str(item.get("name", ""))).name
                if not fname or not fname.lower().endswith((".stl", ".obj", ".glb", ".gltf")):
                    continue
                b64 = item.get("content_base64") or ""
                if not b64:
                    continue
                raw = base64.b64decode(b64)
                (mesh_dir / fname).write_bytes(raw)

        self._cache.pop(safe_id, None)
        model = self.get_robot(safe_id)
        if not model:
            raise ValueError("Failed to reload imported URDF")
        return self._summary(model, builtin=False)

    def resolve_custom_asset(self, robot_id: str, filename: str) -> Optional[Path]:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "", robot_id or "")
        safe_fn = Path(filename or "").name
        if not safe_id or not safe_fn:
            return None
        p = (self.custom_root / safe_id / "meshes" / safe_fn).resolve()
        root = (self.custom_root / safe_id / "meshes").resolve()
        try:
            p.relative_to(root)
        except ValueError:
            return None
        return p if p.is_file() else None


# ---------------------------------------------------------------------------
# Forward Kinematics & Damped Least-Squares Inverse Kinematics (DLS-IK)
# ---------------------------------------------------------------------------

def forward_kinematics(
    model: Dict[str, Any],
    q: List[float],
) -> Tuple[List[List[float]], List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Compute TCP 4x4 transform in robot base frame, plus each active joint origin & axis."""
    T = _mat4_identity()
    joint_origins: List[Tuple[float, float, float]] = []
    joint_axes: List[Tuple[float, float, float]] = []

    q_idx = 0
    for j in model["chain_joints"]:
        r_orig = _rpy_to_mat3(*j["origin_rpy"])
        t_orig = (j["origin_xyz"][0], j["origin_xyz"][1], j["origin_xyz"][2])
        T = _mat4_mul(T, _mat4_from_rt(r_orig, t_orig))

        if j["type"] in ("revolute", "continuous"):
            ax = (j["axis"][0], j["axis"][1], j["axis"][2])
            origin_w = (T[0][3], T[1][3], T[2][3])
            R_cur = [[T[r][c] for c in range(3)] for r in range(3)]
            axis_w = _mat3_mul_vec(R_cur, ax)
            joint_origins.append(origin_w)
            joint_axes.append(axis_w)

            ang = q[q_idx] if q_idx < len(q) else 0.0
            q_idx += 1
            r_rot = _axis_angle_to_mat3(ax, ang)
            T = _mat4_mul(T, _mat4_from_rt(r_rot, (0.0, 0.0, 0.0)))

    # Apply TCP flange-to-UMI-tip transform
    r_tcp = _rpy_to_mat3(*model["tcp_offset_rpy"])
    t_tcp = tuple(model["tcp_offset_xyz"])
    T_tcp = _mat4_mul(T, _mat4_from_rt(r_tcp, t_tcp))
    return T_tcp, joint_origins, joint_axes


def solve_ik_frame(
    model: Dict[str, Any],
    target_pos: Tuple[float, float, float],
    target_rot: List[List[float]],
    q_init: List[float],
    max_iters: int = 28,
    damping: float = 0.045,
    rot_weight: float = 0.38,
    pos_tol_m: float = 0.002,
    rot_tol_rad: float = 0.025,
) -> Tuple[List[float], float, float, float, float]:
    """Solve 6-DoF numerical DLS-IK in robot base frame.

    Returns: (q_rad, pos_err_mm, rot_err_deg, manipulability, min_joint_z_m)
    """
    active = model["active_joints"]
    n = len(active)
    lowers = [j["lower"] for j in active]
    uppers = [j["upper"] for j in active]
    centers = [0.5 * (lowers[i] + uppers[i]) for i in range(n)]
    q = [max(lowers[i], min(uppers[i], q_init[i])) for i in range(n)]

    pos_err = 999.0
    rot_err = 180.0
    manip = 0.0
    min_z = 0.0

    for it in range(max_iters):
        T_tcp, j_origins, j_axes = forward_kinematics(model, q)
        p_cur = (T_tcp[0][3], T_tcp[1][3], T_tcp[2][3])
        R_cur = [[T_tcp[r][c] for c in range(3)] for r in range(3)]

        ep = (target_pos[0] - p_cur[0], target_pos[1] - p_cur[1], target_pos[2] - p_cur[2])
        pos_err = math.sqrt(ep[0] * ep[0] + ep[1] * ep[1] + ep[2] * ep[2])

        # Orientation error R_err = R_target * R_cur^T
        R_err = _mat3_mul(target_rot, _mat3_transpose(R_cur))
        ew = _so3_log(R_err)
        rot_err = math.sqrt(ew[0] * ew[0] + ew[1] * ew[1] + ew[2] * ew[2])

        min_z = min((o[2] for o in j_origins[1:]), default=0.0)
        min_z = min(min_z, p_cur[2])

        # Build 6 x n geometric Jacobian
        J = [[0.0] * n for _ in range(6)]
        for i in range(n):
            ox, oy, oz = j_origins[i]
            ax, ay, az = j_axes[i]
            rx, ry, rz = p_cur[0] - ox, p_cur[1] - oy, p_cur[2] - oz
            # Cross product a x r
            J[0][i] = ay * rz - az * ry
            J[1][i] = az * rx - ax * rz
            J[2][i] = ax * ry - ay * rx
            J[3][i] = ax * rot_weight
            J[4][i] = ay * rot_weight
            J[5][i] = az * rot_weight

        # Compute J * J^T (6x6)
        jjt = [[0.0] * 6 for _ in range(6)]
        for r in range(6):
            for c in range(r, 6):
                s = 0.0
                for k in range(n):
                    s += J[r][k] * J[c][k]
                jjt[r][c] = s
                jjt[c][r] = s

        if pos_err < pos_tol_m and rot_err < rot_tol_rad:
            det_v = max(0.0, _det_6x6(jjt))
            manip = math.sqrt(det_v) / max(1e-6, rot_weight ** 3)
            break

        # Adaptive damping: higher near far targets or singularities
        lam = damping + (0.04 if pos_err > 0.2 else 0.0)
        lam2 = lam * lam
        a6 = [row[:] for row in jjt]
        for d in range(6):
            a6[d][d] += lam2

        e_vec = [ep[0], ep[1], ep[2], ew[0] * rot_weight, ew[1] * rot_weight, ew[2] * rot_weight]
        y = _solve_linear_system(a6, e_vec)
        if y is None:
            break

        # dq = J^T * y + tiny joint-center bias when near limits
        max_step = 0.35
        dq_norm = 0.0
        for i in range(n):
            dq_i = sum(J[r][i] * y[r] for r in range(6))
            dq_i += 0.002 * (centers[i] - q[i])
            if dq_i > max_step:
                dq_i = max_step
            elif dq_i < -max_step:
                dq_i = -max_step
            q[i] = max(lowers[i], min(uppers[i], q[i] + dq_i))
            dq_norm += dq_i * dq_i

        if it == max_iters - 1 or dq_norm < 1e-10:
            det_v = max(0.0, _det_6x6(jjt))
            manip = math.sqrt(det_v) / max(1e-6, rot_weight ** 3)
            break

    return q, round(pos_err * 1000.0, 2), round(math.degrees(rot_err), 2), round(manip, 5), round(min_z, 4)


def _episode_to_sim_zup(
    pos: List[float],
    quat_xyzw: List[float],
    world_up: str,
) -> Tuple[Tuple[float, float, float], List[List[float]]]:
    """Convert episode frame position & orientation into Z-up simulation coordinates."""
    R_raw = _quat_xyzw_to_mat3(quat_xyzw)
    if world_up == "y_up":
        # Rx(+90 deg): (x, y, z)_yup -> (x, -z, y)_zup  (exact inverse of viewer3d's z_up -> Three Y-up)
        R_conv = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ]
        p_sim = (float(pos[0]), -float(pos[2]), float(pos[1]))
        R_sim = _mat3_mul(R_conv, R_raw)
        return p_sim, R_sim
    return (float(pos[0]), float(pos[1]), float(pos[2])), R_raw


def estimate_auto_base_pose(
    frames: List[Dict[str, Any]],
    world_up: str,
    approx_reach_m: float,
    lateral_hint_y: float = 0.0,
) -> Dict[str, Any]:
    """Estimate a comfortable, high-reachability robot base placement (Z-up sim frame)."""
    pts: List[Tuple[float, float, float]] = []
    fwd_x, fwd_y, fwd_cnt = 0.0, 0.0, 0
    step = max(1, len(frames) // 60)
    for i in range(0, len(frames), step):
        f = frames[i]
        p = f.get("pos")
        q = f.get("quat")
        if not p or len(p) != 3 or not all(math.isfinite(v) for v in p):
            continue
        ps, Rs = _episode_to_sim_zup(p, q or [0, 0, 0, 1], world_up)
        pts.append(ps)
        # UMI +X forward vector in sim Z-up XY plane
        fx, fy = Rs[0][0], Rs[1][0]
        fn = math.hypot(fx, fy)
        if fn > 0.25:
            fwd_x += fx / fn
            fwd_y += fy / fn
            fwd_cnt += 1

    if not pts:
        return {"pos": [-0.35, lateral_hint_y, 0.0], "yaw_deg": 0.0}

    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    min_z = min(p[2] for p in pts)
    mean_z = sum(p[2] for p in pts) / len(pts)

    if fwd_cnt > 0 and math.hypot(fwd_x, fwd_y) > 0.2:
        yaw = math.atan2(fwd_y, fwd_x)
    else:
        yaw = 0.0

    standoff = max(0.36, min(0.54, approx_reach_m * 0.68))
    bx = cx - math.cos(yaw) * standoff
    by = cy - math.sin(yaw) * standoff
    # Keep robot base safely below lowest hand height so shoulder sits in comfortable zone
    bz = min(min_z - 0.10, mean_z - 0.24)
    return {
        "pos": [round(bx, 4), round(by, 4), round(bz, 4)],
        "yaw_deg": round(math.degrees(yaw), 1),
    }


def simulate_arm_trajectory(
    model: Dict[str, Any],
    frames: List[Dict[str, Any]],
    world_up: str = "z_up",
    base_pos: Optional[List[float]] = None,
    base_yaw_deg: Optional[float] = None,
    target_hz: float = 30.0,
    max_keyframes: int = 360,
) -> Dict[str, Any]:
    """Run on-demand DLS-IK over an arm's UMI pose trajectory and return reference telemetry."""
    if not frames:
        return {"keyframes": [], "summary": {}}

    if base_pos is None or base_yaw_deg is None:
        auto = estimate_auto_base_pose(frames, world_up, model["approx_reach_m"])
        if base_pos is None:
            base_pos = auto["pos"]
        if base_yaw_deg is None:
            base_yaw_deg = auto["yaw_deg"]

    yaw_rad = math.radians(float(base_yaw_deg))
    T_sim_base = _mat4_from_rt(
        _rpy_to_mat3(0.0, 0.0, yaw_rad),
        (float(base_pos[0]), float(base_pos[1]), float(base_pos[2])),
    )
    T_base_sim = _mat4_inv_rigid(T_sim_base)
    R_base_sim = [[T_base_sim[r][c] for c in range(3)] for r in range(3)]

    # Downsample to ~target_hz (capped at max_keyframes) for crisp <0.3s interactive solve
    t0 = float(frames[0].get("t", 0.0))
    t_end = float(frames[-1].get("t", t0))
    dur = max(0.0, t_end - t0)
    desired_n = min(max_keyframes, max(2, int(round(dur * target_hz)) + 1)) if dur > 0 else min(max_keyframes, len(frames))
    stride = max(1, len(frames) // desired_n)
    sample_indices = list(range(0, len(frames), stride))
    if sample_indices[-1] != len(frames) - 1:
        sample_indices.append(len(frames) - 1)

    active = model["active_joints"]
    dof = len(active)
    lowers = [j["lower"] for j in active]
    uppers = [j["upper"] for j in active]
    vel_limits = [j["velocity"] for j in active]
    home_q = list(model["home_q_rad"])

    keyframes: List[Dict[str, Any]] = []
    prev_q: Optional[List[float]] = None
    prev_t: Optional[float] = None

    max_pos_err = 0.0
    max_rot_err = 0.0
    max_vel_ratio = 0.0
    max_limit_ratio = 0.0
    min_manip = 999.0
    min_clearance_z = 999.0
    unreachable_count = 0
    vel_exceed_count = 0
    limit_near_count = 0
    singular_count = 0

    for k_i, f_idx in enumerate(sample_indices):
        f = frames[f_idx]
        p = f.get("pos")
        q_xyzw = f.get("quat") or [0.0, 0.0, 0.0, 1.0]
        t_val = float(f.get("t", 0.0))
        if not p or len(p) != 3 or not all(math.isfinite(v) for v in p):
            continue

        p_sim, R_sim = _episode_to_sim_zup(p, q_xyzw, world_up)
        # Transform target into robot base frame
        p_b = (
            T_base_sim[0][0] * p_sim[0] + T_base_sim[0][1] * p_sim[1] + T_base_sim[0][2] * p_sim[2] + T_base_sim[0][3],
            T_base_sim[1][0] * p_sim[0] + T_base_sim[1][1] * p_sim[1] + T_base_sim[1][2] * p_sim[2] + T_base_sim[1][3],
            T_base_sim[2][0] * p_sim[0] + T_base_sim[2][1] * p_sim[1] + T_base_sim[2][2] * p_sim[2] + T_base_sim[2][3],
        )
        R_b = _mat3_mul(R_base_sim, R_sim)

        if prev_q is None:
            # First frame: try home pose, mirrored pitch seed (for unknown custom URDFs), and center seed
            best = None
            yaw_guess = math.atan2(p_b[1], p_b[0])
            mirrored = [max(lowers[i], min(uppers[i], -home_q[i])) for i in range(dof)]
            seeds = [
                [max(lowers[0], min(uppers[0], yaw_guess))] + home_q[1:],
                home_q[:],
                [max(lowers[0], min(uppers[0], yaw_guess))] + mirrored[1:],
                [max(lowers[0], min(uppers[0], yaw_guess))] + [0.5 * (lowers[i] + uppers[i]) for i in range(1, dof)],
            ]
            for seed in seeds:
                sol = solve_ik_frame(model, p_b, R_b, seed, max_iters=45)
                score = sol[1] + sol[2] * 0.5
                if best is None or score < best[0]:
                    best = (score, sol)
            q_sol, pos_err_mm, rot_err_deg, manip, min_z = best[1]
        else:
            q_sol, pos_err_mm, rot_err_deg, manip, min_z = solve_ik_frame(model, p_b, R_b, prev_q, max_iters=22)

        # Compute per-joint limit utilization (0 = center, 1.0 = touching hard stop)
        limit_ratios = []
        for i in range(dof):
            span = max(1e-4, 0.5 * (uppers[i] - lowers[i]))
            mid = 0.5 * (uppers[i] + lowers[i])
            limit_ratios.append(round(abs(q_sol[i] - mid) / span, 3))

        # Compute per-joint angular velocities
        if prev_q is not None and prev_t is not None and (t_val - prev_t) > 1e-4:
            dt = t_val - prev_t
            qd_rad = [(q_sol[i] - prev_q[i]) / dt for i in range(dof)]
        else:
            qd_rad = [0.0] * dof

        vel_ratios = [round(abs(qd_rad[i]) / vel_limits[i], 3) for i in range(dof)]
        frame_max_vel = max(vel_ratios) if vel_ratios else 0.0
        frame_max_lim = max(limit_ratios) if limit_ratios else 0.0

        max_pos_err = max(max_pos_err, pos_err_mm)
        max_rot_err = max(max_rot_err, rot_err_deg)
        max_vel_ratio = max(max_vel_ratio, frame_max_vel)
        max_limit_ratio = max(max_limit_ratio, frame_max_lim)
        min_manip = min(min_manip, manip)
        min_clearance_z = min(min_clearance_z, min_z)

        if pos_err_mm > 15.0 or rot_err_deg > 12.0:
            unreachable_count += 1
        if frame_max_vel > 1.0:
            vel_exceed_count += 1
        if frame_max_lim >= 0.95:
            limit_near_count += 1
        if manip < 0.0012:
            singular_count += 1

        keyframes.append(
            {
                "t": round(t_val, 4),
                "frame_idx": f_idx,
                "q_rad": [round(v, 5) for v in q_sol],
                "qd_deg_s": [round(math.degrees(v), 1) for v in qd_rad],
                "limit_ratio": limit_ratios,
                "vel_ratio": vel_ratios,
                "pos_err_mm": pos_err_mm,
                "rot_err_deg": rot_err_deg,
                "manipulability": manip,
                "min_link_z_m": min_z,
                "gripper_mm": round(float(f.get("gripper_mm", 40.0) or 40.0), 1),
            }
        )
        prev_q = q_sol
        prev_t = t_val

    n_kf = max(1, len(keyframes))
    return {
        "base_pos": [round(float(v), 4) for v in base_pos],
        "base_yaw_deg": round(float(base_yaw_deg), 1),
        "keyframes": keyframes,
        "summary": {
            "keyframe_count": len(keyframes),
            "reachable_ratio": round(1.0 - unreachable_count / n_kf, 4),
            "unreachable_frames": unreachable_count,
            "max_pos_err_mm": round(max_pos_err, 2),
            "max_rot_err_deg": round(max_rot_err, 2),
            "max_vel_ratio": round(max_vel_ratio, 3),
            "vel_exceed_frames": vel_exceed_count,
            "max_limit_ratio": round(max_limit_ratio, 3),
            "limit_near_frames": limit_near_count,
            "min_manipulability": round(0.0 if min_manip > 900 else min_manip, 5),
            "singular_frames": singular_count,
            "min_clearance_z_m": round(0.0 if min_clearance_z > 900 else min_clearance_z, 3),
        },
    }


def simulate_episode_robots(
    model: Dict[str, Any],
    frames: List[Dict[str, Any]],
    secondary_frames: Optional[List[Dict[str, Any]]] = None,
    world_up: str = "z_up",
    left_base_pos: Optional[List[float]] = None,
    left_base_yaw_deg: Optional[float] = None,
    right_base_pos: Optional[List[float]] = None,
    right_base_yaw_deg: Optional[float] = None,
    dual_spacing_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Simulate single-arm or dual-arm UMI episode on the selected robot model."""
    is_dual = bool(secondary_frames and len(secondary_frames) >= 2)

    if is_dual and (left_base_pos is None or right_base_pos is None):
        auto_l = estimate_auto_base_pose(frames, world_up, model["approx_reach_m"])
        auto_r = estimate_auto_base_pose(secondary_frames, world_up, model["approx_reach_m"])
        # Align both bases to shared average yaw and symmetric Z height
        yaw_avg = 0.5 * (auto_l["yaw_deg"] + auto_r["yaw_deg"])
        z_avg = min(auto_l["pos"][2], auto_r["pos"][2])
        if dual_spacing_m is not None and dual_spacing_m > 0.15:
            mid_x = 0.5 * (auto_l["pos"][0] + auto_r["pos"][0])
            mid_y = 0.5 * (auto_l["pos"][1] + auto_r["pos"][1])
            dx0 = auto_l["pos"][0] - auto_r["pos"][0]
            dy0 = auto_l["pos"][1] - auto_r["pos"][1]
            d0 = math.hypot(dx0, dy0)
            if d0 > 1e-4:
                lx, ly = dx0 / d0, dy0 / d0
            else:
                yaw_rad = math.radians(yaw_avg)
                lx, ly = -math.sin(yaw_rad), math.cos(yaw_rad)
            half = 0.5 * float(dual_spacing_m)
            auto_l["pos"] = [round(mid_x + lx * half, 4), round(mid_y + ly * half, 4), round(z_avg, 4)]
            auto_r["pos"] = [round(mid_x - lx * half, 4), round(mid_y - ly * half, 4), round(z_avg, 4)]
        else:
            auto_l["pos"][2] = round(z_avg, 4)
            auto_r["pos"][2] = round(z_avg, 4)
        if left_base_pos is None:
            left_base_pos = auto_l["pos"]
        if left_base_yaw_deg is None:
            left_base_yaw_deg = yaw_avg
        if right_base_pos is None:
            right_base_pos = auto_r["pos"]
        if right_base_yaw_deg is None:
            right_base_yaw_deg = yaw_avg

    left_res = simulate_arm_trajectory(
        model,
        frames,
        world_up=world_up,
        base_pos=left_base_pos,
        base_yaw_deg=left_base_yaw_deg,
    )
    right_res = (
        simulate_arm_trajectory(
            model,
            secondary_frames,
            world_up=world_up,
            base_pos=right_base_pos,
            base_yaw_deg=right_base_yaw_deg,
        )
        if is_dual
        else None
    )

    return {
        "robot_id": model["robot_id"],
        "robot_name": model["name"],
        "dof": model["dof"],
        "world_up": world_up,
        "is_dual_arm": is_dual,
        "joint_specs": [
            {
                "name": j["name"],
                "lower_deg": round(math.degrees(j["lower"]), 1),
                "upper_deg": round(math.degrees(j["upper"]), 1),
                "velocity_deg_s": round(math.degrees(j["velocity"]), 1),
            }
            for j in model["active_joints"]
        ],
        "left": left_res,
        "right": right_res,
    }
