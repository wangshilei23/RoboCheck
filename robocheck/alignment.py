"""Pure-stdlib SE(3) rigid trajectory alignment (Horn/Umeyama) and ATE/RPE metrics.

Computes exact closed-form optimal proper rotation R in SO(3) and translation t
minimizing sum || R * p_i + t - q_i ||^2 using Horn's 1987 unit-quaternion
formulation + symmetric 4x4 Jacobi eigendecomposition (zero third-party deps).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from robocheck.schema import Episode


@dataclass
class AlignmentResult:
    """Dual-track SE(3) registration result and millimeter accuracy summary."""

    frame_count: int
    rotation_matrix: List[List[float]]
    rotation_quat_xyzw: List[float]
    rotation_angle_deg: float
    translation_m: List[float]
    translation_norm_mm: float
    raw_ate_rmse_mm: float
    ate_rmse_mm: float
    ate_mean_mm: float
    ate_median_mm: float
    ate_p95_mm: float
    ate_max_mm: float
    rpe_rmse_mm: float
    rpe_delta_frames: int
    aligned_positions: List[Optional[List[float]]]
    per_frame_error_mm: List[Optional[float]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_count": self.frame_count,
            "rotation_matrix": [[round(v, 6) for v in row] for row in self.rotation_matrix],
            "rotation_quat_xyzw": [round(v, 6) for v in self.rotation_quat_xyzw],
            "rotation_angle_deg": round(self.rotation_angle_deg, 3),
            "translation_m": [round(v, 6) for v in self.translation_m],
            "translation_norm_mm": round(self.translation_norm_mm, 3),
            "raw_ate_rmse_mm": round(self.raw_ate_rmse_mm, 3),
            "ate_rmse_mm": round(self.ate_rmse_mm, 3),
            "ate_mean_mm": round(self.ate_mean_mm, 3),
            "ate_median_mm": round(self.ate_median_mm, 3),
            "ate_p95_mm": round(self.ate_p95_mm, 3),
            "ate_max_mm": round(self.ate_max_mm, 3),
            "rpe_rmse_mm": round(self.rpe_rmse_mm, 3),
            "rpe_delta_frames": self.rpe_delta_frames,
            "aligned_positions": [
                [round(v, 6) for v in p] if p is not None else None
                for p in self.aligned_positions
            ],
            "per_frame_error_mm": [
                round(v, 3) if v is not None else None
                for v in self.per_frame_error_mm
            ],
        }


def _jacobi_eigen_4x4(mat: List[List[float]], max_sweeps: int = 50, tol: float = 1e-13) -> Tuple[List[float], List[List[float]]]:
    """Jacobi eigenvalue solver for a 4x4 real symmetric matrix.

    Returns (eigenvalues, eigenvectors_as_columns).
    """
    a = [row[:] for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

    for _ in range(max_sweeps):
        # Find largest off-diagonal magnitude
        p, q = 0, 1
        max_val = abs(a[0][1])
        for i in range(4):
            for j in range(i + 1, 4):
                val = abs(a[i][j])
                if val > max_val:
                    max_val = val
                    p, q = i, j
        if max_val < tol:
            break

        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        # Update diagonal elements
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0

        # Update remaining rows/cols
        for r in range(4):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq

        # Accumulate eigenvectors
        for r in range(4):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq

    eigenvalues = [a[i][i] for i in range(4)]
    return eigenvalues, v


def _quat_wxyz_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> List[List[float]]:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _mat3_vec(r: Sequence[Sequence[float]], p: Sequence[float]) -> List[float]:
    return [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
    ]


def _vec_dist(a: Sequence[float], b: Sequence[float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def align_se3_rigid(
    source_pts: Sequence[Sequence[float]],
    target_pts: Sequence[Sequence[float]],
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Find optimal R in SO(3) and t in R^3 minimizing sum || R * p_i + t - q_i ||^2.

    Returns (R_3x3, t_3, quat_xyzw).
    """
    n = min(len(source_pts), len(target_pts))
    if n == 0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]

    # Centroids
    mu_p = [sum(source_pts[i][k] for i in range(n)) / n for k in range(3)]
    mu_q = [sum(target_pts[i][k] for i in range(n)) / n for k in range(3)]

    if n < 3:
        t = [mu_q[k] - mu_p[k] for k in range(3)]
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t, [0.0, 0.0, 0.0, 1.0]

    # 3x3 cross-covariance S_ab = sum (p_i - mu_p)_a * (q_i - mu_q)_b
    s = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    spread = 0.0
    for i in range(n):
        px = source_pts[i][0] - mu_p[0]
        py = source_pts[i][1] - mu_p[1]
        pz = source_pts[i][2] - mu_p[2]
        qx = target_pts[i][0] - mu_q[0]
        qy = target_pts[i][1] - mu_q[1]
        qz = target_pts[i][2] - mu_q[2]
        spread += px * px + py * py + pz * pz
        s[0][0] += px * qx
        s[0][1] += px * qy
        s[0][2] += px * qz
        s[1][0] += py * qx
        s[1][1] += py * qy
        s[1][2] += py * qz
        s[2][0] += pz * qx
        s[2][1] += pz * qy
        s[2][2] += pz * qz

    if spread < 1e-12:
        t = [mu_q[k] - mu_p[k] for k in range(3)]
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], t, [0.0, 0.0, 0.0, 1.0]

    sxx, sxy, sxz = s[0][0], s[0][1], s[0][2]
    syx, syy, syz = s[1][0], s[1][1], s[1][2]
    szx, szy, szz = s[2][0], s[2][1], s[2][2]

    # Horn's symmetric 4x4 matrix N
    n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]

    eigvals, eigvecs = _jacobi_eigen_4x4(n_mat)
    best_col = max(range(4), key=lambda idx: eigvals[idx])
    qw = eigvecs[0][best_col]
    qx = eigvecs[1][best_col]
    qy = eigvecs[2][best_col]
    qz = eigvecs[3][best_col]
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz

    rot = _quat_wxyz_to_rotmat(qw, qx, qy, qz)
    r_mup = _mat3_vec(rot, mu_p)
    trans = [mu_q[k] - r_mup[k] for k in range(3)]
    return rot, trans, [qx, qy, qz, qw]


def evaluate_dual_track(episode: Episode, rpe_delta_frames: int = 6) -> Optional[AlignmentResult]:
    """Align measured trajectory to reference track and compute ATE/RPE in millimeters.

    `aligned_positions` and `per_frame_error_mm` are strictly indexed 1-to-1 with
    `episode.frames` (length == len(episode.frames)) so missing `ref_pos` or NaN
    frames never cause index shifting in downstream diagnostics.
    """
    pairs = [
        (i, f.pos, f.ref_pos)
        for i, f in enumerate(episode.frames)
        if f.ref_pos is not None
        and len(f.pos) == 3
        and len(f.ref_pos) == 3
        and all(math.isfinite(v) for v in f.pos)
        and all(math.isfinite(v) for v in f.ref_pos)
    ]
    if len(pairs) < 3:
        return None

    meas_pts = [p[1] for p in pairs]
    ref_pts = [p[2] for p in pairs]

    rot, trans, q_xyzw = align_se3_rigid(meas_pts, ref_pts)

    total_frames = len(episode.frames)
    aligned_positions: List[Optional[List[float]]] = [None] * total_frames
    per_frame_error_mm: List[Optional[float]] = [None] * total_frames

    # Transform every finite frame into the aligned coordinate frame so no frame
    # ever falls back to raw unaligned coordinates across missing-ref boundaries.
    for i, f in enumerate(episode.frames):
        if len(f.pos) == 3 and all(math.isfinite(v) for v in f.pos):
            rp = _mat3_vec(rot, f.pos)
            aligned_positions[i] = [rp[0] + trans[0], rp[1] + trans[1], rp[2] + trans[2]]

    valid_aligned: List[List[float]] = []
    valid_errors_mm: List[float] = []
    raw_sq_sum = 0.0
    sq_sum = 0.0

    for idx, p, q in pairs:
        raw_d_mm = _vec_dist(p, q) * 1000.0
        raw_sq_sum += raw_d_mm * raw_d_mm

        ap = aligned_positions[idx]
        assert ap is not None
        valid_aligned.append(ap)

        d_mm = _vec_dist(ap, q) * 1000.0
        per_frame_error_mm[idx] = d_mm
        valid_errors_mm.append(d_mm)
        sq_sum += d_mm * d_mm

    n = len(valid_errors_mm)
    raw_ate_rmse_mm = math.sqrt(raw_sq_sum / n)
    ate_rmse_mm = math.sqrt(sq_sum / n)
    ate_mean_mm = sum(valid_errors_mm) / n
    sorted_err = sorted(valid_errors_mm)
    ate_median_mm = _percentile(sorted_err, 50.0)
    ate_p95_mm = _percentile(sorted_err, 95.0)
    ate_max_mm = sorted_err[-1]

    # Relative Pose Error (translation delta error over rpe_delta_frames on paired frames)
    delta = max(1, min(rpe_delta_frames, n - 1))
    rpe_sq_sum = 0.0
    rpe_count = 0
    for i in range(n - delta):
        dp_a = [valid_aligned[i + delta][k] - valid_aligned[i][k] for k in range(3)]
        dp_r = [ref_pts[i + delta][k] - ref_pts[i][k] for k in range(3)]
        rpe_mm = _vec_dist(dp_a, dp_r) * 1000.0
        rpe_sq_sum += rpe_mm * rpe_mm
        rpe_count += 1
    rpe_rmse_mm = math.sqrt(rpe_sq_sum / rpe_count) if rpe_count else 0.0

    qw_clamped = max(-1.0, min(1.0, abs(q_xyzw[3])))
    rot_angle_deg = math.degrees(2.0 * math.acos(qw_clamped))
    trans_norm_mm = math.sqrt(sum(v * v for v in trans)) * 1000.0

    return AlignmentResult(
        frame_count=n,
        rotation_matrix=rot,
        rotation_quat_xyzw=q_xyzw,
        rotation_angle_deg=rot_angle_deg,
        translation_m=trans,
        translation_norm_mm=trans_norm_mm,
        raw_ate_rmse_mm=raw_ate_rmse_mm,
        ate_rmse_mm=ate_rmse_mm,
        ate_mean_mm=ate_mean_mm,
        ate_median_mm=ate_median_mm,
        ate_p95_mm=ate_p95_mm,
        ate_max_mm=ate_max_mm,
        rpe_rmse_mm=rpe_rmse_mm,
        rpe_delta_frames=delta,
        aligned_positions=aligned_positions,
        per_frame_error_mm=per_frame_error_mm,
    )


# ---------------------------------------------------------------------------
# AX = XB Rotation-Only Mounting Alignment (Tracker -> Gripper Body SO(3))
# ---------------------------------------------------------------------------

def _quat_normalize(q: Sequence[float]) -> List[float]:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) or 1.0
    return [q[0] / n, q[1] / n, q[2] / n, q[3] / n]


def _quat_conj(q: Sequence[float]) -> List[float]:
    return [-q[0], -q[1], -q[2], q[3]]


def quat_mul_xyzw(q1: Sequence[float], q2: Sequence[float]) -> List[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def _quat_to_rotvec(q: Sequence[float]) -> List[float]:
    """Convert unit quaternion [qx, qy, qz, qw] to shortest-path axis-angle vector (rad)."""
    qx, qy, qz, qw = _quat_normalize(q)
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    vnorm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vnorm < 1e-10:
        return [0.0, 0.0, 0.0]
    angle = 2.0 * math.atan2(vnorm, max(-1.0, min(1.0, qw)))
    s = angle / vnorm
    return [qx * s, qy * s, qz * s]


def solve_hand_eye_extrinsic(
    raw_quats: Sequence[Sequence[float]],
    merged_quats: Sequence[Sequence[float]],
    min_angle_deg: float = 8.0,
) -> Optional[Dict[str, Any]]:
    """Solve fixed mounting rotation R_ext in SO(3) via the AX = XB rotation subproblem.

    Given synchronized raw tracker rotations R_raw(t) and an already-calibrated
    reference track R_merged(t) = R_const * R_raw(t) * R_ext, body-frame relative
    rotations satisfy:
        dR_merged = R_ext^T * dR_raw * R_ext   <=>   w_raw = R_ext * w_merged
    independent of frame-0 hand pose and world-frame rotation R_const.

    Note: solves pure SO(3) mounting orientation (3-DoF rotation), not lever-arm
    translation; requires a paired calibrated orientation track.
    Returns dict `{ quat_xyzw, rot_matrix, residual_deg, pairs_used }` or None.
    """
    n = min(len(raw_quats), len(merged_quats))
    if n < 10:
        return None

    min_rad = math.radians(min_angle_deg)
    # Sample well-spaced indices (~60 anchor frames) to form multi-lag motion pairs
    step = max(1, n // 60)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)

    w_merged_list: List[List[float]] = []
    w_raw_list: List[List[float]] = []

    m = len(idxs)
    for a in range(m):
        i = idxs[a]
        qi_r_inv = _quat_conj(_quat_normalize(raw_quats[i]))
        qi_m_inv = _quat_conj(_quat_normalize(merged_quats[i]))
        for lag in (1, 3, 7, 15):
            b = a + lag
            if b >= m:
                break
            j = idxs[b]
            dq_r = quat_mul_xyzw(qi_r_inv, _quat_normalize(raw_quats[j]))
            dq_m = quat_mul_xyzw(qi_m_inv, _quat_normalize(merged_quats[j]))
            wr = _quat_to_rotvec(dq_r)
            wm = _quat_to_rotvec(dq_m)
            nr = math.sqrt(wr[0] * wr[0] + wr[1] * wr[1] + wr[2] * wr[2])
            nm = math.sqrt(wm[0] * wm[0] + wm[1] * wm[1] + wm[2] * wm[2])
            if nr >= min_rad and nm >= min_rad and abs(nr - nm) < math.radians(25.0):
                # Normalize to unit axes weighted by rotation angle for robustness
                w_merged_list.append(wm)
                w_raw_list.append(wr)

    if len(w_merged_list) < 3:
        return None

    # Symmetrize (+w, -w) so centroids are strictly (0,0,0) -> pure SO(3) solve with zero translation
    src_sym = w_merged_list + [[-v[0], -v[1], -v[2]] for v in w_merged_list]
    tgt_sym = w_raw_list + [[-v[0], -v[1], -v[2]] for v in w_raw_list]
    rot_ext, _, q_ext = align_se3_rigid(src_sym, tgt_sym)

    # Measure mean angular alignment residual across all pairs
    ang_errs: List[float] = []
    for wm, wr in zip(w_merged_list, w_raw_list):
        pred = _mat3_vec(rot_ext, wm)
        n_p = math.sqrt(sum(v * v for v in pred)) or 1.0
        n_r = math.sqrt(sum(v * v for v in wr)) or 1.0
        cos_a = max(-1.0, min(1.0, sum((a / n_p) * (b / n_r) for a, b in zip(pred, wr))))
        ang_errs.append(math.degrees(math.acos(cos_a)))

    mean_err_deg = sum(ang_errs) / float(len(ang_errs))
    if mean_err_deg > 12.0:
        return None

    return {
        "quat_xyzw": [round(v, 6) for v in _quat_normalize(q_ext)],
        "rot_matrix": rot_ext,
        "residual_deg": round(mean_err_deg, 3),
        "pairs_used": len(w_merged_list),
    }
