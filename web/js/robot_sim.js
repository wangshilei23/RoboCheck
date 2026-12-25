/**
 * Frontend Robot Kinematic Simulation Client & Pure-ES6 DLS-IK Fallback.
 *
 * - In local Python server mode: calls `/api/robot/simulate` & `/api/robot/import_urdf`.
 * - In static GitHub Pages mode: loads `assets/robots/catalog.json` and runs the exact
 *   same Damped Least-Squares IK solver in the browser with zero external deps.
 * - Provides smooth linear interpolation between IK keyframes for 60 FPS 3D playback.
 */

function mat4Identity() {
  return [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];
}

function mat4Mul(a, b) {
  const out = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
  for (let i = 0; i < 4; i++) {
    const a0 = a[i][0], a1 = a[i][1], a2 = a[i][2], a3 = a[i][3];
    out[i][0] = a0 * b[0][0] + a1 * b[1][0] + a2 * b[2][0] + a3 * b[3][0];
    out[i][1] = a0 * b[0][1] + a1 * b[1][1] + a2 * b[2][1] + a3 * b[3][1];
    out[i][2] = a0 * b[0][2] + a1 * b[1][2] + a2 * b[2][2] + a3 * b[3][2];
    out[i][3] = a0 * b[0][3] + a1 * b[1][3] + a2 * b[2][3] + a3 * b[3][3];
  }
  return out;
}

function rpyToMat3(roll, pitch, yaw) {
  const cr = Math.cos(roll), sr = Math.sin(roll);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  return [
    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
    [-sp, cp * sr, cp * cr],
  ];
}

function axisAngleToMat3(ax, angle) {
  const n = Math.hypot(ax[0], ax[1], ax[2]);
  if (n < 1e-12 || Math.abs(angle) < 1e-15) {
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  }
  const ux = ax[0] / n, uy = ax[1] / n, uz = ax[2] / n;
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  return [
    [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
    [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
    [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
  ];
}

function quatToMat3(q) {
  if (!q || q.length !== 4) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  let [x, y, z, w] = q;
  const n = Math.hypot(x, y, z, w);
  if (n < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  x /= n; y /= n; z /= n; w /= n;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

function mat3Mul(a, b) {
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]));
}

function mat3MulVec(m, v) {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

function mat3Transpose(m) {
  return [
    [m[0][0], m[1][0], m[2][0]],
    [m[0][1], m[1][1], m[2][1]],
    [m[0][2], m[1][2], m[2][2]],
  ];
}

function mat4FromRT(r, t) {
  return [
    [r[0][0], r[0][1], r[0][2], t[0]],
    [r[1][0], r[1][1], r[1][2], t[1]],
    [r[2][0], r[2][1], r[2][2], t[2]],
    [0, 0, 0, 1],
  ];
}

function mat4InvRigid(m) {
  const rt = [
    [m[0][0], m[1][0], m[2][0]],
    [m[0][1], m[1][1], m[2][1]],
    [m[0][2], m[1][2], m[2][2]],
  ];
  const tx = m[0][3], ty = m[1][3], tz = m[2][3];
  return mat4FromRT(rt, [
    -(rt[0][0] * tx + rt[0][1] * ty + rt[0][2] * tz),
    -(rt[1][0] * tx + rt[1][1] * ty + rt[1][2] * tz),
    -(rt[2][0] * tx + rt[2][1] * ty + rt[2][2] * tz),
  ]);
}

function so3Log(r) {
  const tr = r[0][0] + r[1][1] + r[2][2];
  const cosT = Math.max(-1, Math.min(1, 0.5 * (tr - 1)));
  const theta = Math.acos(cosT);
  if (theta < 1e-6) {
    return [0.5 * (r[2][1] - r[1][2]), 0.5 * (r[0][2] - r[2][0]), 0.5 * (r[1][0] - r[0][1])];
  }
  if (Math.PI - theta < 1e-4) {
    let ax = Math.sqrt(Math.max(0, 0.5 * (r[0][0] + 1)));
    let ay = Math.sqrt(Math.max(0, 0.5 * (r[1][1] + 1)));
    let az = Math.sqrt(Math.max(0, 0.5 * (r[2][2] + 1)));
    if (r[2][1] - r[1][2] < 0) ax = -ax;
    if (r[0][2] - r[2][0] < 0) ay = -ay;
    if (r[1][0] - r[0][1] < 0) az = -az;
    const n = Math.hypot(ax, ay, az) || 1;
    return [(theta * ax) / n, (theta * ay) / n, (theta * az) / n];
  }
  const s = theta / (2 * Math.sin(theta));
  return [s * (r[2][1] - r[1][2]), s * (r[0][2] - r[2][0]), s * (r[1][0] - r[0][1])];
}

function solveLinear6(a, b) {
  const n = b.length;
  const aug = a.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[piv][col])) piv = r;
    }
    if (Math.abs(aug[piv][col]) < 1e-12) return null;
    if (piv !== col) [aug[col], aug[piv]] = [aug[piv], aug[col]];
    const d = aug[col][col];
    for (let j = col; j <= n; j++) aug[col][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = aug[r][col];
      if (!f) continue;
      for (let j = col; j <= n; j++) aug[r][j] -= f * aug[col][j];
    }
  }
  return aug.map((row) => row[n]);
}

function det6x6(m) {
  const n = 6;
  const a = m.map((row) => row.slice());
  let det = 1;
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    }
    if (Math.abs(a[piv][col]) < 1e-15) return 0;
    if (piv !== col) {
      [a[col], a[piv]] = [a[piv], a[col]];
      det = -det;
    }
    const d = a[col][col];
    det *= d;
    for (let r = col + 1; r < n; r++) {
      const f = a[r][col] / d;
      for (let j = col + 1; j < n; j++) a[r][j] -= f * a[col][j];
    }
  }
  return det;
}

export function forwardKinematicsJS(model, q) {
  let T = mat4Identity();
  const origins = [];
  const axes = [];
  let qi = 0;
  for (const j of model.chain_joints) {
    T = mat4Mul(T, mat4FromRT(rpyToMat3(...j.origin_rpy), j.origin_xyz));
    if (j.type === "revolute" || j.type === "continuous") {
      origins.push([T[0][3], T[1][3], T[2][3]]);
      const Rcur = [
        [T[0][0], T[0][1], T[0][2]],
        [T[1][0], T[1][1], T[1][2]],
        [T[2][0], T[2][1], T[2][2]],
      ];
      axes.push(mat3MulVec(Rcur, j.axis));
      const ang = qi < q.length ? q[qi] : 0;
      qi++;
      T = mat4Mul(T, mat4FromRT(axisAngleToMat3(j.axis, ang), [0, 0, 0]));
    }
  }
  const Ttcp = mat4Mul(T, mat4FromRT(rpyToMat3(...model.tcp_offset_rpy), model.tcp_offset_xyz));
  return { Ttcp, origins, axes };
}

function solveIkFrameJS(model, pTgt, RTgt, qInit, maxIters = 24) {
  const active = model.active_joints;
  const n = active.length;
  const lowers = active.map((j) => j.lower);
  const uppers = active.map((j) => j.upper);
  const centers = active.map((j) => 0.5 * (j.lower + j.upper));
  const q = qInit.map((v, i) => Math.max(lowers[i], Math.min(uppers[i], v)));
  const rotWeight = 0.38;

  let posErr = 999, rotErr = 180, manip = 0, minZ = 0;
  for (let it = 0; it < maxIters; it++) {
    const { Ttcp, origins, axes } = forwardKinematicsJS(model, q);
    const pCur = [Ttcp[0][3], Ttcp[1][3], Ttcp[2][3]];
    const RCur = [
      [Ttcp[0][0], Ttcp[0][1], Ttcp[0][2]],
      [Ttcp[1][0], Ttcp[1][1], Ttcp[1][2]],
      [Ttcp[2][0], Ttcp[2][1], Ttcp[2][2]],
    ];
    const ep = [pTgt[0] - pCur[0], pTgt[1] - pCur[1], pTgt[2] - pCur[2]];
    posErr = Math.hypot(ep[0], ep[1], ep[2]);
    const ew = so3Log(mat3Mul(RTgt, mat3Transpose(RCur)));
    rotErr = Math.hypot(ew[0], ew[1], ew[2]);

    minZ = pCur[2];
    for (let i = 1; i < origins.length; i++) minZ = Math.min(minZ, origins[i][2]);

    const J = Array.from({ length: 6 }, () => new Array(n).fill(0));
    for (let i = 0; i < n; i++) {
      const [ox, oy, oz] = origins[i];
      const [ax, ay, az] = axes[i];
      const rx = pCur[0] - ox, ry = pCur[1] - oy, rz = pCur[2] - oz;
      J[0][i] = ay * rz - az * ry;
      J[1][i] = az * rx - ax * rz;
      J[2][i] = ax * ry - ay * rx;
      J[3][i] = ax * rotWeight;
      J[4][i] = ay * rotWeight;
      J[5][i] = az * rotWeight;
    }

    const jjt = Array.from({ length: 6 }, () => new Array(6).fill(0));
    for (let r = 0; r < 6; r++) {
      for (let c = r; c < 6; c++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += J[r][k] * J[c][k];
        jjt[r][c] = s;
        jjt[c][r] = s;
      }
    }

    if (posErr < 0.002 && rotErr < 0.025) {
      manip = Math.sqrt(Math.max(0, det6x6(jjt))) / Math.pow(rotWeight, 3);
      break;
    }

    const lam = 0.045 + (posErr > 0.2 ? 0.04 : 0);
    const lam2 = lam * lam;
    const a6 = jjt.map((row, r) => row.map((v, c) => (r === c ? v + lam2 : v)));
    const eVec = [ep[0], ep[1], ep[2], ew[0] * rotWeight, ew[1] * rotWeight, ew[2] * rotWeight];
    const y = solveLinear6(a6, eVec);
    if (!y) break;

    let dqNorm = 0;
    for (let i = 0; i < n; i++) {
      let dqi = 0;
      for (let r = 0; r < 6; r++) dqi += J[r][i] * y[r];
      dqi += 0.002 * (centers[i] - q[i]);
      dqi = Math.max(-0.35, Math.min(0.35, dqi));
      q[i] = Math.max(lowers[i], Math.min(uppers[i], q[i] + dqi));
      dqNorm += dqi * dqi;
    }
    if (it === maxIters - 1 || dqNorm < 1e-10) {
      manip = Math.sqrt(Math.max(0, det6x6(jjt))) / Math.pow(rotWeight, 3);
      break;
    }
  }
  return {
    q,
    posErrMm: Math.round(posErr * 100000) / 100,
    rotErrDeg: Math.round((rotErr * 18000) / Math.PI) / 100,
    manip: Math.round(manip * 100000) / 100000,
    minZ: Math.round(minZ * 10000) / 10000,
  };
}

function episodeToSimZUp(pos, quat, worldUp) {
  const Rraw = quatToMat3(quat);
  if (worldUp === "y_up") {
    const Rconv = [
      [1, 0, 0],
      [0, 0, -1],
      [0, 1, 0],
    ];
    return { p: [pos[0], -pos[2], pos[1]], R: mat3Mul(Rconv, Rraw) };
  }
  return { p: [pos[0], pos[1], pos[2]], R: Rraw };
}

function estimateAutoBaseJS(frames, worldUp, approxReach) {
  const pts = [];
  let fx = 0, fy = 0, cnt = 0;
  const step = Math.max(1, Math.floor(frames.length / 60));
  for (let i = 0; i < frames.length; i += step) {
    const f = frames[i];
    if (!f?.pos || !f.pos.every(Number.isFinite)) continue;
    const { p, R } = episodeToSimZUp(f.pos, f.quat || [0, 0, 0, 1], worldUp);
    pts.push(p);
    const fn = Math.hypot(R[0][0], R[1][0]);
    if (fn > 0.25) {
      fx += R[0][0] / fn;
      fy += R[1][0] / fn;
      cnt++;
    }
  }
  if (!pts.length) return { pos: [-0.35, 0, 0], yaw_deg: 0 };
  const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
  const minZ = Math.min(...pts.map((p) => p[2]));
  const meanZ = pts.reduce((s, p) => s + p[2], 0) / pts.length;
  const yaw = cnt > 0 && Math.hypot(fx, fy) > 0.2 ? Math.atan2(fy, fx) : 0;
  const standoff = Math.max(0.36, Math.min(0.54, approxReach * 0.68));
  return {
    pos: [
      Math.round((cx - Math.cos(yaw) * standoff) * 10000) / 10000,
      Math.round((cy - Math.sin(yaw) * standoff) * 10000) / 10000,
      Math.round(Math.min(minZ - 0.1, meanZ - 0.24) * 10000) / 10000,
    ],
    yaw_deg: Math.round(((yaw * 180) / Math.PI) * 10) / 10,
  };
}

function simulateArmJS(model, frames, worldUp, basePos, baseYawDeg) {
  if (!frames || !frames.length) return { base_pos: [0, 0, 0], base_yaw_deg: 0, keyframes: [], summary: {} };
  if (!basePos || baseYawDeg == null) {
    const auto = estimateAutoBaseJS(frames, worldUp, model.approx_reach_m);
    if (!basePos) basePos = auto.pos;
    if (baseYawDeg == null) baseYawDeg = auto.yaw_deg;
  }
  const yawRad = (Number(baseYawDeg) * Math.PI) / 180;
  const TsimBase = mat4FromRT(rpyToMat3(0, 0, yawRad), basePos);
  const TbaseSim = mat4InvRigid(TsimBase);
  const RbaseSim = [
    [TbaseSim[0][0], TbaseSim[0][1], TbaseSim[0][2]],
    [TbaseSim[1][0], TbaseSim[1][1], TbaseSim[1][2]],
    [TbaseSim[2][0], TbaseSim[2][1], TbaseSim[2][2]],
  ];

  const t0 = frames[0].t || 0;
  const dur = Math.max(0, (frames[frames.length - 1].t || t0) - t0);
  const desiredN = dur > 0 ? Math.min(320, Math.max(2, Math.round(dur * 28) + 1)) : Math.min(320, frames.length);
  const stride = Math.max(1, Math.floor(frames.length / desiredN));
  const idxs = [];
  for (let i = 0; i < frames.length; i += stride) idxs.push(i);
  if (idxs[idxs.length - 1] !== frames.length - 1) idxs.push(frames.length - 1);

  const active = model.active_joints;
  const dof = active.length;
  const lowers = active.map((j) => j.lower);
  const uppers = active.map((j) => j.upper);
  const velLimits = active.map((j) => j.velocity);
  const homeQ = model.home_q_rad.slice();

  const keyframes = [];
  let prevQ = null, prevT = null;
  let maxPosErr = 0, maxRotErr = 0, maxVelRatio = 0, maxLimRatio = 0;
  let minManip = 999, minClearZ = 999;
  let unreachable = 0, velExceed = 0, limNear = 0, singular = 0;

  for (const fi of idxs) {
    const f = frames[fi];
    if (!f?.pos || !f.pos.every(Number.isFinite)) continue;
    const { p: pSim, R: RSim } = episodeToSimZUp(f.pos, f.quat || [0, 0, 0, 1], worldUp);
    const pB = [
      TbaseSim[0][0] * pSim[0] + TbaseSim[0][1] * pSim[1] + TbaseSim[0][2] * pSim[2] + TbaseSim[0][3],
      TbaseSim[1][0] * pSim[0] + TbaseSim[1][1] * pSim[1] + TbaseSim[1][2] * pSim[2] + TbaseSim[1][3],
      TbaseSim[2][0] * pSim[0] + TbaseSim[2][1] * pSim[1] + TbaseSim[2][2] * pSim[2] + TbaseSim[2][3],
    ];
    const RB = mat3Mul(RbaseSim, RSim);

    let sol;
    if (!prevQ) {
      const yawG = Math.atan2(pB[1], pB[0]);
      const clamp0 = Math.max(lowers[0], Math.min(uppers[0], yawG));
      const mirrored = homeQ.map((v, i) => Math.max(lowers[i], Math.min(uppers[i], -v)));
      const seeds = [
        [clamp0, ...homeQ.slice(1)],
        homeQ,
        [clamp0, ...mirrored.slice(1)],
      ];
      let best = null;
      for (const sd of seeds) {
        const s = solveIkFrameJS(model, pB, RB, sd, 40);
        const sc = s.posErrMm + s.rotErrDeg * 0.5;
        if (!best || sc < best.sc) best = { sc, s };
      }
      sol = best.s;
    } else {
      sol = solveIkFrameJS(model, pB, RB, prevQ, 28);
    }

    const limRatios = sol.q.map((v, i) => {
      const span = Math.max(1e-4, 0.5 * (uppers[i] - lowers[i]));
      const mid = 0.5 * (uppers[i] + lowers[i]);
      return Math.round((Math.abs(v - mid) / span) * 1000) / 1000;
    });
    const tVal = f.t || 0;
    const qdRad =
      prevQ && prevT != null && tVal - prevT > 1e-4
        ? sol.q.map((v, i) => (v - prevQ[i]) / (tVal - prevT))
        : new Array(dof).fill(0);
    const velRatios = qdRad.map((v, i) => Math.round((Math.abs(v) / velLimits[i]) * 1000) / 1000);
    const fMaxVel = Math.max(...velRatios, 0);
    const fMaxLim = Math.max(...limRatios, 0);

    maxPosErr = Math.max(maxPosErr, sol.posErrMm);
    maxRotErr = Math.max(maxRotErr, sol.rotErrDeg);
    maxVelRatio = Math.max(maxVelRatio, fMaxVel);
    maxLimRatio = Math.max(maxLimRatio, fMaxLim);
    minManip = Math.min(minManip, sol.manip);
    minClearZ = Math.min(minClearZ, sol.minZ);
    if (sol.posErrMm > 15 || sol.rotErrDeg > 12) unreachable++;
    if (fMaxVel > 1.0) velExceed++;
    if (fMaxLim >= 0.95) limNear++;
    if (sol.manip < 0.0012) singular++;

    keyframes.push({
      t: Math.round(tVal * 10000) / 10000,
      frame_idx: fi,
      q_rad: sol.q.map((v) => Math.round(v * 100000) / 100000),
      qd_deg_s: qdRad.map((v) => Math.round(((v * 180) / Math.PI) * 10) / 10),
      limit_ratio: limRatios,
      vel_ratio: velRatios,
      pos_err_mm: sol.posErrMm,
      rot_err_deg: sol.rotErrDeg,
      manipulability: sol.manip,
      min_link_z_m: sol.minZ,
      gripper_mm: Math.round((f.gripper_mm ?? 40) * 10) / 10,
    });
    prevQ = sol.q;
    prevT = tVal;
  }

  const nKf = Math.max(1, keyframes.length);
  return {
    base_pos: basePos.map((v) => Math.round(v * 10000) / 10000),
    base_yaw_deg: Math.round(Number(baseYawDeg) * 10) / 10,
    keyframes,
    summary: {
      keyframe_count: keyframes.length,
      reachable_ratio: Math.round((1 - unreachable / nKf) * 10000) / 10000,
      unreachable_frames: unreachable,
      max_pos_err_mm: Math.round(maxPosErr * 100) / 100,
      max_rot_err_deg: Math.round(maxRotErr * 100) / 100,
      max_vel_ratio: Math.round(maxVelRatio * 1000) / 1000,
      vel_exceed_frames: velExceed,
      max_limit_ratio: Math.round(maxLimRatio * 1000) / 1000,
      limit_near_frames: limNear,
      min_manipulability: minManip > 900 ? 0 : Math.round(minManip * 100000) / 100000,
      singular_frames: singular,
      min_clearance_z_m: minClearZ > 900 ? 0 : Math.round(minClearZ * 1000) / 1000,
    },
  };
}

export function simulateEpisodeLocalJS(model, opts) {
  const { frames, secondary_frames, world_up = "z_up", dual_spacing_m } = opts;
  let { left_base_pos, left_base_yaw_deg, right_base_pos, right_base_yaw_deg } = opts;
  const isDual = Boolean(secondary_frames && secondary_frames.length >= 2);
  if (isDual && (!left_base_pos || !right_base_pos)) {
    const al = estimateAutoBaseJS(frames, world_up, model.approx_reach_m);
    const ar = estimateAutoBaseJS(secondary_frames, world_up, model.approx_reach_m);
    const yawAvg = 0.5 * (al.yaw_deg + ar.yaw_deg);
    const zAvg = Math.min(al.pos[2], ar.pos[2]);
    if (dual_spacing_m && dual_spacing_m > 0.15) {
      const mx = 0.5 * (al.pos[0] + ar.pos[0]);
      const my = 0.5 * (al.pos[1] + ar.pos[1]);
      const dx0 = al.pos[0] - ar.pos[0];
      const dy0 = al.pos[1] - ar.pos[1];
      const d0 = Math.hypot(dx0, dy0);
      let lx, ly;
      if (d0 > 1e-4) {
        lx = dx0 / d0;
        ly = dy0 / d0;
      } else {
        const yr = (yawAvg * Math.PI) / 180;
        lx = -Math.sin(yr);
        ly = Math.cos(yr);
      }
      const half = 0.5 * dual_spacing_m;
      al.pos = [mx + lx * half, my + ly * half, zAvg];
      ar.pos = [mx - lx * half, my - ly * half, zAvg];
    } else {
      al.pos[2] = zAvg;
      ar.pos[2] = zAvg;
    }
    if (!left_base_pos) left_base_pos = al.pos;
    if (left_base_yaw_deg == null) left_base_yaw_deg = yawAvg;
    if (!right_base_pos) right_base_pos = ar.pos;
    if (right_base_yaw_deg == null) right_base_yaw_deg = yawAvg;
  }

  return {
    robot_id: model.robot_id,
    robot_name: model.name,
    dof: model.dof,
    world_up,
    is_dual_arm: isDual,
    joint_specs: model.active_joints.map((j) => ({
      name: j.name,
      lower_deg: Math.round(((j.lower * 180) / Math.PI) * 10) / 10,
      upper_deg: Math.round(((j.upper * 180) / Math.PI) * 10) / 10,
      velocity_deg_s: Math.round(((j.velocity * 180) / Math.PI) * 10) / 10,
    })),
    left: simulateArmJS(model, frames, world_up, left_base_pos, left_base_yaw_deg),
    right: isDual ? simulateArmJS(model, secondary_frames, world_up, right_base_pos, right_base_yaw_deg) : null,
  };
}

/**
 * Smoothly interpolate robot joint angles & telemetry metrics at arbitrary playback timestamp `t`.
 */
export function interpolateSimFrame(armSim, t) {
  const kfs = armSim?.keyframes;
  if (!kfs || !kfs.length) return null;
  if (t <= kfs[0].t || kfs.length === 1) return kfs[0];
  if (t >= kfs[kfs.length - 1].t) return kfs[kfs.length - 1];

  let lo = 0, hi = kfs.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (kfs[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const a = kfs[lo];
  const b = kfs[hi];
  const dt = Math.max(1e-6, b.t - a.t);
  const u = Math.max(0, Math.min(1, (t - a.t) / dt));

  const lerpArr = (arrA, arrB) => arrA.map((v, i) => v + (arrB[i] - v) * u);
  return {
    t,
    q_rad: lerpArr(a.q_rad, b.q_rad),
    qd_deg_s: lerpArr(a.qd_deg_s, b.qd_deg_s),
    limit_ratio: lerpArr(a.limit_ratio, b.limit_ratio),
    vel_ratio: lerpArr(a.vel_ratio, b.vel_ratio),
    pos_err_mm: a.pos_err_mm + (b.pos_err_mm - a.pos_err_mm) * u,
    rot_err_deg: a.rot_err_deg + (b.rot_err_deg - a.rot_err_deg) * u,
    manipulability: a.manipulability + (b.manipulability - a.manipulability) * u,
    min_link_z_m: a.min_link_z_m + (b.min_link_z_m - a.min_link_z_m) * u,
    gripper_mm: a.gripper_mm + (b.gripper_mm - a.gripper_mm) * u,
  };
}
