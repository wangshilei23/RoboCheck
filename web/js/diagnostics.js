/**
 * Pure ES6 browser diagnostics & Horn/Umeyama SE(3) rigid alignment engine.
 * Mirrors robocheck/alignment.py & robocheck/analyzer.py so GitHub Pages
 * runs 100% client-side with zero backend dependencies.
 */

export const DEFAULT_CONFIG = {
  position_jump_m: 0.05,
  jump_speed_mps: 3.0,
  jump_min_dist_m: 0.015,
  micro_glitch_min_m: 0.007,
  micro_glitch_accel_mps2: 28.0,
  max_dt_s: null,
  max_drop_rate_warn: 0.10,
  max_drop_rate_error: 0.25,
  freeze_min_frames: 10,
  freeze_pos_eps_m: 0.00005,
  freeze_ang_eps_rad: 0.0005,
  quat_norm_tol: 0.05,
  gripper_tol_mm: 0.5,
  drift_threshold_mm: 10.0,
  drift_min_frames: 3,
  rpe_delta_frames: 6,
};

export const DEFAULT_WORKSPACE = {
  name: "6-DoF Tabletop Arm",
  workspace_check_enabled: true,
  base_pos: [0.0, 0.0, 0.0],
  min_reach_m: 0.14,
  max_reach_m: 0.72,
  table_z_m: 0.02,
  max_z_m: 0.65,
  max_linear_speed_mps: 1.25,
  max_angular_speed_rps: 4.5,
  gripper_min_mm: 0.0,
  gripper_max_mm: 85.0,
};

function dist3(a, b) {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return Math.hypot(dx, dy, dz);
}

function mat3Vec(r, p) {
  return [
    r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
    r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
    r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
  ];
}

function quatAngleRad(q1, q2) {
  const n1 = Math.hypot(q1[0], q1[1], q1[2], q1[3]) || 1.0;
  const n2 = Math.hypot(q2[0], q2[1], q2[2], q2[3]) || 1.0;
  let dot = Math.abs(
    (q1[0] / n1) * (q2[0] / n2) +
    (q1[1] / n1) * (q2[1] / n2) +
    (q1[2] / n1) * (q2[2] / n2) +
    (q1[3] / n1) * (q2[3] / n2)
  );
  dot = Math.max(0.0, Math.min(1.0, dot));
  return 2.0 * Math.acos(dot);
}

function percentile(sortedVals, pct) {
  if (!sortedVals.length) return 0;
  if (sortedVals.length === 1) return sortedVals[0];
  const idx = (pct / 100) * (sortedVals.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(sortedVals.length - 1, lo + 1);
  const frac = idx - lo;
  return sortedVals[lo] * (1 - frac) + sortedVals[hi] * frac;
}

function jacobiEigen4x4(mat, maxSweeps = 50, tol = 1e-13) {
  const a = mat.map((row) => row.slice());
  const v = [
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
  ];

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let p = 0;
    let q = 1;
    let maxVal = Math.abs(a[0][1]);
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const val = Math.abs(a[i][j]);
        if (val > maxVal) {
          maxVal = val;
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < tol) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0
      ? 1 / (tau + Math.sqrt(1 + tau * tau))
      : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    for (let r = 0; r < 4; r++) {
      if (r !== p && r !== q) {
        const arp = a[r][p];
        const arq = a[r][q];
        a[r][p] = a[p][r] = c * arp - s * arq;
        a[r][q] = a[q][r] = s * arp + c * arq;
      }
    }
    for (let r = 0; r < 4; r++) {
      const vrp = v[r][p];
      const vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }
  return {
    eigenvalues: [a[0][0], a[1][1], a[2][2], a[3][3]],
    eigenvectors: v,
  };
}

function quatWxyzToRotMat(qw, qx, qy, qz) {
  const n = Math.hypot(qw, qx, qy, qz) || 1;
  const w = qw / n;
  const x = qx / n;
  const y = qy / n;
  const z = qz / n;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ];
}

export function alignSE3Rigid(sourcePts, targetPts) {
  const n = Math.min(sourcePts.length, targetPts.length);
  if (n === 0) {
    return {
      rot: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      trans: [0, 0, 0],
      quat: [0, 0, 0, 1],
    };
  }

  const muP = [0, 0, 0];
  const muQ = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) {
      muP[k] += sourcePts[i][k];
      muQ[k] += targetPts[i][k];
    }
  }
  for (let k = 0; k < 3; k++) {
    muP[k] /= n;
    muQ[k] /= n;
  }

  if (n < 3) {
    return {
      rot: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      trans: [muQ[0] - muP[0], muQ[1] - muP[1], muQ[2] - muP[2]],
      quat: [0, 0, 0, 1],
    };
  }

  const s = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let spread = 0;
  for (let i = 0; i < n; i++) {
    const px = sourcePts[i][0] - muP[0];
    const py = sourcePts[i][1] - muP[1];
    const pz = sourcePts[i][2] - muP[2];
    const qx = targetPts[i][0] - muQ[0];
    const qy = targetPts[i][1] - muQ[1];
    const qz = targetPts[i][2] - muQ[2];
    spread += px * px + py * py + pz * pz;
    s[0][0] += px * qx; s[0][1] += px * qy; s[0][2] += px * qz;
    s[1][0] += py * qx; s[1][1] += py * qy; s[1][2] += py * qz;
    s[2][0] += pz * qx; s[2][1] += pz * qy; s[2][2] += pz * qz;
  }

  if (spread < 1e-12) {
    return {
      rot: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      trans: [muQ[0] - muP[0], muQ[1] - muP[1], muQ[2] - muP[2]],
      quat: [0, 0, 0, 1],
    };
  }

  const [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
  const nMat = [
    [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
    [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
    [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
    [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ];

  const { eigenvalues, eigenvectors } = jacobiEigen4x4(nMat);
  let bestCol = 0;
  for (let i = 1; i < 4; i++) {
    if (eigenvalues[i] > eigenvalues[bestCol]) bestCol = i;
  }
  let qw = eigenvectors[0][bestCol];
  let qx = eigenvectors[1][bestCol];
  let qy = eigenvectors[2][bestCol];
  let qz = eigenvectors[3][bestCol];
  if (qw < 0) {
    qw = -qw; qx = -qx; qy = -qy; qz = -qz;
  }

  const rot = quatWxyzToRotMat(qw, qx, qy, qz);
  const rMuP = mat3Vec(rot, muP);
  const trans = [muQ[0] - rMuP[0], muQ[1] - rMuP[1], muQ[2] - rMuP[2]];
  return { rot, trans, quat: [qx, qy, qz, qw] };
}

export function evaluateDualTrack(episode, rpeDeltaFrames = 6) {
  const frames = episode.frames || [];
  const pairs = [];
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (
      f.ref_pos &&
      Array.isArray(f.pos) && f.pos.length === 3 && f.pos.every(Number.isFinite) &&
      Array.isArray(f.ref_pos) && f.ref_pos.length === 3 && f.ref_pos.every(Number.isFinite)
    ) {
      pairs.push({ idx: i, pos: f.pos, ref: f.ref_pos });
    }
  }
  if (pairs.length < 3) return null;

  const measPts = pairs.map((p) => p.pos);
  const refPts = pairs.map((p) => p.ref);
  const { rot, trans, quat } = alignSE3Rigid(measPts, refPts);

  const alignedPositions = new Array(frames.length).fill(null);
  const rawErrorsMm = new Array(frames.length).fill(null);
  const errorsMm = new Array(frames.length).fill(null);

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    if (Array.isArray(f.pos) && f.pos.length === 3 && f.pos.every(Number.isFinite)) {
      const rp = mat3Vec(rot, f.pos);
      alignedPositions[i] = [rp[0] + trans[0], rp[1] + trans[1], rp[2] + trans[2]];
    }
  }

  const validAligned = [];
  const validErrorsMm = [];
  let rawSqSum = 0;
  let sqSum = 0;

  for (let i = 0; i < pairs.length; i++) {
    const { idx, pos: p, ref: q } = pairs[i];
    const rawMm = dist3(p, q) * 1000;
    rawErrorsMm[idx] = rawMm;
    rawSqSum += rawMm * rawMm;

    const ap = alignedPositions[idx];
    validAligned.push(ap);

    const errMm = dist3(ap, q) * 1000;
    errorsMm[idx] = errMm;
    validErrorsMm.push(errMm);
    sqSum += errMm * errMm;
  }

  const n = validErrorsMm.length;
  const rawAteRmseMm = Math.sqrt(rawSqSum / n);
  const ateRmseMm = Math.sqrt(sqSum / n);
  const ateMeanMm = validErrorsMm.reduce((a, b) => a + b, 0) / n;
  const sortedErr = validErrorsMm.slice().sort((a, b) => a - b);
  const ateMedianMm = percentile(sortedErr, 50);
  const ateP95Mm = percentile(sortedErr, 95);
  const ateMaxMm = sortedErr[sortedErr.length - 1];

  const delta = Math.max(1, Math.min(rpeDeltaFrames, n - 1));
  let rpeSqSum = 0;
  let rpeCount = 0;
  for (let i = 0; i < n - delta; i++) {
    const dpA = [
      validAligned[i + delta][0] - validAligned[i][0],
      validAligned[i + delta][1] - validAligned[i][1],
      validAligned[i + delta][2] - validAligned[i][2],
    ];
    const dpR = [
      refPts[i + delta][0] - refPts[i][0],
      refPts[i + delta][1] - refPts[i][1],
      refPts[i + delta][2] - refPts[i][2],
    ];
    const rpeMm = dist3(dpA, dpR) * 1000;
    rpeSqSum += rpeMm * rpeMm;
    rpeCount++;
  }
  const rpeRmseMm = rpeCount ? Math.sqrt(rpeSqSum / rpeCount) : 0;
  const qwClamped = Math.max(-1, Math.min(1, Math.abs(quat[3])));
  const rotAngleDeg = (2 * Math.acos(qwClamped) * 180) / Math.PI;
  const transNormMm = Math.hypot(trans[0], trans[1], trans[2]) * 1000;

  return {
    frame_count: n,
    rotation_matrix: rot,
    rotation_quat_xyzw: quat,
    rotation_angle_deg: rotAngleDeg,
    translation_m: trans,
    translation_norm_mm: transNormMm,
    raw_ate_rmse_mm: rawAteRmseMm,
    ate_rmse_mm: ateRmseMm,
    ate_mean_mm: ateMeanMm,
    ate_median_mm: ateMedianMm,
    ate_p95_mm: ateP95Mm,
    ate_max_mm: ateMaxMm,
    rpe_rmse_mm: rpeRmseMm,
    rpe_delta_frames: delta,
    aligned_positions: alignedPositions,
    per_frame_error_mm: errorsMm,
    raw_per_frame_error_mm: rawErrorsMm,
  };
}

function mergeFlaggedRuns(frames, flagged, rule, severity, unit, labelFn, maxIndexGap = 2) {
  if (!flagged.length) return [];
  flagged.sort((a, b) => a[0] - b[0]);
  const events = [];
  let [runStart, peakVal] = flagged[0];
  let runEnd = runStart;

  for (let i = 1; i < flagged.length; i++) {
    const [idx, val] = flagged[i];
    if (idx - runEnd <= maxIndexGap) {
      runEnd = idx;
      if (Math.abs(val) > Math.abs(peakVal)) peakVal = val;
    } else {
      events.push({
        rule,
        severity,
        t_start: frames[runStart].t,
        t_end: frames[runEnd].t,
        frame_start: runStart,
        frame_end: runEnd,
        peak_value: peakVal,
        unit,
        message: labelFn(runStart, runEnd, peakVal),
      });
      runStart = runEnd = idx;
      peakVal = val;
    }
  }
  events.push({
    rule,
    severity,
    t_start: frames[runStart].t,
    t_end: frames[runEnd].t,
    frame_start: runStart,
    frame_end: runEnd,
    peak_value: peakVal,
    unit,
    message: labelFn(runStart, runEnd, peakVal),
  });
  return events;
}

function isFrameFinite(f) {
  return (
    Number.isFinite(f.t) &&
    Array.isArray(f.pos) && f.pos.length === 3 && f.pos.every(Number.isFinite) &&
    Array.isArray(f.quat) && f.quat.length === 4 && f.quat.every(Number.isFinite) &&
    Number.isFinite(f.gripper_mm ?? 0)
  );
}

export function analyzeEpisode(episode, workspaceOverride = null, configOverride = null) {
  const ws = { ...DEFAULT_WORKSPACE, ...(episode.workspace || {}), ...(workspaceOverride || {}) };
  const cfg = { ...DEFAULT_CONFIG, ...(configOverride || {}) };
  const frames = episode.frames || [];
  const n = frames.length;

  if (n < 2) {
    return {
      episode_id: episode.episode_id || "unknown",
      verdict: "FAIL",
      health_score: 0,
      frame_count: n,
      duration_s: 0,
      error_count: 1,
      warn_count: 0,
      workspace: ws,
      config: cfg,
      summary_metrics: {},
      events: [{
        rule: "insufficient_frames",
        severity: "error",
        t_start: 0,
        t_end: 0,
        frame_start: 0,
        frame_end: 0,
        peak_value: n,
        unit: "frames",
        message: `轨迹帧数不足（仅 ${n} 帧）`,
      }],
      alignment: null,
      series: { t: [], linear_speed_mps: [], angular_speed_rps: [], reach_m: [], gripper_mm: [], flags: [] },
    };
  }

  const expectedDt = 1.0 / Math.max(1.0, episode.fps_pose || 60.0);
  const maxDtS = cfg.max_dt_s != null ? cfg.max_dt_s : Math.max(0.08, 3.0 * expectedDt);
  const effFreezeFrames = Math.max(cfg.freeze_min_frames, Math.round(0.18 * Math.max(1.0, episode.fps_pose || 60.0)));
  const alignment = evaluateDualTrack(episode, cfg.rpe_delta_frames);

  const tSeries = [];
  const linSpeedSeries = [];
  const angSpeedSeries = [];
  const reachSeries = [];
  const gripperSeries = [];
  const frameFlags = Array.from({ length: n }, () => []);

  const badNumeric = [];
  const badQuat = [];
  const nonMono = [];
  const gaps = [];
  const jumps = [];
  const glitches = [];
  const linOvers = [];
  const angOvers = [];
  const reachOvers = [];
  const tableOvers = [];
  const gripOvers = [];

  const freezeRuns = [];
  let freezeStart = null;

  const effPos = (idx) => {
    if (alignment && idx < alignment.aligned_positions.length && alignment.aligned_positions[idx]) {
      return alignment.aligned_positions[idx];
    }
    return frames[idx].pos;
  };

  let minZ = Infinity;
  const posDts = [];
  const minSpeedDt = Math.min(0.002, 0.2 * expectedDt);

  for (let i = 0; i < n; i++) {
    const f = frames[i];
    const grip = f.gripper_mm ?? 0;
    tSeries.push(Number.isFinite(f.t) ? f.t : 0);
    gripperSeries.push(Number.isFinite(grip) ? grip : 0);

    if (!isFrameFinite(f)) {
      badNumeric.push([i, 1]);
      frameFlags[i].push("invalid_numeric");
      linSpeedSeries.push(0);
      angSpeedSeries.push(0);
      reachSeries.push(0);
      freezeStart = null;
      continue;
    }

    const qNorm = Math.hypot(f.quat[0], f.quat[1], f.quat[2], f.quat[3]);
    if (Math.abs(qNorm - 1.0) > cfg.quat_norm_tol) {
      badQuat.push([i, Math.abs(qNorm - 1.0)]);
      frameFlags[i].push("quaternion_invalid");
    }

    const pEval = effPos(i);
    if (pEval[2] < minZ) minZ = pEval[2];
    const reach = dist3(pEval, ws.base_pos);
    reachSeries.push(reach);

    if (ws.workspace_check_enabled !== false) {
      if (reach < ws.min_reach_m || reach > ws.max_reach_m) {
        reachOvers.push([i, reach]);
        frameFlags[i].push("workspace_reach_exceeded");
      }
      if (pEval[2] < ws.table_z_m || pEval[2] > ws.max_z_m) {
        tableOvers.push([i, pEval[2]]);
        frameFlags[i].push("table_collision");
      }
    }
    const hasGripper = episode.has_gripper !== false;
    if (hasGripper && (grip < ws.gripper_min_mm - cfg.gripper_tol_mm || grip > ws.gripper_max_mm + cfg.gripper_tol_mm)) {
      gripOvers.push([i, grip]);
      frameFlags[i].push("gripper_out_of_range");
    }

    if (i === 0 || !isFrameFinite(frames[i - 1])) {
      linSpeedSeries.push(0);
      angSpeedSeries.push(0);
      continue;
    }

    const prev = frames[i - 1];
    const dt = f.t - prev.t;
    if (dt <= 0) {
      nonMono.push([i, dt * 1000]);
      frameFlags[i].push("timestamp_non_monotonic");
      linSpeedSeries.push(0);
      angSpeedSeries.push(0);
      freezeStart = null;
      continue;
    }

    if (dt > maxDtS) {
      gaps.push([i, dt * 1000]);
      frameFlags[i].push("timestamp_gap");
    }
    posDts.push(dt);

    const stepDist = dist3(pEval, effPos(i - 1));
    const stepAng = quatAngleRad(f.quat, prev.quat);
    const linSpeed = stepDist / dt;
    const angSpeed = stepAng / dt;
    linSpeedSeries.push(linSpeed);
    angSpeedSeries.push(angSpeed);

    const isJump =
      (stepDist > cfg.position_jump_m && dt <= maxDtS) ||
      (linSpeed > cfg.jump_speed_mps && stepDist >= (cfg.jump_min_dist_m ?? 0.015));
    if (isJump) {
      jumps.push([i, stepDist * 1000]);
      frameFlags[i].push("position_jump");
    } else if (linSpeed > ws.max_linear_speed_mps && (dt >= minSpeedDt || stepDist >= 0.008)) {
      linOvers.push([i, linSpeed]);
      frameFlags[i].push("linear_speed_exceeded");
    }

    if (angSpeed > ws.max_angular_speed_rps) {
      angOvers.push([i, angSpeed]);
      frameFlags[i].push("angular_spike");
    }

    if (stepDist <= cfg.freeze_pos_eps_m && stepAng <= cfg.freeze_ang_eps_rad && dt <= maxDtS) {
      if (freezeStart === null) freezeStart = i - 1;
    } else {
      if (freezeStart !== null) {
        if (i - 1 - freezeStart + 1 >= effFreezeFrames) {
          freezeRuns.push([freezeStart, i - 1]);
        }
        freezeStart = null;
      }
    }
  }
  if (freezeStart !== null && n - 1 - freezeStart + 1 >= effFreezeFrames) {
    freezeRuns.push([freezeStart, n - 1]);
  }

  // Micro-glitch detection (7..50mm local residual + non-physical acceleration impulse)
  const jumpIdxSet = new Set(jumps.map((j) => j[0]));
  for (let i = 1; i < n - 1; i++) {
    if (jumpIdxSet.has(i) || jumpIdxSet.has(i - 1) || jumpIdxSet.has(i + 1)) continue;
    if (!isFrameFinite(frames[i - 1]) || !isFrameFinite(frames[i]) || !isFrameFinite(frames[i + 1])) continue;
    const dt1 = frames[i].t - frames[i - 1].t;
    const dt2 = frames[i + 1].t - frames[i].t;
    if (dt1 <= 0 || dt2 <= 0 || dt1 > maxDtS || dt2 > maxDtS) continue;

    const pPrev = effPos(i - 1);
    const pCur = effPos(i);
    const pNext = effPos(i + 1);
    const alpha1 = dt1 / (dt1 + dt2);
    const pred1 = [
      pPrev[0] + alpha1 * (pNext[0] - pPrev[0]),
      pPrev[1] + alpha1 * (pNext[1] - pPrev[1]),
      pPrev[2] + alpha1 * (pNext[2] - pPrev[2]),
    ];
    let bestRes = dist3(pCur, pred1);
    const v1 = [(pCur[0] - pPrev[0]) / dt1, (pCur[1] - pPrev[1]) / dt1, (pCur[2] - pPrev[2]) / dt1];
    const v2 = [(pNext[0] - pCur[0]) / dt2, (pNext[1] - pCur[1]) / dt2, (pNext[2] - pCur[2]) / dt2];
    const accel = dist3(v2, v1) / (0.5 * (dt1 + dt2));

    if (i >= 2 && i <= n - 3 && isFrameFinite(frames[i - 2]) && isFrameFinite(frames[i + 2])) {
      const dtL = frames[i].t - frames[i - 2].t;
      const dtR = frames[i + 2].t - frames[i].t;
      if (dtL > 0 && dtR > 0 && dtL <= 2.2 * maxDtS && dtR <= 2.2 * maxDtS) {
        const pL2 = effPos(i - 2);
        const pR2 = effPos(i + 2);
        const alpha2 = dtL / (dtL + dtR);
        const pred2 = [
          pL2[0] + alpha2 * (pR2[0] - pL2[0]),
          pL2[1] + alpha2 * (pR2[1] - pL2[1]),
          pL2[2] + alpha2 * (pR2[2] - pL2[2]),
        ];
        const res2 = dist3(pCur, pred2);
        if (res2 > bestRes && accel >= cfg.micro_glitch_accel_mps2) bestRes = res2;
      }
    }

    if (bestRes >= cfg.micro_glitch_min_m && bestRes < cfg.position_jump_m && accel >= cfg.micro_glitch_accel_mps2) {
      glitches.push([i, bestRes * 1000]);
      frameFlags[i].push("micro_glitch");
    }
  }

  const events = [];
  events.push(...mergeFlaggedRuns(frames, badNumeric, "invalid_numeric", "error", "frames", (a, b) => `存在 NaN/Inf 异常数值（帧 ${a}~${b}）`));
  events.push(...mergeFlaggedRuns(frames, badQuat, "quaternion_invalid", "error", "norm_err", (_a, _b, v) => `四元数未归一化（模长偏差 ${v.toFixed(3)}）`));
  events.push(...mergeFlaggedRuns(frames, nonMono, "timestamp_non_monotonic", "error", "ms", (_a, _b, v) => `时间戳倒退或重复（dt=${v.toFixed(1)}ms）`, 1));
  events.push(...mergeFlaggedRuns(frames, gaps, "timestamp_gap", "error", "ms", (_a, _b, v) => `传感器时间戳断档（最大间隔 ${v.toFixed(0)}ms）`, 1));

  for (const [fs, fe] of freezeRuns) {
    for (let k = fs; k <= fe; k++) frameFlags[k].push("tracking_freeze");
    const spanMs = (frames[fe].t - frames[fs].t) * 1000;
    events.push({
      rule: "tracking_freeze",
      severity: "error",
      t_start: frames[fs].t,
      t_end: frames[fe].t,
      frame_start: fs,
      frame_end: fe,
      peak_value: fe - fs + 1,
      unit: "frames",
      message: `追踪冻结卡死（连续 ${fe - fs + 1} 帧 / ${spanMs.toFixed(0)}ms 坐标静止）`,
    });
  }

  events.push(...mergeFlaggedRuns(frames, jumps, "position_jump", "error", "mm", (_a, _b, v) => `定位瞬移跳变（单步突变峰值 ${v.toFixed(1)}mm）`, 10));
  events.push(...mergeFlaggedRuns(frames, glitches, "micro_glitch", "warn", "mm", (_a, _b, v) => `疑似定位小毛刺/微跳变（偏离平滑轨迹 ${v.toFixed(1)}mm，非人手惯性尖刺，建议复核）`, 4));
  events.push(...mergeFlaggedRuns(frames, linOvers, "linear_speed_exceeded", "warn", "m/s", (_a, _b, v) => `末端线速度超限（峰值 ${v.toFixed(2)} m/s > ${ws.max_linear_speed_mps.toFixed(2)}）`));
  events.push(...mergeFlaggedRuns(frames, angOvers, "angular_spike", "error", "rad/s", (_a, _b, v) => `手腕角速度突变超限（峰值 ${v.toFixed(2)} rad/s > ${ws.max_angular_speed_rps.toFixed(2)}）`));
  events.push(...mergeFlaggedRuns(frames, reachOvers, "workspace_reach_exceeded", "error", "m", (_a, _b, v) => `超出机械臂可达工作空间（半径 ${v.toFixed(3)}m，允许 ${ws.min_reach_m.toFixed(2)}~${ws.max_reach_m.toFixed(2)}m）`));
  events.push(...mergeFlaggedRuns(
    frames,
    tableOvers,
    "table_collision",
    "error",
    "m",
    (_a, _b, v) => (v < ws.table_z_m
      ? `穿透桌面安全红线（Z=${v.toFixed(3)}m < ${ws.table_z_m.toFixed(2)}m）`
      : `超过高度上限（Z=${v.toFixed(3)}m > ${ws.max_z_m.toFixed(2)}m）`)
  ));
  events.push(...mergeFlaggedRuns(frames, gripOvers, "gripper_out_of_range", "warn", "mm", (_a, _b, v) => `夹爪读数超出行程（峰值 ${v.toFixed(1)}mm，允许 ${ws.gripper_min_mm.toFixed(0)}~${ws.gripper_max_mm.toFixed(0)}mm）`));

  // Sampling rate stability & cumulative drop rate check
  const finiteTs = frames.filter(isFrameFinite).map((f) => f.t);
  const actualSpanS = finiteTs.length >= 2 ? Math.max(0, finiteTs[finiteTs.length - 1] - finiteTs[0]) : 0;
  let nominalHz = episode.fps_pose || 60.0;
  let actualHz = 0;
  let dropRate = 0;
  if (posDts.length && actualSpanS > 0) {
    const sortedDts = posDts.slice().sort((a, b) => a - b);
    const medDt = sortedDts[Math.floor(sortedDts.length / 2)];
    if (medDt > 1e-6) nominalHz = 1.0 / medDt;
    actualHz = posDts.length / actualSpanS;
    const expectedIntervals = Math.max(1, Math.round(actualSpanS * nominalHz));
    const missingIntervals = Math.max(0, expectedIntervals - posDts.length);
    dropRate = missingIntervals / expectedIntervals;
    if (actualSpanS >= 0.5 && posDts.length >= 10) {
      if (dropRate > (cfg.max_drop_rate_error ?? 0.25)) {
        events.push({
          rule: "sampling_drop_rate",
          severity: "error",
          t_start: finiteTs[0],
          t_end: finiteTs[finiteTs.length - 1],
          frame_start: 0,
          frame_end: Math.max(0, n - 1),
          peak_value: Math.round(dropRate * 10000) / 100,
          unit: "%",
          message: `位姿采样严重丢帧（丢帧率 ${(dropRate * 100).toFixed(1)}% > ${((cfg.max_drop_rate_error ?? 0.25) * 100).toFixed(0)}%，实测 ${actualHz.toFixed(1)}Hz / 标称 ${nominalHz.toFixed(1)}Hz）`,
        });
      } else if (dropRate > (cfg.max_drop_rate_warn ?? 0.10)) {
        events.push({
          rule: "sampling_drop_rate",
          severity: "warn",
          t_start: finiteTs[0],
          t_end: finiteTs[finiteTs.length - 1],
          frame_start: 0,
          frame_end: Math.max(0, n - 1),
          peak_value: Math.round(dropRate * 10000) / 100,
          unit: "%",
          message: `位姿采样丢帧偏高（丢帧率 ${(dropRate * 100).toFixed(1)}% > ${((cfg.max_drop_rate_warn ?? 0.10) * 100).toFixed(0)}%，实测 ${actualHz.toFixed(1)}Hz / 标称 ${nominalHz.toFixed(1)}Hz）`,
        });
      }
    }
  }

  if (alignment) {
    const rawDrift = [];
    for (let i = 0; i < alignment.per_frame_error_mm.length; i++) {
      const errV = alignment.per_frame_error_mm[i];
      if (errV != null && errV > cfg.drift_threshold_mm) {
        rawDrift.push([i, errV]);
      }
    }
    const candidates = mergeFlaggedRuns(
      frames,
      rawDrift,
      "tracking_drift",
      "warn",
      "mm",
      (_a, _b, v) => `双轨定位漂移超阈值（峰值误差 ${v.toFixed(1)}mm > ${cfg.drift_threshold_mm.toFixed(1)}mm）`,
      3
    );
    for (const ev of candidates) {
      if (ev.frame_end - ev.frame_start + 1 >= cfg.drift_min_frames) {
        events.push(ev);
        for (let k = ev.frame_start; k <= ev.frame_end; k++) frameFlags[k].push("tracking_drift");
      }
    }
  }

  // Tag primary arm events when dual-arm
  const isDualArm = Boolean(episode.is_dual_arm && Array.isArray(episode.secondary_frames) && episode.secondary_frames.length >= 2);
  if (isDualArm) {
    for (const ev of events) {
      ev.arm = "left";
      ev.message = `[左手] ${ev.message}`;
    }
  } else {
    for (const ev of events) {
      ev.arm = ev.arm || "main";
    }
  }

  // Analyze secondary arm (right_hand) in browser mode too
  let secondarySeries = null;
  if (isDualArm) {
    const secEp = {
      episode_id: `${episode.episode_id}__right`,
      fps_pose: episode.secondary_fps_pose || episode.fps_pose || 60,
      fps_video: episode.fps_video || 30,
      workspace: ws,
      frames: episode.secondary_frames,
      is_dual_arm: false,
      device_mode: episode.device_mode || "handheld_umi",
      has_gripper: episode.has_gripper !== false,
    };
    const secRep = analyzeEpisode(secEp, ws, cfg);
    for (const ev of secRep.events) {
      ev.arm = "right";
      ev.message = `[右手] ${ev.message}`;
      events.push(ev);
    }
    secondarySeries = secRep.series;
  }

  // Video file completeness check (always flag dual-arm single-side missing video;
  // also flag missing video when batch expects videos via episode.expect_video)
  const tFirst = Number.isFinite(frames[0].t) ? frames[0].t : 0;
  const tLast = Number.isFinite(frames[n - 1].t) ? frames[n - 1].t : tFirst;
  const hasPrimVid = Boolean(episode.video_file || episode.video_url);
  const hasSecVid = Boolean(episode.secondary_video_file || episode.secondary_video_url);
  const expectVid = Boolean(episode.expect_video);
  if (isDualArm) {
    if (hasPrimVid !== hasSecVid) {
      const missArm = !hasPrimVid ? "left" : "right";
      const missTag = !hasPrimVid ? "[左手]" : "[右手]";
      const otherZh = !hasPrimVid ? "右手" : "左手";
      events.push({
        rule: "missing_video",
        severity: "error",
        t_start: tFirst,
        t_end: tLast,
        frame_start: 0,
        frame_end: Math.max(0, n - 1),
        peak_value: 1,
        unit: "files",
        message: `${missTag} 视频文件缺失（仅${otherZh}存在视频，疑似采集或回传不完整）`,
        arm: missArm,
      });
    } else if (expectVid && !hasPrimVid && !hasSecVid) {
      events.push({
        rule: "missing_video",
        severity: "error",
        t_start: tFirst,
        t_end: tLast,
        frame_start: 0,
        frame_end: Math.max(0, n - 1),
        peak_value: 2,
        unit: "files",
        message: "视频文件缺失（双路视频均未找到，本批多数会话均含视频，疑似回传残缺）",
        arm: "main",
      });
    }
  } else if (expectVid && !hasPrimVid) {
    events.push({
      rule: "missing_video",
      severity: "error",
      t_start: tFirst,
      t_end: tLast,
      frame_start: 0,
      frame_end: Math.max(0, n - 1),
      peak_value: 1,
      unit: "files",
      message: "视频文件缺失（未找到配对视频文件，本批多数会话均含视频，疑似回传残缺）",
      arm: "main",
    });
  }

  // Merge server-side FFmpeg visual-pose cross-verification results if present
  let visualSummary = null;
  if (episode.server_report) {
    visualSummary = episode.server_report.visual_summary || null;
    const srvEvents = episode.server_report.events || [];
    const serverOnlyVideoRules = new Set([
      "video_black_frame",
      "video_frozen",
      "video_unreadable",
      "video_timestamp_mismatch",
      "video_frame_count_mismatch",
      "video_truncated",
    ]);
    for (const sev of srvEvents) {
      if (serverOnlyVideoRules.has(sev.rule)) {
        events.push({ ...sev });
        continue;
      }
      if (sev.rule === "missing_video") {
        if (!events.some((ev) => ev.rule === "missing_video")) {
          events.push({ ...sev });
        }
        continue;
      }
      if (!sev.visual_check) continue;
      const match = events.find(
        (ev) =>
          ev.rule === sev.rule &&
          (ev.arm || "main") === (sev.arm || "main") &&
          Math.abs(ev.t_start - sev.t_start) < 0.25
      );
      if (match) {
        match.visual_check = sev.visual_check;
        match.severity = sev.severity;
      }
    }
  }

  events.sort((a, b) => (a.t_start - b.t_start) || (a.severity === "error" ? -1 : 1));
  const errorCount = events.filter((e) => e.severity === "error").length;
  const warnCount = events.filter((e) => e.severity === "warn").length;
  const verdict = errorCount > 0 ? "FAIL" : warnCount > 0 ? "WARN" : "PASS";
  const healthScore = Math.max(0, 100 - errorCount * 16 - warnCount * 7);
  let durationS = actualSpanS;
  if (isDualArm) {
    const sfFin = episode.secondary_frames.filter(isFrameFinite);
    if (sfFin.length >= 2) {
      durationS = Math.max(durationS, Math.max(0, sfFin[sfFin.length - 1].t - sfFin[0].t));
    }
  }

  const summaryMetrics = {
    max_linear_speed_mps: Math.max(...linSpeedSeries, 0),
    max_angular_speed_rps: Math.max(...angSpeedSeries, 0),
    min_reach_m: reachSeries.length ? Math.min(...reachSeries) : 0,
    max_reach_m: Math.max(...reachSeries, 0),
    min_z_m: Number.isFinite(minZ) ? minZ : 0,
    max_gripper_mm: Math.max(...gripperSeries, 0),
    anomalous_frame_ratio: frameFlags.filter((fl) => fl.length > 0).length / n,
    nominal_hz: Math.round(nominalHz * 100) / 100,
    actual_hz: Math.round(actualHz * 100) / 100,
    drop_rate: Math.round(dropRate * 10000) / 10000,
  };
  if (alignment) {
    summaryMetrics.ate_rmse_mm = alignment.ate_rmse_mm;
    summaryMetrics.ate_p95_mm = alignment.ate_p95_mm;
    summaryMetrics.ate_max_mm = alignment.ate_max_mm;
    summaryMetrics.rpe_rmse_mm = alignment.rpe_rmse_mm;
  }

  const series = {
    t: tSeries,
    linear_speed_mps: linSpeedSeries,
    angular_speed_rps: angSpeedSeries,
    reach_m: reachSeries,
    gripper_mm: gripperSeries,
    flags: frameFlags,
  };
  if (alignment) {
    series.error_mm = alignment.per_frame_error_mm;
  }
  if (secondarySeries) {
    series.secondary = secondarySeries;
  }

  return {
    episode_id: episode.episode_id,
    verdict,
    health_score: healthScore,
    frame_count: n,
    duration_s: durationS,
    error_count: errorCount,
    warn_count: warnCount,
    workspace: ws,
    config: cfg,
    summary_metrics: summaryMetrics,
    events,
    alignment,
    visual_summary: visualSummary,
    series,
  };
}

/** Binary search nearest frame index for timestamp t. */
export function findFrameIndexAt(frames, t) {
  if (!frames.length) return 0;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t < t) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].t - t) < Math.abs(frames[lo].t - t)) {
    return lo - 1;
  }
  return lo;
}

/** Parse simple user-dropped CSV (columns: t,x,y,z[,qx,qy,qz,qw,gripper_mm,ref_x,ref_y,ref_z]). */
export function parseCsvEpisode(text, filename = "custom.csv") {
  const lines = text.trim().split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) throw new Error("CSV 至少需要表头和 1 行数据");
  const headers = lines[0].split(",").map((h) => h.trim().toLowerCase());
  const idx = (names) => {
    for (const nm of names) {
      const i = headers.indexOf(nm);
      if (i !== -1) return i;
    }
    return -1;
  };
  const iT = idx(["t", "time", "timestamp", "timestamp_s"]);
  const iX = idx(["x", "pos_x", "px"]);
  const iY = idx(["y", "pos_y", "py"]);
  const iZ = idx(["z", "pos_z", "pz"]);
  if (iT < 0 || iX < 0 || iY < 0 || iZ < 0) {
    throw new Error("CSV 缺少必需列：t, x, y, z");
  }
  const iQx = idx(["qx", "quat_x"]);
  const iQy = idx(["qy", "quat_y"]);
  const iQz = idx(["qz", "quat_z"]);
  const iQw = idx(["qw", "quat_w"]);
  const iGrip = idx(["gripper_mm", "gripper", "width_mm"]);
  const iRx = idx(["ref_x", "gt_x"]);
  const iRy = idx(["ref_y", "gt_y"]);
  const iRz = idx(["ref_z", "gt_z"]);
  const hasRef = iRx >= 0 && iRy >= 0 && iRz >= 0;

  const frames = [];
  for (let r = 1; r < lines.length; r++) {
    const cols = lines[r].split(",").map((c) => Number(c.trim()));
    if (cols.length < 4) continue;
    const frame = {
      t: cols[iT],
      pos: [cols[iX], cols[iY], cols[iZ]],
      quat: (iQx >= 0 && iQy >= 0 && iQz >= 0 && iQw >= 0)
        ? [cols[iQx], cols[iQy], cols[iQz], cols[iQw]]
        : [0, 0, 0, 1],
      gripper_mm: iGrip >= 0 ? cols[iGrip] : 40,
    };
    if (hasRef) frame.ref_pos = [cols[iRx], cols[iRy], cols[iRz]];
    frames.push(frame);
  }
  const dt = frames.length >= 2 ? Math.max(1e-4, (frames[frames.length - 1].t - frames[0].t) / (frames.length - 1)) : 1 / 60;
  return {
    episode_id: filename.replace(/\.[^.]+$/, ""),
    title: `自定义 CSV · ${filename}`,
    description: "浏览器本地只读解析的用户 CSV 轨迹文件（不上传任何服务器）。",
    fps_pose: Math.round(1 / dt),
    fps_video: 30,
    duration_s: frames.length >= 2 ? frames[frames.length - 1].t - frames[0].t : 0,
    video_file: null,
    source_format: "user-csv",
    has_reference_track: hasRef,
    tags: ["local-import", "csv"],
    workspace: { ...DEFAULT_WORKSPACE },
    frames,
  };
}

/** Parse 2-column TUM gripper text (`timestamp value`) into sorted [tSec, val] pairs. */
export function parseGripperTum(text) {
  const pairs = [];
  for (const raw of text.split(/\r?\n/)) {
    const s = raw.trim();
    if (!s || s.startsWith("#")) continue;
    const parts = s.replace(/,/g, " ").split(/\s+/);
    if (parts.length < 2) continue;
    const t = Number(parts[0]);
    const v = Number(parts[1]);
    if (Number.isFinite(t) && Number.isFinite(v)) pairs.push([t, v]);
  }
  pairs.sort((a, b) => a[0] - b[0]);
  return pairs;
}

function interpolateGripper(poseAbsTs, gripPairs) {
  if (!gripPairs || !gripPairs.length) return poseAbsTs.map(() => 40.0);
  const m = gripPairs.length;
  const out = [];
  let j = 0;
  for (const t of poseAbsTs) {
    while (j + 1 < m && gripPairs[j + 1][0] < t) j++;
    if (t <= gripPairs[0][0]) out.push(gripPairs[0][1]);
    else if (j + 1 >= m) out.push(gripPairs[m - 1][1]);
    else {
      const [t0, v0] = gripPairs[j];
      const [t1, v1] = gripPairs[j + 1];
      const span = t1 - t0;
      out.push(span <= 1e-9 ? v0 : v0 + Math.max(0, Math.min(1, (t - t0) / span)) * (v1 - v0));
    }
  }
  return out;
}

/** Parse standard TUM 8-col whitespace-separated pose `.txt` (`t x y z qx qy qz qw`), with optional 2-col gripper fusion. */
export function parseTumEpisode(text, filename = "trajectory.txt", gripperText = null) {
  const rawTs = [];
  const rawPos = [];
  const rawQuat = [];
  const inlineGrip = [];
  let hasInlineGrip = false;

  for (const raw of text.split(/\r?\n/)) {
    const s = raw.trim();
    if (!s || s.startsWith("#")) continue;
    const parts = s.replace(/,/g, " ").split(/\s+/);
    if (parts.length < 8) continue;
    const nums = parts.slice(0, 8).map(Number);
    if (!nums.every(Number.isFinite)) continue;
    rawTs.push(nums[0]);
    rawPos.push([nums[1], nums[2], nums[3]]);
    rawQuat.push([nums[4], nums[5], nums[6], nums[7]]);
    if (parts.length >= 9 && Number.isFinite(Number(parts[8]))) {
      hasInlineGrip = true;
      inlineGrip.push(Number(parts[8]));
    } else {
      inlineGrip.push(40.0);
    }
  }
  if (!rawPos.length) {
    throw new Error(`TUM 文件 ${filename} 未解析到有效 8 列位姿数据`);
  }

  // Scale timestamps to seconds without shifting yet so gripper absolute timestamps match
  const diffs = [];
  for (let i = 1; i < rawTs.length; i++) {
    if (rawTs[i] !== rawTs[i - 1]) diffs.push(Math.abs(rawTs[i] - rawTs[i - 1]));
  }
  diffs.sort((a, b) => a - b);
  const medDt = diffs.length ? diffs[diffs.length >> 1] : 0;
  const mag = Math.abs(rawTs[0]);
  const scale = (mag > 1e16 || medDt > 1e5) ? 1e-9 : (mag > 1e13 || medDt > 1e2) ? 1e-6 : (mag > 1e11 || medDt > 5) ? 1e-3 : 1;
  const absTs = rawTs.map((t) => t * scale);

  let grippers = hasInlineGrip ? inlineGrip : rawPos.map(() => 0.0);
  let hasRealGripper = hasInlineGrip;
  if (gripperText) {
    const gPairs = parseGripperTum(gripperText);
    if (gPairs.length) {
      grippers = interpolateGripper(absTs, gPairs);
      hasRealGripper = true;
    }
  }

  const t0 = Math.abs(absTs[0]) > 1e5 ? absTs[0] : 0;
  const relTs = absTs.map((t) => t - t0);
  const frames = relTs.map((t, i) => ({
    t,
    pos: rawPos[i],
    quat: rawQuat[i],
    gripper_mm: grippers[i],
  }));

  const posDts = [];
  for (let i = 1; i < relTs.length; i++) {
    if (relTs[i] > relTs[i - 1]) posDts.push(relTs[i] - relTs[i - 1]);
  }
  posDts.sort((a, b) => a - b);
  const fpsPose = posDts.length ? Math.round(1 / Math.max(1e-5, posDts[posDts.length >> 1])) : 60;

  const p0 = rawPos[0];
  const startsNearOrigin = Math.hypot(p0[0], p0[1], p0[2]) < 0.05;
  const lowName = String(filename || "").toLowerCase();
  const egoHint = ["ego", "head", "fisheye", "cam_pose", "camera_pose"].some((k) => lowName.includes(k));
  const deviceMode = (egoHint || !hasRealGripper) ? "ego_camera" : "handheld_umi";

  const ws = { ...DEFAULT_WORKSPACE };
  ws.workspace_check_enabled = false;
  if (deviceMode === "ego_camera") {
    ws.name = "Ego / 自由空间无夹爪相机 (6DoF)";
    ws.max_angular_speed_rps = 6.5;
  } else {
    ws.name = startsNearOrigin ? "Handheld Relative Frame (原点归零)" : "Handheld Free-Space UMI (无固定底座)";
    ws.gripper_max_mm = 115.0;
  }

  const modeNote =
    deviceMode === "ego_camera"
      ? "无夹爪自由空间 6DoF 相机"
      : startsNearOrigin
        ? "相对归零坐标"
        : "自由空间绝对坐标";

  return {
    episode_id: filename.replace(/\.[^.]+$/, ""),
    title: `${filename.replace(/\.[^.]+$/, "")} · TUM`,
    description: `只读加载自 TUM 轨迹（${frames.length} 帧 @ ${fpsPose} Hz · ${modeNote}）`,
    fps_pose: fpsPose,
    fps_video: 30,
    duration_s: frames.length >= 2 ? frames[frames.length - 1].t - frames[0].t : 0,
    video_file: null,
    source_format: "tum",
    has_reference_track: false,
    device_mode: deviceMode,
    has_gripper: hasRealGripper,
    tags: ["tum", ...(startsNearOrigin ? ["relative-origin"] : []), deviceMode === "ego_camera" ? "ego-camera" : "handheld-umi"],
    workspace: ws,
    frames,
  };
}

function quatNorm(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

export function quatMulXyzw(q1, q2) {
  const [x1, y1, z1, w1] = q1;
  const [x2, y2, z2, w2] = q2;
  return [
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
  ];
}

function quatToRotVec(q) {
  let [qx, qy, qz, qw] = quatNorm(q);
  if (qw < 0) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
  const vn = Math.hypot(qx, qy, qz);
  if (vn < 1e-10) return [0, 0, 0];
  const ang = 2 * Math.atan2(vn, Math.max(-1, Math.min(1, qw)));
  const s = ang / vn;
  return [qx * s, qy * s, qz * s];
}

/** Browser-side AX=XB hand-eye extrinsic solver (mirrors robocheck/alignment.py). */
export function solveHandEyeExtrinsic(rawQuats, mergedQuats, minAngleDeg = 8.0) {
  const n = Math.min(rawQuats.length, mergedQuats.length);
  if (n < 10) return null;
  const minRad = (minAngleDeg * Math.PI) / 180;
  const step = Math.max(1, Math.floor(n / 60));
  const idxs = [];
  for (let i = 0; i < n; i += step) idxs.push(i);
  if (idxs[idxs.length - 1] !== n - 1) idxs.push(n - 1);

  const wmList = [];
  const wrList = [];
  for (let a = 0; a < idxs.length; a++) {
    const i = idxs[a];
    const qr = quatNorm(rawQuats[i]);
    const qm = quatNorm(mergedQuats[i]);
    const qrInv = [-qr[0], -qr[1], -qr[2], qr[3]];
    const qmInv = [-qm[0], -qm[1], -qm[2], qm[3]];
    for (const lag of [1, 3, 7, 15]) {
      const b = a + lag;
      if (b >= idxs.length) break;
      const j = idxs[b];
      const wr = quatToRotVec(quatMulXyzw(qrInv, quatNorm(rawQuats[j])));
      const wm = quatToRotVec(quatMulXyzw(qmInv, quatNorm(mergedQuats[j])));
      const nr = Math.hypot(wr[0], wr[1], wr[2]);
      const nm = Math.hypot(wm[0], wm[1], wm[2]);
      if (nr >= minRad && nm >= minRad && Math.abs(nr - nm) < (25 * Math.PI) / 180) {
        wmList.push(wm);
        wrList.push(wr);
      }
    }
  }
  if (wmList.length < 3) return null;

  const srcSym = wmList.concat(wmList.map((v) => [-v[0], -v[1], -v[2]]));
  const tgtSym = wrList.concat(wrList.map((v) => [-v[0], -v[1], -v[2]]));
  const { rot, quat } = alignSE3Rigid(srcSym, tgtSym);

  let errSum = 0;
  for (let k = 0; k < wmList.length; k++) {
    const pred = mat3Vec(rot, wmList[k]);
    const wr = wrList[k];
    const np = Math.hypot(pred[0], pred[1], pred[2]) || 1;
    const nr = Math.hypot(wr[0], wr[1], wr[2]) || 1;
    const cosA = Math.max(-1, Math.min(1, (pred[0] * wr[0] + pred[1] * wr[1] + pred[2] * wr[2]) / (np * nr)));
    errSum += (Math.acos(cosA) * 180) / Math.PI;
  }
  const meanErr = errSum / wmList.length;
  if (meanErr > 12.0) return null;
  return { quat_xyzw: quatNorm(quat), residual_deg: meanErr, pairs_used: wmList.length };
}
