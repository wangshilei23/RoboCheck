/**
 * RoboCheck Workbench Master Controller
 * Orchestrates dual-arm 3D viewer, dual synchronized videos (with FFmpeg
 * loading/codec status), telemetry charts, visual-pose verification cards,
 * live workspace fence sliders, and Batch QA Queue.
 */

import {
  DEFAULT_CONFIG,
  DEFAULT_WORKSPACE,
  analyzeEpisode,
  findFrameIndexAt,
  parseCsvEpisode,
  parseTumEpisode,
} from "./diagnostics.js";
import { TrajectoryViewer3D } from "./viewer3d.js";
import { TelemetryChart } from "./charts.js";
import { BatchWorkbench } from "./batch_ui.js";
import { interpolateSimFrame, simulateEpisodeLocalJS } from "./robot_sim.js";

const RULE_TITLES = {
  position_jump: "定位瞬移跳变",
  micro_glitch: "定位小毛刺/微跳变",
  timestamp_gap: "时间戳断档",
  timestamp_non_monotonic: "时间戳倒退/重复",
  tracking_freeze: "追踪冻结卡死",
  linear_speed_exceeded: "线速度超限",
  angular_spike: "角速度突变",
  workspace_reach_exceeded: "超出机械臂工作空间",
  table_collision: "桌面红线/高度越界",
  gripper_out_of_range: "夹爪行程超限",
  tracking_drift: "双轨定位漂移",
  quaternion_invalid: "四元数异常",
  invalid_numeric: "数值 NaN/Inf 异常",
  video_black_frame: "视频黑帧异常",
  video_frozen: "视频画面卡死冻结",
  video_unreadable: "视频无法解码",
  video_too_short: "视频时长过短",
  video_low_fps: "视频帧率偏低",
  video_low_resolution: "视频分辨率偏低",
  video_overexposed: "画面严重过曝",
  video_blurry: "画面持续模糊失焦",
  video_cut_or_flash: "画面突变闪帧/跳切",
  video_low_activity: "整段运动过低/静滞无效",
  video_timestamp_mismatch: "视频时长与时间戳不符",
  video_frame_count_mismatch: "视频帧数与时间戳不符",
  video_truncated: "视频时长截断",
  sampling_drop_rate: "位姿采样丢帧率偏高",
  missing_video: "视频文件缺失",
};

const state = {
  viewMode: "inspector", // "batch" | "inspector"
  serverAvailable: false,
  activeBatchItemId: null,
  sourceMode: "demo", // "demo" | "server" | "browser"
  rigConfig: {
    model_type: "builtin_umi",
    custom_model_url: null,
    custom_model_name: null,
    ref_image_urls: [],
    world_up: "z_up",
    pose_source: "raw",
    rot_deg: [0, 0, 0],
    offset_m: [0, 0, 0],
    scale: 1.0,
  },
  demos: [],
  activeDemoId: null,
  episode: null,
  report: null,
  workspace: { ...DEFAULT_WORKSPACE },
  config: { ...DEFAULT_CONFIG },
  playing: false,
  playbackRate: 1.0,
  currentT: 0,
  duration: 0,
  hasVideoLeft: false,
  hasVideoRight: false,
  lastTickMs: 0,
  robotSim: {
    catalog: [],
    enabled: false,
    robotId: "agilex_piper",
    result: null,
    activeGaugeArm: "left",
    autoLeftBase: null,
    autoRightBase: null,
    autoYawDeg: 0,
    offsetX: 0,
    offsetY: 0,
    offsetZ: 0,
    yawDeltaDeg: 0,
    dualSpacingM: 0.6,
    solving: false,
  },
};

const els = {
  btnViewBatch: document.getElementById("btnViewBatch"),
  btnViewInspector: document.getElementById("btnViewInspector"),
  batchView: document.getElementById("batchView"),
  inspectorView: document.getElementById("inspectorView"),
  timelineBar: document.getElementById("timelineBar"),
  reviewStrip: document.getElementById("reviewStrip"),
  btnBackBatch: document.getElementById("btnBackBatch"),
  reviewEpName: document.getElementById("reviewEpName"),
  demoSwitcher: document.getElementById("demoSwitcher"),
  demoSelect: document.getElementById("demoSelect"),
  verdictPill: document.getElementById("verdictPill"),
  viewport3d: document.getElementById("viewport3d"),
  fileInput: document.getElementById("fileInput"),
  btnExportReport: document.getElementById("btnExportReport"),
  poseSourceGroup: document.getElementById("poseSourceGroup"),
  worldUpGroup: document.getElementById("worldUpGroup"),
  armFilterGroup: document.getElementById("armFilterGroup"),
  btnOpenRigModal: document.getElementById("btnOpenRigModal"),
  btnCloseRigModal: document.getElementById("btnCloseRigModal"),
  rigDrawer: document.getElementById("rigDrawer"),
  radBuiltinUmi: document.getElementById("radBuiltinUmi"),
  radBuiltinEgo: document.getElementById("radBuiltinEgo"),
  radCustomMesh: document.getElementById("radCustomMesh"),
  inputCustomModel: document.getElementById("inputCustomModel"),
  customModelName: document.getElementById("customModelName"),
  refImg0: document.getElementById("refImg0"),
  refImg1: document.getElementById("refImg1"),
  inputRefImg0: document.getElementById("inputRefImg0"),
  inputRefImg1: document.getElementById("inputRefImg1"),
  btnZeroRot: document.getElementById("btnZeroRot"),
  slRigRx: document.getElementById("slRigRx"),
  slRigRy: document.getElementById("slRigRy"),
  slRigRz: document.getElementById("slRigRz"),
  slRigScale: document.getElementById("slRigScale"),
  slRigOx: document.getElementById("slRigOx"),
  slRigOy: document.getElementById("slRigOy"),
  slRigOz: document.getElementById("slRigOz"),
  valRigRx: document.getElementById("valRigRx"),
  valRigRy: document.getElementById("valRigRy"),
  valRigRz: document.getElementById("valRigRz"),
  valRigScale: document.getElementById("valRigScale"),
  valRigOx: document.getElementById("valRigOx"),
  valRigOy: document.getElementById("valRigOy"),
  valRigOz: document.getElementById("valRigOz"),
  btnSaveRig: document.getElementById("btnSaveRig"),
  btnResetRig: document.getElementById("btnResetRig"),
  wrapChkSeparate: document.getElementById("wrapChkSeparate"),
  chkSeparate: document.getElementById("chkSeparate"),
  legendRight: document.getElementById("legendRight"),
  wrapChkFence: document.getElementById("wrapChkFence"),
  chkFence: document.getElementById("chkFence"),
  chkAligned: document.getElementById("chkAligned"),
  chkRef: document.getElementById("chkRef"),
  chkHeat: document.getElementById("chkHeat"),
  wrapChkAligned: document.getElementById("wrapChkAligned"),
  wrapChkRef: document.getElementById("wrapChkRef"),
  wrapChkHeat: document.getElementById("wrapChkHeat"),
  hudPosLabel: document.getElementById("hudPosLabel"),
  hudPos: document.getElementById("hudPos"),
  hudPosRightRow: document.getElementById("hudPosRightRow"),
  hudPosRight: document.getElementById("hudPosRight"),
  hudKin: document.getElementById("hudKin"),
  hudGripLabel: document.getElementById("hudGripLabel"),
  hudGrip: document.getElementById("hudGrip"),
  hudErrRow: document.getElementById("hudErrRow"),
  hudErr: document.getElementById("hudErr"),
  videoCardTitle: document.getElementById("videoCardTitle"),
  cardVideo: document.getElementById("cardVideo"),
  videoOnlyStage: document.getElementById("videoOnlyStage"),
  videoOnlySlotHost: document.getElementById("videoOnlySlotHost"),
  videoStageMeta: document.getElementById("videoStageMeta"),
  hudVidMad: document.getElementById("hudVidMad"),
  hudVidQual: document.getElementById("hudVidQual"),
  hudVidStatus: document.getElementById("hudVidStatus"),
  tabBtnRobotSim: document.getElementById("tabBtnRobotSim"),
  tabBtnFence: document.getElementById("tabBtnFence"),
  chkRobotSimEnable: document.getElementById("chkRobotSimEnable"),
  robotModelSelect: document.getElementById("robotModelSelect"),
  btnRobotAutoBase: document.getElementById("btnRobotAutoBase"),
  btnRobotFocus: document.getElementById("btnRobotFocus"),
  inputImportUrdf: document.getElementById("inputImportUrdf"),
  robotSimHint: document.getElementById("robotSimHint"),
  robotSimSummary: document.getElementById("robotSimSummary"),
  robotSimArmSwitch: document.getElementById("robotSimArmSwitch"),
  robotJointBars: document.getElementById("robotJointBars"),
  robotBaseSliders: document.getElementById("robotBaseSliders"),
  slSimBx: document.getElementById("slSimBx"),
  slSimBy: document.getElementById("slSimBy"),
  slSimBz: document.getElementById("slSimBz"),
  slSimYaw: document.getElementById("slSimYaw"),
  slSimSpacing: document.getElementById("slSimSpacing"),
  wrapSimSpacing: document.getElementById("wrapSimSpacing"),
  valSimBx: document.getElementById("valSimBx"),
  valSimBy: document.getElementById("valSimBy"),
  valSimBz: document.getElementById("valSimBz"),
  valSimYaw: document.getElementById("valSimYaw"),
  valSimSpacing: document.getElementById("valSimSpacing"),
  videoMeta: document.getElementById("videoMeta"),
  videoGrid: document.getElementById("videoGrid"),
  videoSlotLeft: document.getElementById("videoSlotLeft"),
  videoSlotRight: document.getElementById("videoSlotRight"),
  videoTagLeft: document.getElementById("videoTagLeft"),
  video: document.getElementById("videoPlayer"),
  videoRight: document.getElementById("videoPlayerRight"),
  videoStatusLeft: document.getElementById("videoStatusLeft"),
  videoStatusRight: document.getElementById("videoStatusRight"),
  chartPrimary: document.getElementById("chartPrimary"),
  chartSecondary: document.getElementById("chartSecondary"),
  chartHint: document.getElementById("chartHint"),
  eventCountBadge: document.getElementById("eventCountBadge"),
  episodeDesc: document.getElementById("episodeDesc"),
  kpiGrid: document.getElementById("kpiGrid"),
  dualSummary: document.getElementById("dualSummary"),
  visualSummary: document.getElementById("visualSummary"),
  eventsList: document.getElementById("eventsList"),
  btnResetFence: document.getElementById("btnResetFence"),
  chkWsEnable: document.getElementById("chkWsEnable"),
  wsModeHint: document.getElementById("wsModeHint"),
  slMaxReach: document.getElementById("slMaxReach"),
  slMinReach: document.getElementById("slMinReach"),
  slTableZ: document.getElementById("slTableZ"),
  slMaxVel: document.getElementById("slMaxVel"),
  slMaxAng: document.getElementById("slMaxAng"),
  slGripMax: document.getElementById("slGripMax"),
  slDriftThr: document.getElementById("slDriftThr"),
  valMaxReach: document.getElementById("valMaxReach"),
  valMinReach: document.getElementById("valMinReach"),
  valTableZ: document.getElementById("valTableZ"),
  valMaxVel: document.getElementById("valMaxVel"),
  valMaxAng: document.getElementById("valMaxAng"),
  valGripMax: document.getElementById("valGripMax"),
  valDriftThr: document.getElementById("valDriftThr"),
  btnPlay: document.getElementById("btnPlay"),
  btnPrev: document.getElementById("btnPrev"),
  btnNext: document.getElementById("btnNext"),
  speedSelect: document.getElementById("speedSelect"),
  timeReadout: document.getElementById("timeReadout"),
  frameReadout: document.getElementById("frameReadout"),
  scrubberWrap: document.getElementById("scrubberWrap"),
  scrubberProgress: document.getElementById("scrubberProgress"),
  scrubberAnomalies: document.getElementById("scrubberAnomalies"),
  scrubberThumb: document.getElementById("scrubberThumb"),
  toast: document.getElementById("toast"),
};

let toastTimer = null;
function showToast(msg, ms = 2800) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, ms);
}

const viewer3d = new TrajectoryViewer3D(els.viewport3d, {
  onSelectEvent: (ev) => {
    pause();
    seekTo(ev.t_start);
    showToast(`已跳转至：${RULE_TITLES[ev.rule] || ev.rule} (${ev.t_start.toFixed(2)}s)`);
  },
});

const chartPrimary = new TelemetryChart(els.chartPrimary, {
  onSeek: (t) => { pause(); seekTo(t); },
});

const chartSecondary = new TelemetryChart(els.chartSecondary, {
  onSeek: (t) => { pause(); seekTo(t); },
});

const batchUI = new BatchWorkbench({
  onInspectEpisode: (ep, videoUrl, secVideoUrl, batchItem, sourceMode) => {
    state.activeBatchItemId = batchItem ? batchItem.episode_id : ep.episode_id;
    state.sourceMode = sourceMode || "server";
    els.reviewEpName.textContent = batchItem ? batchItem.title : ep.episode_id;
    setViewMode("inspector", true);
    loadEpisodeObject(ep, videoUrl, secVideoUrl);
  },
  onToast: showToast,
});

function isVideoOnlyEpisode(ep = state.episode) {
  return Boolean(ep && (ep.device_mode === "video_only" || ep.media_type === "video_only"));
}

function supportsRobotSim(ep = state.episode) {
  if (!ep || isVideoOnlyEpisode(ep)) return false;
  if (ep.is_dual_arm || ep.device_mode === "handheld_umi") return true;
  if (ep.device_mode === "ego_camera" || ep.has_gripper === false) return false;
  if (state.sourceMode === "demo" || String(ep.source_format || "").toLowerCase().includes("synthetic")) return true;
  if (ep.workspace && ep.workspace.workspace_check_enabled === false) return true;
  return false;
}

function activateInspectorTab(tabKey) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabKey));
  document.querySelectorAll(".tab-body").forEach((b) => b.classList.remove("active"));
  const targetId = tabKey === "robotsim" ? "tabRobotSim" : tabKey === "fence" ? "tabFence" : "tabReport";
  document.getElementById(targetId)?.classList.add("active");
}

function setInspectorLayoutMode(videoOnly) {
  els.inspectorView.classList.toggle("mode-video-only", videoOnly);
  els.videoOnlyStage.hidden = !videoOnly;
  if (videoOnly) {
    viewer3d.setActive(false);
    if (els.videoGrid.parentElement !== els.videoOnlySlotHost) {
      els.videoOnlySlotHost.appendChild(els.videoGrid);
    }
    if (els.tabBtnFence) els.tabBtnFence.hidden = true;
    if (els.tabBtnRobotSim) els.tabBtnRobotSim.hidden = true;
    activateInspectorTab("report");
  } else {
    if (els.cardVideo && els.videoGrid.parentElement !== els.cardVideo) {
      els.cardVideo.appendChild(els.videoGrid);
    }
    const showSim = supportsRobotSim(state.episode);
    const showFenceTab = !showSim && state.episode?.device_mode !== "ego_camera" && state.episode?.has_gripper !== false;
    if (els.tabBtnRobotSim) els.tabBtnRobotSim.hidden = !showSim;
    if (els.tabBtnFence) els.tabBtnFence.hidden = !showFenceTab;
    if (els.wrapChkFence) els.wrapChkFence.hidden = !showFenceTab;
    if (state.viewMode === "inspector") {
      viewer3d.setActive(true);
    }
  }
}

function setViewMode(mode, fromBatch = false) {
  state.viewMode = mode;
  const isBatch = mode === "batch";
  els.btnViewBatch.classList.toggle("active", isBatch);
  els.btnViewInspector.classList.toggle("active", !isBatch);
  els.batchView.hidden = !isBatch;
  els.inspectorView.hidden = isBatch;
  els.timelineBar.hidden = isBatch;

  if (isBatch) {
    pause();
    viewer3d.setActive(false);
    els.demoSwitcher.hidden = true;
    els.reviewStrip.hidden = true;
    els.verdictPill.hidden = true;
  } else {
    els.verdictPill.hidden = false;
    if (fromBatch && state.activeBatchItemId) {
      els.demoSwitcher.hidden = true;
      els.reviewStrip.hidden = false;
    } else {
      state.activeBatchItemId = null;
      els.demoSwitcher.hidden = state.serverAvailable && state.sourceMode !== "demo";
      els.reviewStrip.hidden = true;
    }
    requestAnimationFrame(() => {
      if (!isVideoOnlyEpisode()) viewer3d.setActive(true);
      chartPrimary.render();
      chartSecondary.render();
    });
  }
}

function syncSlidersFromState() {
  const ws = state.workspace;
  const cfg = state.config;
  const wsEnabled = ws.workspace_check_enabled !== false;
  els.chkWsEnable.checked = wsEnabled;
  if (els.chkFence) els.chkFence.checked = wsEnabled;
  const isEgoMode = state.episode?.device_mode === "ego_camera" || state.episode?.has_gripper === false;
  els.wsModeHint.textContent = wsEnabled
    ? "绝对底座围栏检查已开启：拖动滑块实时更新 3D 安全罩并重算告警"
    : isEgoMode
      ? "已自动识别为「无夹爪自由空间 Ego 相机」：已关闭机械臂底座围栏与夹爪检测，专注抓跳变、小毛刺、冻结、角速度与视位同步"
      : "已自动识别为「无固定底座手持设备」：跳过底座臂展/桌面碰撞误报，专注检测跳变、小毛刺、冻结与角速度";

  els.slMaxReach.value = ws.max_reach_m;
  els.slMinReach.value = ws.min_reach_m;
  els.slTableZ.value = ws.table_z_m;
  els.slMaxVel.value = ws.max_linear_speed_mps;
  els.slMaxAng.value = ws.max_angular_speed_rps;
  els.slGripMax.value = ws.gripper_max_mm;
  els.slDriftThr.value = cfg.drift_threshold_mm;

  els.valMaxReach.textContent = `${ws.max_reach_m.toFixed(2)} m`;
  els.valMinReach.textContent = `${ws.min_reach_m.toFixed(2)} m`;
  els.valTableZ.textContent = `${ws.table_z_m.toFixed(2)} m`;
  els.valMaxVel.textContent = `${ws.max_linear_speed_mps.toFixed(2)} m/s`;
  els.valMaxAng.textContent = `${ws.max_angular_speed_rps.toFixed(1)} rad/s`;
  els.valGripMax.textContent = `${ws.gripper_max_mm.toFixed(0)} mm`;
  els.valDriftThr.textContent = `${cfg.drift_threshold_mm.toFixed(1)} mm`;
}

function configureVideoSlot(videoEl, statusEl, url) {
  videoEl.pause();
  if (!url) {
    videoEl.removeAttribute("src");
    videoEl.load();
    videoEl.hidden = true;
    statusEl.hidden = false;
    statusEl.textContent =
      state.episode?.is_dual_arm || state.episode?.expect_video
        ? "⚠️ 视频文件缺失（未找到该路配对视频，已按纯 3D 位姿回放）"
        : "该路未配对视频（纯 3D 位姿模式正常回放）";
    return false;
  }

  videoEl.hidden = false;
  statusEl.hidden = false;
  statusEl.textContent = url.startsWith("/api/video")
    ? "⏳ 正在加载视频（如原编码不兼容将自动 FFmpeg 转码，首次需几秒）..."
    : "⏳ 正在加载本地视频...";

  videoEl.onloadeddata = () => {
    statusEl.hidden = true;
  };
  videoEl.onerror = () => {
    statusEl.hidden = false;
    statusEl.innerHTML =
      state.sourceMode === "browser"
        ? "⚠️ 浏览器无法解码该视频编码（多为 mp4v/MJPG）。<br>请回到「批量质检队列」点蓝色 <strong>「📂 选择数据文件夹」</strong> 走本地后端自动 FFmpeg 转码播放！"
        : "⚠️ 视频加载或转码失败，请确认已启动本地后端且系统已安装 FFmpeg。";
  };
  videoEl.src = url;
  videoEl.currentTime = 0;
  return true;
}

function renderVisualSummary(vs) {
  if (!vs) {
    els.visualSummary.hidden = true;
    return;
  }
  if (vs.video_qa && vs.video_qa.mode === "video_only") {
    const vq = vs.video_qa;
    const res = vq.width && vq.height ? `${vq.width}×${vq.height}` : "未知分辨率";
    const tsTag = vq.has_timestamps_csv ? " · 已校验 timestamps.csv" : "";
    els.visualSummary.hidden = false;
    els.visualSummary.innerHTML =
      `🎬 <strong>纯视频第一级硬质检已完成</strong>（${res} · ${vq.fps || 0} FPS · ${String(vq.codec || "").toUpperCase()}${tsTag}）<br>` +
      `全片灰度抽帧 <strong>${vq.sample_count || 0}</strong> 采样点（${vq.sample_fps || 0} Hz）：已自动覆盖黑帧、卡死冻结、模糊失焦、过曝、闪帧跳切与静滞占比检查`;
    return;
  }
  const parts = Object.values(vs).filter((p) => p && p.available);
  if (!parts.length) {
    els.visualSummary.hidden = true;
    return;
  }
  const checked = parts.reduce((s, p) => s + (p.events_cross_checked || 0), 0);
  const confirmed = parts.reduce((s, p) => s + (p.confirmed_glitches || 0), 0);
  const matched = parts.reduce((s, p) => s + (p.motion_matches || 0), 0);
  const pauses = parts.reduce((s, p) => s + (p.static_pauses || 0), 0);
  const offsetTags = parts
    .filter((p) => p.offset_method && p.offset_method !== "assumed_zero")
    .map((p) => `${p.arm === "left" ? "L" : p.arm === "right" ? "R" : ""}${p.time_offset_s >= 0 ? "+" : ""}${Number(p.time_offset_s || 0).toFixed(2)}s (${p.offset_method})`);
  const offsetNote = offsetTags.length ? ` · 时间对齐 ${offsetTags.join(", ")}` : "";
  els.visualSummary.hidden = false;
  els.visualSummary.innerHTML =
    `🎬 <strong>视位交叉辅助验证已完成</strong>（${parts.length} 路视频${offsetNote}）<br>` +
    `局部抽帧比对 <strong>${checked}</strong> 处异常：视位矛盾疑似毛刺/冻结 <strong>${confirmed}</strong> · 画面同步运动 <strong>${matched}</strong> · 同步静止停顿 <strong>${pauses}</strong>`;
}

function recomputeAndRender() {
  if (!state.episode) return;
  const videoOnly = isVideoOnlyEpisode(state.episode);
  setInspectorLayoutMode(videoOnly);

  if (videoOnly) {
    const report = state.episode.server_report || {
      episode_id: state.episode.episode_id,
      verdict: "PASS",
      health_score: 100,
      frame_count: state.episode.frames?.length || 0,
      duration_s: state.episode.duration_s || 0,
      error_count: 0,
      warn_count: 0,
      events: [],
      config: {},
      summary_metrics: {},
      series: { t: [0], motion_mad: [0], mean_luma: [0], sharpness: [0], flags: [[]] },
      visual_summary: {},
    };
    state.report = report;

    els.verdictPill.textContent = `${report.verdict} · ${report.health_score}分`;
    els.verdictPill.title = `自动质检结论 ${report.verdict}，健康分 ${report.health_score} / 100`;
    els.verdictPill.className = `verdict-pill ${String(report.verdict || "pass").toLowerCase()}`;
    els.eventCountBadge.textContent = String((report.events || []).length);

    const m = report.summary_metrics || {};
    const vq = (report.visual_summary && report.visual_summary.video_qa) || {};
    const resStr = m.video_width && m.video_height ? `${m.video_width}×${m.video_height}` : "未知分辨率";
    els.videoStageMeta.textContent =
      `${resStr} · ${(m.video_fps || state.episode.fps_video || 0).toFixed(1)} FPS · ${String(m.video_codec || "").toUpperCase()} · ${(report.duration_s || state.duration || 0).toFixed(2)}s`;

    const tSer = report.series?.t || [];
    const madSer = report.series?.motion_mad || [];
    const sharpSer = report.series?.sharpness || [];
    els.chartHint.textContent = `采样 ${(vq.sample_fps || state.episode.fps_pose || 4).toFixed(1)} Hz · ${tSer.length} 采样点`;

    chartPrimary.setSeries({
      tSeries: tSer,
      values: madSer,
      threshold: report.config?.cut_flash_mad_min || 55.0,
      label: "画面运动能量 Motion MAD",
      unit: "",
      color: "#38bdf8",
    });
    chartSecondary.setSeries({
      tSeries: tSer,
      values: sharpSer,
      threshold: report.config?.blur_laplacian_min || 18.0,
      label: "画面清晰度 Laplacian",
      unit: "",
      color: "#22c55e",
    });

    els.episodeDesc.textContent = state.episode.description || "";
    els.kpiGrid.innerHTML = `
      <div class="kpi-box"><span>健康分</span><strong>${report.health_score} / 100</strong></div>
      <div class="kpi-box"><span>分辨率 / 帧率</span><strong>${resStr} · ${(m.video_fps || 0).toFixed(0)}p</strong></div>
      <div class="kpi-box"><span>静滞占比 Idle</span><strong>${((m.idle_ratio || 0) * 100).toFixed(0)}%</strong></div>
      <div class="kpi-box"><span>清晰度 / 亮度</span><strong>${(m.median_sharpness || 0).toFixed(0)} · L${(m.mean_luma || 0).toFixed(0)}</strong></div>
    `;
    els.dualSummary.hidden = true;
    renderVisualSummary(report.visual_summary);

    if (!report.events || report.events.length === 0) {
      els.eventsList.innerHTML = `<div class="empty-pass">✅ 全程通过纯视频第一级硬质检，未发现黑帧、卡死、过曝或失焦异常</div>`;
    } else {
      els.eventsList.innerHTML = report.events
        .map((ev, idx) => `
          <div class="event-card ${ev.severity}" data-ev-idx="${idx}">
            <div class="event-main">
              <div class="event-rule">${ev.severity === "error" ? "🔴" : "🟡"} ${RULE_TITLES[ev.rule] || ev.rule}</div>
              <div class="event-msg">${ev.message}</div>
            </div>
            <span class="event-jump">${Number(ev.t_start || 0).toFixed(2)}s</span>
          </div>`)
        .join("");
      els.eventsList.querySelectorAll(".event-card").forEach((card) => {
        card.addEventListener("click", () => {
          const ev = report.events[Number(card.dataset.evIdx)];
          if (ev) {
            pause();
            seekTo(ev.t_start);
          }
        });
      });
    }

    renderTimelineAnomalies(report);
    renderFrameAtTime(state.currentT, false);
    return;
  }

  const report = analyzeEpisode(state.episode, state.workspace, state.config);
  state.report = report;

  els.verdictPill.textContent = `${report.verdict} · ${report.health_score}分`;
  els.verdictPill.title = `自动质检结论 ${report.verdict}，健康分 ${report.health_score} / 100`;
  els.verdictPill.className = `verdict-pill ${report.verdict.toLowerCase()}`;
  els.eventCountBadge.textContent = String(report.events.length);

  const isDualTrack = Boolean(report.alignment);
  const isDualArm = Boolean(state.episode.is_dual_arm && state.episode.secondary_frames?.length);
  const hasGripper = state.episode.has_gripper !== false;
  const isEgoMode = state.episode.device_mode === "ego_camera" || !hasGripper;

  els.wrapChkAligned.hidden = !isDualTrack;
  els.wrapChkRef.hidden = !isDualTrack;
  els.wrapChkHeat.hidden = !isDualTrack;
  els.hudErrRow.hidden = !isDualTrack;

  els.armFilterGroup.hidden = !isDualArm;
  els.wrapChkSeparate.hidden = !isDualArm;
  els.legendRight.hidden = !isDualArm;
  els.hudPosRightRow.hidden = !isDualArm;
  els.hudPosLabel.textContent = isDualArm ? "左手 TCP (m)" : isEgoMode ? "相机位姿 (m)" : "TCP (m)";
  els.hudGripLabel.textContent = hasGripper ? "夹爪 / 状态" : "角速 / 状态";

  viewer3d.setOptions(
    {
      showFence: els.chkFence.checked && report.workspace.workspace_check_enabled !== false,
      separateDualOrigin: els.chkSeparate.checked,
    },
    false
  );
  viewer3d.updateData(state.episode, report);

  els.chartHint.textContent = `${state.episode.fps_pose || 60} Hz · ${report.frame_count} 帧`;
  if (isDualTrack) {
    const errSeries = els.chkAligned.checked
      ? report.alignment.per_frame_error_mm
      : report.alignment.raw_per_frame_error_mm;
    chartPrimary.setSeries({
      tSeries: report.series.t,
      values: errSeries,
      threshold: report.config.drift_threshold_mm,
      label: els.chkAligned.checked ? "双轨配准误差 ATE" : "原始未配准误差",
      unit: "mm",
      color: "#38bdf8",
    });
  } else {
    chartPrimary.setSeries({
      tSeries: report.series.t,
      values: report.series.linear_speed_mps,
      threshold: report.workspace.max_linear_speed_mps,
      label: isDualArm ? "左手线速度 Linear Speed" : "末端线速度 Linear Speed",
      unit: "m/s",
      color: "#38bdf8",
    });
  }

  if (!hasGripper) {
    chartSecondary.setSeries({
      tSeries: report.series.t,
      values: report.series.angular_speed_rps,
      threshold: report.workspace.max_angular_speed_rps,
      label: "角速度 Angular Speed",
      unit: "rad/s",
      color: "#a855f7",
    });
  } else if (report.workspace.workspace_check_enabled === false) {
    chartSecondary.setSeries({
      tSeries: report.series.t,
      values: report.series.gripper_mm,
      threshold: report.workspace.gripper_max_mm,
      label: isDualArm ? "左手夹爪开合 Gripper" : "夹爪开合 Gripper",
      unit: "mm",
      color: "#22c55e",
    });
  } else {
    chartSecondary.setSeries({
      tSeries: report.series.t,
      values: report.series.reach_m,
      threshold: report.workspace.max_reach_m,
      label: "机械臂径向臂展 Reach",
      unit: "m",
      color: "#22c55e",
    });
  }

  els.episodeDesc.textContent = state.episode.description || "";
  const m = report.summary_metrics;
  const thirdKpi = hasGripper
    ? `<div class="kpi-box"><span>最大夹爪</span><strong>${(m.max_gripper_mm || 0).toFixed(1)} mm</strong></div>`
    : `<div class="kpi-box"><span>峰值角速</span><strong>${(m.max_angular_speed_rps || 0).toFixed(2)} rad/s</strong></div>`;
  els.kpiGrid.innerHTML = `
    <div class="kpi-box"><span>健康分</span><strong>${report.health_score} / 100</strong></div>
    <div class="kpi-box"><span>峰值线速</span><strong>${(m.max_linear_speed_mps || 0).toFixed(2)} m/s</strong></div>
    ${thirdKpi}
    <div class="kpi-box"><span>异常占比</span><strong>${((m.anomalous_frame_ratio || 0) * 100).toFixed(1)}%</strong></div>
  `;

  if (isDualTrack) {
    const a = report.alignment;
    els.dualSummary.hidden = false;
    els.dualSummary.innerHTML =
      `SE(3) 自动配准：旋转校正 ${a.rotation_angle_deg.toFixed(2)}° · 平移 ${a.translation_norm_mm.toFixed(1)}mm<br>` +
      `原始 RMSE ${a.raw_ate_rmse_mm.toFixed(1)}mm → 配准后 <strong>${a.ate_rmse_mm.toFixed(2)}mm</strong>` +
      `（中位 ${a.ate_median_mm.toFixed(2)}mm · P95 ${a.ate_p95_mm.toFixed(2)}mm · RPE ${a.rpe_rmse_mm.toFixed(2)}mm）`;
  } else {
    els.dualSummary.hidden = true;
  }

  renderVisualSummary(report.visual_summary);

  if (report.events.length === 0) {
    els.eventsList.innerHTML = `<div class="empty-pass">✅ 全程通过质检，未发现定位异常或越界</div>`;
  } else {
    els.eventsList.innerHTML = report.events
      .map((ev, idx) => {
        const vcHtml = ev.visual_check
          ? `<div class="vc-badge ${ev.visual_check.status}">${ev.visual_check.badge} · ${ev.visual_check.detail}</div>`
          : "";
        return `
        <div class="event-card ${ev.severity}" data-ev-idx="${idx}">
          <div class="event-main">
            <div class="event-rule">${ev.severity === "error" ? "🔴" : "🟡"} ${RULE_TITLES[ev.rule] || ev.rule}</div>
            <div class="event-msg">${ev.message}</div>
            ${vcHtml}
          </div>
          <span class="event-jump">${ev.t_start.toFixed(2)}s</span>
        </div>`;
      })
      .join("");
    els.eventsList.querySelectorAll(".event-card").forEach((card) => {
      card.addEventListener("click", () => {
        const ev = report.events[Number(card.dataset.evIdx)];
        if (ev) {
          pause();
          seekTo(ev.t_start);
        }
      });
    });
  }

  renderTimelineAnomalies(report);
  renderFrameAtTime(state.currentT, false);
}

function renderTimelineAnomalies(report) {
  els.scrubberAnomalies.innerHTML = "";
  const dur = Math.max(1e-3, state.duration);
  const t0 = state.episode.frames.length ? state.episode.frames[0].t : 0;
  for (const ev of report.events) {
    const leftPct = Math.max(0, Math.min(100, ((ev.t_start - t0) / dur) * 100));
    const widthPct = Math.max(0.6, Math.min(100 - leftPct, ((ev.t_end - ev.t_start) / dur) * 100));
    const tick = document.createElement("div");
    tick.className = `anom-tick ${ev.severity}`;
    tick.style.left = `${leftPct}%`;
    tick.style.width = `${widthPct}%`;
    els.scrubberAnomalies.appendChild(tick);
  }
}

function renderFrameAtTime(t, syncVideo = false) {
  if (!state.episode || !state.report) return;
  const frames = state.episode.frames || [];
  if (!frames.length) return;
  const t0 = frames[0].t;
  const tMax = t0 + state.duration;
  state.currentT = Math.max(t0, Math.min(tMax, t));

  const idxL = findFrameIndexAt(frames, state.currentT);
  const videoOnly = isVideoOnlyEpisode(state.episode);
  const idxR =
    !videoOnly && state.episode.is_dual_arm && state.episode.secondary_frames?.length
      ? findFrameIndexAt(state.episode.secondary_frames, state.currentT)
      : null;

  if (!videoOnly) {
    viewer3d.setFrame(idxL, idxR);
    updateRobotSimVisualAtTime(state.currentT);
  }
  chartPrimary.setPlayhead(state.currentT);
  chartSecondary.setPlayhead(state.currentT);

  if (syncVideo) {
    const relSec = Math.max(0, state.currentT - t0);
    if (state.hasVideoLeft && Number.isFinite(els.video.duration)) {
      const targetV = Math.min(els.video.duration, relSec);
      if (Math.abs(els.video.currentTime - targetV) > 0.025) els.video.currentTime = targetV;
    }
    if (state.hasVideoRight && Number.isFinite(els.videoRight.duration)) {
      const targetR = Math.min(els.videoRight.duration, relSec);
      if (Math.abs(els.videoRight.currentTime - targetR) > 0.025) els.videoRight.currentTime = targetR;
    }
  }

  const r = state.report;
  if (videoOnly) {
    const mad = r.series?.motion_mad?.[idxL] ?? 0;
    const luma = r.series?.mean_luma?.[idxL] ?? 0;
    const sharp = r.series?.sharpness?.[idxL] ?? 0;
    const fl = r.series?.flags?.[idxL] || [];
    const statusStr = fl.length ? fl.map((k) => RULE_TITLES[k] || k).join(" / ") : "OK";
    if (els.hudVidMad) els.hudVidMad.textContent = Number(mad).toFixed(2);
    if (els.hudVidQual) els.hudVidQual.textContent = `Luma ${Number(luma).toFixed(1)} · Sharp ${Number(sharp).toFixed(0)}`;
    if (els.hudVidStatus) {
      els.hudVidStatus.textContent = statusStr;
      els.hudVidStatus.style.color = fl.length ? "#f87171" : "#4ade80";
    }
  } else {
    const f = frames[idxL];
    const p = (r.alignment && els.chkAligned.checked && r.alignment.aligned_positions[idxL]) || f.pos;
    els.hudPos.textContent = `${p[0].toFixed(3)}, ${p[1].toFixed(3)}, ${p[2].toFixed(3)}`;

    if (idxR !== null && state.episode.secondary_frames[idxR]) {
      const pr = state.episode.secondary_frames[idxR].pos;
      els.hudPosRight.textContent = `${pr[0].toFixed(3)}, ${pr[1].toFixed(3)}, ${pr[2].toFixed(3)}`;
    }

    const reach = r.series.reach_m[idxL] ?? 0;
    const speed = r.series.linear_speed_mps[idxL] ?? 0;
    els.hudKin.textContent = `${reach.toFixed(3)}m · ${speed.toFixed(2)}m/s`;

    const fl = r.series.flags[idxL] || [];
    const flR = (idxR !== null && r.series.secondary?.flags?.[idxR]) || [];
    const allFl = [...new Set([...fl, ...flR])];
    const statusStr = allFl.length ? allFl.map((k) => RULE_TITLES[k] || k).join("/") : "OK";
    const hasGripper = state.episode.has_gripper !== false;
    if (hasGripper) {
      const gripR = idxR !== null ? ` / R:${(state.episode.secondary_frames[idxR]?.gripper_mm ?? 0).toFixed(1)}` : "";
      els.hudGrip.textContent = `${(f.gripper_mm ?? 0).toFixed(1)}mm${gripR} · ${statusStr}`;
    } else {
      const ang = r.series.angular_speed_rps[idxL] ?? 0;
      els.hudGrip.textContent = `${ang.toFixed(2)} rad/s · ${statusStr}`;
    }
    els.hudGrip.style.color = allFl.length ? "#f87171" : "#4ade80";

    if (r.alignment) {
      const errArr = els.chkAligned.checked ? r.alignment.per_frame_error_mm : r.alignment.raw_per_frame_error_mm;
      const errVal = errArr[idxL];
      if (errVal != null && Number.isFinite(errVal)) {
        els.hudErr.textContent = `${errVal.toFixed(2)} mm`;
        els.hudErr.style.color = errVal > r.config.drift_threshold_mm ? "#f87171" : "#38bdf8";
      } else {
        els.hudErr.textContent = "--";
        els.hudErr.style.color = "#94a3b8";
      }
    }
  }

  const dur = Math.max(1e-3, state.duration);
  const frac = Math.max(0, Math.min(1, (state.currentT - t0) / dur));
  els.scrubberProgress.style.width = `${frac * 100}%`;
  els.scrubberThumb.style.left = `${frac * 100}%`;
  els.timeReadout.textContent = `${(state.currentT - t0).toFixed(2).padStart(5, "0")}s / ${dur.toFixed(2).padStart(5, "0")}s`;
  els.frameReadout.textContent = videoOnly
    ? `S ${String(idxL + 1).padStart(3, "0")} / ${frames.length}`
    : `F ${String(idxL).padStart(3, "0")} / ${frames.length}`;
}

function seekTo(t) {
  renderFrameAtTime(t, true);
}

let playbackRafId = null;

function play() {
  if (!state.episode || !state.episode.frames.length) return;
  const t0 = state.episode.frames[0].t;
  if (state.currentT >= t0 + state.duration - 0.02) seekTo(t0);
  state.playing = true;
  state.lastTickMs = performance.now();
  els.btnPlay.textContent = "⏸";
  if (state.hasVideoLeft && els.video.readyState >= 2) {
    els.video.playbackRate = state.playbackRate;
    els.video.play().catch(() => {});
  }
  if (state.hasVideoRight && els.videoRight.readyState >= 2) {
    els.videoRight.playbackRate = state.playbackRate;
    els.videoRight.play().catch(() => {});
  }
  if (playbackRafId === null) {
    playbackRafId = requestAnimationFrame(playbackLoop);
  }
}

function pause() {
  state.playing = false;
  if (playbackRafId !== null) {
    cancelAnimationFrame(playbackRafId);
    playbackRafId = null;
  }
  els.btnPlay.textContent = "▶";
  if (state.hasVideoLeft && !els.video.paused) els.video.pause();
  if (state.hasVideoRight && !els.videoRight.paused) els.videoRight.pause();
}

function playbackLoop(nowMs) {
  playbackRafId = null;
  if (!state.playing || !state.episode || state.episode.frames.length < 2) return;
  const t0 = state.episode.frames[0].t;
  const tMax = t0 + state.duration;
  if (state.hasVideoLeft && !els.video.paused && !els.video.ended && els.video.readyState >= 2) {
    const tCur = t0 + els.video.currentTime;
    // Gently keep right video locked within 80ms of left video
    if (state.hasVideoRight && els.videoRight.readyState >= 2 && Math.abs(els.videoRight.currentTime - els.video.currentTime) > 0.08) {
      els.videoRight.currentTime = Math.min(els.videoRight.duration || els.video.currentTime, els.video.currentTime);
    }
    renderFrameAtTime(tCur, false);
  } else {
    const dt = Math.min(0.1, (nowMs - state.lastTickMs) / 1000) * state.playbackRate;
    const nextT = state.currentT + dt;
    if (nextT >= tMax) {
      renderFrameAtTime(tMax, true);
      pause();
      return;
    }
    renderFrameAtTime(nextT, false);
  }
  state.lastTickMs = nowMs;
  if (state.playing) {
    playbackRafId = requestAnimationFrame(playbackLoop);
  }
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const res = String(reader.result || "");
      const idx = res.indexOf(",");
      resolve(idx >= 0 ? res.slice(idx + 1) : res);
    };
    reader.onerror = () => reject(new Error("读取文件失败"));
    reader.readAsDataURL(file);
  });
}

function syncRigUI() {
  const cfg = state.rigConfig;
  els.radBuiltinUmi.checked = cfg.model_type === "builtin_umi" || !cfg.model_type;
  els.radBuiltinEgo.checked = cfg.model_type === "builtin_ego_camera";
  els.radCustomMesh.checked = cfg.model_type === "custom_mesh";
  els.radCustomMesh.disabled = !cfg.custom_model_url;
  els.customModelName.textContent = cfg.custom_model_name
    ? `已持久化：${cfg.custom_model_name}`
    : "未导入外部模型";

  const [rx, ry, rz] = cfg.rot_deg || [0, 0, 0];
  const [ox, oy, oz] = cfg.offset_m || [0, 0, 0];
  const sc = Number(cfg.scale) || 1.0;

  els.slRigRx.value = rx; els.valRigRx.textContent = `${rx}°`;
  els.slRigRy.value = ry; els.valRigRy.textContent = `${ry}°`;
  els.slRigRz.value = rz; els.valRigRz.textContent = `${rz}°`;
  els.slRigScale.value = sc; els.valRigScale.textContent = `${sc.toFixed(2)}x`;
  els.slRigOx.value = (ox * 100).toFixed(1); els.valRigOx.textContent = `${(ox * 100).toFixed(1)} cm`;
  els.slRigOy.value = (oy * 100).toFixed(1); els.valRigOy.textContent = `${(oy * 100).toFixed(1)} cm`;
  els.slRigOz.value = (oz * 100).toFixed(1); els.valRigOz.textContent = `${(oz * 100).toFixed(1)} cm`;

  els.worldUpGroup?.querySelectorAll("[data-up]").forEach((b) => {
    b.classList.toggle("active", b.dataset.up === (cfg.world_up || "z_up"));
  });

  const refs = cfg.ref_image_urls || [];
  [els.refImg0, els.refImg1].forEach((imgEl, i) => {
    if (refs[i]) {
      imgEl.src = `${refs[i]}&_t=${Date.now()}`;
      imgEl.hidden = false;
    } else {
      imgEl.hidden = true;
    }
  });
}

async function loadPersistedRigConfig() {
  if (state.serverAvailable) {
    try {
      const r = await fetch("/api/device_rig");
      if (r.ok) {
        state.rigConfig = await r.json();
      }
    } catch { /* fallback */ }
  } else {
    try {
      const raw = localStorage.getItem("robocheck_device_rig");
      if (raw) Object.assign(state.rigConfig, JSON.parse(raw));
    } catch { /* ignore */ }
  }
  syncRigUI();
  await viewer3d.applyRigConfig(state.rigConfig);
}

async function saveRigConfig(silent = false) {
  const patch = {
    model_type: state.rigConfig.model_type,
    world_up: state.rigConfig.world_up,
    pose_source: state.rigConfig.pose_source,
    rot_deg: state.rigConfig.rot_deg,
    offset_m: state.rigConfig.offset_m,
    scale: state.rigConfig.scale,
  };
  if (state.serverAvailable) {
    const r = await fetch("/api/device_rig/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || "保存失败");
    state.rigConfig = data;
  } else {
    try {
      localStorage.setItem("robocheck_device_rig", JSON.stringify(state.rigConfig));
    } catch { /* ignore */ }
  }
  syncRigUI();
  await viewer3d.applyRigConfig(state.rigConfig);
  if (!silent) showToast("✅ 设备模型与朝向配置已永久保存（重启后端不变）");
}

function loadEpisodeObject(ep, videoUrl = null, secVideoUrl = null) {
  pause();
  resetRobotSimForNewEpisode();
  state.episode = ep;
  state.workspace = { ...DEFAULT_WORKSPACE, ...(ep.workspace || {}) };
  state.config = { ...DEFAULT_CONFIG };

  // Show Pose Source switcher when both raw & merged are available
  const avail = ep.available_sources || [];
  const hasBothSrc = avail.includes("raw") && avail.includes("merged");
  els.poseSourceGroup.hidden = !hasBothSrc;
  if (hasBothSrc) {
    const activeSrc = ep.active_source || "raw";
    els.poseSourceGroup.querySelectorAll("[data-source]").forEach((b) => {
      b.classList.toggle("active", b.dataset.source === activeSrc);
    });
  }

  // Automatically match world up-axis to the loaded episode:
  //   - backend/batch recommended_world_up (raw SteamVR / world-space tracker -> y_up, merged -> z_up)
  //   - built-in synthetic demos & standard robot-arm datasets -> z_up
  //   - standalone imported raw_vive / ego_pose files far from origin -> y_up
  const srcFmt = String(ep.source_format || "").toLowerCase();
  const epHint = `${ep.episode_id || ""} ${ep.title || ""} ${ep.description || ""}`.toLowerCase();
  const p0 = ep.frames?.[0]?.pos;
  const farFromOrigin = Boolean(p0 && Math.hypot(p0[0] || 0, p0[1] || 0, p0[2] || 0) >= 0.05);
  const looksSteamVrRaw =
    Boolean(ep.tags?.includes("raw-world-pose")) ||
    (farFromOrigin && (epHint.includes("raw_vive") || epHint.includes("ego_pose") || epHint.includes("steamvr")));
  const targetUp =
    ep.recommended_world_up ||
    (state.sourceMode === "demo" || srcFmt.includes("synthetic")
      ? "z_up"
      : looksSteamVrRaw
        ? "y_up"
        : "z_up");
  if (state.rigConfig.world_up !== targetUp) {
    state.rigConfig.world_up = targetUp;
    syncRigUI();
    viewer3d.applyRigConfig(state.rigConfig);
  }

  const frames = ep.frames || [];
  const t0 = frames.length ? frames[0].t : 0;
  const videoOnly = isVideoOnlyEpisode(ep);
  let dur = frames.length >= 2 ? frames[frames.length - 1].t - t0 : 0;
  if (videoOnly && Number.isFinite(ep.duration_s) && ep.duration_s > dur) {
    dur = ep.duration_s;
  }
  if (ep.is_dual_arm && ep.secondary_frames?.length >= 2) {
    dur = Math.max(dur, ep.secondary_frames[ep.secondary_frames.length - 1].t - t0);
  }
  state.currentT = t0;
  state.duration = Math.max(0, dur);

  const isDualArm = Boolean(ep.is_dual_arm && (ep.secondary_frames?.length || secVideoUrl));
  els.videoGrid.classList.toggle("dual", isDualArm);
  els.videoSlotRight.hidden = !isDualArm;
  els.videoTagLeft.hidden = !isDualArm;
  els.videoCardTitle.textContent = isDualArm ? "双手第一视角同步视频 (L + R)" : "第一视角同步视频";

  state.hasVideoLeft = configureVideoSlot(els.video, els.videoStatusLeft, videoUrl);
  state.hasVideoRight = isDualArm
    ? configureVideoSlot(els.videoRight, els.videoStatusRight, secVideoUrl)
    : false;

  els.videoMeta.textContent =
    state.hasVideoLeft || state.hasVideoRight
      ? `${ep.fps_video || 30} FPS · ${isDualArm ? "双路同步" : "H.264 同步"}`
      : "无视频 · 纯 3D 位姿";

  syncSlidersFromState();
  recomputeAndRender();
  if (!videoOnly) {
    viewer3d.focusOnTrajectory();
  }
}

async function loadBuiltInDemo(demoEntry) {
  state.activeDemoId = demoEntry.episode_id;
  state.sourceMode = "demo";
  if (els.demoSelect) els.demoSelect.value = demoEntry.episode_id;

  try {
    const resp = await fetch(`demos/${demoEntry.json_file}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const ep = await resp.json();
    const vUrl = demoEntry.video_file ? `demos/${demoEntry.video_file}` : null;
    loadEpisodeObject(ep, vUrl, null);
  } catch (err) {
    showToast(`加载样例失败：${err.message}`, 4000);
  }
}

async function initDemos() {
  try {
    const resp = await fetch("demos/manifest.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const manifest = await resp.json();
    state.demos = manifest.demos || [];
    if (els.demoSelect) {
      els.demoSelect.innerHTML = state.demos
        .map((d, i) => {
          const shortName = d.title.split("·")[0].trim();
          return `<option value="${d.episode_id}">样例 0${i + 1} · ${shortName}</option>`;
        })
        .join("");
      els.demoSelect.onchange = () => {
        const entry = state.demos.find((d) => d.episode_id === els.demoSelect.value);
        if (entry) loadBuiltInDemo(entry);
      };
    }
    if (!state.serverAvailable && state.viewMode === "inspector") {
      els.demoSwitcher.hidden = false;
    }

    const defaultDemo = state.demos[1] || state.demos[0];
    if (defaultDemo) await loadBuiltInDemo(defaultDemo);
  } catch {
    els.demoSwitcher.hidden = true;
  }
}

async function handleLocalFile(file) {
  if (!file) return;
  try {
    const text = await file.text();
    const low = file.name.toLowerCase();
    const ep = low.endsWith(".txt")
      ? parseTumEpisode(text, file.name)
      : low.endsWith(".csv")
        ? parseCsvEpisode(text, file.name)
        : JSON.parse(text);
    state.activeDemoId = null;
    state.sourceMode = "browser";
    els.demoSwitcher.hidden = true;
    loadEpisodeObject(ep, null, null);
    showToast(`已只读加载本地文件：${file.name}（${ep.frames.length} 帧）`);
  } catch (err) {
    showToast(`文件解析失败：${err.message}`, 4000);
  }
}

function bindUI() {
  els.btnViewBatch.addEventListener("click", () => setViewMode("batch"));
  els.btnViewInspector.addEventListener("click", () => setViewMode("inspector", Boolean(state.activeBatchItemId)));
  els.btnBackBatch.addEventListener("click", () => setViewMode("batch"));

  els.reviewStrip.querySelectorAll("[data-rev]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.activeBatchItemId) return;
      const rev = btn.dataset.rev;
      const nextId = await batchUI.setReview(state.activeBatchItemId, rev);
      showToast(`已标记复核结论，${nextId ? "自动跳转下一条待复核" : "本批已全部复核完"}`);
      if (nextId) await batchUI.openEpisodeFor3D(nextId);
      else setViewMode("batch");
    });
  });

  // Pose source switcher (standard calibrated track vs raw sensor debug track)
  els.poseSourceGroup.querySelectorAll("[data-source]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const src = btn.dataset.source;
      state.rigConfig.pose_source = src;
      state.rigConfig.world_up = src === "raw" ? "y_up" : "z_up";
      syncRigUI();
      await viewer3d.applyRigConfig(state.rigConfig);
      els.poseSourceGroup.querySelectorAll("[data-source]").forEach((b) => b.classList.toggle("active", b.dataset.source === src));
      saveRigConfig(true).catch(() => {});
      if (state.activeBatchItemId) {
        await batchUI.openEpisodeFor3D(state.activeBatchItemId, src);
        showToast(
          src === "raw"
            ? "已切换至：真实空间裸轨 + AX=XB 自动外参 (Y↑ SteamVR)"
            : "已切换至：归零标准轨 (merged · Z↑ UMI)"
        );
      }
    });
  });

  // World Up-Axis manual override (tucked inside Device Rig drawer for rare unknown files)
  els.worldUpGroup?.querySelectorAll("[data-up]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.rigConfig.world_up = btn.dataset.up;
      syncRigUI();
      await viewer3d.applyRigConfig(state.rigConfig);
      viewer3d.focusOnTrajectory();
      showToast(btn.dataset.up === "y_up" ? "已手动切换坐标系：Y↑ (SteamVR)" : "已手动切换坐标系：Z↑ (标准/机械臂)");
    });
  });

  // Persistent Device Rig Studio Drawer controls
  els.btnOpenRigModal.addEventListener("click", () => {
    els.rigDrawer.hidden = !els.rigDrawer.hidden;
    syncRigUI();
  });
  els.btnCloseRigModal.addEventListener("click", () => {
    els.rigDrawer.hidden = true;
  });

  const onRigLiveChange = async () => {
    state.rigConfig.model_type = els.radCustomMesh.checked
      ? "custom_mesh"
      : els.radBuiltinEgo.checked
        ? "builtin_ego_camera"
        : "builtin_umi";
    state.rigConfig.rot_deg = [Number(els.slRigRx.value), Number(els.slRigRy.value), Number(els.slRigRz.value)];
    state.rigConfig.offset_m = [
      Number(els.slRigOx.value) / 100,
      Number(els.slRigOy.value) / 100,
      Number(els.slRigOz.value) / 100,
    ];
    state.rigConfig.scale = Number(els.slRigScale.value);
    syncRigUI();
    await viewer3d.applyRigConfig(state.rigConfig);
  };

  [els.radBuiltinUmi, els.radBuiltinEgo, els.radCustomMesh].forEach((r) => r.addEventListener("change", onRigLiveChange));
  [els.slRigRx, els.slRigRy, els.slRigRz, els.slRigScale, els.slRigOx, els.slRigOy, els.slRigOz].forEach((sl) =>
    sl.addEventListener("input", onRigLiveChange)
  );

  els.rigDrawer.querySelectorAll("[data-mount]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const parts = String(btn.dataset.mount || "0,0,0").split(",").map(Number);
      state.rigConfig.rot_deg = [parts[0] || 0, parts[1] || 0, parts[2] || 0];
      syncRigUI();
      viewer3d.applyRigConfig(state.rigConfig);
      showToast(`已切换安装预设：${btn.textContent.trim()} (${state.rigConfig.rot_deg.join("°, ")}°)`);
    });
  });

  els.rigDrawer.querySelectorAll("[data-qrot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const axis = btn.dataset.qrot === "x" ? 0 : btn.dataset.qrot === "y" ? 1 : 2;
      const cur = (state.rigConfig.rot_deg[axis] || 0) + 90;
      state.rigConfig.rot_deg[axis] = cur > 180 ? cur - 360 : cur;
      syncRigUI();
      viewer3d.applyRigConfig(state.rigConfig);
    });
  });
  els.btnZeroRot.addEventListener("click", () => {
    state.rigConfig.rot_deg = [0, 0, 0];
    syncRigUI();
    viewer3d.applyRigConfig(state.rigConfig);
  });

  els.inputCustomModel.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      if (state.serverAvailable) {
        showToast("正在上传并永久保存 3D 模型...");
        const data_b64 = await fileToBase64(file);
        const r = await fetch("/api/device_rig/upload_model", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, data_b64 }),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.error || "上传失败");
        state.rigConfig = data;
      } else {
        state.rigConfig.custom_model_url = URL.createObjectURL(file);
        state.rigConfig.custom_model_name = file.name;
        state.rigConfig.model_type = "custom_mesh";
      }
      syncRigUI();
      await viewer3d.applyRigConfig(state.rigConfig);
      showToast(`✅ 已导入并持久保存设备 3D 模型：${file.name}`);
    } catch (err) {
      showToast(`导入模型失败：${err.message}`, 4500);
    }
  });

  [
    [els.inputRefImg0, 0],
    [els.inputRefImg1, 1],
  ].forEach(([inp, slot]) => {
    inp.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      try {
        if (state.serverAvailable) {
          const data_b64 = await fileToBase64(file);
          const r = await fetch("/api/device_rig/upload_ref", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ slot, filename: file.name, data_b64 }),
          });
          const data = await r.json();
          if (!r.ok) throw new Error(data.error || "上传失败");
          state.rigConfig = data;
        } else {
          const refs = state.rigConfig.ref_image_urls || [];
          refs[slot] = URL.createObjectURL(file);
          state.rigConfig.ref_image_urls = refs;
        }
        syncRigUI();
        showToast(`✅ 已保存参考图 ${slot + 1}`);
      } catch (err) {
        showToast(`上传参考图失败：${err.message}`, 4000);
      }
    });
  });

  els.btnSaveRig.addEventListener("click", async () => {
    try {
      await saveRigConfig(false);
    } catch (err) {
      showToast(`保存失败：${err.message}`, 4000);
    }
  });

  els.btnResetRig.addEventListener("click", async () => {
    try {
      if (state.serverAvailable) {
        const r = await fetch("/api/device_rig/reset", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ keep_refs: true }),
        });
        state.rigConfig = await r.json();
      } else {
        state.rigConfig = {
          model_type: "builtin_umi",
          custom_model_url: null,
          custom_model_name: null,
          ref_image_urls: state.rigConfig.ref_image_urls || [],
          world_up: "z_up",
          pose_source: "raw",
          rot_deg: [0, 0, 0],
          offset_m: [0, 0, 0],
          scale: 1.0,
        };
        localStorage.removeItem("robocheck_device_rig");
      }
      syncRigUI();
      await viewer3d.applyRigConfig(state.rigConfig);
      viewer3d.focusOnTrajectory();
      showToast("已恢复内置手持 UMI 默认模型");
    } catch (err) {
      showToast(`重置失败：${err.message}`);
    }
  });

  // Camera presets
  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cam]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      viewer3d.setCameraPreset(btn.dataset.cam);
    });
  });

  // Dual-arm filter buttons
  els.armFilterGroup.querySelectorAll("[data-arm]").forEach((btn) => {
    btn.addEventListener("click", () => {
      els.armFilterGroup.querySelectorAll("[data-arm]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      viewer3d.setOptions({ armFilter: btn.dataset.arm });
      viewer3d.focusOnTrajectory();
    });
  });

  els.chkSeparate.addEventListener("change", () => {
    viewer3d.setOptions({ separateDualOrigin: els.chkSeparate.checked });
    viewer3d.focusOnTrajectory();
    renderFrameAtTime(state.currentT, false);
  });

  // 3D toggles
  els.chkFence.addEventListener("change", () => viewer3d.setOptions({ showFence: els.chkFence.checked }));
  els.chkRef.addEventListener("change", () => viewer3d.setOptions({ showReference: els.chkRef.checked }));
  els.chkHeat.addEventListener("change", () => viewer3d.setOptions({ useHeatmap: els.chkHeat.checked }));
  els.chkAligned.addEventListener("change", () => {
    viewer3d.setOptions({ useAligned: els.chkAligned.checked });
    recomputeAndRender();
  });

  // Inspector tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activateInspectorTab(btn.dataset.tab || "report");
    });
  });

  // On-demand UMI Robot Arm Simulation controls
  bindRobotSimControls();

  // Live workspace sliders
  const onSlider = () => {
    state.workspace.workspace_check_enabled = els.chkWsEnable.checked;
    state.workspace.max_reach_m = Number(els.slMaxReach.value);
    state.workspace.min_reach_m = Number(els.slMinReach.value);
    state.workspace.table_z_m = Number(els.slTableZ.value);
    state.workspace.max_linear_speed_mps = Number(els.slMaxVel.value);
    state.workspace.max_angular_speed_rps = Number(els.slMaxAng.value);
    state.workspace.gripper_max_mm = Number(els.slGripMax.value);
    state.config.drift_threshold_mm = Number(els.slDriftThr.value);
    syncSlidersFromState();
    recomputeAndRender();
  };
  els.chkWsEnable.addEventListener("change", onSlider);
  [
    els.slMaxReach, els.slMinReach, els.slTableZ,
    els.slMaxVel, els.slMaxAng, els.slGripMax, els.slDriftThr,
  ].forEach((sl) => sl.addEventListener("input", onSlider));

  els.btnResetFence.addEventListener("click", () => {
    state.workspace = { ...DEFAULT_WORKSPACE, ...((state.episode && state.episode.workspace) || {}) };
    state.config = { ...DEFAULT_CONFIG };
    syncSlidersFromState();
    recomputeAndRender();
    showToast("已恢复默认参数");
  });

  // Transport controls
  els.btnPlay.addEventListener("click", () => (state.playing ? pause() : play()));
  els.btnPrev.addEventListener("click", () => {
    if (!state.episode) return;
    pause();
    const idx = findFrameIndexAt(state.episode.frames, state.currentT);
    seekTo(state.episode.frames[Math.max(0, idx - 1)].t);
  });
  els.btnNext.addEventListener("click", () => {
    if (!state.episode) return;
    pause();
    const idx = findFrameIndexAt(state.episode.frames, state.currentT);
    seekTo(state.episode.frames[Math.min(state.episode.frames.length - 1, idx + 1)].t);
  });
  els.speedSelect.addEventListener("change", () => {
    state.playbackRate = Number(els.speedSelect.value);
    if (state.hasVideoLeft) els.video.playbackRate = state.playbackRate;
    if (state.hasVideoRight) els.videoRight.playbackRate = state.playbackRate;
  });
  els.video.addEventListener("ended", () => pause());

  // Timeline scrubbing
  let scrubbing = false;
  const scrubAt = (clientX) => {
    if (!state.episode || !state.episode.frames.length) return;
    const rect = els.scrubberWrap.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const t0 = state.episode.frames[0].t;
    seekTo(t0 + frac * state.duration);
  };
  els.scrubberWrap.addEventListener("pointerdown", (e) => {
    scrubbing = true;
    pause();
    els.scrubberWrap.setPointerCapture(e.pointerId);
    scrubAt(e.clientX);
  });
  els.scrubberWrap.addEventListener("pointermove", (e) => {
    if (scrubbing) scrubAt(e.clientX);
  });
  els.scrubberWrap.addEventListener("pointerup", () => {
    scrubbing = false;
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (state.viewMode !== "inspector") return;
    if (e.code === "Space") {
      e.preventDefault();
      state.playing ? pause() : play();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      els.btnPrev.click();
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      els.btnNext.click();
    }
  });

  // Single file input
  els.fileInput.addEventListener("change", (e) => {
    handleLocalFile(e.target.files[0]);
    e.target.value = "";
  });

  // Export read-only diagnostic report JSON
  els.btnExportReport.addEventListener("click", () => {
    if (!state.report) return;
    const { series, ...cleanReport } = state.report;
    const blob = new Blob([JSON.stringify(cleanReport, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `robocheck_report_${state.report.episode_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("已导出只读体检报告 JSON");
  });
}

async function loadRobotCatalog() {
  let list = [];
  if (state.serverAvailable) {
    try {
      const r = await fetch("/api/robots");
      if (r.ok) {
        const data = await r.json();
        list = data.robots || [];
      }
    } catch { /* fallback below */ }
  }
  if (!list.length) {
    try {
      const r = await fetch("assets/robots/catalog.json");
      if (r.ok) {
        const data = await r.json();
        list = data.robots || [];
      }
    } catch { /* ignore */ }
  }
  state.robotSim.catalog = list;
  renderRobotModelSelect();
}

function renderRobotModelSelect() {
  if (!els.robotModelSelect) return;
  const list = state.robotSim.catalog || [];
  if (!list.length) {
    els.robotModelSelect.innerHTML = `<option value="">未找到内置机械臂模型</option>`;
    return;
  }
  els.robotModelSelect.innerHTML = list
    .map((r) => `<option value="${r.robot_id}">${r.name}</option>`)
    .join("");
  if (!list.some((r) => r.robot_id === state.robotSim.robotId)) {
    state.robotSim.robotId = list[0].robot_id;
  }
  els.robotModelSelect.value = state.robotSim.robotId;
}

function resetRobotSimForNewEpisode() {
  const rs = state.robotSim;
  rs.enabled = false;
  rs.result = null;
  rs.autoLeftBase = null;
  rs.autoRightBase = null;
  rs.autoYawDeg = 0;
  rs.offsetX = 0;
  rs.offsetY = 0;
  rs.offsetZ = 0;
  rs.yawDeltaDeg = 0;
  rs.activeGaugeArm = "left";
  viewer3d.disableRobotSimulation();
  if (els.chkRobotSimEnable) els.chkRobotSimEnable.checked = false;
  if (els.robotSimSummary) els.robotSimSummary.hidden = true;
  if (els.robotSimArmSwitch) els.robotSimArmSwitch.hidden = true;
  if (els.robotJointBars) els.robotJointBars.hidden = true;
  if (els.robotBaseSliders) els.robotBaseSliders.hidden = true;
  if (els.robotSimHint) {
    els.robotSimHint.textContent =
      "默认关闭（0 耗时）。开启后加载官方 STL 外壳并按当前 UMI 轨迹求解 6 轴逆解，仅供参考预演，不改变质检结论。";
  }
  syncRobotBaseSlidersUI();
  activateInspectorTab("report");
}

function syncRobotBaseSlidersUI() {
  const rs = state.robotSim;
  if (!els.slSimBx) return;
  els.slSimBx.value = rs.offsetX;
  els.slSimBy.value = rs.offsetY;
  els.slSimBz.value = rs.offsetZ;
  els.slSimYaw.value = rs.yawDeltaDeg;
  els.slSimSpacing.value = rs.dualSpacingM;
  els.valSimBx.textContent = `${rs.offsetX >= 0 ? "+" : ""}${rs.offsetX.toFixed(2)} m`;
  els.valSimBy.textContent = `${rs.offsetY >= 0 ? "+" : ""}${rs.offsetY.toFixed(2)} m`;
  els.valSimBz.textContent = `${rs.offsetZ >= 0 ? "+" : ""}${rs.offsetZ.toFixed(2)} m`;
  els.valSimYaw.textContent = `${rs.yawDeltaDeg >= 0 ? "+" : ""}${rs.yawDeltaDeg.toFixed(0)}°`;
  els.valSimSpacing.textContent = `${rs.dualSpacingM.toFixed(2)} m`;
}

function renderRobotSimSummary(sim) {
  if (!els.robotSimSummary || !sim) return;
  const isDual = Boolean(sim.is_dual_arm && sim.right);
  const arm = isDual && state.robotSim.activeGaugeArm === "right" ? sim.right : sim.left;
  const s = arm?.summary || {};
  const reachPct = (Number(s.reachable_ratio || 0) * 100).toFixed(1);
  const reachCls = s.reachable_ratio >= 0.9 ? "ok" : s.reachable_ratio >= 0.7 ? "warn" : "err";
  const velPct = (Number(s.max_vel_ratio || 0) * 100).toFixed(0);
  const velCls = s.max_vel_ratio <= 0.85 ? "ok" : s.max_vel_ratio <= 1.0 ? "warn" : "err";
  const errCls = s.max_pos_err_mm <= 10 ? "ok" : s.max_pos_err_mm <= 25 ? "warn" : "err";
  const singCls = (s.singular_frames || 0) === 0 ? "ok" : (s.singular_frames || 0) <= 10 ? "warn" : "err";

  els.robotSimSummary.hidden = false;
  els.robotSimSummary.innerHTML = `
    <div class="rsim-kpi"><span>末端可达率 (${isDual ? (state.robotSim.activeGaugeArm === "right" ? "右臂" : "左臂") : "单臂"})</span><strong class="${reachCls}">${reachPct}%</strong></div>
    <div class="rsim-kpi"><span>峰值跟踪误差</span><strong class="${errCls}">${Number(s.max_pos_err_mm || 0).toFixed(1)}mm / ${Number(s.max_rot_err_deg || 0).toFixed(1)}°</strong></div>
    <div class="rsim-kpi"><span>峰值关节转速比</span><strong class="${velCls}">${velPct}%${s.vel_exceed_frames ? ` (${s.vel_exceed_frames}帧超限)` : ""}</strong></div>
    <div class="rsim-kpi"><span>奇异点/近限位</span><strong class="${singCls}">奇异 ${s.singular_frames || 0} · 限位 ${s.limit_near_frames || 0}</strong></div>
  `;
}

function updateRobotSimVisualAtTime(t) {
  const rs = state.robotSim;
  if (!rs.enabled || !rs.result) return;
  const kfL = interpolateSimFrame(rs.result.left, t);
  const kfR = rs.result.right ? interpolateSimFrame(rs.result.right, t) : null;
  viewer3d.updateRobotSimFrame(kfL, kfR);

  if (!els.robotJointBars) return;
  const activeKf = rs.result.right && rs.activeGaugeArm === "right" ? kfR : kfL;
  const specs = rs.result.joint_specs || [];
  if (!activeKf || !specs.length) return;

  els.robotJointBars.hidden = false;
  els.robotJointBars.innerHTML = specs
    .map((sp, i) => {
      const angDeg = ((activeKf.q_rad[i] || 0) * 180) / Math.PI;
      const limR = activeKf.limit_ratio?.[i] || 0;
      const limPct = Math.min(100, Math.round(limR * 100));
      const limCls = limR >= 0.96 ? "err" : limR >= 0.85 ? "warn" : "ok";

      const qdDeg = activeKf.qd_deg_s?.[i] || 0;
      const velR = activeKf.vel_ratio?.[i] || 0;
      const velPct = Math.min(100, Math.round(velR * 100));
      const velCls = velR > 1.0 ? "err" : velR >= 0.8 ? "warn" : "ok";

      return `
        <div class="rsim-joint-row">
          <span class="rsim-jname">J${i + 1}</span>
          <div class="rsim-meter">
            <div class="rsim-meter-txt"><span>角度</span><span>${angDeg.toFixed(1)}°</span></div>
            <div class="rsim-bar-track"><div class="rsim-bar-fill ${limCls}" style="width:${limPct}%"></div></div>
          </div>
          <div class="rsim-meter">
            <div class="rsim-meter-txt"><span>转速</span><span>${Math.abs(qdDeg).toFixed(0)}°/s</span></div>
            <div class="rsim-bar-track"><div class="rsim-bar-fill ${velCls}" style="width:${velPct}%"></div></div>
          </div>
        </div>
      `;
    })
    .join("");
}

async function runRobotSimulation({ useAutoBase = false, focusCamera = false } = {}) {
  const rs = state.robotSim;
  if (!rs.enabled || !state.episode || !state.episode.frames?.length) return;
  const entry = rs.catalog.find((r) => r.robot_id === rs.robotId) || rs.catalog[0];
  if (!entry || !entry.model) {
    showToast("未加载到机械臂运动学模型", 3500);
    return;
  }

  rs.solving = true;
  if (els.robotSimHint) {
    els.robotSimHint.textContent = `⏳ 正在加载 ${entry.name} 官方 STL 并求解轨迹逆解...`;
  }

  try {
    const ep = state.episode;
    const isDual = Boolean(ep.is_dual_arm && ep.secondary_frames?.length >= 2);
    const worldUp = state.rigConfig.world_up || "z_up";
    const payload = {
      robot_id: entry.robot_id,
      frames: ep.frames.map((f) => ({ t: f.t, pos: f.pos, quat: f.quat, gripper_mm: f.gripper_mm ?? 40 })),
      secondary_frames: isDual
        ? ep.secondary_frames.map((f) => ({ t: f.t, pos: f.pos, quat: f.quat, gripper_mm: f.gripper_mm ?? 40 }))
        : null,
      world_up: worldUp,
    };

    if (!useAutoBase && rs.autoLeftBase) {
      const yawTot = rs.autoYawDeg + rs.yawDeltaDeg;
      if (isDual && rs.autoRightBase) {
        const midX = 0.5 * (rs.autoLeftBase[0] + rs.autoRightBase[0]) + rs.offsetX;
        const midY = 0.5 * (rs.autoLeftBase[1] + rs.autoRightBase[1]) + rs.offsetY;
        const baseZ = rs.autoLeftBase[2] + rs.offsetZ;
        // Always expand/shrink spacing along the TRUE (Right -> Left) hand base vector so
        // left & right robot arms can NEVER swap sides or cross into an "X".
        const dx0 = rs.autoLeftBase[0] - rs.autoRightBase[0];
        const dy0 = rs.autoLeftBase[1] - rs.autoRightBase[1];
        const d0 = Math.hypot(dx0, dy0);
        let ux, uy;
        if (d0 > 1e-4) {
          ux = dx0 / d0;
          uy = dy0 / d0;
        } else {
          const yr0 = (rs.autoYawDeg * Math.PI) / 180;
          ux = -Math.sin(yr0);
          uy = Math.cos(yr0);
        }
        const dr = (rs.yawDeltaDeg * Math.PI) / 180;
        const cosD = Math.cos(dr), sinD = Math.sin(dr);
        const lx = ux * cosD - uy * sinD;
        const ly = ux * sinD + uy * cosD;
        const half = 0.5 * rs.dualSpacingM;
        payload.left_base_pos = [midX + lx * half, midY + ly * half, baseZ];
        payload.right_base_pos = [midX - lx * half, midY - ly * half, baseZ];
        payload.left_base_yaw_deg = yawTot;
        payload.right_base_yaw_deg = yawTot;
      } else {
        payload.left_base_pos = [
          rs.autoLeftBase[0] + rs.offsetX,
          rs.autoLeftBase[1] + rs.offsetY,
          rs.autoLeftBase[2] + rs.offsetZ,
        ];
        payload.left_base_yaw_deg = yawTot;
      }
    }

    const t0 = performance.now();
    let simRes;
    if (state.serverAvailable) {
      const r = await fetch("/api/robot/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "逆解计算失败");
      simRes = data;
    } else {
      simRes = simulateEpisodeLocalJS(entry.model, payload);
    }
    const elapsedMs = Math.round(performance.now() - t0);

    if (!rs.enabled) return; // user toggled off while solving
    rs.result = simRes;
    if (useAutoBase || !rs.autoLeftBase) {
      rs.autoLeftBase = simRes.left?.base_pos ? simRes.left.base_pos.slice() : [0, 0, 0];
      rs.autoRightBase = simRes.right?.base_pos ? simRes.right.base_pos.slice() : null;
      rs.autoYawDeg = simRes.left?.base_yaw_deg ?? 0;
      rs.offsetX = 0;
      rs.offsetY = 0;
      rs.offsetZ = 0;
      rs.yawDeltaDeg = 0;
      if (rs.autoRightBase) {
        const d = Math.hypot(
          rs.autoLeftBase[0] - rs.autoRightBase[0],
          rs.autoLeftBase[1] - rs.autoRightBase[1]
        );
        rs.dualSpacingM = Math.max(0.3, Math.min(1.2, Math.round(d * 50) / 50));
      }
      syncRobotBaseSlidersUI();
    }

    await viewer3d.enableRobotSimulation(entry.model, simRes, focusCamera);

    if (els.robotSimArmSwitch) els.robotSimArmSwitch.hidden = !isDual;
    if (els.wrapSimSpacing) els.wrapSimSpacing.hidden = !isDual;
    if (els.robotBaseSliders) els.robotBaseSliders.hidden = false;
    if (els.robotSimHint) {
      els.robotSimHint.textContent =
        `✅ ${entry.name} 已就绪（逆解耗时 ${elapsedMs}ms · 仅供参考，不修改质检判定；红/黄连杆表示接近限位或超速）`;
    }
    renderRobotSimSummary(simRes);
    updateRobotSimVisualAtTime(state.currentT);
  } catch (err) {
    showToast(`机械臂模拟失败：${err.message}`, 4500);
    if (els.robotSimHint) els.robotSimHint.textContent = `⚠️ 模拟失败：${err.message}`;
  } finally {
    rs.solving = false;
  }
}

function bindRobotSimControls() {
  if (!els.chkRobotSimEnable) return;
  let sliderTimer = null;

  els.chkRobotSimEnable.addEventListener("change", async () => {
    state.robotSim.enabled = els.chkRobotSimEnable.checked;
    if (state.robotSim.enabled) {
      await runRobotSimulation({ useAutoBase: true, focusCamera: true });
    } else {
      viewer3d.disableRobotSimulation();
      if (els.robotSimSummary) els.robotSimSummary.hidden = true;
      if (els.robotSimArmSwitch) els.robotSimArmSwitch.hidden = true;
      if (els.robotJointBars) els.robotJointBars.hidden = true;
      if (els.robotBaseSliders) els.robotBaseSliders.hidden = true;
      if (els.robotSimHint) {
        els.robotSimHint.textContent = "已关闭 3D 机械臂模拟（0 额外计算开销）。需要查看时勾选上方开关即可。";
      }
    }
  });

  els.robotModelSelect?.addEventListener("change", async () => {
    state.robotSim.robotId = els.robotModelSelect.value;
    if (state.robotSim.enabled) {
      await runRobotSimulation({ useAutoBase: true, focusCamera: true });
    }
  });

  els.btnRobotAutoBase?.addEventListener("click", async () => {
    if (!state.robotSim.enabled) {
      state.robotSim.enabled = true;
      els.chkRobotSimEnable.checked = true;
    }
    await runRobotSimulation({ useAutoBase: true, focusCamera: true });
  });

  els.btnRobotFocus?.addEventListener("click", () => {
    if (state.robotSim.enabled) viewer3d.focusIncludingRobotSim();
    else viewer3d.focusOnTrajectory();
  });

  els.robotSimArmSwitch?.querySelectorAll("[data-sim-arm]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.robotSim.activeGaugeArm = btn.dataset.simArm;
      els.robotSimArmSwitch.querySelectorAll("[data-sim-arm]").forEach((b) =>
        b.classList.toggle("active", b.dataset.simArm === state.robotSim.activeGaugeArm)
      );
      if (state.robotSim.result) {
        renderRobotSimSummary(state.robotSim.result);
        updateRobotSimVisualAtTime(state.currentT);
      }
    });
  });

  const onBaseSliderInput = () => {
    const rs = state.robotSim;
    rs.offsetX = Number(els.slSimBx.value);
    rs.offsetY = Number(els.slSimBy.value);
    rs.offsetZ = Number(els.slSimBz.value);
    rs.yawDeltaDeg = Number(els.slSimYaw.value);
    rs.dualSpacingM = Number(els.slSimSpacing.value);
    syncRobotBaseSlidersUI();
    if (!rs.enabled) return;
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(() => {
      runRobotSimulation({ useAutoBase: false, focusCamera: false });
    }, 110);
  };

  [els.slSimBx, els.slSimBy, els.slSimBz, els.slSimYaw, els.slSimSpacing].forEach((sl) =>
    sl?.addEventListener("input", onBaseSliderInput)
  );

  els.inputImportUrdf?.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files || []);
    e.target.value = "";
    if (!files.length) return;
    const urdfFile = files.find((f) => f.name.toLowerCase().endsWith(".urdf") || f.name.toLowerCase().endsWith(".xml"));
    if (!urdfFile) {
      showToast("请至少选中 1 个 .urdf 文件（可同时多选对应 .stl 网格）", 4000);
      return;
    }
    if (!state.serverAvailable) {
      showToast("自定义 URDF 导入需要本地后端模式（robocheck app / serve）", 4000);
      return;
    }
    try {
      showToast(`正在解析并导入 ${urdfFile.name}...`);
      const urdf_xml = await urdfFile.text();
      const mesh_files = [];
      for (const mf of files) {
        if (mf === urdfFile) continue;
        if (/\.(stl|obj|glb|gltf)$/i.test(mf.name)) {
          mesh_files.push({ name: mf.name, content_base64: await fileToBase64(mf) });
        }
      }
      const r = await fetch("/api/robot/import_urdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          urdf_filename: urdfFile.name,
          urdf_xml,
          mesh_files,
        }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || "URDF 导入失败");
      state.robotSim.catalog = data.robots || state.robotSim.catalog;
      state.robotSim.robotId = data.robot.robot_id;
      renderRobotModelSelect();
      showToast(`✅ 已导入自定义机械臂：${data.robot.name}（${data.robot.dof} 轴，${mesh_files.length} 个网格）`);
      state.robotSim.enabled = true;
      els.chkRobotSimEnable.checked = true;
      await runRobotSimulation({ useAutoBase: true, focusCamera: true });
    } catch (err) {
      showToast(`导入 URDF 失败：${err.message}`, 4500);
    }
  });
}

async function bootstrap() {
  bindUI();
  let health = null;
  try {
    const r = await fetch("/api/health");
    if (r.ok) health = await r.json();
  } catch {
    health = null;
  }
  state.serverAvailable = Boolean(health && health.ok);
  await loadPersistedRigConfig();
  await loadRobotCatalog();
  await batchUI.init(health);
  await initDemos();
  if (health && health.default_root) {
    setViewMode("batch");
  }
}

bootstrap();
