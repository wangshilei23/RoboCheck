/**
 * Batch Inspection Queue Controller (Dual-Mode: Local Python Server OR Pure Browser Sandbox).
 *
 * Supports:
 *   - Scanning any local folder via local server API (`/api/batch/scan`) OR browser webkitdirectory
 *   - One-click 100-episode realistic synthetic queue simulation (zero network overhead on GitHub Pages)
 *   - Safe cap of 100 episodes per batch
 *   - Streaming one-by-one inspection with instant Pause / Resume & clear Checked vs Unchecked tags
 *   - Auto-sorting severe faults to the top (FAIL -> WARN -> PENDING -> PASS)
 *   - Human review tags (approved / needs_repair / rejected) + batch_manifest.json export
 */

import { analyzeEpisode, parseCsvEpisode, parseTumEpisode, quatMulXyzw, solveHandEyeExtrinsic, DEFAULT_WORKSPACE } from "./diagnostics.js";

const SAFE_MAX_EPISODES = 100;

const RULE_LABELS = {
  position_jump: "大跳变",
  micro_glitch: "小毛刺",
  timestamp_gap: "丢包断档",
  timestamp_non_monotonic: "时间倒退",
  tracking_freeze: "追踪冻结",
  linear_speed_exceeded: "线速超限",
  angular_spike: "角速突变",
  workspace_reach_exceeded: "超臂展",
  table_collision: "撞桌面",
  gripper_out_of_range: "夹爪超程",
  tracking_drift: "双轨漂移",
  quaternion_invalid: "四元数错",
  invalid_numeric: "NaN异常",
  video_black_frame: "视频黑帧",
  video_frozen: "视频卡死",
  video_unreadable: "视频损坏",
  video_too_short: "时长过短",
  video_low_fps: "帧率偏低",
  video_low_resolution: "分辨率低",
  video_overexposed: "画面过曝",
  video_blurry: "画面模糊",
  video_cut_or_flash: "闪帧跳切",
  video_low_activity: "静滞无效",
  video_timestamp_mismatch: "视频时长差",
  video_frame_count_mismatch: "视频帧数差",
  video_truncated: "视频截断",
  sampling_drop_rate: "采样丢帧",
  missing_video: "视频文件缺失",
};

const REVIEW_LABELS = {
  unreviewed: "未复核",
  approved: "已放行",
  needs_repair: "待修片",
  rejected: "已剔除",
};

const VIDEO_EXTS = [".mp4", ".avi", ".mkv", ".mov", ".webm"];
const POSE_EXTS = [".csv", ".json", ".jsonl", ".txt"];
const SKIP_DIR_PARTS = new Set(["metadata", "meta", ".git", ".robocheck_cache", "__pycache__", "node_modules", "logs"]);
const SKIP_NAME_TOKENS = ["metadata", "timebase", "timestamps", "timestamp", "clamp", "gripper", "imu", "calib", "report", "batch_state", "batch_manifest", "profile", "readme", "license"];
const TRAJ_DIR_TOKENS = ["traj", "pose", "vive", "track", "odom", "slam", "kinematics"];
const VIDEO_DIR_NAMES = ["rgb_images", "rgb", "video", "videos", "camera", "images"];
const GRIPPER_DIR_NAMES = ["clamp_data", "clamp", "gripper", "gripper_data", "jaw", "hand_data"];

function seededRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function eulerToQuat(r, p, y) {
  const cr = Math.cos(r * 0.5), sr = Math.sin(r * 0.5);
  const cp = Math.cos(p * 0.5), sp = Math.sin(p * 0.5);
  const cy = Math.cos(y * 0.5), sy = Math.sin(y * 0.5);
  const qx = sr * cp * cy - cr * sp * sy;
  const qy = cr * sp * cy + sr * cp * sy;
  const qz = cr * cp * sy - sr * sp * cy;
  const qw = cr * cp * cy + sr * sp * sy;
  const n = Math.hypot(qx, qy, qz, qw) || 1;
  return [qx / n, qy / n, qz / n, qw / n];
}

/** Generate one lightweight synthetic episode on the fly for the 100-item sandbox drill. */
function buildSyntheticQueueEpisode(index) {
  const rng = seededRng(1000 + index * 37);
  const tasks = ["pick_cup", "pour_bottle", "place_tray", "open_box", "wipe_table"];
  const task = tasks[index % tasks.length];
  const epId = `${task}__ep_${String(index + 1).padStart(3, "0")}`;

  // Realistic production fault distribution across 100 items:
  // ~68% clean (including fast human sweeps that must NOT false-alarm),
  // ~14% micro-glitch (8-20mm), ~10% tracking jump/freeze, ~8% workspace/table breach
  const mod = index % 25;
  const scenario =
    mod === 1 || mod === 11 ? "jump"
    : mod === 2 || mod === 14 ? "workspace"
    : mod === 3 || mod === 9 || mod === 18 ? "micro_glitch"
    : mod === 4 ? "freeze_gap"
    : mod === 5 || mod === 19 ? "fast_human_clean"
    : "clean";

  const fps = 60;
  const nFrames = 240; // 4.0s lightweight trajectory
  const frames = [];
  const yShift = (rng() - 0.5) * 0.16;
  const xShift = (rng() - 0.5) * 0.08;
  const speedScale = scenario === "fast_human_clean" ? 1.55 : 1.0;

  let frozenPos = null;
  for (let i = 0; i < nFrames; i++) {
    const t = i / fps;
    if (scenario === "freeze_gap" && t > 1.45 && t < 1.62) continue;

    const phase = Math.min(1, (t / 4.0) * speedScale);
    let x = 0.34 + xShift + 0.14 * Math.sin(Math.PI * phase);
    let y = yShift + 0.16 * Math.sin(2 * Math.PI * phase);
    let z = 0.22 + 0.10 * Math.sin(Math.PI * phase);
    let quat = eulerToQuat(0.5 * Math.sin(2 * Math.PI * phase), 0.15, 0.2 * Math.cos(Math.PI * phase));
    let grip = 55 - 25 * Math.sin(Math.PI * phase);

    // Subtle sensor noise (<0.4mm)
    x += (rng() - 0.5) * 0.0005;
    y += (rng() - 0.5) * 0.0005;
    z += (rng() - 0.5) * 0.0005;

    if (scenario === "micro_glitch" && i >= 90 && i <= 91) {
      x += 0.013;
      y -= 0.009;
    } else if (scenario === "jump" && i >= 110 && i <= 114) {
      x += 0.125;
      y -= 0.08;
    } else if (scenario === "workspace" && i >= 120 && i <= 155) {
      const u = Math.sin(Math.PI * ((i - 120) / 35));
      x += 0.34 * u;
      z -= 0.26 * u;
    } else if (scenario === "freeze_gap" && t >= 1.62 && t <= 1.92) {
      if (!frozenPos) frozenPos = [x, y, z];
      else [x, y, z] = frozenPos;
    }

    frames.push({ t, pos: [x, y, z], quat, gripper_mm: grip });
  }

  return {
    episode_id: epId,
    title: `${task} / ep_${String(index + 1).padStart(3, "0")}`,
    description:
      scenario === "fast_human_clean"
        ? "人手快速平滑搬运对照样本（验证不误报定位毛刺）"
        : scenario === "micro_glitch"
          ? "含 15mm 级 2 帧光学定位小毛刺（验证微跳变检测）"
          : `模拟产线批量队列样本（场景：${scenario}）`,
    fps_pose: fps,
    fps_video: 30,
    duration_s: frames.length >= 2 ? frames[frames.length - 1].t - frames[0].t : 0,
    video_file: null,
    source_format: "synthetic-batch",
    has_reference_track: false,
    tags: [task, scenario],
    workspace: { ...DEFAULT_WORKSPACE },
    frames,
  };
}

export class BatchWorkbench {
  constructor({ onInspectEpisode, onToast }) {
    this.onInspectEpisode = onInspectEpisode;
    this.onToast = onToast;

    this.serverAvailable = false;
    this.defaultServerRoot = null;
    this.demosDir = null;

    // Active batch source: "server" | "browser"
    this.mode = "browser";
    this.status = null;
    this.filterMode = "all"; // all | pending | checked | FAIL | WARN | PASS | unreviewed
    this.sortMode = "severity"; // severity | order

    // Browser-mode local queue state
    this._browserRunning = false;
    this._browserTimer = null;
    this._browserEntries = new Map(); // epId -> { kind: "file"|"synthetic", file, videoFile, videoUrl, synthIndex }

    // Server polling timer
    this._pollTimer = null;

    this._cacheEls();
    this._bindEvents();
  }

  _cacheEls() {
    this.els = {
      serverScanBar: document.getElementById("serverScanBar"),
      btnPickNativeFolder: document.getElementById("btnPickNativeFolder"),
      inputFolderPath: document.getElementById("inputFolderPath"),
      inputMaxLimit: document.getElementById("inputMaxLimit"),
      btnScanFolder: document.getElementById("btnScanFolder"),
      btnScanDemos: document.getElementById("btnScanDemos"),
      folderPickerInput: document.getElementById("folderPickerInput"),
      btnSim100: document.getElementById("btnSim100"),
      btnBatchStart: document.getElementById("btnBatchStart"),
      btnBatchPause: document.getElementById("btnBatchPause"),
      btnBatchReset: document.getElementById("btnBatchReset"),
      btnBatchExport: document.getElementById("btnBatchExport"),
      btnBatchBenchmark: document.getElementById("btnBatchBenchmark"),
      batchBanner: document.getElementById("batchBanner"),
      batchProgressFill: document.getElementById("batchProgressFill"),
      batchProgressText: document.getElementById("batchProgressText"),
      batchKpis: document.getElementById("batchKpis"),
      batchFilters: document.getElementById("batchFilters"),
      batchSortSelect: document.getElementById("batchSortSelect"),
      batchTableBody: document.getElementById("batchTableBody"),
      batchModeBadge: document.getElementById("batchModeBadge"),
    };
  }

  async init(healthInfo) {
    this.serverAvailable = Boolean(healthInfo && healthInfo.ok);
    this.defaultServerRoot = healthInfo ? healthInfo.default_root : null;
    this.demosDir = healthInfo ? healthInfo.demos_dir : null;

    if (this.serverAvailable) {
      this.els.serverScanBar.hidden = false;
      this.els.batchModeBadge.textContent = healthInfo.ffmpeg_available
        ? "本地后端已连接 · FFmpeg 就绪 · 原目录只读"
        : "本地后端已连接 · 原目录只读";
      if (this.defaultServerRoot) {
        this.els.inputFolderPath.value = this.defaultServerRoot;
      } else if (this.demosDir) {
        this.els.inputFolderPath.value = this.demosDir;
      }
      // Check if server already pre-scanned a folder at startup
      const st = await this._apiGet("/api/batch/status");
      if (st && st.root_dir) {
        this.mode = "server";
        this.status = st;
        this.render();
        if (st.running) this._startServerPolling();
        return;
      }
    } else {
      this.els.serverScanBar.hidden = true;
      this.els.batchModeBadge.textContent = "纯浏览器沙盒模式 · 本地只读";
    }

    this.render();
  }

  _bindEvents() {
    this.els.btnPickNativeFolder.addEventListener("click", () => this.pickNativeFolder());
    this.els.btnScanFolder.addEventListener("click", () => this.scanServerFolder());
    this.els.btnScanDemos.addEventListener("click", () => {
      if (this.demosDir) {
        this.els.inputFolderPath.value = this.demosDir;
        this.scanServerFolder();
      }
    });
    this.els.folderPickerInput.addEventListener("change", (e) => {
      this.loadBrowserFolder(Array.from(e.target.files || []));
      e.target.value = "";
    });
    this.els.btnSim100.addEventListener("click", () => this.loadSynthetic100Queue());
    this.els.btnBatchStart.addEventListener("click", () => this.startQueue());
    this.els.btnBatchPause.addEventListener("click", () => this.pauseQueue());
    this.els.btnBatchReset.addEventListener("click", () => this.resetQueue());
    this.els.btnBatchExport.addEventListener("click", () => this.exportManifest());
    if (this.els.btnBatchBenchmark) {
      this.els.btnBatchBenchmark.addEventListener("click", () => this.exportBenchmark());
    }

    this.els.batchFilters.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter]");
      if (!btn) return;
      this.filterMode = btn.dataset.filter;
      this.els.batchFilters.querySelectorAll("[data-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      this.renderTable();
    });

    this.els.batchSortSelect.addEventListener("change", () => {
      this.sortMode = this.els.batchSortSelect.value;
      this.renderTable();
    });
  }

  async _apiGet(url) {
    const r = await fetch(url);
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  async _apiPost(url, body = {}) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }

  async pickNativeFolder() {
    this.onToast("请在弹出的系统窗口中选择数据文件夹...", 4000);
    try {
      const resp = await this._apiPost("/api/pick_folder", {
        initial_dir: this.els.inputFolderPath.value.trim(),
      });
      if (resp.cancelled || !resp.path) return;
      this.els.inputFolderPath.value = resp.path;
      await this.scanServerFolder();
    } catch (err) {
      this.onToast(`打开目录窗口失败：${err.message}`, 4000);
    }
  }

  _resetFilterToAll() {
    this.filterMode = "all";
    this.els.batchFilters?.querySelectorAll("[data-filter]").forEach((b) => {
      b.classList.toggle("active", b.dataset.filter === "all");
    });
  }

  async scanServerFolder() {
    const rootDir = this.els.inputFolderPath.value.trim();
    const limit = Math.max(1, Math.min(1000, Number(this.els.inputMaxLimit.value) || SAFE_MAX_EPISODES));
    if (!rootDir) {
      this.onToast("请输入要扫描的本地数据文件夹路径");
      return;
    }
    this._stopBrowserQueue();
    this._stopServerPolling();
    try {
      const st = await this._apiPost("/api/batch/scan", { root_dir: rootDir, max_episodes: limit });
      this.mode = "server";
      this._resetFilterToAll();
      this.status = st;
      this.render();
      const msg = st.truncated
        ? `扫描完成：共发现 ${st.total_found} 条，按安全上限加载前 ${st.counts.total} 条（已检 ${st.counts.checked}，未检 ${st.counts.pending}）`
        : `扫描完成：加载 ${st.counts.total} 条（已检 ${st.counts.checked}，未检 ${st.counts.pending}）`;
      this.onToast(msg, 3800);
    } catch (err) {
      this.onToast(`扫描失败：${err.message}`, 4500);
    }
  }

  /** Pure-browser folder intake via webkitdirectory or folder drag-drop (multi-modal TUM/CSV/JSON + MP4 + Clamp, safe cap 100). */
  loadBrowserFolder(files) {
    if (!files.length) return;
    this._stopBrowserQueue();
    this._stopServerPolling();
    this._revokeBrowserVideos();
    this._browserEntries.clear();
    this._resetFilterToAll();

    const skipJson = new Set(["manifest.json", "info.json", "meta.json", "metadata.json", "config.json", "package.json"]);
    const videosByDir = new Map();
    const grippersByDir = new Map();
    const poseGroupsByDir = new Map();

    const splitDir = (rel) => (rel.includes("/") ? rel.slice(0, rel.lastIndexOf("/")) : "");
    const baseName = (dir) => (dir.includes("/") ? dir.slice(dir.lastIndexOf("/") + 1) : dir);
    const parentDir = (dir) => (dir.includes("/") ? dir.slice(0, dir.lastIndexOf("/")) : "");

    for (const f of files) {
      const rel = (f._relPath || f.webkitRelativePath || f.name).replace(/\\/g, "/").replace(/^\/+/, "");
      const parts = rel.split("/").map((p) => p.toLowerCase());
      if (parts.slice(0, -1).some((p) => SKIP_DIR_PARTS.has(p) || p.startsWith("."))) continue;

      const low = f.name.toLowerCase();
      const dir = splitDir(rel);
      const dirLeaf = baseName(dir).toLowerCase();

      if (VIDEO_EXTS.some((ext) => low.endsWith(ext))) {
        if (!low.startsWith(".") && !low.includes(".tmp.") && !low.endsWith(".tmp") && !low.includes(".part.")) {
          if (!videosByDir.has(dir)) videosByDir.set(dir, []);
          videosByDir.get(dir).push(f);
        }
        continue;
      }

      if (
        GRIPPER_DIR_NAMES.some((n) => dirLeaf === n || dirLeaf.startsWith(n)) &&
        (low.endsWith(".txt") || low.endsWith(".csv"))
      ) {
        if (!grippersByDir.has(dir)) grippersByDir.set(dir, []);
        grippersByDir.get(dir).push(f);
        continue;
      }

      if (
        POSE_EXTS.some((ext) => low.endsWith(ext)) &&
        !skipJson.has(low) &&
        !low.endsWith(".local.json") &&
        !SKIP_NAME_TOKENS.some((tok) => low.includes(tok))
      ) {
        if (!poseGroupsByDir.has(dir)) poseGroupsByDir.set(dir, []);
        poseGroupsByDir.get(dir).push({ file: f, rel, dir });
      }
    }

    const poseRank = (entry) => {
      const nm = entry.file.name.toLowerCase();
      const rawPen = (nm.includes("raw") || nm.includes("backup")) ? 1 : 0;
      const prim = (nm.includes("merged") || nm.includes("fused") || nm.includes("trajectory") || nm.includes("pose")) ? 0 : 1;
      return `${rawPen}_${prim}_${nm}`;
    };

    const poseFiles = [];
    for (const [dir, list] of Array.from(poseGroupsByDir.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
      list.sort((a, b) => poseRank(a).localeCompare(poseRank(b)));
      const leaf = baseName(dir).toLowerCase();
      const inModalitySub = dir.length > 0 && TRAJ_DIR_TOKENS.some((t) => leaf.includes(t));
      const names = list.map((x) => x.file.name.toLowerCase());
      const collapse = inModalitySub && list.length > 1 && (names.some((n) => n.includes("raw")) || names.some((n) => n.includes("merged")));
      const rawEntry = collapse ? list.find((x) => x.file.name.toLowerCase().includes("raw") && x !== list[0]) : null;
      const chosen = collapse ? [list[0]] : list;
      for (const entry of chosen) {
        poseFiles.push({ ...entry, rawFile: rawEntry ? rawEntry.file : null, inModalitySub, sessionDir: inModalitySub ? parentDir(dir) : dir });
      }
    }

    // Pair sibling left_hand + right_hand branches under the same session into 1 dual-arm entry
    const classifySide = (nm) => {
      const l = (nm || "").toLowerCase();
      if (["left", "left_hand", "l_hand", "arm_l", "arm_left", "hand_left"].includes(l)) return "left";
      if (["right", "right_hand", "r_hand", "arm_r", "arm_right", "hand_right"].includes(l)) return "right";
      return null;
    };

    const branchesByParent = new Map();
    for (const entry of poseFiles) {
      const sp = parentDir(entry.sessionDir);
      if (!branchesByParent.has(sp)) branchesByParent.set(sp, new Set());
      branchesByParent.get(sp).add(entry.sessionDir);
    }

    const findSiblingVideo = (entry) => {
      const stem = entry.file.name.replace(/\.[^.]+$/, "").toLowerCase();
      const cands = [...(videosByDir.get(entry.dir) || [])];
      if (entry.sessionDir !== entry.dir) {
        cands.push(...(videosByDir.get(entry.sessionDir) || []));
      }
      for (const [vDir, vList] of videosByDir.entries()) {
        if (parentDir(vDir) === entry.sessionDir || parentDir(vDir) === entry.dir) {
          const leaf = baseName(vDir).toLowerCase();
          if (VIDEO_DIR_NAMES.some((n) => leaf === n || leaf.startsWith(n))) {
            cands.push(...vList);
          }
        }
      }
      // Sibling camera-only sensor node fallback (e.g. session/tracker_node + session/camera_node/RGB_Center/video.mp4)
      if (!cands.length && entry.sessionDir && classifySide(baseName(entry.sessionDir)) === null) {
        const sessParent = parentDir(entry.sessionDir);
        const sibBranches = branchesByParent.get(sessParent);
        if (sibBranches && sibBranches.size === 1) {
          cands.push(...(videosByDir.get(sessParent) || []));
          for (const [vDir, vList] of videosByDir.entries()) {
            const p1 = parentDir(vDir);
            const p2 = parentDir(p1);
            if (p1 === sessParent && vDir !== entry.sessionDir && classifySide(baseName(vDir)) === null) {
              cands.push(...vList);
            } else if (p2 === sessParent && p1 !== entry.sessionDir && classifySide(baseName(p1)) === null) {
              const leaf = baseName(vDir).toLowerCase();
              if (VIDEO_DIR_NAMES.some((n) => leaf === n || leaf.startsWith(n))) {
                cands.push(...vList);
              }
            }
          }
        }
      }
      if (!cands.length) return null;
      return (
        cands.find((v) => v.name.replace(/\.[^.]+$/, "").toLowerCase() === stem) ||
        cands.find((v) => v.name.toLowerCase() === "video.mp4") ||
        cands.find((v) => v.name.toLowerCase().endsWith(".mp4")) ||
        cands[0]
      );
    };

    const findSiblingGripper = (entry) => {
      const cands = [];
      for (const [gDir, gList] of grippersByDir.entries()) {
        if (parentDir(gDir) === entry.sessionDir || gDir === entry.sessionDir) {
          cands.push(...gList);
        }
      }
      if (!cands.length) return null;
      return (
        cands.find((g) => g.name.toLowerCase().includes("tum") && g.name.toLowerCase().endsWith(".txt")) ||
        cands.find((g) => g.name.toLowerCase().endsWith(".txt")) ||
        cands.find((g) => !g.name.toLowerCase().includes("timebase")) ||
        cands[0]
      );
    };

    const rawRecords = poseFiles.map((entry) => ({
      ...entry,
      matchedVid: findSiblingVideo(entry),
      matchedGrip: findSiblingGripper(entry),
    }));

    const groups = new Map();
    const mergedList = [];
    for (const rec of rawRecords) {
      const branchName = baseName(rec.sessionDir);
      const side = classifySide(branchName);
      if (side) {
        const sessParent = parentDir(rec.sessionDir);
        if (!groups.has(sessParent)) groups.set(sessParent, { sessParent, left: null, right: null });
        const g = groups.get(sessParent);
        if (!g[side]) {
          g[side] = rec;
          continue;
        }
      }
      mergedList.push({ isDual: false, primary: rec, secondary: null, sessParent: rec.sessionDir });
    }
    for (const g of groups.values()) {
      if (g.left && g.right) {
        mergedList.push({ isDual: true, primary: g.left, secondary: g.right, sessParent: g.sessParent });
      } else {
        const single = g.left || g.right;
        if (single) mergedList.push({ isDual: false, primary: single, secondary: null, sessParent: single.sessionDir });
      }
    }

    const totalFound = mergedList.length;
    const cap = Math.max(1, Math.min(SAFE_MAX_EPISODES, Number(this.els.inputMaxLimit?.value) || SAFE_MAX_EPISODES));
    const kept = mergedList.slice(0, cap);

    const items = [];
    const usedIds = new Set();
    const generic = new Set(["pose", "poses", "trajectory", "traj", "merged_trajectory", "raw_vive_pose", "data", "track"]);

    for (const bundle of kept) {
      const entry = bundle.primary;
      const stem = entry.file.name.replace(/\.[^.]+$/, "");
      let rawId = bundle.isDual
        ? (bundle.sessParent || "dual_session")
        : entry.inModalitySub && entry.sessionDir
          ? entry.sessionDir
          : (generic.has(stem.toLowerCase()) && entry.dir ? entry.dir : entry.rel.replace(/\.[^.]+$/, ""));
      rawId = rawId.replace(/\//g, "__");
      let epId = rawId;
      let idx = 2;
      while (usedIds.has(epId)) epId = `${rawId}_${idx++}`;
      usedIds.add(epId);

      const low = entry.file.name.toLowerCase();
      const fmt = low.endsWith(".txt") ? "tum" : low.endsWith(".csv") ? "csv" : "json";
      const sec = bundle.secondary;
      const vidUrl = entry.matchedVid ? URL.createObjectURL(entry.matchedVid) : null;
      const secVidUrl = sec && sec.matchedVid ? URL.createObjectURL(sec.matchedVid) : null;

      this._browserEntries.set(epId, {
        kind: "file",
        isDual: bundle.isDual,
        file: entry.file,
        rawFile: entry.rawFile || null,
        format: fmt,
        videoFile: entry.matchedVid,
        gripperFile: entry.matchedGrip,
        videoUrl: vidUrl,
        secFile: sec ? sec.file : null,
        secRawFile: sec ? (sec.rawFile || null) : null,
        secVideoFile: sec ? sec.matchedVid : null,
        secGripperFile: sec ? sec.matchedGrip : null,
        secVideoUrl: secVidUrl,
      });

      const vCount = (vidUrl ? 1 : 0) + (secVidUrl ? 1 : 0);
      items.push({
        episode_id: epId,
        title: bundle.isDual ? `${epId.replace(/__/g, " / ")} · 双臂 (L+R)` : epId.replace(/__/g, " / "),
        rel_path: bundle.isDual ? `${bundle.sessParent || "."}/(left+right)` : entry.rel,
        format: fmt,
        is_dual_arm: bundle.isDual,
        has_video: vCount > 0,
        video_count: vCount,
        has_gripper: Boolean(entry.matchedGrip || (sec && sec.matchedGrip)),
        status: "PENDING",
        verdict: null,
        health_score: null,
        error_count: 0,
        warn_count: 0,
        frame_count: 0,
        duration_s: 0,
        top_issues: [],
        error_message: null,
        review_status: "unreviewed",
      });
    }

    const firstRel = (files[0]._relPath || files[0].webkitRelativePath || "本地文件夹").replace(/\\/g, "/");
    const rootName = firstRel.split("/")[0] || "本地文件夹";
    this.mode = "browser";
    this.status = this._buildBrowserStatus(rootName, totalFound, cap, items);
    this.render();
    this.onToast(
      totalFound === 0
        ? `文件夹「${rootName}」中未识别到有效位姿轨迹文件`
        : totalFound > cap
          ? `已只读扫描「${rootName}」：发现 ${totalFound} 条，按安全上限加载前 ${cap} 条`
          : `已只读扫描「${rootName}」：自动拼装 ${items.length} 条有效轨迹（已过滤元数据/辅助文件）`,
      4000
    );
  }

  /** One-click 100-item realistic streaming queue simulation (great for GitHub Pages demo!). */
  loadSynthetic100Queue() {
    this._stopBrowserQueue();
    this._stopServerPolling();
    this._revokeBrowserVideos();
    this._browserEntries.clear();
    this._resetFilterToAll();

    const items = [];
    for (let i = 0; i < SAFE_MAX_EPISODES; i++) {
      const tasks = ["pick_cup", "pour_bottle", "place_tray", "open_box", "wipe_table"];
      const task = tasks[i % tasks.length];
      const epId = `${task}__ep_${String(i + 1).padStart(3, "0")}`;
      this._browserEntries.set(epId, { kind: "synthetic", synthIndex: i, videoUrl: null });
      items.push({
        episode_id: epId,
        title: `${task} / ep_${String(i + 1).padStart(3, "0")}`,
        rel_path: `${task}/ep_${String(i + 1).padStart(3, "0")}/pose.json`,
        format: "json",
        has_video: false,
        status: "PENDING",
        verdict: null,
        health_score: null,
        error_count: 0,
        warn_count: 0,
        frame_count: 0,
        duration_s: 0,
        top_issues: [],
        error_message: null,
        review_status: "unreviewed",
      });
    }

    this.mode = "browser";
    this.status = this._buildBrowserStatus("模拟产线批次 (100 条演示队列)", 128, SAFE_MAX_EPISODES, items);
    this.render();
    this.onToast("已生成 100 条模拟质检队列（全为「未质检」），点击「开始质检」可随时暂停体验！");
  }

  _buildBrowserStatus(rootDir, totalFound, cap, items) {
    const done = items.filter((x) => x.status === "DONE").length;
    const errIo = items.filter((x) => x.status === "ERROR").length;
    const running = items.filter((x) => x.status === "RUNNING").length;
    const pending = items.filter((x) => x.status === "PENDING").length;
    const pass = items.filter((x) => x.status === "DONE" && x.verdict === "PASS").length;
    const warn = items.filter((x) => x.status === "DONE" && x.verdict === "WARN").length;
    const fail = items.filter((x) => x.status === "DONE" && x.verdict === "FAIL").length;
    const reviewed = items.filter((x) => x.review_status !== "unreviewed").length;
    return {
      root_dir: rootDir,
      running: this._browserRunning,
      max_episodes: cap,
      total_found: totalFound,
      truncated: totalFound > cap,
      counts: {
        total: items.length,
        checked: done + errIo,
        done,
        running,
        pending,
        parse_error: errIo,
        pass,
        warn,
        fail,
        reviewed,
      },
      pass_rate: done > 0 ? Math.round((pass / done) * 1000) / 10 : null,
      items,
    };
  }

  _recalcBrowserStatus() {
    if (!this.status) return;
    this.status = this._buildBrowserStatus(
      this.status.root_dir,
      this.status.total_found,
      this.status.max_episodes,
      this.status.items
    );
  }

  async _loadBrowserEpisodeObj(epId, poseSource = "auto") {
    const meta = this._browserEntries.get(epId);
    if (!meta) throw new Error(`找不到会话：${epId}`);
    if (meta.kind === "synthetic") {
      return { ep: buildSyntheticQueueEpisode(meta.synthIndex), videoUrl: null, secVideoUrl: null };
    }
    const hasRaw = Boolean(meta.rawFile);
    const useRaw = hasRaw && (poseSource === "raw" || poseSource === "auto");

    const parseOne = async (file, gripFile) => {
      const text = await file.text();
      const low = file.name.toLowerCase();
      if (low.endsWith(".txt")) {
        const gText = gripFile ? await gripFile.text() : null;
        return parseTumEpisode(text, file.name, gText);
      }
      if (low.endsWith(".csv")) return parseCsvEpisode(text, file.name);
      return JSON.parse(text);
    };

    const applyAutoExt = async (rawEp, mergedFile, fallbackQ = null) => {
      let solved = null;
      if (mergedFile) {
        try {
          const mEp = await parseOne(mergedFile, null);
          const rq = rawEp.frames.map((f) => f.quat);
          const mq = mEp.frames.map((f) => f.quat);
          solved = solveHandEyeExtrinsic(rq, mq);
        } catch { solved = null; }
      }
      const qExt = solved ? solved.quat_xyzw : fallbackQ;
      if (qExt) {
        for (const f of rawEp.frames) {
          const qn = quatMulXyzw(f.quat, qExt);
          const norm = Math.hypot(qn[0], qn[1], qn[2], qn[3]) || 1;
          f.quat = [qn[0] / norm, qn[1] / norm, qn[2] / norm, qn[3] / norm];
        }
      }
      return solved;
    };

    const ep = await parseOne(useRaw ? meta.rawFile : meta.file, meta.gripperFile);
    let extL = null;
    if (useRaw) extL = await applyAutoExt(ep, meta.file);

    ep.episode_id = epId;
    ep.available_sources = hasRaw ? ["raw", "merged"] : ["merged"];
    ep.active_source = useRaw ? "raw" : "merged";
    if (!meta.isDual && (ep.device_mode === "ego_camera" || epId.toLowerCase().includes("ego"))) {
      ep.device_mode = "ego_camera";
      ep.has_gripper = false;
      ep.workspace.workspace_check_enabled = false;
      ep.workspace.name = "Ego / 自由空间无夹爪相机 (6DoF)";
    }
    if (useRaw) {
      ep.recommended_world_up = "y_up";
      ep.workspace.workspace_check_enabled = false;
      if (ep.device_mode !== "ego_camera") {
        ep.workspace.name = "Handheld World Pose (裸轨 + 旋转朝向对齐)";
      }
    } else if (ep.device_mode === "ego_camera" && ep.frames?.length) {
      const p0 = ep.frames[0].pos;
      const nearOrigin = Math.hypot(p0[0], p0[1], p0[2]) < 0.05;
      ep.recommended_world_up = !nearOrigin && epId.toLowerCase().includes("vive") ? "y_up" : "z_up";
    } else {
      ep.recommended_world_up = "z_up";
    }
    if (meta.isDual && meta.secFile) {
      const rightFile = (useRaw && meta.secRawFile) ? meta.secRawFile : meta.secFile;
      const rightEp = await parseOne(rightFile, meta.secGripperFile);
      let extR = null;
      if (useRaw) {
        extR = await applyAutoExt(rightEp, meta.secFile, extL ? extL.quat_xyzw : null);
        if (!extL && extR) await applyAutoExt(ep, null, extR.quat_xyzw);
      }
      ep.is_dual_arm = true;
      ep.device_mode = "handheld_umi";
      ep.has_gripper = Boolean(ep.has_gripper || rightEp.has_gripper);
      ep.primary_label = "left_hand";
      ep.secondary_label = "right_hand";
      ep.secondary_video_file = meta.secVideoFile ? meta.secVideoFile.name : null;
      ep.secondary_fps_pose = rightEp.fps_pose;
      ep.secondary_frames = rightEp.frames;
      ep.duration_s = Math.max(ep.duration_s || 0, rightEp.duration_s || 0);
      ep.description = `双臂协同会话（左手 ${ep.frames.length} 帧 + 右手 ${rightEp.frames.length} 帧 @ ${ep.fps_pose} Hz · ${useRaw ? "裸轨 + AX=XB 旋转对齐" : "归零标准轨"}）`;
    }
    ep.video_file = meta.videoFile ? meta.videoFile.name : ep.video_file || null;
    const totalEntries = this._browserEntries.size;
    if (totalEntries >= 2) {
      let withVid = 0;
      for (const m of this._browserEntries.values()) {
        if (m.videoFile || m.secVideoFile) withVid++;
      }
      ep.expect_video = withVid / totalEntries >= 0.5;
    }
    return { ep, videoUrl: meta.videoUrl, secVideoUrl: meta.secVideoUrl || null };
  }

  async _inspectOneBrowserItem(item) {
    item.status = "RUNNING";
    this._recalcBrowserStatus();
    this.renderProgressAndRow(item);

    try {
      const tStart = performance.now();
      const { ep } = await this._loadBrowserEpisodeObj(item.episode_id);
      const report = analyzeEpisode(ep);
      item.inspect_ms = Math.round((performance.now() - tStart) * 100) / 100;
      const uniqueRules = [];
      for (const ev of report.events) {
        if (!uniqueRules.includes(ev.rule)) uniqueRules.push(ev.rule);
      }
      item.status = "DONE";
      item.verdict = report.verdict;
      item.health_score = report.health_score;
      item.error_count = report.error_count;
      item.warn_count = report.warn_count;
      item.frame_count = report.frame_count;
      item.duration_s = report.duration_s;
      item.top_issues = uniqueRules.slice(0, 5);
      item.error_message = null;
    } catch (err) {
      item.status = "ERROR";
      item.verdict = "FAIL";
      item.health_score = 0;
      item.error_message = err.message;
    }
    this._recalcBrowserStatus();
  }

  async startQueue() {
    if (!this.status || !this.status.items.length) {
      this.onToast("请先扫描一个文件夹或点击「演练 100 条队列」");
      return;
    }
    if (this.mode === "server") {
      try {
        this.status = await this._apiPost("/api/batch/start", {});
        this.render();
        this._startServerPolling();
      } catch (err) {
        this.onToast(`启动失败：${err.message}`);
      }
      return;
    }

    // Browser streaming queue (pauses cleanly between items!)
    if (this._browserRunning) return;
    this._browserRunning = true;
    this._recalcBrowserStatus();
    this.render();

    const tick = async () => {
      if (!this._browserRunning || !this.status) return;
      const next = this.status.items.find((x) => x.status === "PENDING");
      if (!next) {
        this._browserRunning = false;
        this._recalcBrowserStatus();
        this.render();
        this.onToast("批量质检已全部完成！坏片已自动置顶。");
        return;
      }
      await this._inspectOneBrowserItem(next);
      this.render();
      if (this._browserRunning) {
        this._browserTimer = setTimeout(tick, 18);
      }
    };
    this._browserTimer = setTimeout(tick, 10);
  }

  async pauseQueue() {
    if (this.mode === "server") {
      this._stopServerPolling();
      try {
        this.status = await this._apiPost("/api/batch/pause", {});
        this.render();
        this.onToast(`已安全暂停（已检 ${this.status.counts.checked}，未检 ${this.status.counts.pending}，进度已保存）`);
      } catch (err) {
        this.onToast(`暂停失败：${err.message}`);
      }
      return;
    }
    this._stopBrowserQueue();
    this._recalcBrowserStatus();
    this.render();
    if (this.status) {
      this.onToast(`已安全暂停（已检 ${this.status.counts.checked}，未检 ${this.status.counts.pending}）`);
    }
  }

  async resetQueue() {
    if (!this.status) return;
    if (this.mode === "server") {
      this._stopServerPolling();
      this.status = await this._apiPost("/api/batch/reset", { clear_reviews: false });
      this.render();
      this.onToast("已重置全部条目为「未质检」（保留人工复核标签）");
      return;
    }
    this._stopBrowserQueue();
    for (const it of this.status.items) {
      it.status = "PENDING";
      it.verdict = null;
      it.health_score = null;
      it.error_count = 0;
      it.warn_count = 0;
      it.frame_count = 0;
      it.duration_s = 0;
      it.ate_rmse_mm = null;
      it.inspect_ms = null;
      it.top_issues = [];
      it.error_message = null;
    }
    this._recalcBrowserStatus();
    this.render();
    this.onToast("已重置全部条目为「未质检」");
  }

  async openEpisodeFor3D(epId, poseSource = "auto") {
    if (!this.status) return;
    const item = this.status.items.find((x) => x.episode_id === epId);
    if (!item) return;

    try {
      if (this.mode === "server") {
        if (item.status === "PENDING") {
          const resp = await this._apiPost("/api/batch/inspect_one", { episode_id: epId });
          this.status = resp.status;
          this.render();
        }
        const srcQ = poseSource && poseSource !== "auto" ? `&source=${encodeURIComponent(poseSource)}` : "";
        const ep = await this._apiGet(`/api/episode?id=${encodeURIComponent(epId)}${srcQ}`);
        this.onInspectEpisode(
          ep,
          ep.video_url || null,
          ep.secondary_video_url || null,
          this.status.items.find((x) => x.episode_id === epId),
          "server"
        );
      } else {
        if (item.status === "PENDING") {
          await this._inspectOneBrowserItem(item);
          this.render();
        }
        const { ep, videoUrl, secVideoUrl } = await this._loadBrowserEpisodeObj(epId, poseSource);
        this.onInspectEpisode(ep, videoUrl, secVideoUrl, item, "browser");
      }
    } catch (err) {
      this.onToast(`加载 3D 复核失败：${err.message}`, 4000);
    }
  }

  async setReview(epId, reviewStatus) {
    if (!this.status) return null;
    if (this.mode === "server") {
      const resp = await this._apiPost("/api/batch/review", {
        episode_id: epId,
        review_status: reviewStatus,
      });
      this.status = resp.status;
    } else {
      const it = this.status.items.find((x) => x.episode_id === epId);
      if (it) it.review_status = reviewStatus;
      this._recalcBrowserStatus();
    }
    this.render();
    return this.getNextUnreviewedId(epId);
  }

  getNextUnreviewedId(currentId) {
    if (!this.status) return null;
    const sorted = this._getFilteredSortedItems(true);
    const curIdx = sorted.findIndex((x) => x.episode_id === currentId);
    for (let i = curIdx + 1; i < sorted.length; i++) {
      if (sorted[i].review_status === "unreviewed") return sorted[i].episode_id;
    }
    for (let i = 0; i < curIdx; i++) {
      if (sorted[i].review_status === "unreviewed") return sorted[i].episode_id;
    }
    return null;
  }

  async exportManifest() {
    if (!this.status) {
      this.onToast("当前没有可导出的批量质检结果");
      return;
    }
    const payload =
      this.mode === "server"
        ? await this._apiGet("/api/batch/manifest")
        : { ...this.status, exported_at: new Date().toISOString(), tool: "RoboCheck" };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "batch_manifest.json";
    a.click();
    URL.revokeObjectURL(url);
    this.onToast("已导出只读批量验收清单 batch_manifest.json");
  }

  _buildBrowserBenchmark() {
    const items = this.status?.items || [];
    const doneItems = items.filter((x) => x.status === "DONE");
    const errItems = items.filter((x) => x.status === "ERROR");
    const sysItems = items.filter((x) => x.status === "SYSTEM");
    const pendItems = items.filter((x) => x.status === "PENDING");
    const passCnt = doneItems.filter((x) => x.verdict === "PASS").length;
    const warnCnt = doneItems.filter((x) => x.verdict === "WARN").length;
    const failCnt = doneItems.filter((x) => x.verdict === "FAIL").length;
    const totalFrames = doneItems.reduce((s, x) => s + (x.frame_count || 0), 0);
    const totalDur = Math.round(doneItems.reduce((s, x) => s + (x.duration_s || 0), 0) * 100) / 100;
    const lats = doneItems.map((x) => x.inspect_ms).filter((v) => typeof v === "number").sort((a, b) => a - b);
    const pct = (arr, p) => (!arr.length ? null : arr[Math.min(arr.length - 1, Math.floor((p / 100) * (arr.length - 1)))]);
    const avgMs = lats.length ? Math.round((lats.reduce((a, b) => a + b, 0) / lats.length) * 100) / 100 : null;
    const medMs = pct(lats, 50);
    const p95Ms = pct(lats, 95);
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (const x of doneItems) {
      if (!["approved", "needs_repair", "rejected"].includes(x.review_status)) continue;
      const predPos = x.verdict === "FAIL" || x.verdict === "WARN";
      const truePos = x.review_status === "needs_repair" || x.review_status === "rejected";
      if (predPos && truePos) tp++;
      else if (predPos && !truePos) fp++;
      else if (!predPos && truePos) fn++;
      else tn++;
    }
    const reviewed = tp + fp + tn + fn;
    const precision = tp + fp > 0 ? Math.round((tp / (tp + fp)) * 10000) / 100 : null;
    const recall = tp + fn > 0 ? Math.round((tp / (tp + fn)) * 10000) / 100 : null;
    const fpr = fp + tn > 0 ? Math.round((fp / (fp + tn)) * 10000) / 100 : null;
    const agreement = reviewed > 0 ? Math.round(((tp + tn) / reviewed) * 10000) / 100 : null;
    const ruleBreakdown = {};
    for (const x of doneItems) {
      for (const r of x.top_issues || []) ruleBreakdown[r] = (ruleBreakdown[r] || 0) + 1;
    }
    return {
      tool: "RoboCheck",
      version: "1.1.0",
      desensitized: true,
      exported_at: new Date().toISOString(),
      counts: {
        total_in_queue: items.length,
        completed: doneItems.length,
        parse_error: errItems.length,
        system_error: sysItems.length,
        pending: pendItems.length,
        pass: passCnt,
        warn: warnCnt,
        fail: failCnt,
        reviewed_completed: reviewed,
      },
      throughput: {
        total_frames: totalFrames,
        total_duration_s: totalDur,
        measured_items: lats.length,
        avg_inspect_ms: avgMs,
        median_inspect_ms: medMs,
        p95_inspect_ms: p95Ms,
      },
      human_eval: {
        reviewed_done_count: reviewed,
        tp, fp, tn, fn,
        precision_pct: precision,
        recall_pct: recall,
        false_positive_rate_pct: fpr,
        agreement_rate_pct: agreement,
      },
      rule_breakdown: ruleBreakdown,
    };
  }

  async exportBenchmark() {
    if (!this.status) {
      this.onToast("当前没有可汇总的质检队列");
      return;
    }
    const payload =
      this.mode === "server"
        ? await this._apiGet("/api/batch/benchmark")
        : this._buildBrowserBenchmark();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "robocheck_benchmark_desensitized.json";
    a.click();
    URL.revokeObjectURL(url);
    const ev = payload.human_eval || {};
    this.onToast(
      `已导出脱敏评测汇总（完成 ${payload.counts?.completed || 0} 条 · 复核 ${ev.reviewed_done_count || 0} 条 · 精确率 ${ev.precision_pct ?? "N/A"}% · 误报率 ${ev.false_positive_rate_pct ?? "N/A"}%）`,
      5000
    );
  }

  _startServerPolling() {
    this._stopServerPolling();
    this._pollTimer = setInterval(async () => {
      try {
        const st = await this._apiGet("/api/batch/status");
        this.status = st;
        this.render();
        if (!st.running) {
          this._stopServerPolling();
          if (st.counts.pending === 0 && st.counts.total > 0) {
            this.onToast("批量质检已全部完成！坏片已自动置顶。");
          }
        }
      } catch {
        this._stopServerPolling();
      }
    }, 350);
  }

  _stopServerPolling() {
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
      this._pollTimer = null;
    }
  }

  _stopBrowserQueue() {
    this._browserRunning = false;
    if (this._browserTimer) {
      clearTimeout(this._browserTimer);
      this._browserTimer = null;
    }
  }

  _revokeBrowserVideos() {
    for (const meta of this._browserEntries.values()) {
      if (meta.videoUrl) URL.revokeObjectURL(meta.videoUrl);
      if (meta.secVideoUrl) URL.revokeObjectURL(meta.secVideoUrl);
    }
  }

  _getFilteredSortedItems(ignoreFilter = false) {
    if (!this.status) return [];
    let list = this.status.items.slice();
    if (!ignoreFilter) {
      if (this.filterMode === "pending") list = list.filter((x) => x.status === "PENDING");
      else if (this.filterMode === "checked") list = list.filter((x) => x.status === "DONE" || x.status === "ERROR" || x.status === "SYSTEM");
      else if (this.filterMode === "FAIL") list = list.filter((x) => x.verdict === "FAIL");
      else if (this.filterMode === "WARN") list = list.filter((x) => x.verdict === "WARN");
      else if (this.filterMode === "PASS") list = list.filter((x) => x.verdict === "PASS");
      else if (this.filterMode === "video_only") list = list.filter((x) => x.media_type === "video_only" || x.format === "video");
      else if (this.filterMode === "unreviewed") list = list.filter((x) => x.review_status === "unreviewed");
    }

    if (this.sortMode === "severity") {
      const rank = (x) => {
        if (x.status === "RUNNING") return 0;
        if (x.status === "ERROR" || x.verdict === "FAIL") return 1;
        if (x.verdict === "WARN") return 2;
        if (x.status === "PENDING") return 3;
        return 4; // PASS
      };
      list.sort((a, b) => rank(a) - rank(b) || (a.health_score ?? 999) - (b.health_score ?? 999));
    }
    return list;
  }

  renderProgressAndRow() {
    this.render();
  }

  render() {
    if (!this.status) {
      this.els.batchBanner.textContent = "请扫描本地文件夹、选择浏览器文件夹，或点击「演练 100 条队列」开始批量质检（原目录 100% 只读，默认安全上限 100 条）。";
      this.els.batchProgressFill.style.width = "0%";
      this.els.batchProgressText.textContent = "已质检 0 / 0 · 未质检 0";
      this.els.batchKpis.innerHTML = "";
      this.els.batchTableBody.innerHTML = `<tr><td colspan="7" class="empty-cell">尚未加载批量数据队列</td></tr>`;
      this.els.btnBatchPause.disabled = true;
      return;
    }

    const st = this.status;
    const c = st.counts;
    const pct = c.total > 0 ? Math.round((c.checked / c.total) * 100) : 0;

    this.els.batchBanner.innerHTML =
      `目录：<code>${st.root_dir}</code> · 安全上限 <strong>${st.max_episodes}</strong> 条` +
      (st.truncated ? `（共发现 <strong>${st.total_found}</strong> 条，已安全截断保护）` : "") +
      ` · 原数据严格只读`;

    this.els.batchProgressFill.style.transition = pct === 0 ? "none" : "width 0.15s ease";
    this.els.batchProgressFill.style.width = `${pct}%`;
    this.els.batchProgressFill.style.opacity = pct === 0 ? "0" : "1";
    this.els.batchProgressText.textContent =
      `${st.running ? "🔄 质检进行中" : c.pending === 0 && c.total > 0 ? "✅ 全部质检完成" : "⏸ 已就绪/已暂停"} · ` +
      `已质检 ${c.checked} / ${c.total} (${pct}%) · 未质检 ${c.pending}`;

    this.els.btnBatchStart.disabled = st.running || c.pending === 0;
    this.els.btnBatchStart.textContent = c.checked > 0 && c.pending > 0 ? "▶ 继续质检剩余" : "▶ 开始批量质检";
    this.els.btnBatchPause.disabled = !st.running;

    const passStr = st.pass_rate != null ? `${st.pass_rate}%` : "--";
    this.els.batchKpis.innerHTML = `
      <div class="bkpi"><span>本批加载</span><strong>${c.total}</strong></div>
      <div class="bkpi"><span>已质检</span><strong class="c-cyan">${c.checked}</strong></div>
      <div class="bkpi"><span>未质检</span><strong class="c-muted">${c.pending}</strong></div>
      <div class="bkpi"><span>PASS 合格率</span><strong class="c-green">${passStr} (${c.pass})</strong></div>
      <div class="bkpi"><span>WARN 待复核</span><strong class="c-amber">${c.warn}</strong></div>
      <div class="bkpi"><span>FAIL 拦截</span><strong class="c-red">${c.fail + c.parse_error}</strong></div>
      <div class="bkpi"><span>已人工复核</span><strong>${c.reviewed} / ${c.total}</strong></div>
    `;

    this.renderTable();
  }

  renderTable() {
    const rows = this._getFilteredSortedItems();
    if (!rows.length) {
      this.els.batchTableBody.innerHTML = `<tr><td colspan="7" class="empty-cell">当前筛选条件下无匹配条目</td></tr>`;
      return;
    }

    this.els.batchTableBody.innerHTML = rows
      .map((it, idx) => {
        const statusTag =
          it.status === "DONE"
            ? `<span class="st-tag st-done">已质检</span>`
            : it.status === "RUNNING"
              ? `<span class="st-tag st-run">质检中...</span>`
              : it.status === "SYSTEM"
                ? `<span class="st-tag st-err">工具异常</span>`
                : it.status === "ERROR"
                  ? `<span class="st-tag st-err">解析失败</span>`
                  : `<span class="st-tag st-pend">未质检</span>`;

        const verdictTag =
          it.status === "DONE"
            ? `<span class="v-tag v-${it.verdict.toLowerCase()}">${it.verdict} · ${it.health_score}</span>`
            : it.status === "SYSTEM"
              ? `<span class="v-tag v-warn">SYSTEM</span>`
              : it.status === "ERROR"
                ? `<span class="v-tag v-fail">ERROR</span>`
                : `<span class="muted-hint">--</span>`;

        const issueHtml = it.error_message
          ? `<span class="issue-chip err" title="${it.error_message}">${it.error_message.slice(0, 32)}</span>`
          : (it.top_issues || []).length
            ? it.top_issues.map((r) => `<span class="issue-chip">${RULE_LABELS[r] || r}</span>`).join("")
            : it.status === "DONE"
              ? `<span class="c-green" style="font-size:11px">无异常</span>`
              : `<span class="muted-hint">待检测</span>`;

        const revClass = it.review_status || "unreviewed";
        const revTag = `<span class="rev-tag rev-${revClass}">${REVIEW_LABELS[revClass] || revClass}</span>`;
        const isVidOnly = it.media_type === "video_only" || it.format === "video";
        const fmtCell = isVidOnly
          ? `<span class="v-mode-badge">🎬 纯视频${it.is_dual_arm ? " ×2" : ""}</span>`
          : `${(it.format || "").toUpperCase()} ${it.is_dual_arm ? "L+R " : ""}${it.video_count === 2 ? "🎬×2" : it.has_video ? "🎬" : ""}`;
        const openBtnLabel = isVidOnly ? "视频复核" : "3D 复核";

        return `
          <tr class="batch-row ${it.verdict ? "row-" + it.verdict.toLowerCase() : ""}">
            <td class="mono">${idx + 1}</td>
            <td>
              <div class="ep-title" title="${it.title}">${it.title}</div>
              <div class="ep-sub mono" title="${it.rel_path}">${it.rel_path}</div>
            </td>
            <td class="mono">${fmtCell}</td>
            <td>${statusTag}</td>
            <td>${verdictTag}</td>
            <td class="issues-cell">${issueHtml}</td>
            <td>
              <div class="row-actions">
                ${revTag}
                <button class="btn-mini" data-open-id="${it.episode_id}" type="button">${openBtnLabel}</button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    this.els.batchTableBody.querySelectorAll("[data-open-id]").forEach((btn) => {
      btn.addEventListener("click", () => this.openEpisodeFor3D(btn.dataset.openId));
    });
  }
}
