/**
 * Three.js 3D Trajectory Sandbox for RoboCheck (Single-Arm & Dual-Arm L+R).
 *
 * Coordinate & Device Rig Architecture:
 *   - Supports switchable World Up-Axis: `z_up` (UMI/ROS) or `y_up` (SteamVR raw)
 *   - Built-in realistic handheld UMI rig matching real hardware geometry:
 *       +X forward (parallel dynamic gripper jaws & fisheye lens)
 *       +Y left    (jaw opening axis)
 *       +Z up      (compute/screen housing & mocap markers)
 *       -Z down    (ergonomic pistol grip & trigger)
 *       -X back    (rear-mounted VIVE Tracker 3.0 delta body)
 *   - Supports persistent custom external 3D models (.glb / .gltf / .stl / .obj)
 *     with live mounting rotation (Roll/Pitch/Yaw), VIVE offset, and scale
 *   - High-contrast walked progress trail (magenta/gold) over translucent guide
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { RobotArmVisualizer } from "./robot_arm_3d.js";

const COLOR_GUIDE_LEFT = new THREE.Color(0x38bdf8);
const COLOR_GUIDE_RIGHT = new THREE.Color(0xfb923c);
const COLOR_WALKED_LEFT = new THREE.Color(0xe879f9);   // vivid magenta walked path (left/main)
const COLOR_WALKED_RIGHT = new THREE.Color(0xfacc15);  // vivid gold walked path (right)
const COLOR_WARN = new THREE.Color(0xf59e0b);
const COLOR_ERR = new THREE.Color(0xef4444);
const COLOR_REF = new THREE.Color(0x22c55e);

function errorToHeatmapColor(errMm, thresholdMm) {
  const c = new THREE.Color();
  const ratio = Math.max(0, Math.min(1.6, errMm / Math.max(1, thresholdMm)));
  if (ratio <= 0.5) {
    c.lerpColors(new THREE.Color(0x22c55e), new THREE.Color(0x38bdf8), ratio / 0.5);
  } else if (ratio <= 1.0) {
    c.lerpColors(new THREE.Color(0x38bdf8), new THREE.Color(0xf59e0b), (ratio - 0.5) / 0.5);
  } else {
    c.lerpColors(new THREE.Color(0xf59e0b), new THREE.Color(0xef4444), Math.min(1, (ratio - 1.0) / 0.6));
  }
  return c;
}

function makeBadgeSprite(label, bgHex) {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = bgHex;
  ctx.beginPath();
  ctx.arc(32, 32, 26, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.fillStyle = "#0b111b";
  ctx.font = "bold 30px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, 32, 34);
  const tex = new THREE.CanvasTexture(canvas);
  const mat = new THREE.SpriteMaterial({ map: tex, depthTest: false });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(0.055, 0.055, 1);
  return sp;
}

/** Build realistic handheld UMI rig oriented with +X forward, +Y left, +Z up, -X rear VIVE. */
function buildBuiltinUmiMesh(accentHex) {
  const root = new THREE.Group();

  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x2a3444, metalness: 0.35, roughness: 0.55 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x181f2b, metalness: 0.4, roughness: 0.6 });
  const screenMat = new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.5, roughness: 0.25 });
  const accentMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    emissive: accentHex,
    emissiveIntensity: 0.32,
    metalness: 0.25,
    roughness: 0.38,
  });
  const pearlMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.3, metalness: 0.1 });

  // 1. Central chassis hub
  const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.062, 0.044, 0.042), bodyMat);
  chassis.position.set(0.01, 0, 0);
  root.add(chassis);

  // 2. Ergonomic pistol grip handle pointing DOWN (-Z), angled slightly backward
  const grip = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.018, 0.105, 16), darkMat);
  grip.rotation.x = Math.PI / 2;
  grip.rotation.y = 0.18;
  grip.position.set(-0.008, 0, -0.068);
  root.add(grip);

  const gripBand = new THREE.Mesh(new THREE.CylinderGeometry(0.0185, 0.0185, 0.009, 16), accentMat);
  gripBand.rotation.x = Math.PI / 2;
  gripBand.rotation.y = 0.18;
  gripBand.position.set(-0.015, 0, -0.108);
  root.add(gripBand);

  // Front trigger below chassis (+X, -Z)
  const trigger = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.012, 0.036), darkMat);
  trigger.rotation.y = -0.35;
  trigger.position.set(0.03, 0, -0.034);
  root.add(trigger);

  // 3. Top vertical compute/screen box (+Z) + front-facing fisheye camera (+X)
  const topBox = new THREE.Mesh(new THREE.BoxGeometry(0.038, 0.068, 0.078), bodyMat);
  topBox.position.set(0.012, 0, 0.058);
  root.add(topBox);

  const rearScreen = new THREE.Mesh(new THREE.BoxGeometry(0.004, 0.056, 0.046), screenMat);
  rearScreen.position.set(-0.008, 0, 0.062);
  root.add(rearScreen);

  const lensBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.013, 0.015, 0.016, 18), darkMat);
  lensBarrel.rotation.z = Math.PI / 2;
  lensBarrel.position.set(0.036, 0, 0.055);
  root.add(lensBarrel);

  // Mocap reflective pearls on top of compute housing
  for (const sy of [-0.022, 0.022]) {
    const pearl = new THREE.Mesh(new THREE.SphereGeometry(0.007, 10, 10), pearlMat);
    pearl.position.set(0.012, sy, 0.104);
    root.add(pearl);
  }

  // 4. Rear-mounted VIVE Tracker 3.0 delta body (-X)
  const viveMount = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.016, 0.024, 14), darkMat);
  viveMount.rotation.z = Math.PI / 2;
  viveMount.position.set(-0.032, 0, 0.002);
  root.add(viveMount);

  const viveCore = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.018, 16), darkMat);
  viveCore.rotation.z = Math.PI / 2;
  viveCore.position.set(-0.052, 0, 0.004);
  root.add(viveCore);

  // 3 iconic VIVE Tracker prongs (top, lower-left, lower-right)
  const prongGeo = new THREE.CylinderGeometry(0.011, 0.013, 0.026, 12);
  const pTop = new THREE.Mesh(prongGeo, darkMat);
  pTop.position.set(-0.054, 0, 0.032);
  const pLeft = new THREE.Mesh(prongGeo, darkMat);
  pLeft.rotation.x = 2.09;
  pLeft.position.set(-0.054, 0.024, -0.014);
  const pRight = new THREE.Mesh(prongGeo, darkMat);
  pRight.rotation.x = -2.09;
  pRight.position.set(-0.054, -0.024, -0.014);
  root.add(pTop, pLeft, pRight);

  // 5. Forward parallel gripper assembly (+X forward, jaws open along +-Y)
  const rail = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.095, 0.018), bodyMat);
  rail.position.set(0.048, 0, 0.0);
  root.add(rail);

  const fingerGeo = new THREE.BoxGeometry(0.088, 0.011, 0.026);
  const leftFinger = new THREE.Mesh(fingerGeo, accentMat);
  const rightFinger = new THREE.Mesh(fingerGeo, accentMat);
  leftFinger.position.set(0.096, 0.028, 0.0);
  rightFinger.position.set(0.096, -0.028, 0.0);
  root.add(leftFinger, rightFinger);

  // TCP yellow indicator bead between fingertips (+X)
  const tcp = new THREE.Mesh(
    new THREE.SphereGeometry(0.008, 12, 12),
    new THREE.MeshBasicMaterial({ color: 0xfacc15 })
  );
  tcp.position.set(0.132, 0, 0);
  root.add(tcp);

  return { root, leftFinger, rightFinger, jawMat: accentMat };
}

/** Build gripperless dual-sided fisheye camera + top VIVE Tracker 3.0 rig (+X forward, +Z up). */
function buildBuiltinEgoCameraMesh(accentHex) {
  const root = new THREE.Group();

  const bodyMat = new THREE.MeshStandardMaterial({ color: 0x243042, metalness: 0.4, roughness: 0.48 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x151c27, metalness: 0.45, roughness: 0.55 });
  const glassMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.85, roughness: 0.12 });
  const statusMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    emissive: accentHex,
    emissiveIntensity: 0.42,
    metalness: 0.25,
    roughness: 0.32,
  });

  // 1. Compact dual-sided camera housing
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.064, 0.068), bodyMat);
  root.add(body);

  // 2. Front (+X) & Rear (-X) protruding fisheye lens domes + glowing accent rings
  const barrelGeo = new THREE.CylinderGeometry(0.017, 0.019, 0.014, 22);
  barrelGeo.rotateZ(Math.PI / 2);
  const domeGeo = new THREE.SphereGeometry(0.015, 18, 12);
  const ringGeo = new THREE.TorusGeometry(0.0185, 0.0025, 10, 24);
  ringGeo.rotateY(Math.PI / 2);

  for (const sx of [1, -1]) {
    const barrel = new THREE.Mesh(barrelGeo, darkMat);
    barrel.position.set(sx * 0.026, 0, 0.004);
    root.add(barrel);

    const dome = new THREE.Mesh(domeGeo, glassMat);
    dome.scale.set(0.55, 1, 1);
    dome.position.set(sx * 0.034, 0, 0.004);
    root.add(dome);

    const ring = new THREE.Mesh(ringGeo, statusMat);
    ring.position.set(sx * 0.032, 0, 0.004);
    root.add(ring);
  }

  // 3. Forward (+X) subtle viewing frustum wireframe so camera heading is unmistakable
  const fz = 0.095;
  const fw = 0.055;
  const fh = 0.038;
  const fPts = [
    new THREE.Vector3(0.035, 0, 0.004), new THREE.Vector3(fz, fw, fh),
    new THREE.Vector3(0.035, 0, 0.004), new THREE.Vector3(fz, -fw, fh),
    new THREE.Vector3(0.035, 0, 0.004), new THREE.Vector3(fz, fw, -fh),
    new THREE.Vector3(0.035, 0, 0.004), new THREE.Vector3(fz, -fw, -fh),
    new THREE.Vector3(fz, fw, fh), new THREE.Vector3(fz, -fw, fh),
    new THREE.Vector3(fz, -fw, fh), new THREE.Vector3(fz, -fw, -fh),
    new THREE.Vector3(fz, -fw, -fh), new THREE.Vector3(fz, fw, -fh),
    new THREE.Vector3(fz, fw, -fh), new THREE.Vector3(fz, fw, fh),
  ];
  const frustum = new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(fPts),
    new THREE.LineBasicMaterial({ color: accentHex, transparent: true, opacity: 0.65 })
  );
  root.add(frustum);

  // 4. Top-mounted VIVE Tracker 3.0 pod (+Z)
  const post = new THREE.Mesh(new THREE.CylinderGeometry(0.01, 0.012, 0.02, 14), darkMat);
  post.rotation.x = Math.PI / 2;
  post.position.set(0, 0, 0.044);
  root.add(post);

  const podCore = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.015, 16), darkMat);
  podCore.rotation.x = Math.PI / 2;
  podCore.position.set(0, 0, 0.058);
  root.add(podCore);

  const prongGeo = new THREE.CylinderGeometry(0.009, 0.011, 0.022, 12);
  for (const ang of [0, 2.094, -2.094]) {
    const p = new THREE.Mesh(prongGeo, darkMat);
    p.position.set(Math.cos(ang) * 0.024, Math.sin(ang) * 0.024, 0.06);
    p.rotation.z = ang - Math.PI / 2;
    root.add(p);
  }

  return { root, statusMat };
}

async function loadExternalMesh(url, filename) {
  const low = (filename || url).toLowerCase();
  let obj = null;

  if (low.endsWith(".glb") || low.endsWith(".gltf")) {
    const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(url);
    obj = gltf.scene;
  } else if (low.endsWith(".stl")) {
    const { STLLoader } = await import("three/addons/loaders/STLLoader.js");
    const loader = new STLLoader();
    const geom = await loader.loadAsync(url);
    geom.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      color: 0xdbeafe,
      metalness: 0.2,
      roughness: 0.45,
    });
    obj = new THREE.Mesh(geom, mat);
  } else if (low.endsWith(".obj")) {
    const { OBJLoader } = await import("three/addons/loaders/OBJLoader.js");
    const loader = new OBJLoader();
    obj = await loader.loadAsync(url);
    obj.traverse((child) => {
      if (child.isMesh && !child.material) {
        child.material = new THREE.MeshStandardMaterial({ color: 0xdbeafe, roughness: 0.45 });
      }
    });
  } else {
    throw new Error(`不支持的 3D 模型格式: ${filename}`);
  }

  // Auto-normalize huge CAD millimeter meshes into realistic ~0.22m handheld scale
  const box = new THREE.Box3().setFromObject(obj);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  const maxDim = Math.max(size.x, size.y, size.z, 1e-4);
  const normScale = maxDim > 2.0 ? 0.22 / maxDim : 1.0;

  const wrapper = new THREE.Group();
  obj.position.sub(center);
  obj.scale.multiplyScalar(normScale);
  wrapper.add(obj);
  return wrapper;
}

export class TrajectoryViewer3D {
  constructor(container, { onSelectEvent } = {}) {
    this.container = container;
    this.onSelectEvent = onSelectEvent || null;
    this.episode = null;
    this.report = null;

    this.options = {
      showFence: true,
      showReference: true,
      useAligned: true,
      useHeatmap: true,
      armFilter: "both",
      separateDualOrigin: true,
      compactTrajectory: false,
    };

    // Persistent device rig config (synced with backend `/api/device_rig`)
    this.rigConfig = {
      model_type: "builtin_umi",
      custom_model_url: null,
      custom_model_name: null,
      world_up: "z_up",
      pose_source: "raw",
      rot_deg: [0, 0, 0],
      offset_m: [0, 0, 0],
      scale: 1.0,
    };
    this._loadedCustomUrl = null;
    this._customTemplate = null;
    this._episodeDeviceMode = "robot_arm";

    this.walkedLeftLine = null;
    this.walkedRightLine = null;
    this.thickLineMaterials = [];
    this.dualVisualOffsetY = 0.0;
    this.rigScale = 1.0;

    // Scene & renderer
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b111b);

    const w = Math.max(100, container.clientWidth);
    const h = Math.max(100, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.005, 40);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    // Fixed crisp pixel ratio capped at 1.5x -> avoids expensive WebGL framebuffer reallocations
    // during pointer start/end that cause intermittent drag stalls on Windows ANGLE/D3D11.
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.setSize(w, h);
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.22;
    this.controls.rotateSpeed = 1.15;
    this.controls.zoomSpeed = 1.15;
    this.controls.zoomToCursor = true;
    this.controls.screenSpacePanning = true;
    this.controls.maxDistance = 8.0;
    this.controls.minDistance = 0.1;

    // On-demand rendering state (0% GPU/CPU while idle or on Batch Queue view)
    this._rafId = null;
    this._paused = false;
    this._isInteracting = false;
    this._dampingTicks = 0;
    this._prevCamPos = new THREE.Vector3();
    this._prevCamTgt = new THREE.Vector3();
    this._renderFrame = this._renderFrame.bind(this);
    this._onVisibilityChange = () => {
      if (document.hidden) {
        if (this._rafId !== null) {
          cancelAnimationFrame(this._rafId);
          this._rafId = null;
        }
      } else if (!this._paused) {
        this.requestRender(2);
      }
    };
    document.addEventListener("visibilitychange", this._onVisibilityChange);

    this.controls.addEventListener("change", () => this.requestRender());
    this.controls.addEventListener("start", () => {
      this._isInteracting = true;
      this.requestRender(4);
    });
    this.controls.addEventListener("end", () => {
      this._isInteracting = false;
      this.requestRender(14);
    });
    this.renderer.domElement.addEventListener("wheel", () => this.requestRender(14), { passive: true });
    this.renderer.domElement.addEventListener(
      "pointermove",
      () => {
        if (this._isInteracting) this.requestRender(2);
      },
      { passive: true }
    );

    // Lighting
    this.scene.add(new THREE.AmbientLight(0xe2e8f0, 1.0));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.2);
    dirLight.position.set(1.8, 3.0, 2.0);
    this.scene.add(dirLight);
    const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
    fillLight.position.set(-1.6, 1.0, -1.4);
    this.scene.add(fillLight);

    this.grid = new THREE.GridHelper(2.8, 28, 0x26354d, 0x151f31);
    this.grid.position.y = -0.002;
    this.scene.add(this.grid);

    // Robotics coordinate root (rotated by world_up: z_up => -90deg X, y_up => 0)
    this.robotRoot = new THREE.Group();
    this.robotRoot.rotation.x = -Math.PI / 2;
    this.scene.add(this.robotRoot);

    this.baseGroup = this._buildRobotBase();
    this.robotRoot.add(this.baseGroup);

    this.originAxes = new THREE.AxesHelper(0.14);
    this.robotRoot.add(this.originAxes);

    this.fenceGroup = new THREE.Group();
    this.robotRoot.add(this.fenceGroup);

    this.trajGroup = new THREE.Group();
    this.robotRoot.add(this.trajGroup);

    this.markerMeshes = [];
    this.markersGroup = new THREE.Group();
    this.robotRoot.add(this.markersGroup);

    this.eeLeft = this._createArmRig(0x38bdf8, "L", "#38bdf8");
    this.eeRight = this._createArmRig(0xfb923c, "R", "#fb923c");
    this.eeRight.group.visible = false;
    this.robotRoot.add(this.eeLeft.group, this.eeRight.group);

    this.refCursor = this._buildRefCursor();
    this.robotRoot.add(this.refCursor);

    // Z-up simulation root for official STL robot arms (always upright in both z_up & y_up modes!)
    this.simRoot = new THREE.Group();
    this.simRoot.rotation.x = -Math.PI / 2;
    this.scene.add(this.simRoot);
    this.robotSimViz = new RobotArmVisualizer(this.simRoot);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this._bindInteractions();

    this.setCameraPreset("iso");

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(container);

    this.requestRender(2);
  }

  _buildRobotBase() {
    const g = new THREE.Group();
    const cylGeo = new THREE.CylinderGeometry(0.065, 0.08, 0.055, 28);
    cylGeo.rotateX(Math.PI / 2);
    const cyl = new THREE.Mesh(
      cylGeo,
      new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.55, roughness: 0.4 })
    );
    cyl.position.z = 0.0275;
    g.add(cyl);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.068, 0.082, 32),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.7 })
    );
    ring.position.z = 0.002;
    g.add(ring);
    return g;
  }

  _createArmRig(accentHex, labelText, badgeHex) {
    const group = new THREE.Group();
    const axes = new THREE.AxesHelper(0.11);
    group.add(axes);

    // Adjustable hardware mounting pivot (holds either built-in UMI or uploaded custom mesh)
    const modelPivot = new THREE.Group();
    group.add(modelPivot);

    const builtin = buildBuiltinUmiMesh(accentHex);
    modelPivot.add(builtin.root);

    const egoCam = buildBuiltinEgoCameraMesh(accentHex);
    egoCam.root.visible = false;
    modelPivot.add(egoCam.root);

    const customHolder = new THREE.Group();
    customHolder.visible = false;
    modelPivot.add(customHolder);

    const badge = makeBadgeSprite(labelText, badgeHex);
    badge.position.set(0, 0, 0.14);
    badge.visible = false;
    group.add(badge);

    return {
      group,
      modelPivot,
      builtin,
      egoCam,
      customHolder,
      badge,
      baseHex: accentHex,
    };
  }

  /**
   * Compute orthonormal operator viewing basis { fwd, left, up } in Three.js world space
   * so Rear view stands strictly behind the operator looking forward along device heading.
   */
  _getOperatorBasisWorld() {
    this.robotRoot.updateMatrixWorld(true);
    const up = new THREE.Vector3(0, 1, 0);
    const isYUp = this.rigConfig.world_up === "y_up";

    // Helper: estimate average horizontal forward (+X of device rig) in Three.js world space
    const estimateDeviceFwd = () => {
      if (!this.episode || !this.episode.frames?.length) return null;
      const rootQuat = new THREE.Quaternion();
      this.robotRoot.getWorldQuaternion(rootQuat);
      const accum = new THREE.Vector3();
      let count = 0;

      const sampleArm = (frames, pivotQuat) => {
        if (!frames || !frames.length) return;
        const n = Math.min(frames.length, 12);
        const step = Math.max(1, Math.floor(n / 6));
        const qFrame = new THREE.Quaternion();
        const qTotal = new THREE.Quaternion();
        const vFwd = new THREE.Vector3();
        for (let i = 0; i < n; i += step) {
          const q = frames[i]?.quat;
          if (!q || q.length !== 4 || !q.every(Number.isFinite)) continue;
          qFrame.set(q[0], q[1], q[2], q[3]).normalize();
          qTotal.copy(rootQuat).multiply(qFrame).multiply(pivotQuat);
          vFwd.set(1, 0, 0).applyQuaternion(qTotal);
          vFwd.y = 0;
          if (vFwd.lengthSq() >= 0.02) {
            accum.add(vFwd.normalize());
            count++;
          }
        }
      };

      sampleArm(this.episode.frames, this.eeLeft.modelPivot.quaternion);
      if (this.episode.is_dual_arm && this.episode.secondary_frames?.length) {
        sampleArm(this.episode.secondary_frames, this.eeRight.modelPivot.quaternion);
      }
      if (count > 0 && accum.length() >= 0.15) {
        return accum.normalize();
      }
      return null;
    };

    // Pre-compute horizontal Left->Right line for dual-arm sessions
    let dualHoriz = null;
    if (
      this.episode &&
      this.episode.is_dual_arm &&
      this.episode.frames?.length &&
      this.episode.secondary_frames?.length
    ) {
      const pL = this._getDisplayPos(0, "left");
      const pR = this._getDisplayPos(0, "right");
      if (pL.every(Number.isFinite) && pR.every(Number.isFinite)) {
        const wL = new THREE.Vector3(pL[0], pL[1], pL[2]).applyMatrix4(this.robotRoot.matrixWorld);
        const wR = new THREE.Vector3(pR[0], pR[1], pR[2]).applyMatrix4(this.robotRoot.matrixWorld);
        const horiz = new THREE.Vector3(wL.x - wR.x, 0, wL.z - wR.z);
        if (horiz.length() >= 0.08) {
          dualHoriz = horiz.normalize();
        }
      }
    }

    // In Y-up (SteamVR raw world coordinates), the operator may face any room yaw:
    // prioritize actual device forward (+X) so Rear view stands behind the hands/camera,
    // UNLESS an uncalibrated dual-arm raw track points +X sideways along L-R.
    if (isYUp) {
      const devFwd = estimateDeviceFwd();
      if (devFwd && (!dualHoriz || Math.abs(devFwd.dot(dualHoriz)) < 0.7)) {
        const left = new THREE.Vector3().crossVectors(up, devFwd).normalize();
        return { fwd: devFwd, left, up };
      }
    }

    if (dualHoriz) {
      const left = dualHoriz.clone();
      const fwd = new THREE.Vector3().crossVectors(left, up).normalize();
      // Guard against swapped hand order / inverted yaw: align with actual gripper heading if not sideways
      const devFwd = estimateDeviceFwd();
      if (devFwd && Math.abs(devFwd.dot(dualHoriz)) < 0.7 && fwd.dot(devFwd) < -0.25) {
        fwd.negate();
        left.negate();
      }
      return { fwd, left, up };
    }

    if (isYUp) {
      return {
        fwd: new THREE.Vector3(0, 0, -1),
        left: new THREE.Vector3(-1, 0, 0),
        up,
      };
    }
    return {
      fwd: new THREE.Vector3(1, 0, 0),
      left: new THREE.Vector3(0, 0, -1),
      up,
    };
  }

  _buildRefCursor() {
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.012, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.92 })
    );
    mesh.visible = false;
    return mesh;
  }

  /** Apply persisted device rig config (world_up, rotation, offset, scale, custom mesh). */
  async applyRigConfig(cfg) {
    if (!cfg) return;
    Object.assign(this.rigConfig, cfg);

    // 1. World up-axis (keep fixed tabletop fence & base level on floor in both Z-up and Y-up)
    const isYUp = this.rigConfig.world_up === "y_up";
    this.robotRoot.rotation.x = isYUp ? 0 : -Math.PI / 2;
    this.fenceGroup.rotation.x = isYUp ? -Math.PI / 2 : 0;
    this.baseGroup.rotation.x = isYUp ? -Math.PI / 2 : 0;
    this.robotRoot.updateMatrixWorld(true);

    // 2. Apply fixed hardware mounting rotation / offset / scale to both left & right pivots
    const [rx, ry, rz] = this.rigConfig.rot_deg || [0, 0, 0];
    const [ox, oy, oz] = this.rigConfig.offset_m || [0, 0, 0];
    const sc = Number(this.rigConfig.scale) || 1.0;

    for (const rig of [this.eeLeft, this.eeRight]) {
      rig.modelPivot.rotation.set(
        THREE.MathUtils.degToRad(rx),
        THREE.MathUtils.degToRad(ry),
        THREE.MathUtils.degToRad(rz)
      );
      rig.modelPivot.position.set(ox, oy, oz);
      rig.modelPivot.scale.setScalar(sc);
    }

    // 3. Built-in UMI vs Built-in Ego Dual-Camera vs Uploaded Custom Mesh (.glb / .stl / .obj)
    const wantCustom = this.rigConfig.model_type === "custom_mesh" && Boolean(this.rigConfig.custom_model_url);
    if (wantCustom) {
      if (this._loadedCustomUrl !== this.rigConfig.custom_model_url || !this._customTemplate) {
        const cacheBustUrl = `${this.rigConfig.custom_model_url}&_t=${Date.now()}`;
        this._customTemplate = await loadExternalMesh(cacheBustUrl, this.rigConfig.custom_model_name || "");
        this._loadedCustomUrl = this.rigConfig.custom_model_url;
        for (const rig of [this.eeLeft, this.eeRight]) {
          this._clearGroup(rig.customHolder);
          rig.customHolder.add(this._customTemplate.clone(true));
        }
      }
    }
    this._syncVisibleRigMesh();
    this.requestRender(2);
  }

  _syncVisibleRigMesh() {
    const wantCustom = this.rigConfig.model_type === "custom_mesh" && Boolean(this.rigConfig.custom_model_url);
    const wantEgo =
      !wantCustom &&
      (this.rigConfig.model_type === "builtin_ego_camera" ||
        (this.rigConfig.model_type === "builtin_umi" && this._episodeDeviceMode === "ego_camera"));
    for (const rig of [this.eeLeft, this.eeRight]) {
      rig.customHolder.visible = wantCustom;
      rig.egoCam.root.visible = wantEgo;
      rig.builtin.root.visible = !wantCustom && !wantEgo;
    }
  }

  _bindInteractions() {
    let downX = 0;
    let downY = 0;
    const dom = this.renderer.domElement;
    dom.addEventListener("pointerdown", (e) => {
      downX = e.clientX;
      downY = e.clientY;
    });
    dom.addEventListener("pointerup", (e) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      if (!this.markerMeshes.length || !this.onSelectEvent) return;
      const rect = dom.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.markerMeshes, false);
      if (hits.length > 0 && hits[0].object.userData.event) {
        this.onSelectEvent(hits[0].object.userData.event);
      }
    });
  }

  _clearGroup(group) {
    while (group.children.length > 0) {
      const child = group.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
      }
    }
  }

  setOptions(partial, redraw = true) {
    Object.assign(this.options, partial);
    if (redraw && this.episode && this.report) {
      this.updateData(this.episode, this.report);
    }
  }

  _applyTrajectoryCompactStyle(compact) {
    this.options.compactTrajectory = Boolean(compact);
    for (const mat of this.thickLineMaterials) {
      if (mat.userData?.isWalked) {
        mat.linewidth = compact ? 2.8 : 3.6;
      } else {
        mat.linewidth = compact ? 1.6 : 2.2;
        mat.opacity = compact ? 0.36 : 0.46;
      }
    }
  }

  async enableRobotSimulation(model, simResult, focusCamera = true) {
    if (!model || !simResult) return;
    await this.robotSimViz.loadModel(model, Boolean(simResult.is_dual_arm));
    this.robotSimViz.setBasePoses(
      simResult.left?.base_pos,
      simResult.left?.base_yaw_deg,
      simResult.right?.base_pos,
      simResult.right?.base_yaw_deg
    );
    // Keep built-in UMI rig at true 1:1 physical scale so Piper/RM65 STL matches real dimensions
    this.eeLeft.group.scale.setScalar(1.0);
    this.eeRight.group.scale.setScalar(1.0);
    this._applyTrajectoryCompactStyle(true);
    if (focusCamera) {
      this.focusIncludingRobotSim();
    }
    this.requestRender(4);
  }

  disableRobotSimulation() {
    const wasEnabled = this.robotSimViz.enabled;
    this.robotSimViz.clear();
    this.eeLeft.group.scale.setScalar(this.rigScale);
    this.eeRight.group.scale.setScalar(this.rigScale);
    this._applyTrajectoryCompactStyle(false);
    if (wasEnabled) this.requestRender(2);
  }

  updateRobotSimFrame(leftKf, rightKf = null) {
    if (!this.robotSimViz.enabled) return;
    this.robotSimViz.applyFrames(leftKf, rightKf);
    this.requestRender();
  }

  focusIncludingRobotSim() {
    this.robotRoot.updateMatrixWorld(true);
    const box = this.robotSimViz.getWorldBox();
    const tmp = new THREE.Vector3();
    if (this.episode?.frames?.length) {
      const step = Math.max(1, Math.floor(this.episode.frames.length / 80));
      for (let i = 0; i < this.episode.frames.length; i += step) {
        const p = this._getDisplayPos(i, "left");
        if (p.every(Number.isFinite)) {
          tmp.set(p[0], p[1], p[2]).applyMatrix4(this.robotRoot.matrixWorld);
          box.expandByPoint(tmp);
        }
      }
      if (this.episode.is_dual_arm && this.episode.secondary_frames?.length) {
        const stepR = Math.max(1, Math.floor(this.episode.secondary_frames.length / 80));
        for (let i = 0; i < this.episode.secondary_frames.length; i += stepR) {
          const p = this._getDisplayPos(i, "right");
          if (p.every(Number.isFinite)) {
            tmp.set(p[0], p[1], p[2]).applyMatrix4(this.robotRoot.matrixWorld);
            box.expandByPoint(tmp);
          }
        }
      }
    }
    if (box.isEmpty()) return;
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const span = Math.max(0.75, size.length());
    this.grid.position.set(center.x, box.min.y - 0.01, center.z);
    this.controls.target.copy(center);
    const { fwd, left, up } = this._getOperatorBasisWorld();
    const dist = Math.max(1.05, span * 1.32);
    this.camera.position
      .copy(center)
      .addScaledVector(fwd, -dist * 0.85)
      .addScaledVector(left, -dist * 0.55)
      .addScaledVector(up, dist * 0.55);
    this.controls.update();
    this.requestRender(4);
  }

  setCameraPreset(preset) {
    const target = this.controls.target.clone();
    const dist = Math.max(0.55, this.camera.position.distanceTo(target) || 1.2);
    const { fwd, left, up } = this._getOperatorBasisWorld();

    if (preset === "rear") {
      // Stand strictly behind hands looking along operator Forward -> L on left, R on right
      this.camera.position
        .copy(target)
        .addScaledVector(fwd, -dist * 1.05)
        .addScaledVector(up, dist * 0.52);
    } else if (preset === "top") {
      this.camera.position
        .copy(target)
        .addScaledVector(up, dist * 1.18)
        .addScaledVector(fwd, -0.02);
    } else if (preset === "side") {
      this.camera.position
        .copy(target)
        .addScaledVector(left, -dist * 1.12)
        .addScaledVector(up, dist * 0.16);
    } else {
      // Rear-right 3/4 isometric view (still keeps L on left, R on right!)
      this.camera.position
        .copy(target)
        .addScaledVector(fwd, -dist * 0.78)
        .addScaledVector(left, -dist * 0.62)
        .addScaledVector(up, dist * 0.58);
    }
    this.controls.update();
    this.requestRender(4);
  }

  _computeDualSeparation() {
    if (!this.episode || !this.episode.is_dual_arm || !this.episode.secondary_frames?.length) {
      return 0;
    }
    if (!this.options.separateDualOrigin) return 0;
    const pl = this.episode.frames[0]?.pos;
    const pr = this.episode.secondary_frames[0]?.pos;
    if (!pl || !pr) return 0;
    const d0 = Math.hypot(pl[0] - pr[0], pl[1] - pr[1], pl[2] - pr[2]);
    // Only artificially separate if both arms were zeroed on top of the exact same origin (<8cm apart).
    // Real absolute `raw_vive_pose` naturally has real hand spacing (>= 0.15m) -> zero fake shift!
    return d0 < 0.08 ? 0.18 : 0.0;
  }

  _getDisplayPos(idx, arm = "left") {
    if (arm === "right") {
      const f = this.episode.secondary_frames[idx];
      return [f.pos[0], f.pos[1] - this.dualVisualOffsetY, f.pos[2]];
    }
    const f = this.episode.frames[idx];
    let p = f.pos;
    if (
      this.report &&
      this.report.alignment &&
      this.options.useAligned &&
      idx < this.report.alignment.aligned_positions.length &&
      this.report.alignment.aligned_positions[idx]
    ) {
      p = this.report.alignment.aligned_positions[idx];
    }
    return [p[0], p[1] + this.dualVisualOffsetY, p[2]];
  }

  focusOnTrajectory() {
    if (!this.episode || !this.episode.frames || !this.episode.frames.length) return;
    this.robotRoot.updateMatrixWorld(true);

    const box = new THREE.Box3();
    const tmp = new THREE.Vector3();
    const accum = (p) => {
      if (!p || !p.every(Number.isFinite)) return;
      tmp.set(p[0], p[1], p[2]).applyMatrix4(this.robotRoot.matrixWorld);
      box.expandByPoint(tmp);
    };

    const showL = this.options.armFilter !== "right";
    const showR = this.episode.is_dual_arm && this.options.armFilter !== "left" && this.episode.secondary_frames?.length;
    if (showL) {
      for (let i = 0; i < this.episode.frames.length; i++) accum(this._getDisplayPos(i, "left"));
    }
    if (showR) {
      for (let i = 0; i < this.episode.secondary_frames.length; i++) accum(this._getDisplayPos(i, "right"));
    }
    if (box.isEmpty()) return;

    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const span = Math.max(0.4, size.length());

    this.rigScale = Math.max(0.38, Math.min(1.05, span / 1.28));
    const activeScale = this.robotSimViz.enabled ? 1.0 : this.rigScale;
    this.eeLeft.group.scale.setScalar(activeScale);
    this.eeRight.group.scale.setScalar(activeScale);

    // Place floor grid cleanly under the trajectory bounding box
    this.grid.position.set(center.x, box.min.y - 0.06, center.z);

    this.controls.target.copy(center);
    const { fwd, up } = this._getOperatorBasisWorld();
    const dist = Math.max(0.65, span * 1.35);
    this.camera.position
      .copy(center)
      .addScaledVector(fwd, -dist)
      .addScaledVector(up, dist * 0.52);
    this.controls.update();
    this.requestRender(4);
  }

  updateWorkspaceFence(ws) {
    this._clearGroup(this.fenceGroup);
    const active = Boolean(ws && ws.workspace_check_enabled !== false);
    this.baseGroup.visible = active;
    this.fenceGroup.visible = this.options.showFence && active;
    if (!active) return;

    const [bx, by, bz] = ws.base_pos || [0, 0, 0];
    const domeGeo = new THREE.SphereGeometry(ws.max_reach_m, 36, 20, 0, Math.PI * 2, 0, Math.PI * 0.52);
    domeGeo.rotateX(Math.PI / 2);
    const domeFill = new THREE.Mesh(
      domeGeo,
      new THREE.MeshBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.045, side: THREE.DoubleSide, depthWrite: false })
    );
    domeFill.position.set(bx, by, bz);
    this.fenceGroup.add(domeFill);

    const domeWire = new THREE.LineSegments(
      new THREE.WireframeGeometry(domeGeo),
      new THREE.LineBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.16 })
    );
    domeWire.position.set(bx, by, bz);
    this.fenceGroup.add(domeWire);

    const outerRing = new THREE.Mesh(
      new THREE.RingGeometry(Math.max(0.01, ws.max_reach_m - 0.004), ws.max_reach_m, 64),
      new THREE.MeshBasicMaterial({ color: 0x22c55e, side: THREE.DoubleSide, transparent: true, opacity: 0.5 })
    );
    outerRing.position.set(bx, by, ws.table_z_m + 0.001);
    this.fenceGroup.add(outerRing);

    const innerRing = new THREE.Mesh(
      new THREE.RingGeometry(Math.max(0.01, ws.min_reach_m - 0.003), ws.min_reach_m, 40),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
    );
    innerRing.position.set(bx, by, ws.table_z_m + 0.001);
    this.fenceGroup.add(innerRing);

    const planeSize = Math.max(1.2, ws.max_reach_m * 2.15);
    const tablePlane = new THREE.Mesh(
      new THREE.PlaneGeometry(planeSize, planeSize),
      new THREE.MeshBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.075, side: THREE.DoubleSide, depthWrite: false })
    );
    tablePlane.position.set(bx + 0.15, by, ws.table_z_m);
    this.fenceGroup.add(tablePlane);

    const borderPts = [
      new THREE.Vector3(-planeSize / 2, -planeSize / 2, 0),
      new THREE.Vector3(planeSize / 2, -planeSize / 2, 0),
      new THREE.Vector3(planeSize / 2, planeSize / 2, 0),
      new THREE.Vector3(-planeSize / 2, planeSize / 2, 0),
      new THREE.Vector3(-planeSize / 2, -planeSize / 2, 0),
    ];
    const borderLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(borderPts),
      new THREE.LineBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.55 })
    );
    borderLine.position.set(bx + 0.15, by, ws.table_z_m);
    this.fenceGroup.add(borderLine);
  }

  _buildArmTrajectory(frames, flags, guideBaseColor, walkedBaseColor, armKey, errSeries, driftThr) {
    const positions = [];
    const guideColors = [];
    const walkedColors = [];
    const validPts = [];
    const sampledFrameIndices = [];

    // Lossless display thinning for long trajectories (>1400 frames) so laptop GPUs
    // stay 60fps smooth while ALWAYS preserving start, end, and every flagged anomaly frame.
    const maxDisplayPts = 1200;
    const stride = frames.length > 1400 ? Math.max(2, Math.ceil(frames.length / maxDisplayPts)) : 1;

    for (let i = 0; i < frames.length; i++) {
      const fl = flags[i] || [];
      if (stride > 1 && i !== 0 && i !== frames.length - 1 && i % stride !== 0 && fl.length === 0) {
        continue;
      }
      const p = this._getDisplayPos(i, armKey);
      if (!p.every(Number.isFinite)) continue;
      positions.push(p[0], p[1], p[2]);
      validPts.push(new THREE.Vector3(p[0], p[1], p[2]));
      sampledFrameIndices.push(i);

      let gCol = guideBaseColor;
      let wCol = walkedBaseColor;
      if (errSeries && this.options.useHeatmap && i < errSeries.length && errSeries[i] != null) {
        gCol = errorToHeatmapColor(errSeries[i], driftThr);
        wCol = gCol;
      } else {
        if (fl.some((r) =>
          r === "position_jump" || r === "workspace_reach_exceeded" || r === "table_collision" ||
          r === "angular_spike" || r === "tracking_freeze" || r === "timestamp_gap" || r === "invalid_numeric"
        )) {
          gCol = COLOR_ERR;
          wCol = COLOR_ERR;
        } else if (fl.length > 0) {
          gCol = COLOR_WARN;
          wCol = COLOR_WARN;
        }
      }
      guideColors.push(gCol.r, gCol.g, gCol.b);
      walkedColors.push(wCol.r, wCol.g, wCol.b);
    }

    if (validPts.length < 2) return null;

    const resW = Math.max(100, this.container.clientWidth || 800);
    const resH = Math.max(100, this.container.clientHeight || 600);

    const guideWidth = this.options.compactTrajectory ? 1.6 : 2.2;
    const walkedWidth = this.options.compactTrajectory ? 2.8 : 3.6;

    // 1. Full path guide (crisp translucent Line2)
    const guideGeo = new LineGeometry();
    guideGeo.setPositions(positions);
    guideGeo.setColors(guideColors);
    const guideMat = new LineMaterial({
      vertexColors: true,
      linewidth: guideWidth,
      transparent: true,
      opacity: this.options.compactTrajectory ? 0.36 : 0.46,
      depthWrite: false,
      resolution: new THREE.Vector2(resW, resH),
    });
    guideMat.userData = { isWalked: false };
    this.thickLineMaterials.push(guideMat);
    const guideLine = new Line2(guideGeo, guideMat);
    guideLine.renderOrder = 1;
    this.trajGroup.add(guideLine);

    // 2. High-contrast walked progress trail (vivid thick magenta/gold Line2)
    const walkedGeo = new LineGeometry();
    walkedGeo.setPositions(positions);
    walkedGeo.setColors(walkedColors);
    walkedGeo.instanceCount = 1;
    const walkedMat = new LineMaterial({
      vertexColors: true,
      linewidth: walkedWidth,
      resolution: new THREE.Vector2(resW, resH),
    });
    walkedMat.userData = { isWalked: true };
    this.thickLineMaterials.push(walkedMat);
    const walkedLine = new Line2(walkedGeo, walkedMat);
    walkedLine.renderOrder = 2;
    walkedLine.visible = false;
    walkedLine.userData.maxSegments = Math.max(1, validPts.length - 1);
    walkedLine.userData.frameIndices = sampledFrameIndices;
    this.trajGroup.add(walkedLine);

    // 3. Start (emerald) & End (violet) anchor markers
    const anchorR = 0.011 * this.rigScale;
    const startDot = new THREE.Mesh(
      new THREE.SphereGeometry(anchorR, 14, 14),
      new THREE.MeshBasicMaterial({ color: 0x22c55e })
    );
    startDot.position.copy(validPts[0]);
    const endDot = new THREE.Mesh(
      new THREE.SphereGeometry(anchorR, 14, 14),
      new THREE.MeshBasicMaterial({ color: 0xc084fc })
    );
    endDot.position.copy(validPts[validPts.length - 1]);
    this.trajGroup.add(startDot, endDot);

    return walkedLine;
  }

  updateData(episode, report) {
    this.episode = episode;
    this.report = report;
    this._episodeDeviceMode = episode.device_mode || (episode.has_gripper === false ? "ego_camera" : "robot_arm");
    this._syncVisibleRigMesh();
    this.dualVisualOffsetY = this._computeDualSeparation();

    this.updateWorkspaceFence(report.workspace);
    this._clearGroup(this.trajGroup);
    this._clearGroup(this.markersGroup);
    this.thickLineMaterials = [];
    this.markerMeshes = [];
    this.walkedLeftLine = null;
    this.walkedRightLine = null;

    const frames = episode.frames || [];
    if (frames.length < 2) return;

    const isDual = Boolean(episode.is_dual_arm && episode.secondary_frames?.length >= 2);
    const showL = !isDual || this.options.armFilter !== "right";
    const showR = isDual && this.options.armFilter !== "left";

    this.eeLeft.group.visible = showL;
    this.eeLeft.badge.visible = isDual && showL;
    this.eeRight.group.visible = showR;
    this.eeRight.badge.visible = showR;

    const hasAlign = Boolean(report.alignment);
    const driftThr = report.config.drift_threshold_mm || 10.0;
    const errSeries = hasAlign
      ? (this.options.useAligned ? report.alignment.per_frame_error_mm : report.alignment.raw_per_frame_error_mm)
      : null;

    if (showL) {
      this.walkedLeftLine = this._buildArmTrajectory(
        frames,
        report.series.flags || [],
        COLOR_GUIDE_LEFT,
        COLOR_WALKED_LEFT,
        "left",
        errSeries,
        driftThr
      );
    }

    if (showR) {
      const secFlags = (report.series.secondary && report.series.secondary.flags) || [];
      this.walkedRightLine = this._buildArmTrajectory(
        episode.secondary_frames,
        secFlags,
        COLOR_GUIDE_RIGHT,
        COLOR_WALKED_RIGHT,
        "right",
        null,
        driftThr
      );
    }

    if (hasAlign && this.options.showReference && showL) {
      const refPts = [];
      for (let i = 0; i < frames.length; i++) {
        if (frames[i].ref_pos && frames[i].ref_pos.every(Number.isFinite)) {
          const rp = frames[i].ref_pos;
          refPts.push(new THREE.Vector3(rp[0], rp[1] + this.dualVisualOffsetY, rp[2]));
        }
      }
      if (refPts.length >= 2) {
        const refLine = new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(refPts),
          new THREE.LineDashedMaterial({ color: COLOR_REF, dashSize: 0.018, gapSize: 0.01, transparent: true, opacity: 0.85 })
        );
        refLine.computeLineDistances();
        this.trajGroup.add(refLine);
      }
    }

    for (const ev of report.events) {
      if (ev.rule === "video_black_frame" || ev.rule === "video_frozen" || ev.rule === "missing_video") continue;
      const isRight = ev.arm === "right";
      if (isRight && !showR) continue;
      if (!isRight && !showL) continue;
      const targetFrames = isRight ? episode.secondary_frames : frames;
      if (!targetFrames || !targetFrames.length) continue;

      const midIdx = Math.min(targetFrames.length - 1, Math.max(0, Math.round((ev.frame_start + ev.frame_end) / 2)));
      const mp = this._getDisplayPos(midIdx, isRight ? "right" : "left");
      if (!mp.every(Number.isFinite)) continue;
      const isErr = ev.severity === "error";
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry((isErr ? 0.016 : 0.013) * this.rigScale, 16, 16),
        new THREE.MeshBasicMaterial({ color: isErr ? 0xef4444 : 0xf59e0b, transparent: true, opacity: 0.94 })
      );
      sphere.position.set(mp[0], mp[1], mp[2]);
      sphere.userData = { event: ev };
      this.markersGroup.add(sphere);
      this.markerMeshes.push(sphere);
    }
    this.requestRender(2);
  }

  _updateRigPose(rig, frames, flags, idx, armKey, applyAlign) {
    if (!frames || !frames.length) return;
    const clamped = Math.max(0, Math.min(frames.length - 1, idx));
    const f = frames[clamped];
    const p = this._getDisplayPos(clamped, armKey);
    if (!p.every(Number.isFinite)) return;

    rig.group.position.set(p[0], p[1], p[2]);
    const q = new THREE.Quaternion(f.quat[0], f.quat[1], f.quat[2], f.quat[3]).normalize();
    if (applyAlign && this.report && this.report.alignment && this.options.useAligned) {
      const aq = this.report.alignment.rotation_quat_xyzw;
      q.premultiply(new THREE.Quaternion(aq[0], aq[1], aq[2], aq[3]).normalize());
    }
    rig.group.quaternion.copy(q);

    // Animate built-in parallel gripper jaws along local +-Y
    const halfOpenM = Math.max(0.008, Math.min(0.062, ((f.gripper_mm ?? 40) / 1000) * 0.5));
    rig.builtin.leftFinger.position.y = halfOpenM;
    rig.builtin.rightFinger.position.y = -halfOpenM;

    const fl = (flags && flags[clamped]) || [];
    if (fl.some((r) => r !== "linear_speed_exceeded" && r !== "gripper_out_of_range" && r !== "tracking_drift" && r !== "micro_glitch")) {
      rig.builtin.jawMat.color.setHex(0xef4444);
      rig.builtin.jawMat.emissive.setHex(0x991b1b);
      rig.egoCam.statusMat.color.setHex(0xef4444);
      rig.egoCam.statusMat.emissive.setHex(0x991b1b);
    } else if (fl.length > 0) {
      rig.builtin.jawMat.color.setHex(0xf59e0b);
      rig.builtin.jawMat.emissive.setHex(0x92400e);
      rig.egoCam.statusMat.color.setHex(0xf59e0b);
      rig.egoCam.statusMat.emissive.setHex(0x92400e);
    } else {
      rig.builtin.jawMat.color.setHex(rig.baseHex);
      rig.builtin.jawMat.emissive.setHex(rig.baseHex);
      rig.egoCam.statusMat.color.setHex(rig.baseHex);
      rig.egoCam.statusMat.emissive.setHex(rig.baseHex);
    }
  }

  _segmentsForFrame(walkedLine, frameIdx) {
    const idxs = walkedLine?.userData?.frameIndices;
    if (!idxs || !idxs.length) {
      return Math.min(walkedLine.userData.maxSegments || 1, Math.max(0, frameIdx));
    }
    let lo = 0;
    let hi = idxs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (idxs[mid] <= frameIdx) lo = mid;
      else hi = mid - 1;
    }
    return Math.min(walkedLine.userData.maxSegments || 1, Math.max(0, lo));
  }

  setFrame(idxLeft, idxRight = null) {
    if (!this.episode || !this.episode.frames.length) return;
    const clampedL = Math.max(0, Math.min(this.episode.frames.length - 1, idxLeft));
    this._updateRigPose(this.eeLeft, this.episode.frames, this.report?.series?.flags, clampedL, "left", true);
    if (this.walkedLeftLine) {
      const segsL = this._segmentsForFrame(this.walkedLeftLine, clampedL);
      this.walkedLeftLine.visible = segsL > 0;
      if (segsL > 0) this.walkedLeftLine.geometry.instanceCount = segsL;
    }

    if (this.episode.is_dual_arm && this.episode.secondary_frames?.length && idxRight !== null) {
      const clampedR = Math.max(0, Math.min(this.episode.secondary_frames.length - 1, idxRight));
      this._updateRigPose(
        this.eeRight,
        this.episode.secondary_frames,
        this.report?.series?.secondary?.flags,
        clampedR,
        "right",
        false
      );
      if (this.walkedRightLine) {
        const segsR = this._segmentsForFrame(this.walkedRightLine, clampedR);
        this.walkedRightLine.visible = segsR > 0;
        if (segsR > 0) this.walkedRightLine.geometry.instanceCount = segsR;
      }
    }

    const f = this.episode.frames[clampedL];
    if (f.ref_pos && this.options.showReference && f.ref_pos.every(Number.isFinite)) {
      this.refCursor.visible = true;
      this.refCursor.position.set(f.ref_pos[0], f.ref_pos[1] + this.dualVisualOffsetY, f.ref_pos[2]);
    } else {
      this.refCursor.visible = false;
    }
    this.requestRender();
  }

  setActive(active) {
    this._paused = !active;
    if (this._paused) {
      if (this._rafId !== null) {
        cancelAnimationFrame(this._rafId);
        this._rafId = null;
      }
      this._isInteracting = false;
      this._dampingTicks = 0;
    } else {
      this.resize();
      this.requestRender(2);
    }
  }

  requestRender(dampingFrames = 0) {
    if (dampingFrames > this._dampingTicks) this._dampingTicks = dampingFrames;
    if (this._paused || document.hidden) return;
    if (this._rafId === null) {
      this._rafId = requestAnimationFrame(this._renderFrame);
    }
  }

  resize() {
    const w = Math.max(100, this.container.clientWidth);
    const h = Math.max(100, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    for (const mat of this.thickLineMaterials) {
      mat.resolution.set(w, h);
    }
    this.requestRender();
  }

  _renderFrame() {
    this._rafId = null;
    if (this._paused || document.hidden) return;

    this._prevCamPos.copy(this.camera.position);
    this._prevCamTgt.copy(this.controls.target);

    const changed = this.controls.update();
    this.renderer.render(this.scene, this.camera);

    const moved =
      changed ||
      this._prevCamPos.distanceToSquared(this.camera.position) > 1e-7 ||
      this._prevCamTgt.distanceToSquared(this.controls.target) > 1e-7;

    if (this._isInteracting) {
      this._rafId = requestAnimationFrame(this._renderFrame);
    } else if (moved) {
      this._dampingTicks = Math.max(0, this._dampingTicks - 1);
      this._rafId = requestAnimationFrame(this._renderFrame);
    } else if (this._dampingTicks > 0) {
      this._dampingTicks -= 1;
      this._rafId = requestAnimationFrame(this._renderFrame);
    }
  }

  dispose() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    document.removeEventListener("visibilitychange", this._onVisibilityChange);
    this._ro.disconnect();
    this.renderer.dispose();
  }
}
