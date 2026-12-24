/**
 * Three.js Official STL / Custom URDF Kinematic Robot Arm Visualizer.
 *
 * Renders 1 (single-arm) or 2 (dual-arm L+R) articulated robot arms directly inside
 * the Z-up `simRoot` frame so their TCP aligns millimeter-for-millimeter with UMI tracks:
 *   - Loads official binary/ASCII `.STL` visual meshes via STLLoader (with geometry caching)
 *   - Automatically falls back to clean industrial joint/link cylinders when a custom URDF
 *     is imported without mesh files
 *   - Animates prismatic gripper jaws (e.g. AgileX Piper link7/link8) from UMI `gripper_mm`
 *   - Gently highlights individual links in amber/red when a joint nears angle or speed limits
 */

import * as THREE from "three";

const _stlGeoCache = new Map();
let _stlLoaderPromise = null;

async function loadStlGeometry(url) {
  if (_stlGeoCache.has(url)) {
    return _stlGeoCache.get(url);
  }
  const p = (async () => {
    if (!_stlLoaderPromise) {
      _stlLoaderPromise = import("three/addons/loaders/STLLoader.js").then(
        ({ STLLoader }) => new STLLoader()
      );
    }
    const loader = await _stlLoaderPromise;
    const geom = await loader.loadAsync(url);
    geom.computeVertexNormals();
    return geom;
  })();
  _stlGeoCache.set(url, p);
  try {
    return await p;
  } catch (err) {
    _stlGeoCache.delete(url);
    throw err;
  }
}

function makeLinkMaterial(baseColorHex, isDarkAccent = false) {
  return new THREE.MeshStandardMaterial({
    color: isDarkAccent ? 0x334155 : baseColorHex,
    metalness: isDarkAccent ? 0.45 : 0.28,
    roughness: isDarkAccent ? 0.52 : 0.42,
    emissive: new THREE.Color(0x000000),
    emissiveIntensity: 0.0,
  });
}

function buildFallbackLinkMesh(childOffsets, mat) {
  const grp = new THREE.Group();
  const jointHub = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.055, 18), mat);
  jointHub.rotation.x = Math.PI / 2;
  grp.add(jointHub);

  for (const off of childOffsets) {
    const v = new THREE.Vector3(off[0], off[1], off[2]);
    const len = v.length();
    if (len < 0.025) continue;
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.026, len, 14), mat);
    const mid = v.clone().multiplyScalar(0.5);
    cyl.position.copy(mid);
    cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), v.clone().normalize());
    grp.add(cyl);
  }
  return grp;
}

class SingleRobotInstance {
  constructor(model, accentHex, baseColorHex) {
    this.model = model;
    this.accentHex = accentHex;
    this.baseColorHex = baseColorHex;
    this.root = new THREE.Group();
    this.activeJointNodes = [];
    this.gripperJointNodes = [];
    this.linkMaterials = new Map();
    this._disposed = false;
  }

  async build() {
    const model = this.model;

    // Subtle colored ring on floor under the robot pedestal so Left vs Right base is clear
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.072, 0.088, 36),
      new THREE.MeshBasicMaterial({
        color: this.accentHex,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.78,
      })
    );
    ring.position.z = 0.002;
    this.root.add(ring);

    // Map outgoing offsets for procedural skeleton fallback if STL is absent
    const outgoingOffsets = new Map();
    for (const j of model.render_joints || []) {
      if (!outgoingOffsets.has(j.parent)) outgoingOffsets.set(j.parent, []);
      outgoingOffsets.get(j.parent).push(j.origin_xyz || [0, 0, 0]);
    }

    // Create a Group per link
    const linkGroups = new Map();
    const meshTasks = [];
    for (const [lname, lspec] of Object.entries(model.links || {})) {
      const grp = new THREE.Group();
      grp.name = `link:${lname}`;
      linkGroups.set(lname, grp);

      const isGripperPart = lname.toLowerCase().includes("gripper") || lname === "link7" || lname === "link8";
      const isBase = lname.toLowerCase().includes("base");
      const mat = makeLinkMaterial(this.baseColorHex, isGripperPart || isBase);
      this.linkMaterials.set(lname, mat);

      const visuals = lspec.visuals || [];
      let hasMeshUrl = false;
      for (const vis of visuals) {
        if (!vis.mesh_url) continue;
        hasMeshUrl = true;
        meshTasks.push(
          loadStlGeometry(vis.mesh_url)
            .then((geom) => {
              if (this._disposed) return;
              const mesh = new THREE.Mesh(geom, mat);
              const [vx, vy, vz] = vis.origin_xyz || [0, 0, 0];
              const [vr, vp, vyaw] = vis.origin_rpy || [0, 0, 0];
              const [sx, sy, sz] = vis.scale || [1, 1, 1];
              mesh.position.set(vx, vy, vz);
              mesh.rotation.set(vr, vp, vyaw, "ZYX");
              mesh.scale.set(sx, sy, sz);
              grp.add(mesh);
            })
            .catch(() => {
              if (this._disposed) return;
              grp.add(buildFallbackLinkMesh(outgoingOffsets.get(lname) || [], mat));
            })
        );
      }
      if (!hasMeshUrl && lname !== "dummy_link") {
        grp.add(buildFallbackLinkMesh(outgoingOffsets.get(lname) || [], mat));
      }
    }

    // Attach root link
    const rootLinkGrp = linkGroups.get(model.root_link);
    if (rootLinkGrp) {
      this.root.add(rootLinkGrp);
    }

    // Wire kinematic hierarchy from render_joints
    const activeNames = new Map((model.active_joints || []).map((j, idx) => [j.name, idx]));
    const activeNodesByIdx = new Array((model.active_joints || []).length).fill(null);

    for (const j of model.render_joints || []) {
      const pGrp = linkGroups.get(j.parent);
      const cGrp = linkGroups.get(j.child);
      if (!pGrp || !cGrp) continue;

      const fixedFrame = new THREE.Group();
      const [ox, oy, oz] = j.origin_xyz || [0, 0, 0];
      const [rr, rp, ry] = j.origin_rpy || [0, 0, 0];
      fixedFrame.position.set(ox, oy, oz);
      fixedFrame.rotation.set(rr, rp, ry, "ZYX");
      pGrp.add(fixedFrame);

      const motionFrame = new THREE.Group();
      fixedFrame.add(motionFrame);
      motionFrame.add(cGrp);

      const ax = j.axis || [0, 0, 1];
      const axisVec = new THREE.Vector3(ax[0], ax[1], ax[2]).normalize();

      if (activeNames.has(j.name)) {
        const idx = activeNames.get(j.name);
        activeNodesByIdx[idx] = {
          name: j.name,
          motionFrame,
          axisVec,
          childMat: this.linkMaterials.get(j.child) || null,
        };
      } else if (j.type === "prismatic") {
        this.gripperJointNodes.push({
          name: j.name,
          motionFrame,
          axisVec,
          lower: j.lower ?? 0,
          upper: j.upper ?? 0.035,
        });
      }
    }

    this.activeJointNodes = activeNodesByIdx.filter(Boolean);
    await Promise.all(meshTasks);
  }

  setBasePose(basePos, yawDeg) {
    if (!basePos || basePos.length !== 3) return;
    this.root.position.set(basePos[0], basePos[1], basePos[2]);
    this.root.rotation.set(0, 0, THREE.MathUtils.degToRad(yawDeg || 0));
  }

  applySimFrame(kf) {
    if (!kf || !kf.q_rad) return;
    for (let i = 0; i < this.activeJointNodes.length; i++) {
      const node = this.activeJointNodes[i];
      const ang = kf.q_rad[i] ?? 0;
      node.motionFrame.quaternion.setFromAxisAngle(node.axisVec, ang);

      if (node.childMat) {
        const velR = kf.vel_ratio?.[i] ?? 0;
        const limR = kf.limit_ratio?.[i] ?? 0;
        if (velR > 1.0 || limR >= 0.96) {
          node.childMat.emissive.setHex(0xdc2626);
          node.childMat.emissiveIntensity = 0.45;
        } else if (velR > 0.82 || limR >= 0.88) {
          node.childMat.emissive.setHex(0xd97706);
          node.childMat.emissiveIntensity = 0.3;
        } else {
          node.childMat.emissive.setHex(0x000000);
          node.childMat.emissiveIntensity = 0.0;
        }
      }
    }

    // Animate official prismatic gripper jaws (e.g. AgileX Piper link7/link8)
    const gripMm = Number.isFinite(kf.gripper_mm) ? kf.gripper_mm : 40;
    const openFrac = Math.max(0, Math.min(1, gripMm / 70));
    for (const g of this.gripperJointNodes) {
      const disp = g.upper > 0 ? openFrac * g.upper : openFrac * g.lower;
      g.motionFrame.position.copy(g.axisVec).multiplyScalar(disp);
    }
  }

  dispose() {
    this._disposed = true;
    for (const mat of this.linkMaterials.values()) {
      mat.dispose();
    }
    this.linkMaterials.clear();
  }
}

export class RobotArmVisualizer {
  constructor(simRoot) {
    this.simRoot = simRoot;
    this.leftArm = null;
    this.rightArm = null;
    this.activeModelId = null;
    this.enabled = false;
  }

  clear() {
    if (this.leftArm) {
      this.simRoot.remove(this.leftArm.root);
      this.leftArm.dispose();
      this.leftArm = null;
    }
    if (this.rightArm) {
      this.simRoot.remove(this.rightArm.root);
      this.rightArm.dispose();
      this.rightArm = null;
    }
    this.activeModelId = null;
    this.enabled = false;
  }

  async loadModel(model, isDualArm) {
    this.clear();
    if (!model) return;
    const isRm = String(model.robot_id || "").includes("realman");
    const baseHex = isRm ? 0xe5ecf4 : 0xc7d2e4;

    this.leftArm = new SingleRobotInstance(model, 0x38bdf8, baseHex);
    await this.leftArm.build();
    this.simRoot.add(this.leftArm.root);

    if (isDualArm) {
      this.rightArm = new SingleRobotInstance(model, 0xfb923c, baseHex);
      await this.rightArm.build();
      this.simRoot.add(this.rightArm.root);
    }
    this.activeModelId = model.robot_id;
    this.enabled = true;
  }

  setBasePoses(leftBasePos, leftYawDeg, rightBasePos = null, rightYawDeg = null) {
    if (this.leftArm && leftBasePos) {
      this.leftArm.setBasePose(leftBasePos, leftYawDeg);
    }
    if (this.rightArm && rightBasePos) {
      this.rightArm.setBasePose(rightBasePos, rightYawDeg);
    }
  }

  applyFrames(leftKf, rightKf = null) {
    if (this.leftArm && leftKf) {
      this.leftArm.applySimFrame(leftKf);
    }
    if (this.rightArm && rightKf) {
      this.rightArm.applySimFrame(rightKf);
    }
  }

  getWorldBox() {
    const box = new THREE.Box3();
    this.simRoot.updateMatrixWorld(true);
    if (this.leftArm) box.expandByObject(this.leftArm.root);
    if (this.rightArm) box.expandByObject(this.rightArm.root);
    return box;
  }
}
