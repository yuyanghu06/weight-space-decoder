import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import armUrl from "./so101.glb?url";
import type { ScenePart, Trace } from "./index";

function tabletop(checker: boolean) {
  // Keep the simulated checkerboard at low contrast against the window.
  const surface = document.createElement("canvas");
  surface.width = surface.height = 1024;
  const ctx = surface.getContext("2d")!;
  ctx.fillStyle = "#eeede7";
  ctx.fillRect(0, 0, 1024, 1024);
  const shade = ctx.createRadialGradient(450, 570, 60, 450, 570, 438);
  shade.addColorStop(0, checker ? "rgba(105, 96, 71, .092)" : "rgba(105, 96, 71, .15)");
  shade.addColorStop(1, "rgba(105, 96, 71, 0)");
  ctx.fillStyle = shade;
  if (checker) {
    for (let i = 0; i < 16; i++) {
      for (let j = i % 2; j < 16; j += 2) ctx.fillRect(i * 64, j * 64, 64, 64);
    }
  } else {
    ctx.fillRect(0, 0, 1024, 1024);
  }
  const texture = new THREE.CanvasTexture(surface);
  texture.colorSpace = THREE.SRGBColorSpace;
  const table = new THREE.Mesh(
    new THREE.PlaneGeometry(0.9, 0.9),
    new THREE.MeshBasicMaterial({ map: texture, toneMapped: false }),
  );
  table.position.set(0.2, 0, -0.0001);
  const shadow = new THREE.Mesh(table.geometry, new THREE.ShadowMaterial({ opacity: 0.2 }));
  shadow.position.z = 0.0001;
  shadow.receiveShadow = true;
  table.add(shadow);
  return table;
}

function addLighting(scene: THREE.Scene, renderer: THREE.WebGLRenderer) {
  const room = new RoomEnvironment();
  const generator = new THREE.PMREMGenerator(renderer);
  const reflection = generator.fromScene(room, 0.04);
  generator.dispose();
  room.dispose();
  scene.environment = reflection.texture;
  scene.environmentIntensity = 0.48;
  scene.environmentRotation.x = Math.PI / 2;
  const key = new THREE.DirectionalLight(0xfffbf4, 1.85);
  key.position.set(-0.16, -0.38, 0.8);
  key.target.position.set(0.13, -0.05, 0);
  key.castShadow = true;
  Object.assign(key.shadow.camera, {
    left: -0.4, right: 0.4, bottom: -0.4, top: 0.4, near: 0.1, far: 1.8,
  });
  key.shadow.mapSize.set(1536, 1536);
  key.shadow.bias = -0.0012;
  key.shadow.normalBias = 0.00035;
  key.shadow.radius = 8;
  const rim = new THREE.DirectionalLight(0xf8faff, 1.35);
  rim.position.set(0.3, 0.48, 0.38);
  scene.add(key, key.target, rim);
  return () => {
    reflection.dispose();
    key.shadow.dispose();
  };
}

// Older saved traces only describe the original red cube and tray.
function originalParts(): ScenePart[] {
  const box = (body: ScenePart["body"], size: number[], pos: number[], red: number): ScenePart =>
    ({ body, type: "box", size, pos, quat: [1, 0, 0, 0], rgba: [red, 0.04, 0.03, 1] });
  const parts = [
    box("block", [0.014, 0.014, 0.014], [0, 0, 0], 0.92),
    box("slot", [0.046, 0.046, 0.001], [0, 0, 0.001], 0.5),
  ];
  for (const sign of [-1, 1]) {
    parts.push(box("slot", [0.046, 0.003, 0.012], [0, sign * 0.043, 0.012], 0.85));
    parts.push(box("slot", [0.003, 0.046, 0.012], [sign * 0.043, 0, 0.012], 0.85));
  }
  return parts;
}

function shape({ type, size: [x, y, z] }: ScenePart) {
  // MuJoCo gives half lengths in metres. Its round solids point along Z,
  // while the corresponding Three.js primitives are aligned with Y.
  switch (type) {
    case "box":
      return new RoundedBoxGeometry(2 * x, 2 * y, 2 * z, 3, Math.min(0.0015, x / 3, y / 3, z / 3));
    case "sphere":
      return new THREE.SphereGeometry(x, 48, 32);
    case "ellipsoid":
      return new THREE.SphereGeometry(1, 48, 32).scale(x, y, z);
    case "cylinder":
      return new THREE.CylinderGeometry(x, x, 2 * y, 64).rotateX(Math.PI / 2);
    case "capsule":
      return new THREE.CapsuleGeometry(x, 2 * y, 10, 32).rotateX(Math.PI / 2);
  }
}

function addProps(bodies: THREE.Group, parts: ScenePart[]) {
  const props = new Map<string, THREE.Group>();
  for (const part of parts) {
    let body = props.get(part.body);
    if (!body) {
      body = new THREE.Group();
      body.name = part.body;
      props.set(part.body, body);
      bodies.add(body);
    }
    const [r, g, b, alpha] = part.rgba;
    const mesh = new THREE.Mesh(shape(part), new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
      roughness: 0.55,
      opacity: alpha,
      transparent: alpha < 1,
    }));
    mesh.position.fromArray(part.pos);
    const [qw, qx, qy, qz] = part.quat;
    mesh.quaternion.set(qx, qy, qz, qw);
    body.add(mesh);
  }
}

export async function loadScene(trace: Trace, preserveDrawingBuffer = false) {
  const { scene: bodies } = await new GLTFLoader().loadAsync(armUrl);
  const shell = new THREE.MeshStandardMaterial({
    color: 0xdeddd8, roughness: 0.38, metalness: 0.09,
  });
  const motor = new THREE.MeshStandardMaterial({
    color: 0x303336, roughness: 0.46, metalness: 0.32,
  });
  bodies.traverse((node) => {
    if (node instanceof THREE.Mesh) {
      node.material = /^(sts3215|wrist_camera)/.test(node.name) ? motor : shell;
    }
  });

  addProps(bodies, trace.scene?.parts ?? originalParts());
  bodies.traverse((node) => {
    if (node instanceof THREE.Mesh) node.castShadow = node.receiveShadow = true;
  });

  // All bodies have independent world transforms. The object can fall, slide or
  // stay on the table even while the fingers are closing around it.
  const { frames } = trace;
  const end = frames.length - 1;
  const nextPosition = new THREE.Vector3();
  const nextRotation = new THREE.Quaternion();
  function poseAt(frame: number) {
    const step = Math.floor(frame);
    const blend = frame - step;
    for (const part of bodies.children) {
      // The painted pull target is fixed directly to the world, with no moving body.
      if (part.name === "world") continue;
      const a = frames[step][part.name];
      const b = frames[Math.min(step + 1, end)][part.name];
      part.position.fromArray(a).lerp(nextPosition.fromArray(b), blend);
      part.quaternion.set(a[4], a[5], a[6], a[3])
        .slerp(nextRotation.set(b[4], b[5], b[6], b[3]), blend);
    }
  }

  // Compute the bounds of the whole recorded motion once. A left-hand bowl,
  // a wide box or a dropped object should stay visible without a moving camera.
  const localBounds = bodies.children.map((part) => new THREE.Box3().setFromObject(part));
  function frameBounds(camera: THREE.Camera) {
    const bounds = new THREE.Box3();
    const partBounds = new THREE.Box3();
    const transform = new THREE.Matrix4();
    camera.updateMatrixWorld();
    for (let frame = 0; frame <= end; frame++) {
      poseAt(frame);
      bodies.children.forEach((part, i) => {
        part.updateMatrix();
        transform.multiplyMatrices(camera.matrixWorldInverse, part.matrix);
        bounds.union(partBounds.copy(localBounds[i]).applyMatrix4(transform));
      });
    }
    poseAt(0);
    return bounds;
  }
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xeeede7);
  const table = tabletop(trace.scene?.table !== "plain");
  scene.add(table, bodies);
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer });
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 0.86;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.VSMShadowMap;
  const freeLights = addLighting(scene, renderer);

  function dispose() {
    freeLights();
    table.material.map?.dispose();
    const materials = new Set<THREE.Material>();
    const geometry = new Set<THREE.BufferGeometry>();
    scene.traverse((node) => {
      if (node instanceof THREE.Mesh) {
        materials.add(node.material);
        geometry.add(node.geometry);
      }
    });
    materials.forEach((item) => item.dispose());
    geometry.forEach((item) => item.dispose());
    renderer.dispose();
  }
  return { renderer, scene, poseAt, frameBounds, dispose };
}
