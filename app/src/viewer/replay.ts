import { OrthographicCamera, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { loadScene } from "./scene";
import type { PlaybackAction, Trace } from "./index";
import "./viewer.css";

const symbols = {
  Pause: '<path d="M8 5v14M16 5v14" stroke="currentColor" stroke-width="3.6" stroke-linecap="round"/>',
  Play: '<path d="M6 5a1.5 1.5 0 0 1 2.3-1.3l12 7a1.5 1.5 0 0 1 0 2.6l-12 7A1.5 1.5 0 0 1 6 19Z" fill="currentColor"/>',
  Replay: '<path d="M4 9a8.4 8.4 0 1 1 .5 7M4 3.5V9h5.5" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>',
};

// Moving one player between the card and the larger view keeps its clock,
// measured pose and WebGL context intact.
async function createPlayer(trace: Trace, onState?: (action: PlaybackAction) => void) {
  const { renderer, scene, poseAt, frameBounds, dispose } = await loadScene(trace);
  const camera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 3);
  camera.up.set(0, 0, 1);
  const { slot, dial, pad_0 } = trace.frames[0];
  const side = (slot ?? dial)?.[1] > 0 ? 1 : -1;
  const rollingBall = trace.scene?.object === "ball" && trace.scene.destination === "square";
  // Look into the open boxes, or past the pushing finger at the rolling ball.
  if (trace.scene?.object === "color sorting") camera.position.set(1.15, -0.4, 1.55);
  else if (rollingBall) camera.position.set(0.3, side, 1.05);
  else if (pad_0) camera.position.set(1.6, -0.97, 1.1);
  else if (dial) camera.position.set(0.05, side * 0.97, 1);
  else camera.position.set(-0.36, side * 0.97, 0.69);
  const target = new Vector3(0.125, side * 0.042, 0.114);
  camera.lookAt(target);
  const bounds = frameBounds(camera);
  const extent = bounds.getSize(new Vector3());
  const offset = bounds.getCenter(new Vector3()).setZ(0).applyQuaternion(camera.quaternion);
  target.add(offset);
  camera.position.add(offset);

  const canvas = renderer.domElement;
  const stage = document.createElement("div");
  stage.className = "so101-viewer";
  stage.append(canvas);
  let compact = true;

  function render() {
    renderer.render(scene, camera);
  }
  function resize() {
    const { clientWidth: width, clientHeight: height } = stage;
    if (!width || !height) return;
    const halfHeight = Math.max(
      (extent.y + 0.015) * height / (compact ? height * 0.91 : height - 178),
      (extent.x + 0.035) * height / (compact ? width * 0.93 : width - 48),
    ) / 2;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.right = halfHeight * width / height;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();

    // Supplement hardware antialiasing by drawing above display resolution.
    // Limit the extra work on large windows while retaining native Retina detail.
    const native = window.devicePixelRatio;
    const oversample = Math.max(2, native * 1.5);
    const maxScale = Math.sqrt(5_000_000 / (width * height));
    const scale = Math.max(native, Math.min(oversample, maxScale));
    if (canvas.width !== Math.floor(width * scale) || canvas.height !== Math.floor(height * scale)) {
      renderer.setDrawingBufferSize(width, height, scale);
    }
    render();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(stage);
  const item = trace.scene?.object ?? "cube";
  canvas.setAttribute("aria-label", `SO-101 ${item} simulation. Drag to rotate, scroll to zoom and double-click to reset the view.`);
  const orbit = new OrbitControls(camera, canvas);
  orbit.target.copy(target);
  orbit.enablePan = false;
  orbit.minZoom = 0.65;
  orbit.maxZoom = 3;
  orbit.maxPolarAngle = Math.PI / 2 - 0.04;
  orbit.update();
  orbit.saveState();
  orbit.addEventListener("change", () => { if (!compact) render(); });
  canvas.ondblclick = () => orbit.reset();

  const bar = document.createElement("div");
  bar.className = "so101-controls";
  const toggle = document.createElement("button");
  toggle.type = "button";
  const slider = document.createElement("input");
  slider.type = "range";
  slider.setAttribute("aria-label", "Simulation time");
  slider.min = "0";
  const end = trace.frames.length - 1;
  slider.max = String(end);
  slider.step = "1";
  const clock = document.createElement("span");
  bar.append(toggle, slider, clock);

  let playing = false;
  let frame = 0;
  let request = 0;
  let startedAt = 0;
  function updateControl() {
    const label = playing ? "Pause" : frame >= end ? "Replay" : "Play";
    onState?.(label);
    toggle.title = label;
    toggle.setAttribute("aria-label", label);
    toggle.innerHTML = `<svg width="19" height="19" viewBox="0 0 24 24" aria-hidden="true">${symbols[label]}</svg>`;
  }
  function show(at: number) {
    frame = Math.min(at, end);
    poseAt(frame);
    if (!compact) updateClock();
    render();
  }
  function updateClock() {
    slider.value = String(Math.round(frame));
    slider.style.setProperty("--played", `${frame / end * 100}%`);
    const seconds = (frame / trace.fps).toFixed(1);
    clock.textContent = `${seconds} / ${(end / trace.fps).toFixed(1)}s`;
    slider.setAttribute("aria-valuetext", `${seconds} seconds`);
  }
  function tick(now: number) {
    show(Math.max(0, (now - startedAt) * trace.fps / 1000));
    if (frame < end) request = requestAnimationFrame(tick);
    else {
      playing = false;
      updateControl();
    }
  }
  function setPlaying(on: boolean) {
    cancelAnimationFrame(request);
    playing = on;
    if (on) {
      if (frame === end) show(0);
      startedAt = performance.now() - frame * 1000 / trace.fps;
      request = requestAnimationFrame(tick);
    }
    updateControl();
  }
  function togglePlay() {
    setPlaying(!playing);
  }
  toggle.onclick = togglePlay;
  slider.oninput = () => {
    show(slider.valueAsNumber);
    setPlaying(false);
  };
  function moveTo(container: HTMLElement, inline: boolean) {
    compact = inline;
    stage.classList.toggle("so101-preview", compact);
    stage.setAttribute("aria-hidden", String(compact));
    orbit.enabled = !compact;
    if (compact) {
      setPlaying(false);
      bar.remove();
    } else {
      stage.append(bar);
      updateClock();
      if (!playing) setPlaying(true);
    }
    container.append(stage);
    resize();
  }

  function destroy() {
    cancelAnimationFrame(request);
    observer.disconnect();
    canvas.ondblclick = null;
    orbit.dispose();
    stage.remove();
    dispose();
  }
  async function exportVideo(onProgress: (percent: number) => void) {
    const view = camera.clone();
    const { encodeReplay } = await import("./video");
    return encodeReplay(trace, view, onProgress);
  }
  return { moveTo, toggle: togglePlay, exportVideo, dispose: destroy };
}

const previews = new WeakMap<Trace, {
  player: Awaited<ReturnType<typeof createPlayer>>;
  container: HTMLElement;
}>();

export async function preview(container: HTMLElement, trace: Trace, onState: (action: PlaybackAction) => void) {
  const player = await createPlayer(trace, onState);
  player.moveTo(container, true);
  previews.set(trace, { player, container });
  return {
    toggle: player.toggle,
    exportVideo: player.exportVideo,
    dispose() {
      previews.delete(trace);
      player.dispose();
    },
  };
}

export async function replay(container: HTMLElement, trace: Trace) {
  const preview = previews.get(trace);
  const player = preview?.player ?? await createPlayer(trace);
  player.moveTo(container, false);
  return () => {
    if (preview) player.moveTo(preview.container, true);
    else player.dispose();
  };
}
