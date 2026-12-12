import { clouds } from "./clouds";
import { drawTree } from "./tree";
import { drawWildlife } from "./wildlife";
import dawn from "./landscapes/dawn.png";
import day from "./landscapes/day.png";
import dusk from "./landscapes/dusk.png";
import night from "./landscapes/night.png";

const scenes = { dawn, day, dusk, night };

function localTime() {
  const hour = new Date().getHours();
  if (hour < 5 || hour >= 20) return "night";
  if (hour < 8) return "dawn";
  if (hour < 17) return "day";
  return "dusk";
}

function meadow(image: HTMLImageElement, phase: string) {
  // All three layers use the same photo coordinates and the same CSS crop.
  function layer() {
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    return canvas.getContext("2d")!;
  }
  const tree = layer();
  const animals = layer();
  const terrain = document.createElement("div");
  terrain.className = "terrain";
  terrain.append(image, tree.canvas);
  animals.canvas.className = "wildlife";
  return {
    terrain,
    wildlife: animals.canvas,
    draw(seconds: number) {
      tree.clearRect(0, 0, tree.canvas.width, tree.canvas.height);
      animals.clearRect(0, 0, animals.canvas.width, animals.canvas.height);
      drawTree(tree, seconds, phase);
      drawWildlife(animals, seconds, phase);
    },
  };
}

export function landscape(container: HTMLElement) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const sky = container.querySelector("canvas")!;
  const layers = new Set<ReturnType<typeof meadow>>();
  let active = true, request = 0, last = 0, seconds = 0;

  function refresh() {
    const phase = localTime();
    if (phase === container.dataset.time) return;
    container.dataset.time = phase;
    const image = new Image();
    image.alt = "";
    image.onload = async () => {
      const [previous] = layers;
      const next = meadow(image, phase);
      layers.add(next);
      next.draw(seconds);
      container.append(next.terrain, next.wildlife);
      // The old photo stays opaque under the incoming one. The animals sit
      // above both photos and need their own matching fade out.
      const options = { duration: reduced.matches ? 0 : previous ? 2400 : 450, easing: "ease-in-out" };
      const fade = next.terrain.animate({ opacity: [0, 1] }, options);
      next.wildlife.animate({ opacity: [0, 1] }, options);
      if (previous) {
        previous.wildlife.animate({ opacity: [1, 0] }, options);
        await fade.finished;
        layers.delete(previous);
        previous.terrain.remove();
        previous.wildlife.remove();
      }
    };
    image.src = scenes[phase];
  }

  refresh();
  window.setInterval(refresh, 60_000);
  window.addEventListener("focus", refresh);
  const drawClouds = clouds(sky);

  function render(now: number) {
    request = requestAnimationFrame(render);
    if (last && now - last < 32) return;
    const dt = last ? (now - last) / 1000 : 0;
    last = now;
    seconds += dt;
    drawClouds(seconds, dt);
    for (const layer of layers) layer.draw(seconds);
  }

  function update() {
    cancelAnimationFrame(request);
    last = 0;
    sky.hidden = reduced.matches;
    if (active && !document.hidden && !reduced.matches) request = requestAnimationFrame(render);
  }
  document.addEventListener("visibilitychange", update);
  reduced.addEventListener("change", update);
  update();
  return (show: boolean) => {
    active = show;
    update();
  };
}
