// The connections stop at each rim so their glint only appears between neurons.
export function drawNetwork(network: HTMLElement) {
  const radius = 16.2;
  network.style.setProperty("--diameter", `${200 * radius / 540}%`);
  const layers = [3, 5, 5, 5, 3].map((count, column) =>
    Array.from({ length: count }, (_, row) => ({
      x: 30 + column * 120,
      y: 120 + (row - (count - 1) / 2) * 48,
    })),
  );
  network.innerHTML = layers.map((layer, i) => {
    // Each column owns its incoming paths, so the moving light ends at the
    // neurons that are lit. The input column has no incoming connections.
    const links = (layers[i - 1] ?? []).flatMap((from) => layer.map((to) => {
      const dy = to.y - from.y;
      const inset = radius / Math.hypot(120, dy);
      return `M${from.x + 120 * inset} ${from.y + dy * inset}L${to.x - 120 * inset} ${to.y - dy * inset}`;
    })).join("");
    const neurons = layer.map(({ x, y }) =>
      `<div class="neuron glass liquid" style="left:${100 * x / 540}%;top:${100 * y / 240}%"></div>`,
    );
    return `<div class="network-layer">
      <svg viewBox="0 0 540 240" fill="none">
        <defs><path id="edges-${i}" d="${links}"/></defs>
        <use href="#edges-${i}" class="dashed"/>
        <use href="#edges-${i}" class="pulse"/>
        <use href="#edges-${i}" class="glint"/>
      </svg>
      ${neurons.join("")}
    </div>`;
  }).join("");

  // Only start the next column once the current glass has faded back
  // to rest. One neuron in the column keeps time for the whole group.
  const columns = network.querySelectorAll(".network-layer:not(:first-child)");
  columns.forEach((group, i) => {
    const first = group.querySelector<HTMLElement>(".neuron")!;
    first.addEventListener("animationend", (event) => {
      if (event.animationName !== "glass-light" || !group.classList.contains("on")) return;
      group.classList.remove("on");
      columns[(i + 1) % columns.length].classList.add("on");
    });
  });
  return (loading: boolean) => {
    columns.forEach((group, i) => group.classList.toggle("on", loading && i === 0));
  };
}

// Sample the two curves bounding the ribbon once. Every strand follows the
// same smooth centreline, with a slightly different distance from it.
function ribbon() {
  return Array.from({ length: 161 }, (_, i) => {
    const left = i <= 80;
    const t = left ? i / 80 : i / 80 - 1;
    const u = 1 - t;
    const curve = (a: number, b: number, c: number, d: number) =>
      u ** 3 * a + 3 * t * u * (u * b + t * c) + t ** 3 * d;
    return {
      x: left ? curve(-20, 245, 383, 614) : curve(614, 845, 978, 1220),
      center: left ? curve(377, 395, 340, 380) : curve(380, 420, 430, 345),
      width: left ? curve(183, -225, 90, 35) : curve(35, -20, -310, 185),
    };
  });
}

// The result screen retains a static, faint ribbon behind the preview.
export function drawField(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext("2d")!;
  canvas.width = 1200 * devicePixelRatio;
  canvas.height = 760 * devicePixelRatio;
  ctx.scale(devicePixelRatio, devicePixelRatio);
  ctx.strokeStyle = "#787568";
  ctx.lineWidth = .75;
  const points = ribbon();
  for (let i = 0; i < 46; i++) {
    const strand = (i / 45) * 2 - 1;
    ctx.beginPath();
    for (const { x, center, width } of points) {
      ctx.lineTo(x, center + strand * width);
    }
    ctx.stroke();
  }
}
