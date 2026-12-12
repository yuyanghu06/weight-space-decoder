// Root and colours sampled at the same tree in the four 1536 × 1024 scenes.
const trees: Record<string, { x: number; y: number; wood: string; leaves: string[] }> = {
  dawn: { x: 189, y: 804, wood: "#211c1b", leaves: ["#292a2e", "#373637", "#48403c", "#655243"] },
  day: { x: 189, y: 839, wood: "#17170c", leaves: ["#182115", "#2b3216", "#434718", "#66641d"] },
  dusk: { x: 189, y: 804, wood: "#120f0d", leaves: ["#100e0c", "#18150f", "#251910", "#402812"] },
  night: { x: 190, y: 809, wood: "#02050b", leaves: ["#01050c", "#020711", "#040b14", "#08121f"] },
};

// Each bough grows from one of the two forks. Heights are measured up from the root.
// [fork, elbow x, height, tip x, height, crown radius, light level]
const boughs = [
  [0, -30, 38, -49, 31, 9, 0],
  [0, -34, 43, -60, 45, 13, 0],
  [0, -35, 54, -51, 60, 13, 1],
  [0, -24, 55, -38, 70, 12, 1],
  [0, -13, 59, -23, 78, 14, 2],
  [1,   7, 43,  27, 51, 13, 2],
  [1,  10, 55,  17, 66, 13, 2],
  [1,  -1, 55,   0, 72, 12, 2],
  [0, -10, 46,  -6, 53, 14, 1],
  [0, -26, 50, -29, 54, 13, 0],
  [1,  14, 33,  20, 38,  9, 1],
  [0, -15, 29, -23, 24,  9, 0],
];

// Build uneven leaf clusters only once, so the outline stays stable in the wind.
const crowns = boughs.map(([, , , , , radius], index) => {
  const leaves = new Path2D();
  const tips = new Path2D();
  for (let i = 0; i < 28; i++) {
    const angle = i * 2.4 + index;
    const distance = radius * Math.sqrt(i / 28);
    const x = Math.cos(angle) * distance * 1.14;
    const y = Math.sin(angle) * distance * 0.86;
    const r = 0.30 * radius + 1.6 * Math.sin(i * 7 + index);
    const path = x - y > radius * 0.65 && i % 3 ? tips : leaves;
    path.moveTo(x + r, y);
    path.arc(x, y, r, 0, Math.PI * 2);
  }
  return { leaves, tips };
});

export function drawTree(ctx: CanvasRenderingContext2D, time: number, phase: string) {
  const tree = trees[phase];
  ctx.save();
  ctx.translate(tree.x, tree.y);
  ctx.strokeStyle = tree.wood;
  ctx.lineCap = "round";

  // The left side catches a gust first. The trunk barely flexes while the
  // outer branches spring back independently after the gust passes.
  const gust = (t: number) => 0.2 + 0.75 * Math.sin(1.6 * t) + 0.28 * Math.sin(2.8 * t + 0.8);
  const wind = gust(time);
  const left = -11 + 1.6 * wind;
  const right = 6 + 1.2 * wind;
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(-1, -2);
  ctx.quadraticCurveTo(-3, -16, left, -25);
  ctx.stroke();
  ctx.lineWidth = 2.7;
  ctx.beginPath();
  ctx.moveTo(3, -2);
  ctx.quadraticCurveTo(7, -12, right, -24);
  ctx.stroke();

  for (const [i, [fork, x, h, tx, th, , light]] of boughs.entries()) {
    const breeze = gust(time - tx * 0.006 - 0.17);
    const bend = breeze * (th / 79) * 11;
    const flutter = Math.sin(time * 4.2 + i * 1.3);
    const endX = tx + bend + 1.6 * flutter;
    const endY = -th + breeze * tx * 0.055 + 0.7 * flutter;
    ctx.beginPath();
    ctx.moveTo(fork ? right : left, fork ? -24 : -25);
    ctx.quadraticCurveTo(x + wind * 2.5, -h, endX, endY);
    ctx.stroke();

    ctx.save();
    ctx.translate(endX, endY);
    ctx.rotate(0.13 * breeze + 0.04 * flutter);
    ctx.fillStyle = tree.leaves[light];
    ctx.fill(crowns[i].leaves);
    ctx.fillStyle = tree.leaves[light + 1];
    ctx.fill(crowns[i].tips);
    ctx.restore();
  }
  ctx.restore();
}
