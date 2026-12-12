type Palette = {
  coat: string;
  light: string;
  shade: string;
  hoof: string;
  spots: string;
  shadow: string;
  birds: string;
};

const palettes: Record<string, Palette> = {
  dawn: {
    coat: "#59534b", light: "#786a5a", shade: "#484542", hoof: "#393a37",
    spots: "#a59778", shadow: "rgba(38, 40, 35, 0.26)", birds: "#504f56",
  },
  day: {
    coat: "#56514b", light: "#776958", shade: "#45433e", hoof: "#34342e",
    spots: "#ad9a77", shadow: "rgba(40, 43, 31, 0.29)", birds: "#4d545d",
  },
  dusk: {
    coat: "#514942", light: "#776354", shade: "#41403e", hoof: "#343332",
    spots: "#a48a6d", shadow: "rgba(31, 32, 29, 0.32)", birds: "#514750",
  },
  night: {
    coat: "#394044", light: "#4e5250", shade: "#2d3439", hoof: "#292e32",
    spots: "#616359", shadow: "rgba(20, 26, 31, 0.39)", birds: "#454a53",
  },
};

const body = new Path2D(
  "M -36 -50 C -35 -58 -26 -62 -16 -60 C -5 -59 5 -58 13 -60 " +
  "C 21 -63 28 -58 28 -49 C 29 -41 26 -37 20 -34 " +
  "C 11 -33 5 -37 -3 -36 C -13 -34 -22 -33 -28 -37 C -34 -40 -37 -44 -36 -50 Z",
);
const tail = new Path2D(
  "M -31 -54 C -37 -58 -42 -55 -45 -49 C -43 -48 -39 -47 -33 -50 Z",
);
const head = new Path2D(
  "M -8 -3 C -8 -7 -4 -9 1 -8 C 6 -7 8 -4 12 -2 " +
  "L 17 0 C 19 2 17 5 13 6 L 6 6 C 2 8 -4 6 -6 3 Z",
);
const ear = new Path2D(
  "M -5 -5 C -10 -7 -14 -11 -15 -17 C -10 -18 -4 -13 -2 -7 Z",
);
const fawnSpots = [
  [-26, -54, 1.6], [-19, -55, 1.7], [-11, -53, 1.9], [-2, -54, 1.6],
  [-25, -48, 1.4], [-16, -47, 1.6], [-7, -46, 1.3], [2, -48, 1.4],
];

function oval(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, width: number, height: number,
) {
  ctx.beginPath();
  ctx.ellipse(x, y, width, height, 0, 0, 2 * Math.PI);
  ctx.fill();
}

function leg(
  ctx: CanvasRenderingContext2D, x: number, hind: boolean, step: number, lift: number,
) {
  const knee = x + (hind ? 5 : -2) + step * 0.38;
  const foot = x + (hind ? -3 : 1) + step;
  const sole = -lift;
  ctx.beginPath();
  ctx.moveTo(x - (hind ? 7 : 4), -48);
  ctx.bezierCurveTo(x - 5, -36, knee - 2, -31, knee - 2, -23);
  ctx.lineTo(foot - 1.5, sole - 4);
  ctx.lineTo(foot - 2, sole);
  ctx.lineTo(foot + 2.5, sole);
  ctx.lineTo(foot + 2.8, sole - 4);
  ctx.lineTo(knee + 2.4, -24);
  ctx.bezierCurveTo(knee + 4, -31, x + 5, -38, x + (hind ? 8 : 4), -46);
  ctx.closePath();
  ctx.fill();
}

function deer(
  ctx: CanvasRenderingContext2D, time: number, colors: Palette,
  x: number, y: number, scale: number, direction: number, fawn: boolean,
) {
  const strideCycle = (time + (fawn ? 5.4 : 0.7)) % 12;
  const takingStep = Math.min(1, Math.max(0, strideCycle - 10.4) / 0.95);
  const step = -5 * Math.sin(2 * Math.PI * takingStep);
  const lift = 4 * Math.sin(Math.PI * takingStep);
  const breathing = 0.42 * Math.sin(time * 2.3 + x);
  const listen = Math.pow(0.5 + 0.5 * Math.sin(time * 0.51 + x), 11);
  const neckAngle = 0.94 + 0.10 * Math.sin(time * 1.1 + x) - 0.72 * listen;
  const crownX = 21 + (fawn ? 24 : 31) * Math.cos(neckAngle);
  const crownY = -41 + 34 * Math.sin(neckAngle) + breathing;

  ctx.save();
  ctx.translate(x + 1.7 * Math.sin(time * 0.37 + x), y);
  ctx.scale(scale * direction, scale);
  ctx.fillStyle = colors.shadow;
  oval(ctx, -3, -1.5, 38, 4);
  ctx.globalAlpha *= 0.91;

  ctx.fillStyle = colors.shade;
  leg(ctx, -21, true, -4, 2);
  leg(ctx, 12, false, 4, 2);
  ctx.fillStyle = colors.coat;
  leg(ctx, -28, true, 0, 0);
  leg(ctx, 21, false, step, lift);

  ctx.save();
  ctx.translate(0, breathing);
  ctx.fillStyle = colors.shade;
  ctx.fill(tail);
  const coat = ctx.createLinearGradient(0, -61, 5, -33);
  coat.addColorStop(0, colors.light);
  coat.addColorStop(0.54, colors.coat);
  coat.addColorStop(1, colors.shade);
  ctx.fillStyle = coat;
  ctx.fill(body);
  if (fawn) {
    ctx.fillStyle = colors.spots;
    for (const [sx, sy, radius] of fawnSpots) oval(ctx, sx, sy, radius, 1);
  }
  ctx.restore();

  ctx.fillStyle = colors.coat;
  ctx.beginPath();
  ctx.moveTo(13, -56 + breathing);
  ctx.bezierCurveTo(25, -58, crownX - 9, crownY - 12, crownX + 2, crownY - 5);
  ctx.lineTo(crownX + 2, crownY + 3);
  ctx.bezierCurveTo(crownX - 8, crownY + 8, 24, -33, 18, -35);
  ctx.bezierCurveTo(13, -38, 9, -49, 13, -56 + breathing);
  ctx.fill();

  ctx.translate(crownX, crownY);
  ctx.rotate(0.65 * neckAngle - 0.39 * listen + 0.08 * Math.sin(time * 2.9 + x));
  ctx.fillStyle = colors.shade;
  ctx.save();
  ctx.rotate(-0.34);
  ctx.fill(ear);
  ctx.restore();
  ctx.fillStyle = colors.light;
  ctx.save();
  ctx.rotate(0.16 * Math.sin(time * 2.2 + x) + 0.13 * listen);
  ctx.fill(ear);
  ctx.restore();
  ctx.fillStyle = colors.coat;
  ctx.fill(head);
  ctx.fillStyle = colors.hoof;
  oval(ctx, 15.6, 2.5, 2.5, 2);
  oval(ctx, 0.7, -4, 1.15, 0.9);
  ctx.restore();
}

function bird(
  ctx: CanvasRenderingContext2D, time: number, colors: Palette,
  speed: number, offset: number, altitude: number, scale: number,
) {
  const duration = 49;
  const elapsed = (time + offset) % duration;
  const x = 245 + elapsed * speed;
  const y = altitude + 5 * Math.sin(elapsed * 0.29) + 1.5 * Math.sin(elapsed * 0.78);
  const flap = Math.pow(0.5 + 0.5 * Math.sin(elapsed * 0.7 + offset), 5);
  const beat = Math.sin(elapsed * 16 + offset) * flap;
  const leftTip = -2.2 + 5.2 * beat;
  const rightTip = -2.7 + 4.6 * beat;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(0.16 * Math.sin(elapsed * 0.43 + offset));
  ctx.scale(scale, scale);
  ctx.globalAlpha *= 0.59 * Math.min(1, elapsed / 3, (duration - elapsed) / 3);
  ctx.fillStyle = colors.birds;
  ctx.beginPath();
  ctx.moveTo(-0.65, -0.55);
  ctx.quadraticCurveTo(-3.8, -2.9 + beat * 2, -10, leftTip);
  ctx.quadraticCurveTo(-6.3, leftTip + 1.7, -2.5, 1.15);
  ctx.quadraticCurveTo(-0.8, 1.2, -1.2, 3.1);
  ctx.lineTo(0.9, 2.8);
  ctx.quadraticCurveTo(1.1, 1.1, 2.7, 0.65);
  ctx.quadraticCurveTo(5.9, rightTip + 1.5, 9, rightTip);
  ctx.quadraticCurveTo(5, -3.8 + beat * 2, 1.1, -0.65);
  ctx.quadraticCurveTo(0.4, -1.7, -0.65, -0.55);
  ctx.fill();
  ctx.restore();
}

export function drawWildlife(ctx: CanvasRenderingContext2D, time: number, phase: string) {
  const colors = palettes[phase] ?? palettes.day;
  bird(ctx, time, colors, 7.2, 5, 225, 1);
  bird(ctx, time, colors, 7.2, 1, 243, 0.78);
  bird(ctx, time, colors, 7.2, 8, 252, 0.68);
  deer(ctx, time, colors, 1147, 879, 1, 1, false);
  deer(ctx, time + 4.1, colors, 1255, 871, 0.61, -1, true);
}
