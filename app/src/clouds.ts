// A low-resolution volume in front of the landscape. The photo and this layer
// share the same soft focus, so the GPU only has to shade the sky at 480 x 320.
const vertex = `#version 300 es
out vec2 uv;
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  uv = vec2(corner.x, 1.0 - corner.y);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

const fragment = `#version 300 es
precision highp float;
uniform highp sampler3D field;
uniform vec2 crop;
uniform float phase;
uniform vec3 shade, sun;
in vec2 uv;
out vec4 result;

// Smooth interpolation between the random values in each 3D cell. Every
// frequency travels a whole number of texture lengths per loop.
float sampleField(vec3 p, float turns) {
  p.x -= 16.0 * phase * turns;
  vec3 f = fract(p);
  return texture(field, (floor(p) + f*f*(3.0 - 2.0*f) + 0.5) / 16.0).r;
}

void main() {
  // Follow the image's object-fit: cover and object-position: 50% 65%.
  vec2 anchor = vec2(0.5, 0.65);
  vec2 sky = (uv - anchor) * crop + anchor;
  float mist = 1.0 - smoothstep(0.40, 0.59, sky.y);
  if (mist <= 0.0) { result = vec4(0); return; }

  vec4 cloud = vec4(0);
  float rise = 0.20 * sin(phase * 25.132741);
  vec3 light = vec3(0.25, -0.38, -0.12);
  for (int i = 0; i < 8; i++) {
    // Farther clouds look smaller and drift more slowly across the sky.
    float depth = (float(i) + 0.5) / 8.0;
    vec2 plane = (sky - vec2(0.5, 0.62)) * (0.85 + depth * 0.42);
    vec3 p = vec3(plane * vec2(4.8, 9.0), depth * 2.1 + rise) + vec3(3.0, 5.0, 1.0);
    float body = sampleField(p, 1.0);
    float mass = body * 0.52
               + sampleField(p * 2.28 + 2.1, 2.0) * 0.27
               + sampleField(p * 4.72 + 6.7, 5.0) * 0.14
               + sampleField(p * 9.60 + 3.2, 10.0) * 0.07;
    float density = smoothstep(0.50, 0.72, mass);
    // The sun lights the billows facing it. Denser material along the light
    // direction casts a soft shadow. Accumulate from front to back.
    float lit = clamp(0.55 + (body - sampleField(p + light, 1.0)) * 2.1, 0.0, 1.0);
    float opacity = (1.0 - cloud.a) * density * 0.54;
    cloud += vec4(mix(shade, sun, lit), 1.0) * opacity;
  }
  result = cloud * (0.78 * mist);
}`;

const lighting: Record<string, number[]> = {
  dawn: [0.38, 0.43, 0.62, 1.0, 0.83, 0.78],
  day: [0.42, 0.56, 0.70, 1.0, 0.99, 0.96],
  dusk: [0.31, 0.27, 0.39, 1.0, 0.64, 0.44],
  night: [0.025, 0.065, 0.15, 0.47, 0.55, 0.72],
};

export function clouds(canvas: HTMLCanvasElement): (timeSeconds: number, dtSeconds: number) => void {
  canvas.width = 480;
  canvas.height = 320;
  const gl = canvas.getContext("webgl2", { depth: false, antialias: false, powerPreference: "low-power" });
  // The photograph remains visible if hardware rendering isn't available.
  if (!gl) return () => {};
  const program = gl.createProgram()!;
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return () => {};
  gl.useProgram(program);

  // A repeatable 4 KiB volume, shared across all depths and scales.
  const noise = new Uint8Array(16 ** 3);
  let seed = 5147;
  for (let i = 0; i < noise.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    noise[i] = seed >>> 24;
  }
  gl.bindTexture(gl.TEXTURE_3D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, 16, 16, 16, 0, gl.RED, gl.UNSIGNED_BYTE, noise);
  const phase = gl.getUniformLocation(program, "phase");
  const crop = gl.getUniformLocation(program, "crop");
  const shade = gl.getUniformLocation(program, "shade");
  const sun = gl.getUniformLocation(program, "sun");
  const palette = () => lighting[canvas.parentElement?.dataset.time ?? "day"];
  const color = [...palette()];
  return (timeSeconds, dtSeconds) => {
    const target = palette();
    const blend = dtSeconds ? 1 - Math.exp(-dtSeconds / 0.6) : 1;
    for (let i = 0; i < color.length; i++) color[i] += (target[i] - color[i]) * blend;
    const aspect = canvas.clientWidth / canvas.clientHeight;
    gl.uniform2f(crop, Math.min(1, aspect / 1.5), Math.min(1, 1.5 / aspect));
    gl.uniform1f(phase, (timeSeconds % 210) / 210);
    gl.uniform3f(shade, color[0], color[1], color[2]);
    gl.uniform3f(sun, color[3], color[4], color[5]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
}
