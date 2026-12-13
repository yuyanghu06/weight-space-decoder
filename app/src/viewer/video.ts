import { BufferTarget, canEncodeVideo, CanvasSource, Mp4OutputFormat, Output } from "mediabunny";
import type { OrthographicCamera } from "three";
import type { Trace } from "./index";
import { loadScene } from "./scene";

// Render the saved poses independently of the visible player and its wall clock.
// The camera is a snapshot of the user's framing at the instant they clicked.
export async function encodeReplay(
  trace: Trace, camera: OrthographicCamera, progress: (percent: number) => void,
) {
  const aspect = (camera.right - camera.left) / (camera.top - camera.bottom);
  const even = (pixels: number) => 2 * Math.round(pixels / 2);
  const height = even(Math.min(1080, 1920 / aspect));
  const width = even(height * aspect);
  const frameRate = trace.fps;
  const bitrate = 6_000_000;
  if (!await canEncodeVideo("avc", { width, height, frameRate, bitrate })) {
    throw new Error("This device doesn't support H.264 video export.");
  }
  const { renderer, scene, poseAt, dispose } = await loadScene(trace, true);
  const output = new Output({
    format: new Mp4OutputFormat({ fastStart: "in-memory" }),
    target: new BufferTarget(),
  });
  try {
    renderer.setSize(width, height, false);
    const source = new CanvasSource(renderer.domElement, { codec: "avc", bitrate, keyFrameInterval: 2 });
    output.addVideoTrack(source, { frameRate });
    await output.start();
    // The trace includes both endpoints of each interval. Keep the same
    // duration as the player, including its first and final pose.
    const count = trace.frames.length - 1;
    let percent = 0;
    for (let i = 0; i < count; i++) {
      poseAt(i * count / Math.max(1, count - 1));
      renderer.render(scene, camera);
      await source.add(i / frameRate, 1 / frameRate);
      const next = Math.floor(100 * (i + 1) / count);
      if (next !== percent) progress(percent = next);
    }
    source.close();
    await output.finalize();
    return output.target.buffer!;
  } catch (error) {
    await output.cancel();
    throw error;
  } finally {
    dispose();
    renderer.forceContextLoss();
  }
}
