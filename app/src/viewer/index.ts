/** A visual shape mounted in the movable object or destination's local frame. */
export type ScenePart = {
  body: "block" | "slot";
  type: "box" | "sphere" | "ellipsoid" | "cylinder" | "capsule";
  size: number[];
  pos: number[];
  quat: number[];
  rgba: number[];
};

/** xyz in metres, followed by MuJoCo's scalar-first unit quaternion. */
export type Trace = {
  scene?: {
    table: "checker" | "plain";
    object: string;
    destination: string;
    parts: ScenePart[];
  };
  fps: number;
  frames: Record<string, number[]>[];
  success: boolean | null;
  liftCm: number;
  holdSeconds: number;
  settledSeconds: number;
  clipped: number;
};

export type PlaybackAction = "Play" | "Pause" | "Replay";

export async function mountPreview(
  container: HTMLElement,
  trace: Trace,
  onState: (action: PlaybackAction) => void,
) {
  const { preview } = await import("./replay");
  return preview(container, trace, onState);
}

export async function mountViewer(container: HTMLElement, trace: Trace): Promise<() => void> {
  const { replay } = await import("./replay");
  return replay(container, trace);
}
