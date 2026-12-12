"""Render one SO-101 run or compare --hold and --place from verified run folders."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from weight_space_decoder.so101 import JOINTS, SO101Sim, START


HEADER = 96
HEIGHT = 768
TITLES = {"hold": "Hold the cube", "place": "Place the cube in the tray"}


def load(folder, skill):
    record = json.loads((folder / "targets.json").read_text())
    if record["metrics"] != json.loads((folder / "replay.json").read_text()):
        raise ValueError(f"{folder} replay disagrees with the original policy run")
    if tuple(record["joint_names"]) != JOINTS or len(record["targets_rad"]) != 150:
        raise ValueError("Expected 150 targets in SO-101 joint order")
    if record["fps"] != 30 or record["scene"] != "red":
        raise ValueError("This demo uses the 30 Hz red-cube scene")
    log = (folder / "generation.log").read_text().strip()
    if log and json.loads(log)["matched_task"] != "sim-" + skill:
        raise ValueError(f"{folder} was generated for a different task")
    return record


def camera():
    # The policy observes the wrist. The replay uses a fixed spectator view.
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.16, -0.05, 0.10]
    cam.azimuth, cam.elevation, cam.distance = 120, -28, 0.56
    return cam


def font(size, bold=False):
    face = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if face.is_file():
        return ImageFont.truetype(str(face), size, index=int(bold))
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def held(sim, start):
    return sim.hold_seconds >= 1 and np.linalg.norm(sim.data.qpos[6:8] - start) <= 0.04


class Panel:
    def __init__(self, stack, skill, record, width):
        self.skill = skill
        self.record = record
        self.start = np.array(record.get("cube_xy_m", START[:2]))
        self.sim = stack.enter_context(
            SO101Sim(
                fps=record["fps"],
                scene=record["scene"],
                initial_rad=record["initial_rad"],
                cube_xy_m=self.start,
            )
        )
        # Style only the spectator's view. The policy already saw the original wrist images.
        model = self.sim.model
        checks = model.texture("mat").data.reshape(-1, 3)
        light = checks[:, 0] > 127
        checks[light], checks[~light] = (116, 131, 142), (93, 108, 119)
        model.texture(0).data[:] = (43, 55, 64)
        model.geom_rgba[model.geom_bodyid == model.body("slot").id, :3] = (
            0.56,
            0.12,
            0.16,
        )
        model.geom("cube").rgba[:3] = 1.0, 0.20, 0.09
        visual = model.vis
        visual.global_.offwidth, visual.global_.offheight = width, HEIGHT
        visual.quality.offsamples = 4
        visual.quality.shadowsize = 2048
        visual.headlight.ambient[:] = 0.46
        self.renderer = stack.enter_context(
            mj.Renderer(model, height=HEIGHT, width=width)
        )
        self.options = mj.MjvOption()
        self.options.geomgroup[3:] = 0
        self.camera = camera()
        self.width = width
        self.bar = Image.new("RGB", (width, HEADER), "#141B22")
        draw = ImageDraw.Draw(self.bar)
        draw.text(
            (30, 16),
            "SmolVLA   /   SO-101 SIMULATION",
            font=font(16, True),
            fill="#B3C2CF",
            anchor="lt",
        )
        draw.text(
            (29, 44), TITLES[skill], font=font(35, True), fill="white", anchor="lt"
        )
        self.status = font(23, True)

    def frame(self, index):
        self.sim.step(self.record["targets_rad"][index])
        self.renderer.update_scene(
            self.sim.data, camera=self.camera, scene_option=self.options
        )
        metrics = self.sim.metrics()
        height = max(0.0, 100 * (metrics["cube_xyz_m"][2] - START[2]))
        text, color = f"{height:.1f} cm lift", "#FFCF4E"
        if self.skill == "hold" and held(self.sim, self.start):
            text, color = f"Held for {self.sim.hold_seconds:.1f} s", "#79E6BA"
        elif self.skill == "place" and metrics["success"]:
            text, color = "Placed in tray", "#79E6BA"
        bar = self.bar.copy()
        ImageDraw.Draw(bar).text(
            (self.width - 30, 56), text, font=self.status, fill=color, anchor="rm"
        )
        return np.vstack((np.asarray(bar), self.renderer.render()))

    def verify(self):
        metrics = self.sim.metrics()
        if metrics != self.record["metrics"]:
            raise ValueError(f"{self.skill} rendering changed the physics outcome")
        success = (
            held(self.sim, self.start) if self.skill == "hold" else metrics["success"]
        )
        print(
            f"{TITLES[self.skill]} — {'success' if success else 'incomplete'}. "
            f"Peak lift {100 * metrics['peak_lift_m']:.2f} cm. Replay matched."
        )


def render(runs, output):
    if len(runs) == 2:
        left, right = runs.values()
        for key in (
            "command",
            "initial_rad",
            "cube_xy_m",
            "seed",
            "fixed_noise",
            "profile",
            "num_steps",
            "replan",
            "draws",
        ):
            if left.get(key) != right.get(key):
                raise ValueError(f"The two runs differ in {key}")
    width = HEIGHT if len(runs) == 2 else HEIGHT + HEADER
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        panels = [Panel(stack, skill, record, width) for skill, record in runs.items()]
        video = stack.enter_context(
            av.open(str(output), "w", options={"movflags": "+faststart"})
        )
        stream = video.add_stream("libx264", rate=30)
        stream.width, stream.height = len(panels) * width, HEIGHT + HEADER
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "16", "preset": "veryfast", "threads": "3"}
        for i in range(150):
            pixels = np.hstack([panel.frame(i) for panel in panels])
            if len(panels) == 2:
                pixels[:, width - 2 : width + 2] = (20, 27, 34)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
        for panel in panels:
            panel.verify()
    with av.open(str(output)) as video:
        if sum(1 for _ in video.decode(video=0)) != 150:
            raise ValueError("Incomplete replay video")
    print(f"Video saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hold", type=Path, help="Run folder for the hold adapter")
    parser.add_argument(
        "--place", type=Path, help="Run folder for the placement adapter"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {
        skill: load(folder, skill)
        for skill, folder in (("hold", args.hold), ("place", args.place))
        if folder
    }
    if not runs:
        parser.error("Supply --hold, --place or both")
    render(runs, args.output)


if __name__ == "__main__":
    main()
