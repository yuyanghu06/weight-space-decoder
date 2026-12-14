"""Collect synchronized front and wrist images before offline SO-101 commands."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .general_layouts import GROUPS, scene, seed_for, task_for

ROOT = Path(".runs/vla/data")
INITIAL = Path(".runs/vla/initial")
LABELS = Path(".runs/general/data")
SIZE = 128


class Cameras:
    """Reuse a renderer across layouts sharing the same meshes and textures."""

    def __init__(self, sim):
        import mujoco

        self.mj = mujoco
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:] = 0  # Hide collision proxies.
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.renderer = mujoco.Renderer(sim.model, height=SIZE, width=SIZE)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.renderer.close()

    def _view(self, sim, name):
        self.camera.fixedcamid = sim.model.camera(name).id
        self.mj.mjv_updateScene(
            sim.model,
            sim.data,
            self.options,
            None,
            self.camera,
            self.mj.mjtCatBit.mjCAT_ALL.value,
            self.renderer.scene,
        )
        return self.renderer.render().copy()

    def read(self, sim):
        """Read both RGB views from the current physics state without stepping."""
        return self._view(sim, "front"), self._view(sim, "wrist_cam")


def record(
    sim, cameras, actions, index, command, description, *, settle=0, initial_only=False,
    dense=False,
):
    """Replay every command. Sample the observation just before actions[t].

    Joint state and the original task description are for offline analysis.
    Some descriptions contain numeric layout hints, so keep both out of training
    inputs for an image-and-command policy.
    """
    actions = np.asarray(actions, dtype=np.float64)
    steps = np.arange(len(actions), dtype=np.int32)
    if not dense:
        steps = steps[(steps == 0) | (steps % 10 == index % 10)]
    if initial_only:
        steps = steps[:1]
    front = np.empty((len(steps), SIZE, SIZE, 3), dtype=np.uint8)
    wrist = np.empty_like(front)
    state = np.empty((len(steps), 6), dtype=np.float32)
    sample = 0
    for t, action in enumerate(actions):
        if sample < len(steps) and t == steps[sample]:
            front[sample], wrist[sample] = cameras.read(sim)
            state[sample] = sim.state
            sample += 1
        if initial_only:
            break
        sim.step(action)
    episode = {
        "front": front,
        "wrist": wrist,
        "steps": steps,
        "actions": actions,
        "initial": state[0].copy(),
        "state": state,
        "command": command,
        "description": description,
    }
    if not initial_only:
        for _ in range(settle):
            sim.step(actions[-1])
        episode["success"] = bool(sim.metrics()["success"])
    return episode


def save(path, episode):
    """Publish only complete episodes so a stopped collection can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez(stream, **episode)
    pending.replace(path)


def _labels(group, split):
    """Read only the six commands per turn. Never load the old controller or its inputs."""
    label_path = LABELS / f"{group}.npz"
    if split == "train" and label_path.exists():
        with np.load(label_path) as archive:
            return archive["y"].reshape(int(archive["count"]), -1, 6)
    return None


def episodes(group, split, indices, *, dense=False, initial_only=False, paired=False,
             reverse=False):
    """Replay a stream of demonstrations, keeping only one pair of videos in memory."""
    from . import vla_boxes, vla_contrast

    labels = _labels(group, split)
    cameras = None
    with ExitStack() as stack:
        for index in indices:
            if group == "sort_boxes":
                task = vla_boxes.task_for(split, index)
                world = vla_boxes.simulation(task, task["seed"])
            else:
                task = task_for(group, split, index)
                world = scene(task, seed_for(group, split, index))
            with world as sim:
                if cameras is None:
                    cameras = stack.enter_context(Cameras(sim))
                if labels is not None and index < len(labels):
                    actions = labels[index]
                else:
                    actions = list(sim.expert_targets())
                if reverse:
                    actions = vla_contrast.reverse_actions(actions, task["colors"])
                data = record(
                    sim, cameras, actions, index, task["command"], task["capability_description"],
                    settle=30 if group == "sort_boxes" else 450 - len(actions),
                    initial_only=initial_only, dense=dense,
                )
                if paired:
                    data["order"] = list(task["colors"])
                    if reverse:
                        data["order"].reverse()
                        data["success"] = vla_contrast.completed(sim.metrics(), data["order"])
                yield index, data


def collect(group, split, start, count, root=None, initial_only=False):
    """Write one file per layout. The existing training archives supply actions only."""
    if root is None:
        root = INITIAL if initial_only else ROOT

    written = successes = 0
    paths = {i: root / f"{group}-{split}-{i:05d}.npz" for i in range(start, start + count)}
    missing = [i for i, path in paths.items() if not path.exists()]
    for index, episode in episodes(group, split, missing, initial_only=initial_only):
        save(paths[index], episode)
        written += 1
        if not initial_only:
            successes += episode["success"]
        if written % (64 if initial_only else 8) == 0:
            print(group, split, "through", index, flush=True)
    result = "initial images only" if initial_only else f"{successes} successful"
    print(group, split, "saved", written, result, "skipped", count - written, flush=True)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--split", choices=("train", "guard", "test"), default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--initial-only", action="store_true",
        help="Save only the initial views and action labels, without replay or scoring.",
    )
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("Expected a nonnegative start and a positive count")
    groups = dict.fromkeys(args.groups)
    params = args.split, args.start, args.count, args.root, args.initial_only
    if args.workers == 1:
        for group in groups:
            collect(group, *params)
    else:
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
            jobs = [pool.submit(collect, group, *params) for group in groups]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
