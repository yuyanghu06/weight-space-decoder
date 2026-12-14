"""Collect color-matched box demonstrations with the standard front and wrist cameras."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import sorting_physics
from .skill_scene import SkillScene
from .so101 import HOME
from .sorting_layouts import layout
from .sorting_motor import _demonstration
from .synthetic_scene import FRAMES, JAWS, _vector


def task_for(split, index):
    """Use the original box generator's validation stream for the shared guard split."""
    task = layout("validation" if split == "guard" else split, index)
    task.update(
        behavior="sort_boxes",
        command="Sort the items into boxes by color.",
        capability_description="A model that can sort multiple items into boxes by color.",
    )
    return task


class _BoxScene(SkillScene):
    """Full arm meshes and cameras, with the same bin contacts and scores as sorting_physics."""

    _inside = sorting_physics.Scene._inside
    _measure = sorting_physics.Scene._measure
    metrics = sorting_physics.Scene.metrics

    def build(self, world):
        # Bring just the physical props into the ordinary SO-101 world. Its
        # original arm, camera mount and lights stay visible in both views.
        props = ET.fromstring(sorting_physics._xml(self.task)).find("worldbody")
        for body in props.findall("body"):
            if body.get("name").startswith(("item_", "bin_")):
                world.append(body)
        world.find("light").set("diffuse", _vector([0.7 * self.task["light"]] * 3))
        self.horizon = FRAMES * len(self.task["items"])

    def reset_episode(self, seed):
        # The box generator already samples all positions and rotations in the layout.
        self.seed = seed
        self.initial_rad = np.asarray(HOME)
        self.reset(self.initial_rad)
        count = len(self.task["items"])
        self.items = [self.data.joint(f"free_{i}") for i in range(count)]
        self.geom_index = {self.model.geom(f"item_{i}").id: i for i in range(count)}
        self.jaws = {self.model.body(jaw).id for jaw in JAWS}
        boxes = self.task["boxes"]
        self.floors = {self.model.geom(f"floor_{i}").id: i for i in range(len(boxes))}
        colors = {tuple(box["rgb"]): i for i, box in enumerate(boxes)}
        self.targets = [colors[tuple(item["rgb"])] for item in self.task["items"]]
        self.half = np.array([item["half"] for item in self.task["items"]])
        self.grasped = [False] * count
        self.lifted_at = [None] * count
        self.peak = [0.0] * count
        self.bins = [None] * count
        self.settled = [0] * count

    def expert_targets(self):
        """Offline labels only. Pick from positive to negative y, returning home each time."""
        paths = []
        for i in sorted(range(len(self.items)), key=lambda j: -self.items[j].qpos[1]):
            start = self.items[i].qpos[:2].copy()
            goal = np.asarray(self.task["boxes"][self.targets[i]]["xy"])
            paths.append(_demonstration(self, start, goal, self.initial_rad))
        return np.concatenate(paths)


def simulation(task, seed):
    """Construct the same two-camera scene for either collection or policy playback."""
    return _BoxScene(task, seed)


def collect(output, split, start, count):
    from .vla_data import Cameras, record, save

    output.mkdir(parents=True, exist_ok=True)
    for index in range(start, start + count):
        task = task_for(split, index)
        path = output / f"sort_boxes-{split}-{index:05d}.npz"
        with simulation(task, task["seed"]) as sim, Cameras(sim) as cameras:
            episode = record(
                sim,
                cameras,
                sim.expert_targets(),
                index,
                task["command"],
                task["capability_description"],
                settle=30,
            )
        save(path, episode)
        print(path, len(episode["actions"]), "commands", bool(episode["success"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".runs/vla/data"))
    parser.add_argument("--split", choices=("train", "guard", "test"), default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=8)
    collect(**vars(parser.parse_args()))
