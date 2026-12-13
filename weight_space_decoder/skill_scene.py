"""Shared simulation contract for the seven additional SO-101 movement families."""

from importlib import import_module
import xml.etree.ElementTree as ET

import numpy as np

from .so101 import HOME, JOINTS, LIMITS, SO101Sim, _scene
from .synthetic_scene import FPS, SyntheticScene

BEHAVIORS = ("stack", "sort", "push", "pull", "rotate", "drawer", "tool")


def family(behavior):
    if behavior not in BEHAVIORS:
        raise ValueError(f"Unknown behavior {behavior!r}")
    return import_module(f".skill_{behavior}", __package__)


class SkillScene(SO101Sim):
    """Build a tabletop once, then reset the same model for independent starts."""

    horizon = 150
    _pose = SyntheticScene._pose
    wrist_image = SyntheticScene.wrist_image

    def __init__(self, task, seed):
        import mujoco

        self.mj = mujoco
        self.task = task
        self.fps = FPS
        self.renderer = None
        root = ET.fromstring(_scene("red" if task.get("table") == "checker" else "purple"))
        world = root.find("worldbody")
        for name in ("block", "slot"):
            world.remove(world.find(f"body[@name='{name}']"))
        self.build(world)
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        if (tuple(self.model.joint(i).name for i in range(6)) != JOINTS
                or tuple(self.model.actuator(i).name for i in range(self.model.nu)) != JOINTS
                or not np.array_equal(self.model.actuator_ctrlrange, LIMITS)):
            raise ValueError("Expected the standard six SO-101 controls")
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.reset_episode(seed)

    def reset_episode(self, seed):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.initial_rad = np.asarray(HOME) + self.rng.uniform(-.02, .02, len(JOINTS))
        self.reset(self.initial_rad)
        self.randomize()
        self.mj.mj_forward(self.model, self.data)

    def expert_targets(self):
        """Ease between expert waypoints, then leave time for objects to settle."""
        previous = self.initial_rad
        segments = []
        for count, target in self.path():
            if count < 1:
                raise ValueError("Each waypoint needs at least one command")
            blend = (1 - np.cos(np.linspace(0, np.pi, count + 1)[1:]))[:, None] / 2
            segments.append(previous + blend * (target - previous))
            previous = target
        actions = np.concatenate(segments)
        if len(actions) > self.horizon:
            raise ValueError("Trajectory exceeds the allotted frame count")
        return np.pad(actions, ((0, self.horizon - len(actions)), (0, 0)), mode="edge")
