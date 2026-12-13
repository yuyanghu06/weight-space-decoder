"""Continuous three-pick sorting probes, kept separate from the two-pick training scenes."""

from itertools import permutations
import xml.etree.ElementTree as ET

import numpy as np

from .skill_sort import CUBE, FLOOR, PAD, Scene as SortScene
from .synthetic_scene import JAWS, _rgba, _table_xy, _vector


def tasks():
    """Each of the six possible pickup orders has a different color and pad layout."""
    slots = {"left": -.29, "middle": .04, "right": .37}
    palettes = (
        ("red", "blue", "yellow"), ("green", "orange", "purple"),
        ("pink", "green", "blue"), ("blue", "yellow", "red"),
        ("purple", "red", "orange"), ("yellow", "pink", "green"),
    )
    rows = []
    for i, (order, colors) in enumerate(zip(permutations(slots), palettes, strict=True)):
        side = 1 if i % 2 == 0 else -1
        if side == 1:
            pads = ("left", "inner right", "outer right")
        else:
            pads = ("right", "inner left", "outer left")
        a, b, c = colors
        start = f"the {a} cube from the {order[0]}, the {b} cube from the {order[1]}, and the {c} cube from the {order[2]}"
        end = f"The {a} pad is on the {pads[0]}, the {b} pad on the {pads[1]}, and the {c} pad on the {pads[2]}."
        rows.append(dict(
            id=f"sort-three-{a}-{b}-{c}", behavior="sort_three", table="plain",
            command=f"Move {start} onto matching pads in that order. {end}",
            capability_description=f"A model that can sort three cubes onto matching pads, picking up {start} in that order. {end}",
            colors=list(colors), start_pan=[slots[name] for name in order],
            start_radius=[.203, .211, .207], goal_pan=[-.90 * side, .90 * side, 1.51 * side],
            goal_radius=[.201, .210, .203],
        ))
    return rows


class Scene(SortScene):
    """Use the ordinary sorting path once per cube without resetting the world."""

    horizon = 450

    def build(self, world):
        self.starts, self.goals = [], []
        for i, color in enumerate(self.task["colors"]):
            start = _table_xy(self.task["start_pan"][i], self.task["start_radius"][i])
            goal = _table_xy(self.task["goal_pan"][i], self.task["goal_radius"][i])
            self.starts.append(start)
            self.goals.append(goal)
            body = ET.SubElement(world, "body", name=f"cube_{i}", pos=_vector((*start, CUBE)))
            ET.SubElement(body, "freejoint", name=f"free_{i}")
            ET.SubElement(body, "geom", name=f"cube_{i}", type="box", size=_vector([CUBE] * 3),
                          rgba=_rgba(color), mass=".024", condim="6", friction="1.6 .008 .0006")
            pad = ET.SubElement(world, "body", name=f"pad_{i}", pos=_vector((*goal, FLOOR / 2)))
            ET.SubElement(pad, "geom", type="box", size=_vector((PAD, PAD, FLOOR / 2)), rgba=_rgba(color))

    def randomize(self):
        self.start_xy = np.array(self.starts) + self.rng.uniform(-.0015, .0015, (3, 2))
        self.cubes = [self.data.joint(f"free_{i}") for i in range(3)]
        for i, cube in enumerate(self.cubes):
            cube.qpos[:3] = [*self.start_xy[i], CUBE]
            yaw = -self.task["start_pan"][i] + self.rng.uniform(-.06, .06)
            cube.qpos[3:] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        self.geom_index = {self.model.geom(f"cube_{i}").id: i for i in range(3)}
        self.jaws = {self.model.body(jaw).id for jaw in JAWS}
        self.pads = [self.model.body(f"pad_{i}").id for i in range(3)]
        self.lifted_at = [None] * 3
        self.grasped = [False] * 3
        self.peak = [0.] * 3
        self.settled = [0] * 3

    def _measure(self):
        # Keep the original grasp, lift, containment and stability requirements for each cube.
        contacts = [set() for _ in self.cubes]
        for a, b in self.data.contact.geom:
            if a in self.geom_index:
                contacts[self.geom_index[a]].add(self.model.geom_bodyid[b])
            if b in self.geom_index:
                contacts[self.geom_index[b]].add(self.model.geom_bodyid[a])
        for i, cube in enumerate(self.cubes):
            lift = float(cube.qpos[2] - CUBE)
            self.peak[i] = max(self.peak[i], lift)
            if self.jaws <= contacts[i]:
                self.grasped[i] = True
                if lift >= .03 and self.lifted_at[i] is None:
                    self.lifted_at[i] = self.frames
            stable = (self.lifted_at[i] is not None and contacts[i] == {self.pads[i]}
                      and np.max(abs(cube.qpos[:2] - self.goals[i])) + np.sqrt(3) * CUBE < PAD
                      and abs(lift - FLOOR) < .003 and np.linalg.norm(cube.qvel[:3]) < .01
                      and np.linalg.norm(cube.qvel[3:]) < .1)
            self.settled[i] = self.settled[i] + 1 if stable else 0

    def metrics(self):
        result = super().metrics()
        first, second, third = self.lifted_at
        ordered = None not in self.lifted_at and first < second < third
        result["lifted_in_order"] = ordered
        result["success"] = ordered and all(row["success"] for row in result["objects"])
        return result
