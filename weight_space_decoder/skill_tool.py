"""Pick up a free plunger and use its tip to press a recessed spring button."""

from itertools import product
import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import JAWS, _rgba, _table_xy, _vector


def tasks():
    rows = []
    choices = product(("left", "right"), ("near", "far"), ("short", "long"),
                      ("left", "right"), ("near", "far"), ("low", "raised"))
    for origin, reach, stem, side, depth, panel in choices:
        handle = "orange" if stem == "short" else "blue"
        button = "red" if panel == "low" else "green"
        tool = f"the {stem} {handle} plunger from the {reach} {origin} stand"
        goal = f"the recessed {button} button on the {panel} panel at the {depth} {side}"
        rows.append(dict(
            id=f"tool-{stem}-{reach}-{origin}-{panel}-{depth}-{side}", behavior="tool",
            command=f"Lift {tool} and use its tip to press and hold {goal}.",
            capability_description=f"A model that can pick up {tool} and hold down {goal} with its tip.",
            table="checker" if reach == "far" else "plain", color=handle, button_color=button,
            start_pan=-.10 if origin == "left" else .10, start_radius=.181 if reach == "near" else .207,
            pan=-.72 if side == "left" else .72, radius=.177 if depth == "near" else .206,
            stem=.017 if stem == "short" else .024, height=.019 if panel == "low" else .027,
        ))
    return rows


class Scene(SkillScene):
    def build(self, world):
        task = self.task
        stem, height = task["stem"], task["height"]
        self.handle_z = .012 + stem + .001
        tool = ET.SubElement(world, "body", name="plunger", pos=_vector((.23, 0, self.handle_z)))
        ET.SubElement(tool, "freejoint", name="tool")
        ET.SubElement(tool, "geom", name="handle", type="box", size=".014 .015 .012",
                      rgba=_rgba(task["color"]), mass=".018", condim="6")
        half = (stem - .005) / 2
        ET.SubElement(tool, "geom", name="shaft", type="cylinder", size=_vector((.004, half)),
                      pos=_vector((0, 0, -.012 - half)), rgba=_rgba("gray"), mass=".003")
        ET.SubElement(tool, "geom", name="tip", type="sphere", size=".005",
                      pos=_vector((0, 0, -.012 - stem + .005)), rgba=_rgba("black"), mass=".002")
        # Two supports leave an open gap below the handle for the projecting stem.
        stand = ET.SubElement(world, "body", name="stand")
        half = (stem + .001) / 2
        for y in (-.011, .011):
            ET.SubElement(stand, "geom", type="box", size=_vector((.011, .0025, half)),
                          pos=_vector((0, y, half)), rgba=_rgba("gray"))

        panel = ET.SubElement(world, "body", name="panel")
        half = (height + .003) / 2
        for axis in (0, 1):
            for sign in (-1, 1):
                pos, size = [0, 0, half], [.022, .022, half]
                pos[axis], size[axis] = sign * .019, .003
                ET.SubElement(panel, "geom", type="box", pos=_vector(pos), size=_vector(size),
                              rgba=_rgba("gray"))
        cap = ET.SubElement(panel, "body", name="button", pos=_vector((0, 0, height - .003)))
        # A small preload balances the button's own weight at the upper stop.
        ET.SubElement(cap, "joint", name="press", type="slide", axis="0 0 -1", range="0 .012",
                      stiffness="30", springref="-.004", damping=".65")
        ET.SubElement(cap, "geom", name="cap", type="box", size=".015 .015 .003",
                      mass=".012", rgba=_rgba(task["button_color"]))

    def randomize(self):
        t = self.task
        self.start_pan = t["start_pan"] + self.rng.uniform(-.015, .015)
        self.radius = t["start_radius"] + self.rng.uniform(-.0025, .0025)
        self.pan = t["pan"] + self.rng.uniform(-.01, .01)
        self.goal_radius = t["radius"] + self.rng.uniform(-.002, .002)
        start = _table_xy(self.start_pan, self.radius)
        rotation = [np.cos(self.start_pan / 2), 0, 0, -np.sin(self.start_pan / 2)]
        self.data.joint("tool").qpos[:] = [*start, self.handle_z, *rotation]
        self.model.body("stand").pos[:2] = start
        self.model.body("stand").quat[:] = rotation
        self.model.body("panel").pos[:2] = _table_xy(self.pan, self.goal_radius)
        self.handle, self.cap, self.tip = (self.model.geom(k).id for k in ("handle", "cap", "tip"))
        self.pressed = 0
        self.tip_contact = self.direct = False
        self.max_travel = self.tip_force = 0.

    def path(self):
        # Offset the vertical reference to center the handle between the two jaws.
        start = _table_xy(self.start_pan, self.radius + .0105)
        goal = _table_xy(self.pan, self.goal_radius + .0105)
        lift = np.r_[start, .078]
        reach = np.r_[start, self.handle_z]
        press = np.r_[goal, self.handle_z + self.task["height"] - .010]
        return [
            (18, self._pose(lift, .56)),
            (14, self._pose(reach, .56)),
            (12, self._pose(reach, .055)),
            (18, self._pose(lift, .055)),
            (31, self._pose(np.r_[goal, .078], .055)),
            (19, self._pose(press, .055)),
        ]

    def _measure(self):
        touching = set()
        self.tip_force = 0.
        for i, (a, b) in enumerate(self.data.contact.geom):
            if self.handle in (a, b):
                other = b if a == self.handle else a
                touching.add(self.model.body(self.model.geom_bodyid[other]).name)
            if self.cap in (a, b):
                if self.tip in (a, b):
                    force = np.zeros(6)
                    self.mj.mj_contactForce(self.model, self.data, i, force)
                    self.tip_force += float(force[0])
                else:
                    self.direct = True
        grasp = JAWS <= touching
        self.grasped |= grasp
        lift = float(self.data.body("plunger").xpos[2] - self.handle_z)
        self.peak_lift = max(self.peak_lift, lift)
        self.lifted |= grasp and lift >= .025
        travel = float(self.data.joint("press").qpos[0])
        self.max_travel = max(self.max_travel, travel)
        self.tip_contact |= self.tip_force > 0
        if self.lifted and grasp and self.tip_force >= .05 and travel >= .005:
            self.pressed += 1
        else:
            self.pressed = 0

    def metrics(self):
        return dict(success=self.pressed >= 9 and not self.direct, both_jaws_contact=self.grasped,
                    peak_lift_m=self.peak_lift, tip_contact=self.tip_contact,
                    direct_contact=self.direct, max_travel_m=self.max_travel, tip_force_n=self.tip_force,
                    travel_m=float(self.data.joint("press").qpos[0]), press_seconds=self.pressed / self.fps)
