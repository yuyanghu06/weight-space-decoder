"""Grasp a rotary selector, turn its white index to a gold mark and let go."""

import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import GRASP_POINT, JAWS, _rgba, _table_xy, _vector


def tasks():
    rows = []
    for i, color in enumerate(("red", "blue", "orange", "green", "purple", "pink", "yellow", "brown")):
        pan = (-.27, -.09, .09, .27)[i % 4]
        side = ("left", "center-left", "center-right", "right")[i % 4]
        reach = "near" if i < 4 else "far"
        for degrees in (30, 60, 90, 120):
            for sign, direction in ((-1, "clockwise"), (1, "counterclockwise")):
                selector = f"the {color} dial on the {reach} {side}"
                rows.append(dict(
                    id=f"rotate-{color}-{degrees}-{direction}", behavior="rotate",
                    command=f"Turn {selector} {degrees} degrees {direction} and release it at the gold mark.",
                    capability_description=(
                        f"A model that can grip {selector}, turn it {degrees} degrees {direction} "
                        "and leave its white pointer aligned with the gold mark."),
                    color=color, table="plain" if i % 2 else "checker", pan=pan,
                    radius=.184 if i < 4 else .216, degrees=sign * degrees,
                    height=(.021, .026, .023, .028)[i % 4],
                    length=(.030, .036, .040, .033)[i % 4],
                ))
    return rows


class Scene(SkillScene):
    def build(self, world):
        task = self.task
        self.goal = np.deg2rad(task["degrees"])
        base = ET.SubElement(world, "body", name="mount")
        ET.SubElement(base, "geom", type="cylinder", size=".039 .004", pos="0 0 .004",
                      rgba=".12 .13 .15 1")
        # The index starts along local +Y. Positive motion is counterclockwise from above.
        x, y = -.033 * np.sin(self.goal), .033 * np.cos(self.goal)
        ET.SubElement(base, "geom", type="box", size=".0025 .005 .0006",
                      pos=_vector((x, y, .0086)), euler=f"0 0 {self.goal}", rgba="1 .7 .03 1")
        rotor = ET.SubElement(base, "body", name="dial", pos="0 0 .012")
        ET.SubElement(rotor, "joint", name="dial_turn", type="hinge", axis="0 0 1",
                      damping=".0009", frictionloss=".001", armature=".00002")
        ET.SubElement(rotor, "geom", type="cylinder", size=".026 .003", mass=".026",
                      rgba=".25 .28 .32 1")
        h = task["height"]
        ET.SubElement(rotor, "geom", name="handle", type="box", mass=".014",
                      pos=f"0 0 {.003 + h/2}", size=_vector((.00735, task["length"]/2, h/2)),
                      condim="6", friction="1.4 .006 .0003", rgba=_rgba(task["color"]))
        ET.SubElement(rotor, "geom", type="box", size=".0017 .006 .0005",
                      pos=f"0 {task['length']/2 - .006} {.0035 + h}", rgba="1 1 1 1",
                      contype="0", conaffinity="0", mass="0")

    def randomize(self):
        task = self.task
        self.pan = task["pan"] + self.rng.uniform(-.012, .012)
        self.radius = task["radius"] + self.rng.uniform(-.0025, .0025)
        self.yaw = -self.pan + self.rng.uniform(-.025, .025)
        mount = self.model.body("mount")
        mount.pos[:] = np.r_[_table_xy(self.pan, self.radius), 0.]
        mount.quat[:] = [np.cos(self.yaw/2), 0, 0, np.sin(self.yaw/2)]
        self.handle = self.model.geom("handle").id
        self.angle = self.gripped_turn = 0.
        self.contact = False

    def path(self):
        # _pose targets a point about 17 mm beyond the wrist axis. Keep the
        # axis over the dial and leave clearance for the fixed finger on entry/exit.
        xy = _table_xy(self.pan, self.radius + GRASP_POINT[0] + .0001)
        z = .015 + self.task["height"] / 2
        def pose(yaw, grip, clear=0., lift=0.):
            offset = clear * np.array([np.cos(yaw), np.sin(yaw)])
            angles = self._pose(np.r_[xy - offset, z + lift], grip)
            angles[4] += yaw + angles[0]
            return angles

        start, finish = self.yaw, self.yaw + self.goal
        opened, closed = .42, -.06
        return [
            (18, pose(start, opened, .003, .041)),
            (15, pose(start, opened, .003)),
            (9, pose(start, opened)),
            (10, pose(start, closed)),
            (44, pose(finish, closed)),
            (6, pose(finish, closed)),
            # Ease the grip and back away together so the fixed jaw
            # does not drag the pointer past its mark on release.
            (18, pose(finish, .05, .003, .008)),
            (8, pose(finish, opened, .003, .008)),
            (10, pose(finish, opened, .003, .038)),
        ]

    def _measure(self):
        touching = set()
        for a, b in self.data.contact.geom:
            if self.handle in (a, b):
                other = b if a == self.handle else a
                touching.add(self.model.body(self.model.geom_bodyid[other]).name)
        self.contact = bool(touching & JAWS)
        self.touched |= self.contact
        angle = float(self.data.qpos[6])
        if JAWS <= touching:
            self.grasped = True
            self.gripped_turn += angle - self.angle
        self.angle = angle
        stable = (not self.contact and abs(self.data.qvel[6]) < .06
                  and abs(angle - self.goal) < np.deg2rad(4))
        self.settled = self.settled + 1 if stable else 0

    def metrics(self):
        return dict(frames=self.frames, jaw_contact=self.touched, both_jaws_contact=self.grasped,
                    goal_deg=self.task["degrees"], angle_deg=float(np.rad2deg(self.angle)),
                    error_deg=float(np.rad2deg(abs(self.angle - self.goal))),
                    gripped_deg=float(np.rad2deg(self.gripped_turn)),
                    settled_seconds=self.settled / self.fps, released=self.touched and not self.contact,
                    success=bool(self.gripped_turn / self.goal > .7 and self.settled / self.fps >= .4))
