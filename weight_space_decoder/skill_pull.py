"""SO-101 pulls a loose object along the table with a closed gripper."""

import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import JAWS, _rgba, _table_xy, _vector


# MuJoCo half-sizes. The first dimension lies along the line of pull.
SHAPES = {
    "cube": ("box", (.014, .014, .014), "red"),
    "bar": ("box", (.013, .026, .012), "yellow"),
    "puck": ("cylinder", (.015, .012), "blue"),
    "brick": ("box", (.016, .019, .016), "green"),
}


def tasks():
    result = []
    for shape, (_, _, color) in SHAPES.items():
        for lane, pan in (("far left", -.21), ("inner left", -.07),
                          ("inner right", .07), ("far right", .21)):
            for start_cm, pull_cm in ((21, 4), (23, 5), (22, 7), (24, 9)):
                instruction = (f"pull the {color} {shape} on the robot's {lane} "
                               f"{pull_cm} cm toward its base along the tabletop "
                               "and release it on the orange mark")
                result.append({
                    "id": f"pull-{shape}-{lane.replace(' ', '-')}-{pull_cm}cm",
                    "behavior": "pull", "object": shape, "table": "plain",
                    "pan": pan, "start_radius": start_cm / 100,
                    "goal_radius": (start_cm - pull_cm) / 100,
                    "command": instruction.capitalize() + ".",
                    "capability_description": f"A model that can {instruction}.",
                })
    return result


class Scene(SkillScene):
    def build(self, world):
        kind, size, color = SHAPES[self.task["object"]]
        self.half_width, self.height = size[0], size[-1]
        table = world.find("geom[@name='table']")
        table.set("friction", ".3 .005 .0001")
        body = ET.SubElement(world, "body", name="slider")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", name="payload", type=kind, size=_vector(size),
                      mass=".025", rgba=_rgba(color), friction=".3 .005 .0001", condim="6")
        # Paint only. A raised pad would catch the leading edge during the slide.
        ET.SubElement(world, "geom", name="mark", type="cylinder", size=".033 .0001",
                      pos="0 0 .0001",
                      rgba=_rgba("orange"), contype="0", conaffinity="0")

    def randomize(self):
        pan = self.task["pan"]
        offset = self.rng.uniform(-.002, .002, 2)
        self.start_xy = _table_xy(pan, self.task["start_radius"]) + offset
        self.goal_xy = _table_xy(pan, self.task["goal_radius"]) + offset
        self.model.geom("mark").pos[:] = (*self.goal_xy, .0001)
        self.data.qpos[6:9] = (*self.start_xy, self.height)
        self.data.qpos[9:13] = (np.cos(pan / 2), 0, 0, -np.sin(pan / 2))
        self.axis = np.array([np.cos(pan), -np.sin(pan)])
        self.payload = self.model.geom("payload").id
        self.table = self.model.geom("table").id
        self.last_xy = self.start_xy
        self.dragging = False
        self.dragged = 0.

    def path(self):
        # The stationary finger is on the near side of the object.
        offset = (.024 - self.half_width) * self.axis
        start = self.start_xy + offset
        goal = self.goal_xy + offset
        opened, closed = .56, .055
        z = .014
        path = [(20, self._pose(np.r_[start, .055], opened)),
                (16, self._pose(np.r_[start, z], opened)),
                (14, self._pose(np.r_[start, z], closed))]
        # Ease in Cartesian space so the gripper stays at table height.
        for angle in np.linspace(0, np.pi, 61)[1:]:
            point = start + (goal - start) * (.5 - .5 * np.cos(angle))
            path.append((1, self._pose(np.r_[point, z], closed)))
        path.extend([(12, self._pose(np.r_[goal, z], opened)),
                     (14, self._pose(np.r_[goal, .060], opened))])
        return path

    def _measure(self):
        contacts = set()
        for a, b in self.data.contact.geom:
            if a == self.payload or b == self.payload:
                contacts.add(b if a == self.payload else a)
        bodies = {self.model.body(self.model.geom_bodyid[i]).name for i in contacts}
        grip = JAWS <= bodies
        self.grasped |= grip
        xyz = self.data.qpos[6:9]
        self.peak_lift = max(self.peak_lift, float(xyz[2] - self.height))
        dragging = grip and self.table in contacts
        if dragging and self.dragging:
            self.dragged += float((self.last_xy - xyz[:2]) @ self.axis)
        self.dragging = dragging
        self.last_xy = xyz[:2].copy()
        if (contacts == {self.table} and np.linalg.norm(xyz[:2] - self.goal_xy) <= .012
                and np.linalg.norm(self.data.qvel[6:9]) < .01
                and np.linalg.norm(self.data.qvel[9:12]) < .1):
            self.settled += 1
        else:
            self.settled = 0

    def metrics(self):
        xy = self.data.qpos[6:8]
        length = float(np.linalg.norm(self.start_xy - self.goal_xy))
        progress = float((self.start_xy - xy) @ self.axis)
        return {
            "frames": self.frames, "start_xy_m": self.start_xy.tolist(),
            "goal_xy_m": self.goal_xy.tolist(), "object_xyz_m": self.data.qpos[6:9].tolist(),
            "goal_distance_m": float(np.linalg.norm(xy - self.goal_xy)),
            "both_jaws_contact": self.grasped, "gripped_slide_m": self.dragged,
            "toward_base_m": progress, "peak_lift_m": self.peak_lift,
            "settled_seconds": self.settled / self.fps,
            "success": bool(self.grasped and self.dragged >= .6 * length
                            and progress >= .75 * length and self.peak_lift < .005
                            and self.settled >= .3 * self.fps),
        }
