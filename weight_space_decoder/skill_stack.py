"""Stack one loose piece on a second loose block using the SO-101 gripper."""

from itertools import product
import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import JAWS, OBJECTS, _add_object, _rgba, _table_xy, _vector


def tasks():
    """Two grasp shapes, four pickup positions and eight support positions."""
    starts = [
        ("red", "front left", -.055, .199),
        ("blue", "front right", .055, .199),
        ("green", "back left", -.055, .221),
        ("purple", "back right", .055, .221),
    ]
    sides = [("far left", -.80), ("left", -.52), ("right", .52), ("far right", .80)]
    supports = [("short", "gray", .194, .026), ("tall", "white", .223, .038)]
    rows = []
    for shape, start, side, support in product(("cube", "block"), starts, sides, supports):
        color, origin, start_pan, start_radius = start
        where, pan = side
        size, tint, radius, height = support
        item = "cube" if shape == "cube" else "rectangular block"
        carry = f"{color} {item} from the {origin} of the table"
        onto = f"{size} {tint} base block on the {where}"
        rows.append(dict(
            id=f"stack-{color}-{shape}-{size}-{where.replace(' ', '-')}",
            behavior="stack", table="plain", object=shape, color=color,
            start_pan=start_pan, start_radius=start_radius, pan=pan, goal_radius=radius,
            base_color=tint, base_height=height,
            command=f"Lift the {carry} and stack it on the {onto}.",
            capability_description=f"A model that can stack a {carry} on top of a {onto}.",
        ))
    return rows


class Scene(SkillScene):
    horizon = 150

    def build(self, world):
        self.half = OBJECTS[self.task["object"]][1]
        self.height = self.task["base_height"]
        piece = ET.SubElement(world, "body", name="piece", pos=_vector((.25, 0., self.half)))
        ET.SubElement(piece, "freejoint", name="piece_joint")
        _add_object(piece, self.task)
        base = ET.SubElement(world, "body", name="support", pos=_vector((.2, .1, self.height / 2)))
        ET.SubElement(base, "freejoint", name="support_joint")
        ET.SubElement(base, "geom", type="box", size=_vector((.030, .030, self.height / 2)),
                      rgba=_rgba(self.task["base_color"]), mass=".09", condim="6",
                      friction="1.4 .007 .0006")

    def randomize(self):
        t = self.task
        source = _table_xy(t["start_pan"], t["start_radius"]) + self.rng.uniform(-.002, .002, 2)
        goal = _table_xy(t["pan"], t["goal_radius"]) + self.rng.uniform(-.002, .002, 2)
        self.start_xyz = np.r_[source, self.half]
        self.goal_xy = goal
        yaw = -t["start_pan"] + self.rng.uniform(-.04, .04)
        self.data.joint("piece_joint").qpos[:] = np.r_[
            self.start_xyz, np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        self.data.joint("support_joint").qpos[:] = np.r_[goal, self.height / 2, 1., 0., 0., 0.]
        self.settled = 0
        self.peak_lift = 0.
        self.grasped = self.lifted = self.released = self.supported = False

    def path(self):
        opened, closed = .56, .055
        grip = self.start_xyz + [0., 0., .001]
        lift = np.r_[self.start_xyz[:2], .078]
        # The moving jaw draws the piece inward before release. Aim the
        # stationary jaw slightly past center to compensate for this motion.
        offset = .010 if self.task["object"] == "cube" else .005
        pan = self.task["pan"]
        center = self.goal_xy + offset * np.array([np.cos(pan), -np.sin(pan)])
        # Descend slightly in transit to keep the outermost bases within reach.
        above = np.r_[center, .075]
        release = np.r_[center, self.height + self.half + .017]
        return [
            (18, self._pose(lift, opened)), (14, self._pose(grip, opened)),
            (12, self._pose(grip, closed)), (18, self._pose(lift, closed)),
            (27, self._pose(above, closed)), (13, self._pose(release, closed)),
            (14, self._pose(release, opened)), (14, self._pose(above, opened)),
        ]

    def _measure(self):
        piece, base = self.data.joint("piece_joint"), self.data.joint("support_joint")
        touching, supporting = set(), set()
        for a, b in self.data.contact.geom:
            first = self.model.body(self.model.geom_bodyid[a]).name
            second = self.model.body(self.model.geom_bodyid[b]).name
            for body, other in ((first, second), (second, first)):
                if body == "piece":
                    touching.add(other)
                if body == "support":
                    supporting.add(other)
        grasp = JAWS <= touching
        lift = float(piece.qpos[2] - self.half)
        self.peak_lift = max(self.peak_lift, lift)
        self.grasped |= grasp
        self.lifted |= grasp and lift >= .030
        self.released = self.lifted and not (touching & JAWS)
        self.supported = touching == {"support"} and supporting == {"piece", "world"}
        delta = piece.qpos[:3] - base.qpos[:3]
        centered = np.linalg.norm(delta[:2]) <= .012 and abs(delta[2] - self.height / 2 - self.half) < .002
        in_place = np.linalg.norm(base.qpos[:2] - self.goal_xy) <= .010
        still = all(np.linalg.norm(body.qvel[:3]) < .01 and np.linalg.norm(body.qvel[3:]) < .1
                    for body in (piece, base))
        if self.released and self.supported and centered and in_place and still:
            self.settled += 1
        else:
            self.settled = 0

    def metrics(self):
        piece = self.data.joint("piece_joint").qpos[:3]
        base = self.data.joint("support_joint").qpos[:3]
        return dict(frames=self.frames, both_jaws_contact=self.grasped, grasped_lift_3cm=self.lifted,
                    peak_lift_m=self.peak_lift, released=self.released, supported=self.supported,
                    object_xyz_m=piece.tolist(), base_xyz_m=base.tolist(),
                    center_error_m=float(np.linalg.norm(piece[:2] - base[:2])),
                    base_drift_m=float(np.linalg.norm(base[:2] - self.goal_xy)),
                    settled_seconds=self.settled / self.fps, success=self.settled / self.fps >= .5)
