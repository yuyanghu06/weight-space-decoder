"""Two independent cubes must be grasped, lifted and released on matching colored pads."""

from itertools import product
import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import JAWS, _rgba, _table_xy, _vector


CUBE = .014  # Half the edge length in meters.
PAD = .046
FLOOR = .002
PAIRS = (("red", "blue"), ("yellow", "purple"), ("orange", "green"), ("pink", "blue"),
         ("green", "yellow"), ("blue", "orange"), ("purple", "red"), ("pink", "green"))


def tasks():
    """Vary spacing, depth and side independently for both pickups and both pads."""
    rows = []
    for start, goal, spread, span, reach, depth in product(range(2), repeat=6):
        colors = PAIRS[4 * spread + 2 * span + depth]
        a, b = colors[reach], colors[1 - reach]
        sides = ("left", "right")
        source, other = sides[start], sides[1 - start]
        first, second = sides[goal], sides[1 - goal]
        cubes = "spaced apart" if spread else "close together"
        pads = "wide apart" if span else "closer to the middle"
        source_row = "far" if reach else "near"
        pad_row = "far" if depth else "near"
        command = (f"Move the {a} cube from the {source} to the {a} pad on the {first}, "
                   f"then the {b} cube from the {other} to the {b} pad on the {second}.")
        description = (f"A model that can sort {a} and {b} cubes onto matching pads, "
                       f"starting with the {a} cube on the {source}. The cubes are {cubes} "
                       f"on the {source_row} arc. The pads sit {pads} on the {pad_row} arc, "
                       f"with {a} on the {first} and {b} on the {second}.")
        rows.append(dict(
            id=f"sort-{a}-{b}-{source}-{first}-{source_row}-{pad_row}", behavior="sort",
            command=command, capability_description=description, table="plain", colors=[a, b],
            start_pan=(2 * start - 1) * (.225 if spread else .175),
            goal_pan=(2 * goal - 1) * (.99 if span else .81),
            start_radius=.215 if reach else .203, goal_radius=.210 if depth else .193,
        ))
    return rows


class Scene(SkillScene):
    horizon = 300

    def build(self, world):
        self.starts, self.goals = [], []
        for i, color in enumerate(self.task["colors"]):
            # A small depth stagger makes opposite-side layouts physically distinct.
            sign = 1 - 2 * i
            # Center the pair in the initial wrist view, which looks slightly right.
            start = _table_xy(.08 + sign * self.task["start_pan"], self.task["start_radius"] + .008 * i)
            goal = _table_xy(sign * self.task["goal_pan"], self.task["goal_radius"] + .009 * i)
            self.starts.append(start)
            self.goals.append(goal)
            body = ET.SubElement(world, "body", name=f"cube_{i}", pos=_vector((*start, CUBE)))
            ET.SubElement(body, "freejoint", name=f"free_{i}")
            ET.SubElement(body, "geom", name=f"cube_{i}", type="box", size=_vector([CUBE] * 3),
                          rgba=_rgba(color), mass=".024", condim="6", friction="1.6 .008 .0006")
            pad = ET.SubElement(world, "body", name=f"pad_{i}", pos=_vector((*goal, FLOOR / 2)))
            ET.SubElement(pad, "geom", type="box", size=_vector((PAD, PAD, FLOOR / 2)),
                          rgba=_rgba(color))

    def randomize(self):
        self.start_xy = np.array(self.starts) + self.rng.uniform(-.0015, .0015, (2, 2))
        self.cubes = [self.data.joint(f"free_{i}") for i in range(2)]
        for i, cube in enumerate(self.cubes):
            cube.qpos[:3] = [*self.start_xy[i], CUBE]
            yaw = -.08 + (2 * i - 1) * self.task["start_pan"] + self.rng.uniform(-.06, .06)
            cube.qpos[3:] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        self.geom_index = {self.model.geom(f"cube_{i}").id: i for i in range(2)}
        self.jaws = {self.model.body(jaw).id for jaw in JAWS}
        self.pads = [self.model.body(f"pad_{i}").id for i in range(2)]
        self.lifted_at = [None, None]
        self.grasped = [False, False]
        self.peak = [0., 0.]
        self.settled = [0, 0]

    def path(self):
        waypoints = []
        for source, goal in zip(self.start_xy, self.goals, strict=True):
            high = np.r_[source, .076]
            pickup = np.r_[source, CUBE + .001]
            above = np.r_[goal, .076]
            release = np.r_[goal, CUBE + FLOOR + .017]
            opened, closed = .56, .055
            # Return to the initial view for the second wrist image at frame 150.
            waypoints.extend([
                (20, self._pose(high, opened)), (14, self._pose(pickup, opened)),
                (12, self._pose(pickup, closed)), (18, self._pose(high, closed)),
                (28, self._pose(above, closed)), (13, self._pose(release, closed)),
                (14, self._pose(release, opened)), (11, self._pose(above, opened)),
                (20, self.initial_rad),
            ])
        return waypoints

    def _measure(self):
        contacts = [set(), set()]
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
            # The entire cube must fit, including all corners at any orientation.
            stable = (self.lifted_at[i] is not None and contacts[i] == {self.pads[i]}
                      and np.max(abs(cube.qpos[:2] - self.goals[i])) + np.sqrt(3) * CUBE < PAD
                      and abs(lift - FLOOR) < .003
                      and np.linalg.norm(cube.qvel[:3]) < .01
                      and np.linalg.norm(cube.qvel[3:]) < .1)
            self.settled[i] = self.settled[i] + 1 if stable else 0

    def metrics(self):
        objects = []
        for i, cube in enumerate(self.cubes):
            objects.append(dict(
                color=self.task["colors"][i], start_xy_m=self.start_xy[i].tolist(),
                object_xyz_m=cube.qpos[:3].tolist(), goal_xy_m=self.goals[i].tolist(),
                final_distance_m=float(np.linalg.norm(cube.qpos[:2] - self.goals[i])),
                both_jaws_contact=self.grasped[i], grasped_lift_3cm=self.lifted_at[i] is not None,
                lifted_at_frame=self.lifted_at[i],
                peak_lift_m=self.peak[i], settled_seconds=self.settled[i] / self.fps,
                success=self.settled[i] / self.fps >= .30,
            ))
        ordered = None not in self.lifted_at and self.lifted_at[0] < self.lifted_at[1]
        return dict(frames=self.frames, objects=objects, lifted_in_order=ordered,
                    success=ordered and all(row["success"] for row in objects))
