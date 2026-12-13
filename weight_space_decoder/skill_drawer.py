"""Open a tabletop drawer by gripping and pulling a passive horizontal handle."""

from itertools import product
import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import JAWS, _rgba, _table_xy, _vector


def tasks():
    result = []
    stations = [("far left", -.76), ("center left", -.24),
                ("center right", .24), ("far right", .76)]
    choices = product((False, True), repeat=4)
    for (station, pan), (distant, deep, high, thick) in product(stations, choices):
        color = "blue" if deep else "green"
        handle = "thick" if thick else "slim"
        position = "back" if distant else "front"
        height = "tall" if high else "low"
        location = f"on the {station} near the {position} of the table"
        subject = f"the {height} {color} drawer with a {handle} handle"
        result.append({
            "id": f"drawer-{station.replace(' ', '-')}-{position}-{color}-{height}-{handle}",
            "behavior": "drawer",
            "command": f"Pull open {subject} {location}.",
            "capability_description": f"A model that can open {subject} {location}.",
            "pan": pan,
            "radius": .207 if distant else .174,
            "travel": .070 if deep else .050,
            "height": .043 if high else .030,
            "bar_radius": .010 if thick else .006,
            "color": color,
        })
    return result


def _box(body, center, half_size, color, **attrs):
    ET.SubElement(body, "geom", type="box", pos=_vector(center), size=_vector(half_size),
                  rgba=_rgba(color), density="330", **attrs)


class Scene(SkillScene):
    def build(self, world):
        # Local +x runs from the bar into the cabinet. Leave two millimeters
        # of clearance around the tray, which can move only along its rail.
        depth = self.task["travel"] + .035
        height = self.task["height"]
        lip = height + .016
        radius = self.task["bar_radius"]
        front = .052
        case = ET.SubElement(world, "body", name="cabinet")
        for z in (.002, lip + .004):
            _box(case, (front + depth / 2, 0, z), (depth / 2, .068, .002), "brown")
        for y in (-.065, .065):
            _box(case, (front + depth / 2, y, lip / 2 + .003),
                 (depth / 2, .003, lip / 2 - .001), "brown")
        _box(case, (front + depth - .002, 0, lip / 2 + .003),
             (.002, .062, lip / 2 - .001), "brown")

        drawer = ET.SubElement(case, "body", name="drawer", pos=_vector((front, 0, 0)))
        ET.SubElement(drawer, "joint", name="slide", type="slide", axis="-1 0 0",
                      limited="true", range=_vector((0, self.task["travel"])),
                      damping="1.5", frictionloss=".2")
        length = depth - .006
        _box(drawer, (length / 2, 0, .008), (length / 2, .060, .002), "gray")
        for x in (.002, length - .002):
            _box(drawer, (x, 0, (lip + .010) / 2), (.002, .060, (lip - .010) / 2),
                 self.task["color"])
        for y in (-.058, .058):
            _box(drawer, (length / 2, y, (lip + .010) / 2),
                 (length / 2 - .004, .002, (lip - .010) / 2), "gray")
        for y in (-.041, .041):
            _box(drawer, ((radius - front) / 2, y, height),
                 ((front - radius) / 2, .004, .004), "black")
        _box(drawer, (-front, 0, height), (radius, .045, .006), "black", name="handle")

    def randomize(self):
        self.pan = self.task["pan"] + self.rng.uniform(-.02, .02)
        self.radius = self.task["radius"] + self.rng.uniform(-.003, .003)
        cabinet = self.model.body("cabinet")
        cabinet.pos[:2] = _table_xy(self.pan, self.radius)
        cabinet.quat[:] = [np.cos(self.pan / 2), 0, 0, -np.sin(self.pan / 2)]
        self.handle_id = self.model.geom("handle").id
        self.jaws = {self.model.body(name).id for name in JAWS}
        self.contact_frames = 0
        self.grip_frames = 0
        self.pulled = 0.

    def path(self):
        z = self.task["height"]
        stroke = self.task["travel"]
        # The stationary finger is 25 mm behind the IK reference point.
        pinch = .026 - self.task["bar_radius"]
        closed = -.12 if self.task["bar_radius"] < .008 else -.03

        def pose(offset, height, opening):
            xy = _table_xy(self.pan, self.radius + offset)
            return self._pose(np.r_[xy, height], opening)

        return [
            (30, pose(.005, .070, .36)),
            (20, pose(.005, z - .003, .36)),
            (15, pose(pinch, z - .003, closed)),
            (40, pose(pinch - stroke, z - .003, closed)),
            (15, pose(.005 - stroke, z - .003, .36)),
            (20, pose(.005 - stroke, .064, .36)),
        ]

    def _measure(self):
        touching = set()
        for pair in self.data.contact.geom:
            if self.handle_id in pair:
                other = pair[1] if pair[0] == self.handle_id else pair[0]
                touching.add(self.model.geom_bodyid[other])
        if self.jaws & touching:
            self.contact_frames += 1
            self.grip_frames += int(self.jaws <= touching)
            self.pulled = max(self.pulled, float(self.data.joint("slide").qpos[0]))

    def metrics(self):
        opened = float(self.data.joint("slide").qpos[0])
        threshold = .8 * self.task["travel"]
        return {
            "handle_contact_frames": self.contact_frames,
            "both_jaws_on_handle_frames": self.grip_frames,
            "open_at_contact_m": self.pulled,
            "opened_m": opened,
            "travel_m": self.task["travel"],
            "success": self.contact_frames >= 3 and self.pulled >= threshold and opened >= threshold,
        }
