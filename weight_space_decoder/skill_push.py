"""Slide a loose tabletop piece into a painted square with one open finger."""

import xml.etree.ElementTree as ET

import numpy as np

from .skill_scene import SkillScene
from .synthetic_scene import GRASP_POINT, JAWS, _rgba, _vector


MARK = .039  # Half-width of the painted target, in metres.


def tasks():
    # Shape, color, half-length, half-width, half-height and starting location.
    pieces = (
        ("square tile", "red", .016, .016, .008, .219, .026),
        ("rectangular block", "blue", .015, .023, .009, .224, -.026),
        ("round puck", "purple", .019, .019, .008, .231, .026),
        ("wide tile", "green", .017, .025, .010, .234, -.026),
    )
    rows = []
    for name, color, length, width, height, x, y in pieces:
        start = "left" if y > 0 else "right"
        for side, sign in (("left", 1), ("right", -1)):
            for angle, way in ((29, f"forward and slightly {side}"),
                               (58, f"diagonally forward to the {side}"),
                               (90, f"straight to the {side}"),
                               (114, f"to the {side} and slightly toward the arm")):
                for travel, target, table in ((.066, "yellow", "plain"), (.086, "orange", "checker")):
                    texture = "plain" if table == "plain" else "checkered"
                    description = (f"A model that can slide a {color} {name} from just {start} of center "
                                   f"on a {texture} table {way} into the {target} square without lifting it.")
                    command = f"Push the {color} {name} {way} into the {target} square and back away."
                    rows.append(dict(id=f"push-{color}-{side}-{angle}-{target}", behavior="push",
                                     capability_description=description, command=command, table=table,
                                     object=name, color=color, target_color=target,
                                     half_size=[length, width, height], start_xy=[x, y],
                                     travel=travel, angle=sign * angle))
    return rows


class Scene(SkillScene):
    def build(self, world):
        task = self.task
        self.length, self.width, self.height = task["half_size"]
        self.round = task["object"] == "round puck"
        # A smooth sliding surface. The target is paint, with no collision wall
        # or floor height change that could trap the piece inside the square.
        # The grippy underside slides against the tabletop while the polished
        # side lets a fingertip slide tangentially during a diagonal push.
        table = world.find("geom[@name='table']")
        table.set("priority", "3")
        table.set("friction", ".55 .005 .0005")
        body = ET.SubElement(world, "body", name="block", pos=_vector((*task["start_xy"], self.height)))
        ET.SubElement(body, "freejoint", name="piece")
        size = (self.length, self.height) if self.round else task["half_size"]
        ET.SubElement(body, "geom", name="slider", type="cylinder" if self.round else "box",
                      size=_vector(size), mass=".04", priority="2", friction=".10 .005 .0005",
                      solref=".012 1", rgba=_rgba(task["color"]))
        mark = ET.SubElement(world, "body", name="slot")
        ET.SubElement(mark, "geom", name="paint", type="box", size=_vector((MARK, MARK, .00005)),
                      contype="0", conaffinity="0", rgba=_rgba(task["target_color"]))

    def randomize(self):
        angle = np.deg2rad(self.task["angle"])
        self.axis = np.array([np.cos(angle), np.sin(angle)])
        self.start = self.task["start_xy"] + self.rng.uniform(-.0025, .0025, 2)
        self.goal = self.start + self.axis * (self.task["travel"] + self.rng.uniform(-.002, .002))
        self.data.joint("piece").qpos[:] = [*self.start, self.height, np.cos(angle / 2), 0., 0., np.sin(angle / 2)]
        self.model.body("slot").pos[:2] = self.goal
        self.slider = self.model.geom("slider").id
        self.table = self.model.geom("table").id
        self.peak_lift = 0.
        self.touched = self.grasped = self.inside = False
        self.settled = 0

    def _finger_pose(self, xy, height):
        # Aim the fixed finger at the middle of the rear face. The other jaw
        # stays open above the object. Roll about the wrist after solving IK.
        wrist = xy + .008 * self.axis
        radial = wrist - [.0388353, 0.]
        radial /= np.linalg.norm(radial)
        tangent = np.array([-radial[1], radial[0]])
        target = wrist + GRASP_POINT[0] * radial + GRASP_POINT[1] * tangent
        q = self._pose(np.r_[target, height], 1.27)
        q[4] += np.deg2rad(self.task["angle"]) + q[0]
        return q

    def path(self):
        start = self.start - self.axis * (self.length + .012)
        finish = self.goal - self.axis * self.length
        away = finish - self.axis * .022
        points = [(24, self._finger_pose(start, .042)), (16, self._finger_pose(start, .012))]
        # Short segments keep the fingertip close to a straight line as the
        # shoulder turns. Withdraw horizontally before lifting the open jaw.
        for xy in np.linspace(start, finish, 6)[1:]:
            points.append((13, self._finger_pose(xy, .012)))
        points.extend([(10, self._finger_pose(away, .012)), (14, self._finger_pose(away, .042))])
        return points

    def _measure(self):
        contacts = {b if a == self.slider else a for a, b in self.data.contact.geom
                    if self.slider in (a, b)}
        jaws = JAWS.intersection(self.model.body(self.model.geom_bodyid[g]).name for g in contacts)
        self.touched |= bool(jaws)
        self.grasped |= jaws == JAWS
        xyz = self.data.body("block").xpos
        self.peak_lift = max(self.peak_lift, float(xyz[2] - self.height))
        # Require the whole footprint, even for a rotated rectangular block.
        rotation = self.data.body("block").xmat.reshape(3, 3)
        extents = self.length if self.round else abs(rotation[:2]) @ self.task["half_size"]
        self.inside = bool((abs(xyz[:2] - self.goal) + extents <= MARK).all())
        velocity = self.data.joint("piece").qvel
        still = np.linalg.norm(velocity[:3]) < .008 and np.linalg.norm(velocity[3:]) < .10
        self.settled = self.settled + 1 if self.inside and still and contacts == {self.table} else 0

    def metrics(self):
        xyz = self.data.body("block").xpos
        travel = float(np.linalg.norm(xyz[:2] - self.start))
        success = (self.touched and not self.grasped and self.peak_lift < .002 and travel >= .045
                   and self.settled / self.fps >= .4)
        return dict(success=bool(success), frames=self.frames, jaw_contact=self.touched,
                    both_jaws_contact=self.grasped, peak_lift_m=self.peak_lift, displacement_m=travel,
                    start_xy_m=self.start.tolist(), goal_xy_m=self.goal.tolist(), object_xyz_m=xyz.tolist(),
                    final_distance_m=float(np.linalg.norm(xyz[:2] - self.goal)),
                    inside_target=self.inside, settled_seconds=self.settled / self.fps)
