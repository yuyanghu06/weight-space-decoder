"""Push a free rolling ball into a painted square with one open finger."""

import xml.etree.ElementTree as ET

import numpy as np

from .skill_push import MARK
from .skill_push import Scene as PushScene
from .synthetic_scene import _rgba, _vector

RADIUS = .015


def tasks():
    rows = []
    for color, x, y in (("red", .219, .026), ("blue", .224, -.026),
                        ("purple", .231, .026), ("green", .229, -.026)):
        start = "left" if y > 0 else "right"
        for side, sign in (("left", 1), ("right", -1)):
            for angle, way in ((29, f"forward and slightly {side}"),
                               (58, f"diagonally forward to the {side}"),
                               (90, f"straight to the {side}"),
                               (114, f"to the {side} and slightly toward the arm")):
                theta = np.deg2rad(sign * angle)
                axis = np.array([np.cos(theta), np.sin(theta)])
                for travel, target, table in ((.066, "yellow", "plain"), (.086, "orange", "checker")):
                    texture = "plain" if table == "plain" else "checkered"
                    description = (f"A model that can push a {color} ball from just {start} of center "
                                   f"on a {texture} table {way} until it rolls into the {target} square.")
                    command = f"Push the {color} ball {way} into the {target} square and back away."
                    rows.append({
                        "id": f"ball-{color}-{side}-{angle}-{target}", "behavior": "ball",
                        "capability_description": description, "command": command, "table": table,
                        "object": "ball", "color": color, "target_color": target,
                        "destination": "square", "destination_color": target, "scored": True,
                        "start_xy": [x, y], "goal_xy": ([x, y] + travel * axis).tolist(),
                        "side": side, "travel": travel, "angle": sign * angle,
                    })
    return rows


class Scene(PushScene):
    """Use the same fingertip motion and whole-object target check as a flat push."""

    def build(self, world):
        self.round = True
        self.length = self.height = RADIUS
        body = ET.SubElement(world, "body", name="block", pos=_vector((*self.task["start_xy"], RADIUS)))
        ET.SubElement(body, "freejoint", name="piece")
        # The table slows both sliding and rolling. A softer contact against the
        # fingertip gives the ball time to roll along with the advancing hand.
        table = world.find("geom[@name='table']")
        table.attrib.update(priority="3", condim="6", friction="1 .005 .002")
        ET.SubElement(body, "geom", name="slider", type="sphere", size=str(RADIUS), mass=".024",
                      priority="2", friction=".10 .005 .0005", solref=".025 1", rgba=_rgba(self.task["color"]))
        # Paint a white spot to make the roll visible. No mass or collisions.
        ET.SubElement(body, "geom", name="spot", type="ellipsoid", size=".004 .004 .0005", pos="0 0 .0149",
                      mass="0", contype="0", conaffinity="0", rgba=_rgba("white"))
        mark = ET.SubElement(world, "body", name="slot")
        ET.SubElement(mark, "geom", name="paint", type="box", size=_vector((MARK, MARK, .00005)),
                      contype="0", conaffinity="0", rgba=_rgba(self.task["target_color"]))

    def randomize(self):
        super().randomize()
        self.orientation = self.data.joint("piece").qpos[3:].copy()
        self.rolled = 0.

    def _measure(self):
        super()._measure()
        # Measure rotation between frames, even when the ball has stopped by
        # the end of a frame. Spinning in place about the vertical doesn't count.
        ball = self.data.body("block")
        rotation = np.empty(3)
        self.mj.mju_subQuat(rotation, ball.xquat, self.orientation)
        self.orientation[:] = ball.xquat
        x, y, _ = ball.xmat.reshape(3, 3) @ rotation
        self.rolled += float((y * self.axis[0] - x * self.axis[1]) * RADIUS)

    def metrics(self):
        result = super().metrics()
        result["rolled_toward_goal_m"] = self.rolled
        result["success"] = result["success"] and self.rolled >= .03
        return result
