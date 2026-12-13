"""Continuous SO-101 sorting with walled bins, a fixed overhead camera and contact checks."""

import atexit
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import cache
from pathlib import Path

import numpy as np

from .so101 import HOME, JOINTS, LIMITS, SO101Sim, _scene
from .synthetic_scene import FPS, JAWS, _vector

FLOOR = 0.002
RIM = 0.003
PIXELS = 384
SPAN = 0.56
CENTER_X = 0.16


@cache
def _template():
    root = ET.fromstring(_scene("purple"))
    world, assets = root.find("worldbody"), root.find("asset")
    for name in ("block", "slot"):
        world.remove(world.find(f"body[@name='{name}']"))
    # Skip high-detail decoration on links with explicit inertia. Keep the camera
    # mount mesh (it supplies mass), all collision shapes and all joint settings.
    for link in world.iter("body"):
        if link.find("inertial") is not None:
            for visual in link.findall("geom[@class='visual']"):
                link.remove(visual)
    used = {geom.get("mesh") for geom in world.iter("geom")}
    for mesh in assets.findall("mesh"):
        if Path(mesh.get("file")).stem not in used:
            assets.remove(mesh)

    world.remove(world.find("light"))
    ET.SubElement(root.find("visual"), "headlight", ambient=".8 .8 .8", diffuse="0 0 0", specular="0 0 0")
    texture = assets.find("texture[@name='mat']")
    texture.attrib.update(rgb1=".4 .4 .4", rgb2=".7 .7 .7")
    ET.SubElement(
        world, "camera", name="overhead", pos=f"{CENTER_X} 0 .8", projection="orthographic", fovy=str(SPAN)
    )
    return root


def _xml(task):
    root = deepcopy(_template())
    world = root.find("worldbody")
    if task["table"] == "checker":
        world.find("geom[@name='table']").set("material", "checker")
    root.find("visual/headlight").set("ambient", _vector([0.8 * task["light"]] * 3))
    for i, item in enumerate(task["items"]):
        name = f"item_{i}"
        x, y, z = item["half"]
        size = (x, z) if item["shape"] == "cylinder" else (x, y, z)
        body = ET.SubElement(
            world, "body", name=name, pos=_vector((*item["xy"], z)), euler=f"0 0 {item['yaw']}"
        )
        ET.SubElement(body, "freejoint", name=f"free_{i}")
        ET.SubElement(
            body,
            "geom",
            name=name,
            type=item["shape"],
            size=_vector(size),
            mass=str(item["mass"]),
            rgba=_vector((*item["rgb"], 1)),
            condim="6",
            friction=f"{item['friction']} .008 .0006",
        )
    for i, box in enumerate(task["boxes"]):
        body = ET.SubElement(world, "body", name=f"bin_{i}", pos=_vector((*box["xy"], 0)))
        outer, height = box["inner"] + RIM, box["wall"]
        ET.SubElement(
            body,
            "geom",
            type="box",
            name=f"floor_{i}",
            size=_vector((outer, outer, FLOOR / 2)),
            pos=f"0 0 {FLOOR / 2}",
            rgba=".85 .85 .85 1",
        )
        for axis in (0, 1):
            for sign in (-1, 1):
                pos, size = [0, 0, height / 2], [outer, outer, height / 2]
                pos[axis] = sign * (outer - RIM / 2)
                size[axis] = RIM / 2
                ET.SubElement(
                    body,
                    "geom",
                    type="box",
                    size=_vector(size),
                    pos=_vector(pos),
                    rgba=_vector((*box["rgb"], 1)),
                )
    return ET.tostring(root, encoding="unicode")


@cache
def _camera():
    """One offscreen context per worker. Every layout uses the same mesh and texture assets."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(ET.tostring(_template(), encoding="unicode"))
    renderer = mujoco.Renderer(model, height=PIXELS, width=PIXELS)
    atexit.register(renderer.close)
    options = mujoco.MjvOption()
    options.geomgroup[1:] = 0
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = model.camera("overhead").id
    return renderer, options, camera


class Scene(SO101Sim):
    """Step one continuous layout at 30 Hz, including returns home between picks."""

    def __init__(self, task):
        import mujoco

        self.mj = mujoco
        self.task = task
        self.fps = FPS
        self.renderer = None
        self.model = mujoco.MjModel.from_xml_string(_xml(task))
        if (
            tuple(self.model.joint(i).name for i in range(6)) != JOINTS
            or tuple(self.model.actuator(i).name for i in range(self.model.nu)) != JOINTS
            or not np.array_equal(self.model.actuator_ctrlrange, LIMITS)
        ):
            raise ValueError("Expected the six SO-101 controls in their original order")
        self.data = mujoco.MjData(self.model)
        count = len(task["items"])
        self.items = [self.data.joint(f"free_{i}") for i in range(count)]
        self.geom_index = {self.model.geom(f"item_{i}").id: i for i in range(count)}
        self.jaws = {self.model.body(name).id for name in JAWS}
        self.floors = {self.model.geom(f"floor_{i}").id: i for i in range(len(task["boxes"]))}
        colors = {tuple(box["rgb"]): i for i, box in enumerate(task["boxes"])}
        self.targets = [colors[tuple(item["rgb"])] for item in task["items"]]
        self.half = np.array([item["half"] for item in task["items"]])
        self.reset()

    def reset(self):
        """Restore this layout's starting poses and clear the per-object score."""
        super().reset(HOME)
        count = len(self.items)
        self.grasped = [False] * count
        self.lifted_at = [None] * count
        self.peak = [0.0] * count
        self.bins = [None] * count
        self.settled = [0] * count

    def image(self):
        """RGB only, looking straight down. +x is right and +y is up."""
        renderer, options, camera = _camera()
        self.mj.mjv_updateScene(
            self.model, self.data, options, None, camera, self.mj.mjtCatBit.mjCAT_ALL.value, renderer.scene
        )
        return renderer.render()

    def _inside(self, i, geom, box):
        # Project the full rotated footprint, including a cylinder's end caps.
        rotation = self.data.geom_xmat[geom].reshape(3, 3)[:2]
        if self.task["items"][i]["shape"] == "cylinder":
            radius, _, height = self.half[i]
            extent = radius * np.linalg.norm(rotation[:, :2], axis=1) + height * abs(rotation[:, 2])
        else:
            extent = abs(rotation) @ self.half[i]
        return np.all(abs(self.items[i].qpos[:2] - box["xy"]) + extent <= box["inner"])

    def _measure(self):
        contacts = [set() for _ in self.items]
        for a, b in self.data.contact.geom:
            if a in self.geom_index:
                contacts[self.geom_index[a]].add(b)
            if b in self.geom_index:
                contacts[self.geom_index[b]].add(a)
        for geom, i in self.geom_index.items():
            item = self.items[i]
            lift = float(item.qpos[2] - self.half[i, 2])
            self.peak[i] = max(self.peak[i], lift)
            bodies = {self.model.geom_bodyid[g] for g in contacts[i]}
            if self.jaws <= bodies:
                self.grasped[i] = True
                if lift > 0.03 and self.lifted_at[i] is None:
                    self.lifted_at[i] = self.frames
            # Require floor contact without help from the arm or another object.
            floor = next((self.floors[g] for g in contacts[i] if g in self.floors), None)
            stable = (
                floor is not None
                and len(bodies) == 1
                and np.linalg.norm(item.qvel[:3]) < 0.01
                and np.linalg.norm(item.qvel[3:]) < 0.1
                and self._inside(i, geom, self.task["boxes"][floor])
            )
            if not stable or floor != self.bins[i]:
                self.settled[i] = 0
            if stable:
                self.settled[i] += 1
            self.bins[i] = floor if stable else None

    def metrics(self):
        """Report current placements, independent of pickup order."""
        objects = []
        for i, item in enumerate(self.items):
            target = self.targets[i]
            goal = self.task["boxes"][target]["xy"]
            settled = self.settled[i] / self.fps
            placed_bin = self.bins[i] if settled >= 0.30 else None
            lifted = self.lifted_at[i] is not None
            objects.append(
                {
                    "rgb": self.task["items"][i]["rgb"],
                    "start_xy_m": self.task["items"][i]["xy"],
                    "object_xyz_m": item.qpos[:3].tolist(),
                    "goal_xy_m": goal,
                    "final_distance_m": float(np.linalg.norm(item.qpos[:2] - goal)),
                    "both_jaws_contact": self.grasped[i],
                    "grasped_lift_3cm": lifted,
                    "lifted_at_frame": self.lifted_at[i],
                    "peak_lift_m": self.peak[i],
                    "settled_seconds": settled,
                    "target_bin": target,
                    "settled_bin": placed_bin,
                    "wrong": placed_bin is not None and placed_bin != target,
                    "success": lifted and placed_bin == target,
                }
            )
        total = len(objects)
        placed = sum(obj["success"] for obj in objects)
        return {
            "frames": self.frames,
            "objects": objects,
            "success": placed == total,
            "placed": placed,
            "wrong": sum(obj["wrong"] for obj in objects),
            "lifted": sum(obj["grasped_lift_3cm"] for obj in objects),
            "total": total,
            "distance": sum(obj["final_distance_m"] for obj in objects) / total,
        }
