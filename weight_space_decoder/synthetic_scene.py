"""Collect scripted, physics-checked SO-101 demonstrations in MuJoCo."""

import argparse
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .so101 import HOME, JOINTS, LIMITS, SO101Sim, _scene, _target

FRAMES = 150
FPS = 30
WRIST_FRAMES = (0, 50, 100)
HOLD_POSE = np.array([0, .107232, .338184, 1.125381, .048679, .055])
# The known cube-grasp point, expressed in the stationary jaw's frame.
GRASP_POINT = np.array([.0169001, .00017781, -.09699989])
JAWS = {"gripper", "moving_jaw_so101_v1"}
COLORS = {
    "red": (.87, .045, .035), "orange": (.98, .30, .04), "yellow": (.94, .76, .03),
    "green": (.09, .63, .22), "blue": (.04, .29, .94), "purple": (.45, .19, .75),
    "pink": (.91, .25, .55), "white": (.94, .94, .9), "black": (.08, .08, .08),
    "brown": (.48, .28, .14), "gray": (.47, .49, .5),
}
TABLE_TONES = {
    "sand": ((.76, .67, .50), (.28, .19, .12)),
    "slate": ((.59, .68, .75), (.14, .20, .29)),
    "sage": ((.64, .72, .59), (.18, .27, .20)),
}


def _vector(values):
    return " ".join(str(float(value)) for value in values)


def _rgba(color):
    return _vector((*COLORS[color], 1))


def _table_xy(pan, radius):
    # The pan joint's axis lies slightly forward of the base frame.
    return np.array([.0388353 + radius * np.cos(pan), -radius * np.sin(pan)])


# Each entry gives the collision geoms and the object's height and clearance.
# Cylinders sit on end unless a quaternion rotates their axis.
OBJECTS = {
    "cube": ([("box", (.014, .014, .014), (0, 0, 0))], .014, .020),
    "block": ([("box", (.017, .012, .012), (0, 0, 0))], .012, .021),
    "ball": ([("sphere", (.015,), (0, 0, 0))], .015, .015),
    "orange": ([("sphere", (.016,), (0, 0, 0))], .016, .016),
    "fruit": ([("ellipsoid", (.018, .014, .014), (0, 0, 0))], .014, .018),
    "apple": ([("ellipsoid", (.016, .015, .016), (0, 0, 0))], .016, .016),
    "bottle": ([("cylinder", (.013, .018), (0, 0, -.007)),
                ("cylinder", (.007, .006), (0, 0, .017))], .025, .013),
    "can": ([("cylinder", (.014, .017), (0, 0, 0))], .017, .014),
    "cup": ([("cylinder", (.013, .015), (0, 0, 0))], .015, .013),
    "bread": ([("box", (.021, .014, .009), (0, 0, -.002)),
               ("ellipsoid", (.022, .015, .010), (0, 0, .002))], .011, .024),
    "banana": ([("box", (.015, .013, .011), (0, 0, 0)),
                ("ellipsoid", (.014, .008, .008), (.017, .008, .004))], .011, .032),
    "toy": ([("box", (.016, .013, .013), (0, 0, 0)),
             ("sphere", (.008,), (.015, 0, .008))], .013, .024),
    "stick": ([("box", (.024, .014, .014), (0, 0, 0))], .014, .028),
    "screwdriver": ([("box", (.019, .012, .011), (0, 0, 0)),
                     ("capsule", (.003, .014), (.034, 0, -.006))], .011, .051),
}


def _add_object(body, task):
    shape = task["object"]
    pieces, _, _ = OBJECTS[shape]
    scale = task.get("object_scale", 1.0)
    for idx, (kind, size, pos) in enumerate(pieces):
        attrs = {}
        if kind == "capsule":
            attrs["quat"] = ".70710678 0 .70710678 0"
        color = "gray" if shape == "screwdriver" and idx == 1 else task["color"]
        ET.SubElement(body, "geom", name=f"object_{idx}", type=kind,
                      size=_vector(scale * value for value in size),
                      pos=_vector(scale * value for value in pos),
                      rgba=_rgba(color), mass=str(.024 / len(pieces)),
                      condim="6", friction="1.6 .008 .0006", **attrs)


def _destination_kind(name):
    if name in {"hold", "none", ""}:
        return "hold"
    if name in {"mat", "pad", "plate", "target", "marker", "coaster", "spot", "mark"}:
        return "flat"
    return "container"


def _model_xml(task, start_xyz, goal_xy, yaw):
    root = ET.fromstring(_scene("red"))
    world = root.find("worldbody")
    table = world.find("geom[@name='table']")
    if task["table"] == "plain":
        table.attrib.pop("material")
        table.set("rgba", ".65 .64 .60 1")
    if "table_tone" in task:
        light, dark = TABLE_TONES[task["table_tone"]]
        if task["table"] == "checker":
            texture = root.find("asset/texture[@name='mat']")
            texture.set("rgb1", _vector(dark))
            texture.set("rgb2", _vector(light))
        else:
            table.set("rgba", _vector((*light, 1.0)))
    body = world.find("body[@name='block']")
    body.set("pos", _vector(start_xyz))
    body.set("euler", f"0 0 {yaw}")
    body.remove(body.find("geom"))
    _add_object(body, task)
    slot = world.find("body[@name='slot']")
    world.remove(slot)
    kind = _destination_kind(task["destination"])
    inner = .057 if task["destination"] == "plate" else .039
    if task["object"] == "screwdriver":
        inner = .073
    if task["destination"] in {"box", "bin", "basket"}:
        inner += .006
    floor_z = .003 if kind == "container" else .002
    if kind == "hold":
        return ET.tostring(root, encoding="unicode"), inner, 0.
    slot = ET.SubElement(world, "body", name="slot", pos=_vector((*goal_xy, 0.)))
    rgba = _rgba(task["destination_color"])
    if task["destination"] == "plate":
        ET.SubElement(slot, "geom", type="cylinder", pos=f"0 0 {floor_z / 2}",
                      size=f"{inner} {floor_z / 2}", rgba=rgba)
        return ET.tostring(root, encoding="unicode"), inner, floor_z
    if task["destination"] in {"bowl", "cup"}:
        ET.SubElement(slot, "geom", type="cylinder", pos=f"0 0 {floor_z / 2}",
                      size=f"{inner + .004} {floor_z / 2}", rgba=rgba)
        for angle in np.arange(16) * (2 * np.pi / 16):
            wall = inner + .002
            ET.SubElement(slot, "geom", type="box",
                          pos=_vector((wall * np.cos(angle), wall * np.sin(angle), .010)),
                          size=_vector((.002, wall * np.tan(np.pi / 16), .010)),
                          euler=_vector((0, 0, angle)), rgba=rgba)
        return ET.tostring(root, encoding="unicode"), inner, floor_z
    outer = inner + .003
    ET.SubElement(slot, "geom", type="box", pos=f"0 0 {floor_z / 2}",
                  size=f"{outer} {outer} {floor_z / 2}", rgba=rgba)
    if kind == "container":
        wall_z = .016 if task["destination"] in {"box", "bin", "basket"} else .011
        for axis in (0, 1):
            for sign in (-1, 1):
                pos, size = [0., 0., wall_z], [outer, outer, wall_z]
                pos[axis], size[axis] = sign * inner + sign * .0015, .0015
                ET.SubElement(slot, "geom", type="box", pos=_vector(pos),
                              size=_vector(size), rgba=rgba)
    return ET.tostring(root, encoding="unicode"), inner, floor_z


class SyntheticScene(SO101Sim):
    """One task and starting layout, shared by the expert and policy evaluation."""

    def __init__(self, task, seed, *, layout=None):
        import mujoco

        self.task = task
        self.mj = mujoco
        self.fps = FPS
        self.renderer = None
        self.kind = _destination_kind(task["destination"])
        scale = task.get("object_scale", 1.0)
        self.object_height = OBJECTS[task["object"]][1] * scale
        self.object_radius = OBJECTS[task["object"]][2] * scale
        if layout is None:
            layout = _model_xml(task, (0, 0, self.object_height), (0, 0), 0.)
        xml, self.inner, self.floor = layout
        self.model = mujoco.MjModel.from_xml_string(xml)
        if (tuple(self.model.joint(i).name for i in range(6)) != JOINTS
                or tuple(self.model.actuator(i).name for i in range(6)) != JOINTS
                or not np.array_equal(self.model.actuator_ctrlrange, LIMITS)):
            raise ValueError("Pinned robot joint order or limits changed")
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.object_geoms = {i for i in range(self.model.ngeom)
                             if self.model.geom(i).name.startswith("object_")}
        self.reset_episode(seed)

    def reset_episode(self, seed):
        """Choose a new layout while keeping the loaded scene and camera."""
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        task = self.task
        start = _table_xy(task["start_pan"] + self.rng.uniform(-.025, .025),
                          task.get("start_radius", .2112) + self.rng.uniform(-.007, .007))
        self.goal_xy = _table_xy(task["pan"] + self.rng.uniform(-.025, .025),
                                 task.get("goal_radius", .2112) + self.rng.uniform(-.005, .005))
        self.start_xyz = np.array([*start, self.object_height])
        yaw = task.get("object_yaw", 0.0) + self.rng.uniform(-.10, .10)
        self.initial_rad = _target(np.asarray(HOME) + self.rng.uniform(-.025, .025, 6))
        self.model.qpos0[6:9] = self.start_xyz
        self.model.qpos0[9:13] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if self.kind != "hold":
            self.model.body("slot").pos[:2] = self.goal_xy
        self.reset(self.initial_rad)

    @property
    def object_xyz(self):
        return self.data.qpos[6:9].copy()

    def wrist_image(self):
        """Render just the observation that feeds the trained wrist policy."""
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, height=256, width=256)
        options = self.mj.MjvOption()
        options.geomgroup[3:] = 0
        self.renderer.update_scene(self.data, camera="wrist_cam", scene_option=options)
        return self.renderer.render()

    def _measure(self):
        touching = set()
        for first, second in self.data.contact.geom:
            if first in self.object_geoms or second in self.object_geoms:
                other = second if first in self.object_geoms else first
                touching.add(self.model.body(self.model.geom_bodyid[other]).name)
        self.touched |= bool(JAWS & touching)
        grasp = JAWS <= touching
        self.grasped |= grasp
        xyz = self.object_xyz
        lift = float(xyz[2] - self.object_height)
        self.peak_lift = max(self.peak_lift, lift)
        if grasp and lift >= .03:
            self.lifted = True
            if self._hold_start is None:
                self._hold_start = self.ticks
        else:
            self._hold_start = None
        if self.kind == "hold":
            return
        at_rest = (np.linalg.norm(self.data.qvel[6:9]) < .01
                   and np.linalg.norm(self.data.qvel[9:12]) < .1)
        delta = xyz[:2] - self.goal_xy
        # The screwdriver is grasped by its handle, so check both pieces
        # against the target rather than guessing its footprint from the handle.
        if self.task["object"] == "screwdriver":
            inside = all(np.max(abs(self.data.geom_xpos[i, :2] - self.goal_xy))
                         + self.model.geom_size[i, :2].sum() < self.inner
                         for i in self.object_geoms)
        elif self.task["destination"] in {"bowl", "cup", "plate"}:
            inside = np.linalg.norm(delta) + self.object_radius < self.inner
        else:
            inside = np.max(abs(delta)) + self.object_radius < self.inner
        on_floor = abs(xyz[2] - self.object_height - self.floor) < .004
        if self.lifted and touching == {"slot"} and inside and on_floor and at_rest:
            self.settled += 1
        else:
            self.settled = 0

    def metrics(self):
        held = self.hold_seconds >= 1 and np.linalg.norm(
            self.object_xyz[:2] - self.start_xyz[:2]) < .04
        settled = self.settled / self.fps
        return {
            "frames": self.frames, "object_xyz_m": self.object_xyz.tolist(),
            "start_xyz_m": self.start_xyz.tolist(), "goal_xy_m": self.goal_xy.tolist(),
            "peak_lift_m": self.peak_lift, "both_jaws_contact": self.grasped,
            "grasped_lift_3cm": self.lifted, "hold_seconds": self.hold_seconds,
            "settled_seconds": settled, "success": bool(held if self.kind == "hold" else settled >= .30),
        }

    def _pose(self, xyz, gripper):
        # The 5-DOF arm has no independent yaw while pointing vertically.
        # Solve position and vertical pitch, keeping wrist roll near the known grasp.
        angles = HOLD_POSE.copy()
        angles[0] = -np.arctan2(xyz[1], xyz[0] - .0388353)
        angles[5] = gripper
        q_min, q_max = np.asarray(LIMITS).T
        jac = np.zeros((3, self.model.nv))
        ctrl_data = self.ik_data
        for _ in range(36):
            ctrl_data.qpos[:6] = angles
            self.mj.mj_forward(self.model, ctrl_data)
            jaw = ctrl_data.body("gripper")
            xyz_here = jaw.xpos + jaw.xmat.reshape(3, 3) @ GRASP_POINT
            residual = np.r_[xyz - xyz_here, .15 * (np.pi / 2 - angles[1:4].sum())]
            if np.linalg.norm(residual) < .00015:
                return angles
            self.mj.mj_jac(self.model, ctrl_data, jac, None, xyz_here, jaw.id)
            matrix = np.vstack((jac[:, :4], [0, .15, .15, .15]))
            update = np.linalg.lstsq(matrix, residual, rcond=None)[0]
            angles[:4] = np.clip(angles[:4] + np.clip(update, -.25, .25), q_min[:4], q_max[:4])
        raise RuntimeError(f"Could not reach target point {xyz.tolist()}")

    def expert_targets(self):
        """Make a smooth approach, physical grasp, and task-specific hold or placement."""
        start = self.start_xyz.copy()
        dest = np.r_[self.goal_xy, self.object_height + self.floor]
        close = .055
        opened = .56
        if self.task["object"] in {"ball", "orange", "apple", "fruit", "cup", "can",
                                   "bottle", "bread"}:
            close = .015
        lift_z = max(.073, start[2] + .041) + self.rng.uniform(-.004, .008)
        grip_xyz = start + [0, 0, .001]
        lift_xyz = np.r_[start[:2], lift_z]
        drop_xyz = dest + [0, 0, .017]
        path = [
            (18, self._pose(lift_xyz, opened)),
            (14, self._pose(grip_xyz, opened)),
            (12, self._pose(grip_xyz, close)),
            (18, self._pose(lift_xyz, close)),
        ]
        if self.kind != "hold":
            above = np.r_[dest[:2], lift_z]
            path.extend([
                (27, self._pose(above, close)),
                (13, self._pose(drop_xyz, close)),
                (14, self._pose(drop_xyz, opened)),
                (14, self._pose(above, opened)),
            ])
        path.append((FRAMES - sum(count for count, _ in path), path[-1][1]))
        previous = self.initial_rad
        for count, target in path:
            for t in np.linspace(0, np.pi, count + 1)[1:]:
                yield previous + (target - previous) * (.5 - .5 * np.cos(t))
            previous = target


def generate_episode(task, seed, *, render=True):
    """Return the state just before each command and score the actual physical result."""
    with SyntheticScene(task, seed) as sim:
        return _run_episode(sim, render=render)


def _run_episode(sim, *, render):
    states, targets, positions, wrist = [], [], [], []
    for frame, action in enumerate(sim.expert_targets()):
        states.append(sim.state)
        targets.append(action)
        positions.append(sim.object_xyz)
        if render and frame in WRIST_FRAMES:
            wrist.append(sim.wrist_image())
        sim.step(action)
    metrics = sim.metrics()
    return {
        "states_rad": np.asarray(states, dtype=np.float32),
        "targets_rad": np.asarray(targets, dtype=np.float32),
        "object_xyz": np.asarray(positions, dtype=np.float32),
        "wrist": np.asarray(wrist, dtype=np.uint8),
        "seed": np.asarray(sim.seed, dtype=np.int64),
        "success": np.asarray(metrics["success"]),
    }, metrics


def _collect_task(job):
    task, folder, episodes, first_seed = job
    folder.mkdir()
    saved = 0
    with (folder / "episodes.jsonl").open("x") as log, SyntheticScene(task, first_seed) as sim:
        for attempt in range(250):
            seed = first_seed + attempt
            sim.reset_episode(seed)
            data, metrics = _run_episode(sim, render=True)
            record = {"seed": seed, "metrics": metrics, "file": None}
            if metrics["success"]:
                name = f"{saved:03d}.npz"
                np.savez_compressed(folder / name, **data)
                record["file"] = name
                saved += 1
            log.write(json.dumps(record) + "\n")
            log.flush()
            if saved == episodes:
                break
    print(f"{task['id']}: {saved} successful episodes from {attempt + 1} attempts", flush=True)
    if saved < episodes:
        raise RuntimeError(f"{task['id']} yielded {saved} of {episodes} requested episodes")


def collect(tasks, output, episodes, *, workers=1, seed_offset=0):
    """Write only successful episodes while recording every attempted seed."""
    if seed_offset < 0 or seed_offset + len(tasks) * 1000 >= 9_000_000:
        raise ValueError("Collection seeds must stay below 9000000, reserved for evaluation")
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(task, output / task["id"], episodes, seed_offset + 1 + index * 1000)
            for index, task in enumerate(tasks)]
    if workers == 1:
        for job in jobs:
            _collect_task(job)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_collect_task, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=16, choices=range(1, 251), metavar="1-250")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    collect(tasks, args.output, args.episodes, workers=args.workers, seed_offset=args.seed_offset)


if __name__ == "__main__":
    main()
