"""Run absolute SO-101 joint targets in an isolated MuJoCo tabletop scene."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
LIMITS = (
    (-1.91986, 1.91986), (-1.74533, 1.74533), (-1.69, 1.69),
    (-1.65806, 1.65806), (-2.74385, 2.84121), (-0.17453, 1.74533),
)
REVISION = "3abca2e302625cec9429c49806121ea2855cef81"
ASSETS = Path(".runs/so101") / REVISION


def fetch():
    """Download the licensed model and only the meshes it uses, once."""
    url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REVISION}/robotstudio_so101"
    (ASSETS / "assets").mkdir(parents=True, exist_ok=True)

    def get(name):
        target = ASSETS / name
        if not target.exists():
            with urlopen(f"{url}/{name}", timeout=60) as response:
                target.write_bytes(response.read())
        return target

    get("LICENSE")
    for mesh in ET.parse(get("so101.xml")).findall("./asset/mesh"):
        get(f"assets/{mesh.attrib['file']}")


# A 28 mm cube and an open red square tray with an 80 mm interior.
START = np.array([0.250, 0.0, 0.014])
GOAL = np.array([0.198, -0.139])
HOME = (0.0, -0.55, 0.45, 1.15, 0.049, 0.60)


def _scene(scene):
    if scene not in ("red", "purple"):
        raise ValueError("Expected 'red' or 'purple' tabletop scene")
    path = ASSETS / "so101.xml"
    if not path.exists():
        raise FileNotFoundError("First run python -m weight_space_decoder.so101 fetch")
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str((ASSETS / "assets").resolve()))
    root.find("option").set("timestep", str(1 / 600))
    root.find("asset").extend(ET.fromstring("""
        <asset>
          <texture type="skybox" builtin="gradient" width="128" height="128"
                   rgb1=".89 .9 .91" rgb2=".54 .56 .52"/>
          <texture name="mat" type="2d" builtin="checker" width="256" height="256"
                   rgb1=".15 .16 .18" rgb2=".83 .82 .78"/>
          <material name="checker" texture="mat" texrepeat="16 16"/>
        </asset>"""))
    world = root.find("worldbody")
    world.extend(ET.fromstring(f"""
        <worldbody>
          <light pos=".3 .35 .9" dir="0 -.4 -1" diffuse=".7 .7 .7"/>
          <geom name="table" type="box" pos=".20 0 -.025" size=".45 .45 .025"/>
          <camera name="front" pos=".70 .04 .36" xyaxes="0 1 0 -.40 0 1" fovy="51"/>
          <camera name="side" pos=".20 .60 .34" xyaxes="-1 0 0 0 -.38 1" fovy="48"/>
          <camera name="top" pos=".20 0 .72" xyaxes="0 -1 0 1 0 0" fovy="51"/>
          <camera name="belly" pos=".10 0 .046" xyaxes="0 -1 0 0 0 1" fovy="64"/>
          <body name="block" pos="{START[0]} {START[1]} {START[2]}">
            <freejoint/>
            <geom name="cube" type="box" size=".014 .014 .014" rgba=".92 .04 .03 1"
                  mass=".025" condim="6" friction="1 .005 .0005"/>
          </body>
          <body name="slot" pos="{GOAL[0]} {GOAL[1]} 0">
            <geom type="box" pos="0 0 .001" size=".046 .046 .001" rgba=".5 .03 .03 1"/>
          </body>
        </worldbody>"""))
    for axis in (0, 1):
        for sign in (-1, 1):
            pos, size = ["0", "0", ".012"], [".046", ".046", ".012"]
            pos[axis], size[axis] = str(sign * .043), ".003"
            ET.SubElement(world.find("./body[@name='slot']"), "geom", type="box",
                          pos=" ".join(pos), size=" ".join(size), rgba=".85 .04 .03 1")
    if scene == "red":
        world.find("geom[@name='table']").set("material", "checker")
    else:
        world.find(".//geom[@name='cube']").set("rgba", ".34 .19 .56 1")
        for geom in world.findall("body[@name='slot']/geom"):
            geom.set("rgba", ".65 .48 .28 1")
    return ET.tostring(root, encoding="unicode")


def _target(values):
    q = np.asarray(values, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Expected six finite joint angles in radians")
    if (q < np.array(LIMITS)[:, 0] - 1e-6).any() or (q > np.array(LIMITS)[:, 1] + 1e-6).any():
        raise ValueError("Joint angles outside the SO-101 actuator limits")
    return q


class SO101Sim:
    """Step the simulated arm at the target file's rate, measuring actual motion."""

    def __init__(self, fps=30, initial_rad=None, scene="red", cube_xy_m=None):
        import mujoco

        if not 0 < fps <= 600:
            raise ValueError("fps must be positive and at most 600")
        self.mj = mujoco
        self.scene = scene
        self.model = mujoco.MjModel.from_xml_string(_scene(scene))
        if (tuple(self.model.joint(i).name for i in range(6)) != JOINTS or
                tuple(self.model.actuator(i).name for i in range(6)) != JOINTS or
                not np.array_equal(self.model.actuator_ctrlrange, LIMITS)):
            raise ValueError("Model joint order or limits changed")
        self.data = mujoco.MjData(self.model)
        self.fps = fps
        self.renderer = None
        self.reset(initial_rad, cube_xy_m)

    def reset(self, initial_rad=None, cube_xy_m=None):
        self.mj.mj_resetData(self.model, self.data)
        self.frames = self.ticks = self.settled = 0
        self._hold_start = None
        self.touched = self.grasped = self.lifted = False
        self.peak_lift = 0.0
        self.data.qpos[:6] = self.data.ctrl[:] = _target(HOME if initial_rad is None else initial_rad)
        if cube_xy_m is not None:
            self.data.qpos[6:8] = cube_xy_m
        self.mj.mj_forward(self.model, self.data)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.renderer is not None:
            self.renderer.close()

    @property
    def state(self):
        return self.data.qpos[:6].copy()

    @property
    def hold_seconds(self):
        """Elapsed time since the start of the current two-jaw lift, sampled per frame."""
        return 0.0 if self._hold_start is None else (self.ticks - self._hold_start) / 600

    def images(self):
        """Current 256 × 256 uint8 RGB images, rendered without a window."""
        if self.renderer is None:
            self.renderer = self.mj.Renderer(self.model, height=256, width=256)
        images = {}
        options = self.mj.MjvOption()
        options.geomgroup[3:] = 0  # Hide collision proxies.
        for camera in ("front", "side", "top", "belly", "wrist_cam"):
            self.renderer.update_scene(self.data, camera=camera, scene_option=options)
            images[camera.removesuffix("_cam")] = self.renderer.render()
        if self.scene == "purple":
            # This dataset labels an inverted gripper view as "front".
            images["front"] = images["wrist"][::-1, ::-1].copy()
        return images

    def step(self, target_rad):
        self.data.ctrl[:] = _target(target_rad)
        self.frames += 1
        ticks = round(self.frames * 600 / self.fps)
        self.mj.mj_step(self.model, self.data, nstep=ticks - self.ticks)
        self.ticks = ticks
        self.mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or abs(self.data.time - ticks / 600) > 1e-6:
            raise RuntimeError("MuJoCo failed to integrate the target trajectory")
        self._measure()

    def _measure(self):
        touching = set()
        cube = self.model.geom("cube").id
        for pair in self.data.contact.geom:
            if cube in pair:
                other = pair[1] if pair[0] == cube else pair[0]
                touching.add(self.model.body(self.model.geom_bodyid[other]).name)
        jaws = {"gripper", "moving_jaw_so101_v1"}
        self.touched |= bool(jaws & touching)
        grasp = jaws <= touching
        self.grasped |= grasp
        xyz = self.data.qpos[6:9]
        lift = float(xyz[2] - START[2])
        self.peak_lift = max(self.peak_lift, lift)
        if grasp and lift >= 0.03:
            self.lifted = True
            if self._hold_start is None:
                self._hold_start = self.ticks
        else:
            self._hold_start = None
        at_rest = (np.linalg.norm(self.data.qvel[6:9]) < .01 and
                   np.linalg.norm(self.data.qvel[9:12]) < .1)
        inside = np.all(abs(xyz[:2] - GOAL) <= .026) and abs(xyz[2] - .016) < .002
        if self.lifted and inside and touching == {"slot"} and at_rest:
            self.settled += 1
        else:
            self.settled = 0

    def metrics(self):
        return {
            "frames": self.frames,
            "seconds": self.ticks / 600,
            "state_rad": self.state.tolist(),
            "cube_xyz_m": self.data.qpos[6:9].tolist(),
            "jaw_contact": self.touched,
            "both_jaws_contact": self.grasped,
            "peak_lift_m": self.peak_lift,
            "grasped_lift_3cm": self.lifted,
            "hold_seconds": self.hold_seconds,
            "settled_in_slot_s": self.settled / self.fps,
            "success": self.settled / self.fps >= .30,
        }


def replay(record):
    if tuple(record["joint_names"]) != JOINTS:
        raise ValueError(f"Expected joint_names in order {JOINTS}")
    if not record["targets_rad"]:
        raise ValueError("targets_rad is empty")
    with SO101Sim(fps=record["fps"], initial_rad=record.get("initial_rad"),
                  scene=record.get("scene", "red"), cube_xy_m=record.get("cube_xy_m")) as sim:
        for target in record["targets_rad"]:
            sim.step(target)
        return sim.metrics()


def demonstration(lift_only=False, scene="red"):
    """A scripted physics control for this layout, independent of any learned policy."""
    # Solved against Menagerie for a vertical approach, then a rotation over the slot.
    above = (.008180, .058776, 1.503841)
    near = (.062355, .277810, 1.230631)
    low = (.107232, .338184, 1.125381)
    drop = (.030543, .203014, 1.337239)
    opened, closed = .46, .055

    def pose(arm, grip, pan=0.):
        return (pan, *arm, .048679, grip)

    if lift_only:
        initial = pose(above, opened)
        path = [
            (10, pose(near, opened)), (7, pose(low, opened)), (10, pose(low, closed)),
            (8, pose(near, closed)), (15, pose(above, closed)),
        ]
    else:
        initial = HOME
        path = [
            (16, pose(above, opened)), (8, pose(near, opened)), (6, pose(low, opened)),
            (10, pose(low, closed)), (10, pose(near, closed)), (14, pose(above, closed)),
            (36, pose(above, closed, .72)), (10, pose(drop, closed, .72)),
            (12, pose(drop, opened, .72)), (28, pose(above, opened, .72)),
        ]
    targets, states = [], []
    with SO101Sim(initial_rad=initial, scene=scene) as sim:
        previous = np.array(initial)
        for count, target in path:
            for t in np.linspace(0, np.pi, count + 1)[1:]:
                action = previous + (target - previous) * (.5 - .5 * np.cos(t))
                states.append(sim.state.tolist())
                targets.append(action.tolist())
                sim.step(action)
            previous = np.array(target)
        return {
            "source": "scripted", "joint_names": JOINTS, "fps": sim.fps, "scene": scene,
            "initial_rad": initial, "targets_rad": targets, "states_rad": states,
            "metrics": sim.metrics(),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="Download the pinned Menagerie model")
    demo = commands.add_parser("demo", help="Save a scripted positive control")
    demo.add_argument("--lift-only", action="store_true")
    demo.add_argument("--scene", default="red", choices=("red", "purple"))
    demo.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("replay", help="Apply absolute radian targets to the simulated arm")
    run.add_argument("targets", type=Path)
    run.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch()
    elif args.command == "demo":
        record = demonstration(args.lift_only, args.scene)
        args.output.write_text(json.dumps(record) + "\n")
        print(json.dumps(record["metrics"], indent=2))
    else:
        result = json.dumps(replay(json.loads(args.targets.read_text())), indent=2)
        if args.output:
            args.output.write_text(result + "\n")
        print(result)


if __name__ == "__main__":
    main()
