"""Script a measured off-axis wrist view and a corrective approach in MuJoCo."""

import numpy as np

from .synthetic_scene import FRAMES, GRASP_POINT, WRIST_FRAMES, SyntheticScene, _run_episode

RECOVERY_SEED_OFFSET = 2_000_000
DENSE_NORMAL_SEED_OFFSET = 3_000_000
RECOVERY_FRAME = WRIST_FRAMES[1]
CLOSE_FRAME = RECOVERY_FRAME + 10 + 12
OPEN = 0.56


def slide(previous, target, count):
    """Ease from one six-joint target to the next without abrupt commands."""
    for phase in np.linspace(0.0, np.pi, count + 1)[1:]:
        yield previous + (target - previous) * (0.5 - 0.5 * np.cos(phase))


class RecoveryScene(SyntheticScene):
    """Approach the wrong lateral position before a vision-aligned action chunk."""

    def grasp_point(self):
        body = self.data.body("gripper")
        return body.xpos + body.xmat.reshape(3, 3) @ GRASP_POINT

    def expert_targets(self):
        start = self.start_xyz.copy()
        radial = start[:2] - [0.0388353, 0.0]
        lateral = np.array([-radial[1], radial[0]]) / np.linalg.norm(radial)
        signed_offset = (-1 if self.seed % 2 else 1) * self.rng.uniform(0.013, 0.019)
        approach_z = start[2] + 0.035
        displaced = np.r_[start[:2] + signed_offset * lateral, approach_z]
        offset_pose = self._pose(displaced, OPEN)
        yield from slide(self.initial_rad, offset_pose, 32)
        for _ in range(RECOVERY_FRAME - 32):
            yield offset_pose

        # The frame-50 observation contains the actual offset after physics.
        # Use simulator object position only for generating the demonstration.
        pickup = self.object_xyz
        recovery_error = self.grasp_point()[:2] - pickup[:2]
        self.recovery = {
            "frame": RECOVERY_FRAME,
            "commanded_offset_m": signed_offset,
            "error_xy_m": recovery_error.tolist(),
        }
        align_pose = self._pose(np.r_[pickup[:2], approach_z], OPEN)
        grip_xyz = pickup + [0.0, 0.0, 0.001]
        grip_pose = self._pose(grip_xyz, OPEN)
        yield from slide(self.state, align_pose, 10)
        yield from slide(align_pose, grip_pose, 12)
        self.recovery["preclose_error_xy_m"] = (self.grasp_point()[:2] - self.object_xyz[:2]).tolist()

        close = 0.015 if self.task["object"] in {
            "ball", "orange", "apple", "fruit", "cup", "can", "bottle", "bread",
        } else 0.055
        closed = self._pose(grip_xyz, close)
        lift_z = max(0.073, pickup[2] + 0.041)
        lifted = self._pose(np.r_[pickup[:2], lift_z], close)
        yield from slide(grip_pose, closed, 12)
        yield from slide(closed, lifted, 16)

        if self.kind == "hold":
            for _ in range(FRAMES - WRIST_FRAMES[2]):
                yield lifted
            return
        dest = np.r_[self.goal_xy, self.object_height + self.floor]
        above = self._pose(np.r_[dest[:2], lift_z], close)
        drop = self._pose(dest + [0.0, 0.0, 0.017], close)
        release = self._pose(dest + [0.0, 0.0, 0.017], OPEN)
        clear = self._pose(np.r_[dest[:2], lift_z], OPEN)
        yield from slide(lifted, above, 16)
        yield from slide(above, drop, 9)
        yield from slide(drop, release, 9)
        yield from slide(release, clear, 10)
        for _ in range(FRAMES - WRIST_FRAMES[2] - 44):
            yield clear


def run_dense_episode(sim, *, stride):
    """Record more wrist views while keeping the original episode fields."""
    states, targets, positions, wrist = [], [], [], []
    frames = tuple(range(0, FRAMES, stride))
    for frame, action in enumerate(sim.expert_targets()):
        states.append(sim.state)
        targets.append(action)
        positions.append(sim.object_xyz)
        if frame in frames:
            wrist.append(sim.wrist_image())
        sim.step(action)
    metrics = sim.metrics()
    images = np.asarray(wrist, dtype=np.uint8)
    return {
        "states_rad": np.asarray(states, dtype=np.float32),
        "targets_rad": np.asarray(targets, dtype=np.float32),
        "object_xyz": np.asarray(positions, dtype=np.float32),
        "wrist": images[[frames.index(frame) for frame in WRIST_FRAMES]],
        "wrist_dense": images,
        "wrist_dense_frames": np.asarray(frames, dtype=np.int64),
        "seed": np.asarray(sim.seed, dtype=np.int64),
        "success": np.asarray(metrics["success"]),
    }, metrics


def run_recovery_episode(sim, *, render=True, stride=None):
    """Return regular training tensors plus measured correction evidence."""
    if render and stride is not None:
        data, metrics = run_dense_episode(sim, stride=stride)
    else:
        data, metrics = _run_episode(sim, render=render)
    recovery = sim.recovery
    metrics["recovery"] = recovery
    data.update(
        recovery_frame=np.asarray(recovery["frame"], dtype=np.int64),
        recovery_close_frame=np.asarray(CLOSE_FRAME, dtype=np.int64),
        recovery_error_xy_m=np.asarray(recovery["error_xy_m"], dtype=np.float32),
        preclose_error_xy_m=np.asarray(recovery["preclose_error_xy_m"], dtype=np.float32),
    )
    return data, metrics
