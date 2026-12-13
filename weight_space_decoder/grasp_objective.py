"""Opt-in training weights and measured preparation for an SO-101 grasp."""

import math

import numpy as np
import torch

from .multilayer_reward import reward
from .synthetic_scene import FRAMES, GRASP_POINT, SyntheticScene

CLOSE_STEPS = 12
OPEN_THRESHOLD = 0.40
ALIGNMENT_RANGE_M = 0.04
GRASP_POINT_HEIGHT_M = 0.001


def grasp_mse(prediction, target, rows, focus=1.0, *, actions_per_observation=50, recovery=None):
    """Give extra weight to arm alignment and jaw closure in expert action targets."""
    actions = actions_per_observation
    if (
        not math.isfinite(focus) or focus < 1 or not 1 <= actions <= 50 or FRAMES % actions
        or prediction.ndim != 3 or target.ndim != 3
        or prediction.shape[0] != target.shape[0] or min(prediction.shape[1], target.shape[1]) < actions
        or prediction.shape[2] != 6 or target.shape[2] != 6
    ):
        raise ValueError("Expected six-joint chunks, a focus of at least one, and an even 150-frame split")
    error = (prediction[:, :actions] - target[:, :actions]).square()
    if focus == 1.0:
        return error.mean()
    rows = torch.as_tensor(rows, device=error.device)
    recovery = (
        torch.zeros_like(rows, dtype=torch.bool) if recovery is None
        else torch.as_tensor(recovery, device=error.device, dtype=torch.bool)
    )
    if rows.shape != (len(error),) or recovery.shape != rows.shape:
        raise ValueError("Provide one observation row index and recovery flag per sample")
    frames = (rows % (FRAMES // actions))[:, None] * actions + torch.arange(actions, device=error.device)
    start = torch.where(recovery, 50, 0)
    close = torch.where(recovery, 72, 32)
    end = close + CLOSE_STEPS
    reach_mask = (frames >= start[:, None]) & (frames < end[:, None])
    close_mask = (frames >= close[:, None]) & (frames < end[:, None])
    arm = error[:, :, :5] * (1 + (focus - 1) * reach_mask[:, :, None])
    jaw = error[:, :, 5] * (1 + (focus**2 - 1) * close_mask)
    # Keep the expected scale comparable to ordinary MSE over a recording.
    # Recovery training excludes the deliberately missed first 50 steps.
    normalizer = 1 + (
        (focus - 1) * 5 * (end - start) + (focus**2 - 1) * CLOSE_STEPS
    ) / ((FRAMES - start) * 6)
    return ((arm.sum((1, 2)) + jaw.sum(1)) / (actions * 6 * normalizer)).mean()


class GraspFocusScene(SyntheticScene):
    """Record grip alignment before moving the object, using the original physics."""

    def reset_episode(self, seed):
        self.reach_alignment_m = None
        self.close_alignment_m = None
        super().reset_episode(seed)

    def step(self, target_rad):
        previous = self.data.ctrl[5]
        # Measure before stepping so pushing the object cannot make this
        # close look better than the grip position that initiated it.
        open_jaw = previous >= OPEN_THRESHOLD
        if not self.lifted and open_jaw:
            jaw = self.data.body("gripper")
            grip = jaw.xpos + jaw.xmat.reshape(3, 3) @ GRASP_POINT
            point = self.object_xyz + [0, 0, GRASP_POINT_HEIGHT_M]
            distance = float(np.linalg.norm(grip - point))
            if self.reach_alignment_m is None or distance < self.reach_alignment_m:
                self.reach_alignment_m = distance
            if target_rad[5] < OPEN_THRESHOLD and (
                self.close_alignment_m is None or distance < self.close_alignment_m
            ):
                self.close_alignment_m = distance
        super().step(target_rad)

    def metrics(self):
        return dict(
            super().metrics(),
            reach_alignment_m=self.reach_alignment_m,
            close_alignment_m=self.close_alignment_m,
        )


def alignment_score(distance):
    if distance is None:
        return 0.0
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Expected a finite, nonnegative measured grip distance")
    return max(0.0, 1.0 - distance / ALIGNMENT_RANGE_M)


def grasp_reward(task, metrics):
    """Keep completion decisive and give closer, lifted failures a better score."""
    baseline = reward(task, metrics)
    if metrics["success"]:
        return baseline
    reach = alignment_score(metrics["reach_alignment_m"])
    close = alignment_score(metrics["close_alignment_m"])
    contact = float(metrics["both_jaws_contact"])
    lift = float(metrics["grasped_lift_3cm"])
    # The original task-specific measure still distinguishes failures after a lift.
    task_progress = (baseline + 1.0) / 0.9
    progress = 0.15 * reach + 0.30 * close + 0.15 * contact + 0.25 * lift + 0.15 * task_progress
    return min(-0.1, -1.0 + 0.9 * progress)
