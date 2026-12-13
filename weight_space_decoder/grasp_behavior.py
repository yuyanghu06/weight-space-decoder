"""Backpropagate a simulated action imitation loss into generated LoRA scores."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .grasp_objective import grasp_mse
from .grasp_recovery import CLOSE_FRAME, RECOVERY_FRAME
from .multilayer import predict
from .synthetic_baseline import ACTION_ROWS, ACTIONS_PER_VIEW
from .synthetic_scene import FRAMES

NOISE_WIDTH = 32
NOISE_DRAWS = (1, 2, 4, 8)
NORMAL_CLOSE_FRAME = 32


@dataclass(frozen=True)
class ImitationBatch:
    states: torch.Tensor
    images: torch.Tensor
    targets: torch.Tensor
    noise: torch.Tensor
    rows: torch.Tensor
    recovery: torch.Tensor
    episode_seed: int


def load_batch(
    episode_path, *, seed=17, actions_per_observation=10, view_count=1,
    grasp_views=False, noise_draws=1,
):
    """Read a deterministic sample of aligned observations from one accepted recording."""
    stride = actions_per_observation
    if stride not in (10, 50) or view_count < 1:
        raise ValueError("Choose a positive number of views and a 10- or 50-action interval")
    if noise_draws not in NOISE_DRAWS:
        raise ValueError("Choose 1, 2, 4 or 8 noise draws")
    frames = np.arange(0, FRAMES, stride)
    rng = torch.Generator().manual_seed(seed)
    with np.load(episode_path, allow_pickle=False) as episode:
        if not episode["success"].item():
            raise ValueError(f"Failed demonstration cannot be used for imitation: {episode_path}")
        recovery = "recovery_frame" in episode
        if recovery and episode["recovery_frame"].item() != RECOVERY_FRAME:
            raise ValueError(f"Wrong start frame for the recorded grasp correction: {episode_path}")
        episode_seed = int(episode["seed"].item())
        if not 0 < episode_seed < 9_000_000:
            raise ValueError(f"Expected a demonstration seed, not an evaluation seed: {episode_path}")
        first = RECOVERY_FRAME // stride if recovery else 0
        available = len(frames) - first
        if view_count > available:
            raise ValueError(f"Only {available} eligible views in {episode_path}")
        order = torch.randperm(available, generator=rng) + first
        if grasp_views:
            close = (CLOSE_FRAME if recovery else NORMAL_CLOSE_FRAME) // stride
            rows = torch.cat((torch.tensor([close]), order[order != close][:view_count - 1]))
        else:
            rows = order[:view_count]
        rows = rows.sort().values
        states = episode["states_rad"]
        targets = episode["targets_rad"]
        if stride == ACTIONS_PER_VIEW and ("wrist" in episode or not recovery):
            images = episode["wrist"]
        else:
            dense_stride = 10
            dense_frames = np.arange(0, FRAMES, dense_stride)
            if ("wrist_dense" not in episode or "wrist_dense_frames" not in episode
                    or not np.array_equal(episode["wrist_dense_frames"], dense_frames)):
                raise ValueError(f"Expected a saved wrist image every {dense_stride} actions: {episode_path}")
            dense = episode["wrist_dense"]
            if dense.shape != (len(dense_frames), 256, 256, 3) or dense.dtype != np.uint8:
                raise ValueError(f"Expected aligned dense RGB wrist images: {episode_path}")
            images = dense[::stride // dense_stride]
        if (
            states.shape != (FRAMES, ACTION_ROWS) or targets.shape != states.shape
            or not np.isfinite(states).all() or not np.isfinite(targets).all()
            or images.shape != (len(frames), 256, 256, 3) or images.dtype != np.uint8
        ):
            raise ValueError(f"Expected aligned RGB wrist images and finite six-joint angles: {episode_path}")
        draws = [
            torch.randn(view_count, ACTIONS_PER_VIEW, NOISE_WIDTH, generator=rng)
            for _ in range(noise_draws)
        ]
        return ImitationBatch(
            states=torch.from_numpy(states[frames[rows.numpy()]]).float(),
            images=torch.from_numpy(images[rows.numpy()]),
            targets=torch.from_numpy(targets.reshape(len(frames), stride, ACTION_ROWS)[rows.numpy()]).float(),
            noise=draws[0] if noise_draws == 1 else torch.stack(draws, dim=1),
            rows=rows,
            recovery=torch.full((view_count,), recovery, dtype=torch.bool),
            episode_seed=episode_seed,
        )


def paired_reach_loss(prediction, target):
    """Match how the arm moves differently between two first wrist views."""
    if prediction.shape != (2, ACTIONS_PER_VIEW, ACTION_ROWS) or target.shape != prediction.shape:
        raise ValueError("Expected paired predictions and targets of shape [2, 50, 6]")
    predicted_change = prediction[1, 18:44, :5] - prediction[0, 18:44, :5]
    target_change = target[1, 18:44, :5] - target[0, 18:44, :5]
    return (predicted_change - target_change).square().mean()


def behavior_loss(
    scores, basis, runner, task, batch, *, actions_per_observation=10, focus=2.0,
    checkpoint_policy=True, noise_draws=None, aligned_refresh=False, paired_reach_weight=0.,
):
    """Evaluate one task's live adapter against measured joint-action targets.

    The decoder and functional injection run inside checkpoint recomputation.
    Saving only the score tensor keeps the caller from holding all generated
    projection matrices and policy activations until its optimizer step.
    """
    from .grasp_inject import grasp_inject

    if scores.ndim != 2 or not scores.is_floating_point():
        raise ValueError("Expected floating generator scores with one row per layer")
    stride = actions_per_observation
    if aligned_refresh and stride != 10:
        raise ValueError("Aligned refresh requires 10 actions per observation")
    count = len(batch.rows)
    noise = batch.noise.unsqueeze(1) if batch.noise.ndim == 3 else batch.noise
    if (
        stride not in (10, 50) or count < 1
        or batch.states.shape != (count, ACTION_ROWS)
        or batch.targets.shape != (count, stride, ACTION_ROWS)
        or batch.images.ndim != 4 or batch.images.shape[0] != count or batch.images.shape[-1] != 3
        or batch.images.dtype != torch.uint8
        or noise.ndim != 4 or noise.shape[0] != count or noise.shape[1] not in NOISE_DRAWS
        or noise.shape[2:] != (ACTIONS_PER_VIEW, NOISE_WIDTH)
        or (noise_draws is not None and noise_draws != noise.shape[1])
    ):
        raise ValueError("Expected an aligned imitation batch with 1, 2, 4 or 8 noise draws per wrist view")
    if paired_reach_weight and (
        not math.isfinite(paired_reach_weight) or paired_reach_weight < 0
        or count != 2 or stride != ACTIONS_PER_VIEW or batch.rows.any() or batch.recovery.any()
        or not torch.equal(noise[0], noise[1])
    ):
        raise ValueError("Paired reach needs a positive weight and two ordinary first views with identical noise")
    if runner.policy.config.num_steps != 1 or runner.profile.units != "radians":
        raise ValueError("Imitation needs one-step SmolVLA with the radian policy profile")
    command = task["command"]
    if not command.strip():
        raise ValueError("Keep the simulator's original command for imitation")

    def predict_draw(coordinates, draw):
        factors = basis(coordinates)
        with grasp_inject(runner.policy, factors):
            prediction = predict(runner, command, batch.states, batch.images, draw)
        if aligned_refresh:
            # Each example may have a different position in its 50-step plan.
            # For instance, frames 20 and 70 both supervise predictions 20:30.
            offset = (batch.rows.to(prediction.device) * stride) % ACTIONS_PER_VIEW
            indices = offset[:, None] + torch.arange(stride, device=prediction.device)
            return prediction.gather(1, indices[:, :, None].expand(-1, -1, ACTION_ROWS)).float()
        return prediction[:, :stride].float()

    recompute = checkpoint_policy and torch.is_grad_enabled() and scores.requires_grad
    draws = (batch.noise,) if batch.noise.ndim == 3 else noise.unbind(dim=1)
    predictions = [
        checkpoint(predict_draw, scores, draw, use_reentrant=False)
        if recompute else predict_draw(scores, draw)
        for draw in draws
    ]
    # Match rollout: average commands before comparing them to the recorded action.
    mean = predictions[0] if len(predictions) == 1 else torch.stack(predictions).mean(dim=0)
    target = batch.targets.to(device=mean.device, dtype=torch.float32)
    loss = grasp_mse(mean, target, batch.rows, focus, actions_per_observation=stride, recovery=batch.recovery)
    if paired_reach_weight:
        loss = loss + paired_reach_weight * paired_reach_loss(mean, target)
    return loss
