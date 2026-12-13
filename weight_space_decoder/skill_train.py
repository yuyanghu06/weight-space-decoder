"""Fit each movement policy to its own successful wrist observations and joint commands."""

import json
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from .generated_movement import _FEEDBACK_SCHEMA, flatten, load_policy, predict, save_policy, unpack
from .grasp_camera import camera_inputs
from .grasp_pickup import Pickup
from .grasp_table import saturation_filter
from .movement_specialists import FRAMES as PREFIX, fit_transfer, transfer_features
from .skill_collect import DEMOS, digest, run, task_list, task_seed
from .skill_scene import family
from .so101 import JOINTS
from .synthetic_scene import FPS, FRAMES

# One complete sorting policy has two consecutive camera-conditioned movements.
PAIR = dict(format="so101-two-movements-v1", joints=list(JOINTS), units="radians",
            fps=FPS, segment_frames=FRAMES, wrist="rgb-u8-256", mask="saturation-61")
# The second wrist observation is relative to the start of each 150-frame segment.
PAIR_V2 = dict(_FEEDBACK_SCHEMA, format="so101-two-movements-v2", segment_frames=FRAMES, frames=2 * FRAMES)


def _pair_schema(weights):
    """Validate both rows before choosing the camera contract for their width."""
    state = unpack(weights)
    if len(weights) != 2 or not weights.isfinite().all():
        raise ValueError("Expected two complete, finite movements")
    for name, value in state.items():
        if name.endswith("scale") and (value <= 0).any():
            raise ValueError(f"Expected positive movement scales in {name}")
    return PAIR_V2 if "feedback.weight" in state else PAIR


def save_movements(path, weights):
    if weights.ndim != 2:
        raise ValueError("Expected a matrix with one or two movement rows")
    if len(weights) == 1:
        save_policy(weights[0], path)
        return
    weights = weights.detach().cpu().contiguous()
    schema = _pair_schema(weights)
    save_file({"movements": weights}, path, metadata={"schema": json.dumps(schema)})


def load_movements(path):
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            if "movements" in handle.keys():
                weights = handle.get_tensor("movements")
                schema = json.loads((handle.metadata() or {}).get("schema", "null"))
                if handle.keys() != ["movements"] or schema != _pair_schema(weights):
                    raise ValueError("Invalid two-movement policy schema")
                return weights
    except SafetensorError as error:
        raise ValueError("Invalid movement safetensors file") from error
    return load_policy(path)[None]


def examples(folder, task, index):
    record = json.loads((folder / "collection.json").read_text())
    data = folder / "demos.npz"
    if (record["task"] != task or digest(data) != record["demos_sha256"]
            or digest(Path(family(task["behavior"]).__file__)) != record["source_sha256"]):
        raise ValueError("Task, scene or training data changed")
    good = [a["seed"] for a in record["attempts"] if a["success"]]
    first = task_seed(task["behavior"], index)
    with np.load(data, allow_pickle=False) as f:
        seeds, y, states, images = (f[k] for k in ("seeds", "targets_rad", "qpos", "wrist"))
    segments = 2 if task["behavior"] == "sort" else 1
    if (len(set(good)) != DEMOS or len(seeds) != DEMOS or seeds.tolist() != good
            or min(good) < first or max(good) >= first + 250
            or y.shape != (DEMOS, segments * FRAMES, 6)
            or states.shape[:2] != (DEMOS, segments * FRAMES + 1)
            or images.shape != (DEMOS, segments, 256, 256, 3)
            or not np.isfinite(y).all() or not np.isfinite(states).all()):
        raise ValueError("Expected 50 distinct successful episodes in this task's seed range")
    for part in range(segments):
        start = part * FRAMES
        views = np.stack([saturation_filter(image) for image in images[:, part]])
        x = camera_inputs(states[:, start, :6], views)
        yield x, torch.from_numpy(y[:, start:start + FRAMES])


def learn(x, y, steps, initial_penalty):
    """Fit a 16-component motion basis, then learn its scores from the wrist and arm."""
    torch.manual_seed(17)
    model = Pickup(PREFIX)
    model.prepare(x, y[:, :PREFIX])
    with torch.no_grad():
        # A constant image statistic in the demonstrations has no predictive value.
        silent = x.std(0) < 1e-6
        model.x_scale[silent] = 1e20
        z = ((x - model.x_mean) / model.x_scale).double()
        target = ((y[:, :PREFIX] - model.y_mean) / model.y_scale).flatten(1).double()
        scores = target @ torch.linalg.pinv(model.basis.double(), rtol=1e-4)
        gram = z.T @ z
        gram.diagonal().add_(initial_penalty)
        model.linear.weight.copy_(torch.linalg.solve(gram, z.T @ scores).T)
        model.linear.bias.zero_()
        model.residual[-1].weight.zero_()
        model.residual[-1].bias.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(steps):
        loss = F.smooth_l1_loss((model(x) - y[:, :PREFIX]) / model.y_scale,
                                torch.zeros_like(y[:, :PREFIX]), beta=.1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def finish(model, x, y, penalty):
    pickup = model(x)[None]
    features = transfer_features(pickup).float()
    center, scale = features.mean(1), features.std(1).clamp_min(.002)
    tail = fit_transfer(pickup, y[None], center, scale, penalty)
    state = {f"pickup.{k}": v for k, v in model.state_dict().items()}
    state.update({f"transfer.{k}": v[0] for k, v in tail.items()})
    return flatten(state)


def fit_segment(x, y):
    # Only use demonstrations to choose regularization. The simulator test
    # starts never enter either the calibration or the final 50-example fit.
    steps = 24
    candidates = {}
    for initial in (.001, .01, .1, 1., 5.):
        pilot = learn(x[:40], y[:40], steps, initial)
        for strength in (.01, .1, 1., 10., 100.):
            w = finish(pilot, x[:40], y[:40], strength)
            errors = (predict(w[None], x[None, 40:])[0] - y[40:]).abs()
            candidates[initial, strength] = float(errors.mean())
    initial, penalty = min(candidates, key=candidates.get)
    weights = finish(learn(x, y, steps, initial), x, y, penalty)
    error = (predict(weights[None], x[None])[0] - y).abs()
    return weights, dict(steps=steps, initial_penalty=initial, penalty=penalty,
                         validation_mae_rad=candidates[initial, penalty],
                         training_mae_rad=float(error.mean()), max_error_rad=float(error.max()))


def train_one(root, behavior, index):
    """Train independent SO-101 movement weights from 50 successful demonstrations."""
    torch.set_num_threads(1)
    task = task_list(behavior)[index]
    folder = root / behavior / task["id"]
    fitted = [fit_segment(x, y) for x, y in examples(folder, task, index)]
    weights = torch.stack([w for w, _ in fitted])
    path = folder / "policy.safetensors"
    temp = folder / "training.safetensors"
    save_movements(temp, weights)
    if not torch.equal(load_movements(temp), weights):
        raise RuntimeError("Exported policy failed exact reload")
    temp.replace(path)
    info = dict(id=task["id"], behavior=behavior, demos=DEMOS, segments=[r for _, r in fitted],
                policy_sha256=digest(path), demos_sha256=digest(folder / "demos.npz"))
    (folder / "training.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return task["id"], info["policy_sha256"][:10]


if __name__ == "__main__":
    run(train_one)
