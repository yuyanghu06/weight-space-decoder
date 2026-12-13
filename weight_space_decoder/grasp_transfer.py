"""Fit the last 88 arm commands from recorded pickups and a predicted direction."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .grasp_camera import RECORDINGS, partition
from .synthetic_scene import FRAMES


def direction(pan):
    """The mean pan of commands 90–100 is already available in the second prediction."""
    return torch.where(pan.abs() < .25, 0, pan.sign()).long()


def features(pickup):
    # Use the arm pose at the bottom of the reach and all six commands after lifting.
    return torch.cat((pickup[:, 32, :4], pickup[:, 61]), dim=1).double()


def fit(paths):
    if paths.ndim != 3 or paths.shape[1:] != (FRAMES, 6) or not paths.isfinite().all():
        raise ValueError("Expected 150 finite six-joint commands per recording")
    x = features(paths)
    y = paths[:, 62:].double().flatten(1)
    labels = direction(paths[:, 89:100, 0].double().mean(1))
    models = {}
    for key in (-1, 0, 1):
        inputs, outputs = x[labels == key], y[labels == key]
        if len(inputs) < 2:
            raise ValueError("Need examples of left, hold and right movements")
        center = inputs.mean(0)
        scale = inputs.std(0).clamp_min(.001)
        baseline = outputs.mean(0)
        normalized = (inputs - center) / scale
        # Ridge regression with one unit of shrinkage on standardized inputs.
        gram = normalized.T @ normalized
        gram.diagonal().add_(1.)
        coefficients = torch.linalg.solve(gram, normalized.T @ (outputs - baseline))
        models[key] = dict(count=len(inputs), center=center, scale=scale,
                           mean=baseline, coefficients=coefficients)
    return models


def predict(models, pickup, pan):
    """Predict only from the learned pickup and the generated policy's turn estimate."""
    if pickup.shape != (len(pan), 62, 6) or pan.ndim != 1 or not pan.isfinite().all():
        raise ValueError("Expected a predicted pickup and finite pan per scene")
    x = features(pickup)
    labels = direction(pan)
    result = x.new_empty((len(x), (FRAMES - 62) * 6))
    for key in (-1, 0, 1):
        model = models[key]
        rows = labels == key
        normalized = (x[rows] - model["center"]) / model["scale"]
        result[rows] = model["mean"] + normalized @ model["coefficients"]
    return result.view(len(x), FRAMES - 62, 6)


def train(accepted, episodes, output):
    groups = partition(accepted)
    samples, digest = [], sha256()
    for names in groups["fit"].values():
        for name in names:
            paths = sorted((episodes / name).glob("*.npz"))
            if len(paths) != RECORDINGS:
                raise ValueError(f"Expected {RECORDINGS} recordings for {name}")
            for path in paths:
                with np.load(path, allow_pickle=False) as demo:
                    if ("recovery_frame" in demo or not demo["success"].item()
                            or not 0 < demo["seed"].item() < 9_000_000):
                        raise ValueError("Expected successful original training demonstrations")
                    commands = demo["targets_rad"]
                samples.append(commands)
                digest.update(f"{name}/{path.name}".encode())
                digest.update(commands.tobytes())
    models = fit(torch.from_numpy(np.stack(samples)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save(dict(groups=groups, models=models, fit_sha256=digest.hexdigest(),
                        accepted_sha256=sha256(accepted.read_bytes()).hexdigest()), handle)
    return {key: value["count"] for key, value in models.items()}


def command_direction(command):
    """Control experiment for the three fixed templates in the original simulator."""
    if "hold it" in command:
        return 0
    if command.endswith("arm's right."):
        return 1
    if command.endswith("arm's left."):
        return -1
    raise ValueError("The template comparison needs a left, right or hold command")


def _apply(scenes, targets):
    from .policy import HIGH, LOW

    if not targets.isfinite().all():
        raise ValueError("Expected finite transfer actions")
    for scene, path in zip(scenes, targets, strict=True):
        for action in np.clip(path.numpy(), LOW, HIGH):
            scene.step(action)


@torch.no_grad()
def compare(runner, task, scenes, pickup, models):
    """Run the generator and three paired controls from the same initial observations."""
    from .grasp_camera import camera_inputs
    from .synthetic_fit import observe
    from .synthetic_rollout import DRAW_SEEDS, _noise, play

    def view():
        angles = np.stack([scene.state for scene in scenes])
        images = np.stack([scene.wrist_image() for scene in scenes])
        return torch.as_tensor(angles, dtype=torch.float32), torch.from_numpy(images)

    def reset():
        for scene, seed in zip(scenes, seeds, strict=True):
            scene.reset_episode(seed)

    seeds = [s.seed for s in scenes]
    raw = play(runner, task, scenes)
    reset()
    states, images = view()
    path = pickup(camera_inputs(states, images)).double()
    if path.shape != (len(scenes), 62, 6):
        raise ValueError("Expected the full 62-command pickup")
    _apply(scenes, path[:, :50])
    states, images = view()
    streams = [torch.Generator().manual_seed(seed) for seed in DRAW_SEEDS]
    _noise(streams)  # Skip the draws used for the initial view by the unmodified policy.
    noise = _noise(streams).expand(len(scenes), -1, -1, -1)
    _, draws = observe(runner, task["command"], states, images, noise)
    pan = draws.mean(1).double()[:, 39:50, 0].mean(1)
    explicit = torch.full_like(pan, command_direction(task["command"]))
    methods = {"raw": [row["metrics"] for row in raw]}
    for key, signal in (("transfer", pan), ("command", explicit), ("reverse", -pan)):
        tail = predict(models, path, signal)
        reset()
        _apply(scenes, torch.cat((path, tail), dim=1))
        methods[key] = [s.metrics() for s in scenes]
        for before, after in zip(methods["raw"], methods[key], strict=True):
            if any(before[k] != after[k] for k in ("start_xyz_m", "goal_xy_m")):
                raise ValueError("Trial layouts differ between methods")
    return dict(id=task["id"], seeds=seeds, methods=methods, pan=pan.tolist(),
                direction=direction(pan).tolist(), command_direction=int(explicit[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("accepted", "episodes", "output"):
        parser.add_argument(argument, type=Path)
    torch.set_num_threads(2)
    print(train(**vars(parser.parse_args())))
