"""Train and evaluate two CPU probes on the original simulated wrist recordings.

Both use the first six joint angles and measurements of colored pixels in the
first image. The wrist probe predicts sideways position in millimeters. The
reach probe predicts four demonstrated joint targets at command 33 in radians.
Each diagnostic holds out whole skills drawn only from admitted training data.
"""

import argparse
from collections import Counter
from copy import deepcopy
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED = 17
FRAME = 32
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
RECORDINGS = 50
TARGETS = ("wrist", "reach")


def partition(accepted):
    """Recreate the fixed split of 192 training skills with four per family for each check."""
    rows = [json.loads(line) for line in accepted.read_text().splitlines() if line.strip()]
    families = {}
    seen = set()
    for row in rows:
        name = row["id"]
        if (row["split"] != "train" or row.get("task_id", name) != name
                or not name or Path(name).name != name or name == ".."):
            raise ValueError(f"Expected a training skill ID, got {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate training skill ID: {name}")
        seen.add(name)
        families.setdefault(row["group"], []).append(name)
    if len(seen) != 192 or len(families) != 6 or min(map(len, families.values())) <= 8:
        raise ValueError("Expected 192 admitted training skills across six families with at least nine each")
    rng = random.Random(SEED)
    groups = {"fit": {}, "tune": {}, "diagnostic": {}}
    for family, members in sorted(families.items()):
        names = sorted(members)
        rng.shuffle(names)
        groups["diagnostic"][family] = names[:4]
        groups["tune"][family] = names[4:8]
        groups["fit"][family] = names[8:]
    return groups


def image_features(wrist):
    """Measure the colored foreground above the fixed yellow gripper on a neutral table."""
    wrist = np.asarray(wrist)
    if wrist.shape != (256, 256, 3) or wrist.dtype != np.uint8:
        raise ValueError("Expected a 256×256 RGB wrist image with uint8 pixels")
    r, g, b = wrist[:172].transpose(2, 0, 1)
    span = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    y, x = np.nonzero(span > 24)
    if not len(x):
        return [0.] * 12
    dx, dy = x - x.mean(), y - y.mean()
    return [x.mean(), y.mean(), len(x), dx.std(), dy.std(), (dx * dy).mean(),
            (dx**3).mean(), (dy**3).mean(), (x == 0).sum(), (y == 0).sum(),
            (y == 171).sum(), (dx * dy**2).mean()]


def camera_inputs(states, images):
    """Combine B×6 joint states and B×256×256×3 wrist images into B×18 CPU float32."""
    states, images = np.asarray(states), np.asarray(images)
    if (states.ndim != 2 or states.shape[1] != 6 or not len(states) or not np.isfinite(states).all()
            or images.shape != (len(states), 256, 256, 3)):
        raise ValueError("Expected one wrist image for each finite six-joint state")
    return torch.tensor(np.column_stack((states, [image_features(w) for w in images])), dtype=torch.float32)


class Wrist(nn.Module):
    """Use width 6 for the joints-only control, or 18 to include the wrist measurements."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.linear = nn.Linear(width, 1)
        self.residual = nn.Sequential(nn.Linear(width, 48), nn.SiLU(),
                                      nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, inputs):
        x = (inputs[:, :len(self.center)] - self.center) / self.scale
        return 20. * (self.linear(x) + self.residual(x)).squeeze(-1)


class Reach(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(18))
        self.register_buffer("x_scale", torch.ones(18))
        self.register_buffer("y_mean", torch.zeros(4))
        self.register_buffer("y_scale", torch.ones(4))
        self.linear = nn.Linear(18, 4)
        self.residual = nn.Sequential(
            nn.Linear(18, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 4),
        )

    def forward(self, inputs):
        x = (inputs - self.x_mean) / self.x_scale
        return self.y_mean + self.y_scale * (self.linear(x) + self.residual(x))


def _load(saved, target, width=18):
    # Avoid consuming random numbers from a policy that calls the probe.
    with torch.random.fork_rng(devices=[]):
        if target == "reach":
            if saved.get("joints") != JOINTS or saved.get("frame") != FRAME:
                raise ValueError("Expected four reach angles for frame 32 in the trained joint order")
            model, item = Reach(), saved
        else:
            key = "wrist_joints" if width == 18 else "joints"
            item = saved.get("models", {}).get(key, {})
            if item.get("width") != width:
                raise ValueError(f"Expected a wrist checkpoint with {width} inputs")
            model = Wrist(width)
    model.load_state_dict(item["state"])
    return model.eval().requires_grad_(False)


def load_reach(path):
    """Return a frozen CPU model mapping B×18 features to B×4 joint targets in radians."""
    return _load(torch.load(path, map_location="cpu", weights_only=True), "reach")


def load_wrist(path):
    """Return a frozen CPU model mapping B×18 features to B sideways positions in mm."""
    return _load(torch.load(path, map_location="cpu", weights_only=True), "wrist")


@dataclass
class Samples:
    inputs: torch.Tensor
    targets: torch.Tensor
    labels: list[tuple[str, str, str]]
    fingerprint: str


def observations(episodes, groups, target):
    """Read only the requested skills, retaining features instead of full wrist recordings."""
    if target not in TARGETS:
        raise ValueError("Choose wrist or reach")
    features, targets, labels = [], [], []
    digest = sha256()
    for family, names in groups.items():
        for name in names:
            paths = sorted((episodes / name).glob("*.npz"))
            if len(paths) != RECORDINGS:
                raise ValueError(f"Expected {RECORDINGS} recordings for {name}")
            for path in paths:
                with np.load(path, allow_pickle=False) as demo:
                    if ("recovery_frame" in demo or not demo["success"].item()
                            or not 0 < demo["seed"].item() < 9_000_000):
                        raise ValueError(f"Expected an ordinary successful training demonstration: {path}")
                    wrist = demo["wrist"][0]
                    state = demo["states_rad"][0]
                    if target == "reach":
                        value = demo["targets_rad"][FRAME, :4].copy()
                    else:
                        value = demo["object_xyz"][0, 1]
                digest.update(f"{name}/{path.name}".encode())
                for array in (wrist, state, value):
                    digest.update(array.tobytes())
                features.append([*state, *image_features(wrist)])
                targets.append(value if target == "reach" else float(value) * 1000.)
                labels.append((family, name, path.name))
    x = torch.tensor(np.array(features), dtype=torch.float32)
    y = torch.tensor(np.array(targets), dtype=torch.float32)
    expected = (len(labels), 4) if target == "reach" else (len(labels),)
    if x.shape != (len(labels), 18) or y.shape != expected or not x.isfinite().all() or not y.isfinite().all():
        raise ValueError("Expected finite first-view inputs and demonstrated targets")
    return Samples(x, y, labels, digest.hexdigest())


def _fit(training, tuning, target, width=18):
    x, y = training.inputs, training.targets
    counts = Counter(f for f, _, _ in training.labels)
    # Equal total influence for each family despite different numbers of admitted skills.
    weights = torch.tensor([len(y) / (len(counts) * counts[f]) for f, _, _ in training.labels])
    torch.random.default_generator.manual_seed(SEED)
    reach = target == "reach"
    if reach:
        model = Reach()
        model.x_mean.copy_(x.mean(0))
        model.x_scale.copy_(x.std(0).clamp_min(1e-6))
        model.y_mean.copy_(y.mean(0))
        model.y_scale.copy_(y.std(0).clamp_min(1e-6))
        patience, threshold = 25, .00025
    else:
        model = Wrist(width)
        model.center.copy_(x[:, :width].mean(0))
        model.scale.copy_(x[:, :width].std(0).clamp_min(1e-6))
        patience, threshold = 20, .005

    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    if reach:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=.5, patience=6, threshold=threshold, threshold_mode="abs", min_lr=1e-5,
        )
    curve, best, reset, stale = [], math.inf, math.inf, 0
    while stale < patience:
        model.train()
        for idx in torch.randperm(len(y)).split(128):
            error = model(x[idx]) - y[idx]
            if reach:
                error = error / model.y_scale
            losses = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.05 if reach else 1., reduction="none")
            loss = (weights[idx] * (losses.mean(1) if reach else losses)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            errors = (model(tuning.inputs) - tuning.targets).abs()
            mae = float((errors / model.y_scale if reach else errors).mean())
        if not math.isfinite(mae):
            raise FloatingPointError("Nonfinite tuning error")
        if reach:
            curve.append(dict(normalized_mae=mae, joint_mae_rad=errors.mean(0).tolist(),
                              lr=optimizer.param_groups[0]["lr"]))
            scheduler.step(mae)
        else:
            curve.append(mae)
        if mae < best:
            state, best_epoch, best = deepcopy(model.state_dict()), len(curve), mae
        if mae < reset - threshold:
            reset, stale = mae, 0
        else:
            stale += 1
    result = dict(state=state, best_epoch=best_epoch, parameters=sum(p.numel() for p in model.parameters()))
    if reach:
        return dict(result, joints=JOINTS, frame=FRAME, tune=curve,
                    stop="25 epochs without reducing normalized tuning MAE by 0.00025, keep absolute best")
    return dict(result, width=width, tune_mae_mm=curve)


def train(target, accepted, episodes, output):
    """Fit on 144 skills and stop on 24 tuning skills. No diagnostic files are read."""
    groups = partition(accepted)
    training = observations(episodes, groups["fit"], target)
    tuning = observations(episodes, groups["tune"], target)
    saved = dict(groups=groups, seed=SEED, manifest_sha256=sha256(accepted.read_bytes()).hexdigest(),
                 fit_sha256=training.fingerprint, tune_sha256=tuning.fingerprint)
    with torch.random.fork_rng(devices=[]):
        if target == "reach":
            saved.update(_fit(training, tuning, target))
        else:
            saved.update(
                torch_version=str(torch.__version__),
                stop="20 epochs without reducing tuning mean absolute error by 0.005 mm, keep absolute best",
                models={k: _fit(training, tuning, target, w) for k, w in (("joints", 6), ("wrist_joints", 18))},
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save(saved, handle)


def _measure(samples, predictions, target, family=None):
    idx = [i for i, (f, _, _) in enumerate(samples.labels) if family is None or family == f]
    result = dict(skills=len({samples.labels[i][1] for i in idx}), images=len(idx))
    if target == "reach":
        errors = (predictions["reach"] - samples.targets).abs().numpy()[idx]
        baseline = (predictions["mean"] - samples.targets).abs().numpy()[idx]
        return dict(result, median_abs_rad=np.median(errors, axis=0).tolist(),
                    p90_abs_rad=np.quantile(errors, .9, axis=0).tolist(),
                    constant_train_mean_median_abs_rad=np.median(baseline, axis=0).tolist())

    # Sorted recordings for each skill are contiguous. Centering within each one
    # measures tracking of changes beyond predicting that skill's usual side.
    def centered(values):
        rows = values.reshape(-1, RECORDINGS)
        return (rows - rows.mean(1, keepdims=True)).ravel()

    y = samples.targets.numpy().astype(np.float64)[idx]
    truth = centered(y)
    result["positive_mm"] = int((y > 0).sum())
    for name, guess in predictions.items():
        p = guess[idx]
        err, residual = np.abs(p - y), centered(p)
        side = np.sign(p) == np.sign(y)
        correlation = float(np.corrcoef(residual, truth)[0, 1]) if residual.std() and truth.std() else None
        result[name] = dict(
            median_abs_mm=float(np.median(err)), mean_abs_mm=float(err.mean()),
            p90_abs_mm=float(np.quantile(err, .9)), correct_direction=int(side.sum()),
            direction_accuracy=float(side.mean()),
            within_skill_median_abs_mm=float(np.median(np.abs(residual - truth))),
            within_skill_correlation=correlation,
        )
    return result


@torch.no_grad()
def evaluate(target, accepted, episodes, output, checkpoint):
    """Check an existing checkpoint on the disjoint diagnostic skills of this manifest."""
    groups = partition(accepted)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved.get("groups") != groups or saved.get("seed") != SEED
            or saved.get("manifest_sha256") != sha256(accepted.read_bytes()).hexdigest()):
        raise ValueError("Checkpoint does not match the accepted manifest and disjoint training splits")
    diagnostic = groups["diagnostic"]
    samples = observations(episodes, diagnostic, target)
    if target == "reach":
        model = _load(saved, target)
        predictions = dict(reach=model(samples.inputs), mean=model.y_mean)
        result = dict(joints=JOINTS, frame=FRAME, best_epoch=saved["best_epoch"],
                      epochs=len(saved["tune"]), parameters=saved["parameters"])
    else:
        predictions = {"center": np.zeros(len(samples.labels), dtype=np.float64)}
        for key, width in (("joints", 6), ("wrist_joints", 18)):
            predictions[key] = _load(saved, target, width)(samples.inputs).numpy().astype(np.float64)
            del saved["models"][key]["state"]
        result = dict(
            saved, direction="Strict sign agreement. A zero prediction abstains and gets no credit for nonzero targets.",
        )
    result.update(
        diagnostic_sha256=samples.fingerprint, checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        overall=_measure(samples, predictions, target),
        families={f: _measure(samples, predictions, target, f) for f in diagnostic},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if target == "wrist":
        with output.with_name(output.stem + "-predictions.csv").open("x", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["family", "skill", "recording", "target_mm", *predictions])
            for i, label in enumerate(samples.labels):
                writer.writerow([*label, samples.targets[i].item(), *(p[i] for p in predictions.values())])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("target", choices=TARGETS)
    parser.add_argument("accepted", type=Path, help="JSONL of the 192 admitted training skills")
    parser.add_argument("episodes", type=Path, help="Folder containing 50 .npz recordings per skill ID")
    parser.add_argument("output", type=Path, help="New model file for train, or new JSON report for evaluate")
    parser.add_argument("--checkpoint", type=Path, help="Existing model to evaluate")
    args = parser.parse_args(argv)
    if (args.mode == "evaluate") != (args.checkpoint is not None):
        parser.error("--checkpoint is required only for evaluation")
    if args.mode == "train":
        train(args.target, args.accepted, args.episodes, args.output)
    else:
        result = evaluate(args.target, args.accepted, args.episodes, args.output, args.checkpoint)
        print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    main()
