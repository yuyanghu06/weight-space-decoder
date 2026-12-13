"""Train and compare whole-pickup curves from one simulated wrist view.

The fit, tuning and diagnostic skills all come from admitted training data.
The simulator diagnostic ends after 50 or 62 commands, before placement.
"""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .grasp_camera import RECORDINGS, SEED, camera_inputs, image_features, load_reach, partition

LENGTHS = (50, 62)
WIDTH = 16
SEED_BASE = 706_130_100


def checkpoint(output, frames):
    return output / f"pickup-curve{frames}.pt"


def samples(episodes, groups):
    """Read the same first-view inputs and all six demonstrated command columns."""
    features, curves, labels = [], [], []
    seen_seeds = set()
    fingerprints = {n: sha256() for n in LENGTHS}
    for family, names in groups.items():
        for name in names:
            files = sorted((episodes / name).glob("*.npz"))
            if len(files) != RECORDINGS:
                raise ValueError(f"Expected {RECORDINGS} recordings for {name}")
            for path in files:
                with np.load(path, allow_pickle=False) as data:
                    seed = data["seed"].item()
                    if (
                        "recovery_frame" in data or not data["success"].item()
                        or type(seed) is not int or not 0 < seed < 9_000_000 or seed in seen_seeds
                    ):
                        raise ValueError(f"Expected an ordinary successful training demonstration: {path}")
                    seen_seeds.add(seed)
                    states, commands, images = data["states_rad"], data["targets_rad"], data["wrist"]
                    if (
                        states.shape != (150, 6) or commands.shape != states.shape
                        or images.shape != (3, 256, 256, 3)
                    ):
                        raise ValueError(f"Expected six joint values for 150 commands and three wrist views: {path}")
                    wrist, state = images[0], states[0]
                    targets = commands[:LENGTHS[-1]].copy()
                features.append([*state, *image_features(wrist)])
                curves.append(targets)
                labels.append(family)
                for n, h in fingerprints.items():
                    h.update(f"{name}/{path.name}".encode())
                    for array in (state, wrist, targets[:n]):
                        h.update(array.tobytes())
    x, y = [torch.tensor(np.asarray(part), dtype=torch.float32) for part in (features, curves)]
    if (
        x.shape != (len(y), 18) or y.shape != (len(labels), LENGTHS[-1], 6)
        or not x.isfinite().all() or not y.isfinite().all()
    ):
        raise ValueError("Expected finite first-view features and 62 six-joint targets per recording")
    counts = Counter(labels)
    weights = torch.tensor([len(labels) / (len(counts) * counts[label]) for label in labels])
    return x, y, weights, {n: h.hexdigest() for n, h in fingerprints.items()}


class Pickup(nn.Module):
    """Map a first view to the full six-joint path in a training-only movement basis."""

    def __init__(self, frames):
        super().__init__()
        if type(frames) is not int or frames not in LENGTHS:
            raise ValueError("A pickup curve must have 50 or 62 commands")
        self.frames = frames
        self.register_buffer("x_mean", torch.zeros(18))
        self.register_buffer("x_scale", torch.ones(18))
        self.register_buffer("y_mean", torch.zeros(frames, 6))
        self.register_buffer("y_scale", torch.ones(frames, 6))
        self.register_buffer("basis", torch.zeros(WIDTH, frames * 6))
        self.linear = nn.Linear(18, WIDTH)
        self.residual = nn.Sequential(
            nn.Linear(18, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(),
            nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, WIDTH),
        )

    @torch.no_grad()
    def prepare(self, x, y):
        self.x_mean.copy_(x.mean(0))
        self.x_scale.copy_(x.std(0).clamp_min(1e-6))
        self.y_mean.copy_(y.mean(0))
        self.y_scale.copy_(y.std(0).clamp_min(.001))
        z = ((y - self.y_mean) / self.y_scale).flatten(1).double()
        eigenvalues, vectors = torch.linalg.eigh(z.T @ z / (len(z) - 1))
        kept = eigenvalues[-WIDTH:].clamp_min(0)
        self.basis.copy_(vectors[:, -WIDTH:].T * kept.sqrt()[:, None])
        return float(kept.sum() / eigenvalues.sum())

    def forward(self, x):
        z = (x - self.x_mean) / self.x_scale
        scores = self.linear(z) + self.residual(z)
        return self.y_mean + self.y_scale * (scores @ self.basis).reshape(-1, self.frames, 6)


def fit(frames, training, tuning):
    x, y, weights, fit_hash = training
    tx, ty, _, tune_hash = tuning
    y, ty = y[:, :frames], ty[:, :frames]
    torch.random.default_generator.manual_seed(SEED)
    model = Pickup(frames)
    retained = model.prepare(x, y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=.5, patience=6, threshold=.00025, threshold_mode="abs", min_lr=1e-5,
    )
    history, best, reset, stale = [], math.inf, math.inf, 0
    while stale < 25:
        model.train()
        for idx in torch.randperm(len(y)).split(128):
            # Supervise every command, including the wrist roll and jaw, not just a grip waypoint.
            err = (model(x[idx]) - y[idx]) / model.y_scale
            losses = F.smooth_l1_loss(err, torch.zeros_like(err), beta=.05, reduction="none")
            loss = (weights[idx] * losses.mean((1, 2))).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = (model(tx) - ty).abs()
            score = float((error / model.y_scale).mean())
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite pickup tuning error")
        history.append(dict(normalized_mae=score, mae_rad=float(error.mean()), lr=optimizer.param_groups[0]["lr"]))
        if score < best:
            best, epoch, state = score, len(history), deepcopy(model.state_dict())
        if score < reset - .00025:
            stale, reset = 0, score
        else:
            stale += 1
        scheduler.step(score)
    return dict(
        frames=frames, width=WIDTH, state=state, seed=SEED, fit_count=len(y), tune_count=len(ty),
        fit_sha256=fit_hash[frames], tune_sha256=tune_hash[frames], best_epoch=epoch, tune=history,
        parameters=sum(p.numel() for p in model.parameters()), variance_retained=retained,
        stop="25 epochs without improving normalized tuning MAE by 0.00025, retain absolute best",
    )


def _verified_reach(path, groups, accepted_hash):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if (saved.get("groups") != groups or saved.get("seed") != SEED
            or saved.get("manifest_sha256") != accepted_hash):
        raise ValueError("Reach checkpoint does not match the admitted training manifest and partition")
    return load_reach(path)


def train(accepted, episodes, reach_checkpoint, output):
    """Fit two curves on the fit/tune partitions without reading diagnostic recordings."""
    if any(checkpoint(output, frames).exists() for frames in LENGTHS):
        raise FileExistsError("Gather pickup checkpoints in a new output directory")
    groups = partition(accepted)
    accepted_hash = sha256(accepted.read_bytes()).hexdigest()
    _verified_reach(reach_checkpoint, groups, accepted_hash)
    reach_hash = sha256(reach_checkpoint.read_bytes()).hexdigest()
    training, tuning = (samples(episodes, groups[split]) for split in ("fit", "tune"))
    output.mkdir(parents=True, exist_ok=True)
    for frames in LENGTHS:
        with torch.random.fork_rng(devices=[]):
            saved = fit(frames, training, tuning)
        saved.update(groups=groups, accepted_sha256=accepted_hash, reach_sha256=reach_hash)
        with checkpoint(output, frames).open("xb") as handle:
            torch.save(saved, handle)
        print(json.dumps({
            "frames": frames, "best_epoch": saved["best_epoch"], "epochs": len(saved["tune"]),
            "best_tune": saved["tune"][saved["best_epoch"] - 1],
        }), flush=True)


def _load_pickup(saved):
    frames = saved.get("frames")
    if type(frames) is not int or frames not in LENGTHS or saved.get("width") != WIDTH:
        raise ValueError("Expected a trained 50- or 62-command pickup curve")
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        model = Pickup(frames)
    model.load_state_dict(saved["state"])
    if (
        any(not value.isfinite().all() for value in model.state_dict().values())
        or (model.x_scale <= 0).any() or (model.y_scale <= 0).any()
    ):
        raise ValueError("Pickup curve contains nonfinite values or nonpositive scales")
    return model.eval().requires_grad_(False)


def load_pickup(path):
    """Return frozen CPU weights that predict B×frames×6 radian commands from B×18 features."""
    return _load_pickup(torch.load(path, weights_only=True, map_location="cpu"))


def measure(scene):
    """Recompute simultaneous object contacts now, independently of earlier contact."""
    from .synthetic_scene import JAWS

    touching = set()
    for a, b in scene.data.contact.geom:
        if a in scene.object_geoms or b in scene.object_geoms:
            other = b if a in scene.object_geoms else a
            touching.add(scene.model.body(scene.model.geom_bodyid[other]).name)
    contact = bool(JAWS <= touching)
    height = float(scene.object_xyz[2] - scene.object_height)
    return dict(frames=scene.frames, both_now=contact, both_ever=bool(scene.grasped),
                raised_3cm_now=contact and height >= .03, raised_3cm_ever=bool(scene.lifted),
                height_mm=1000 * height, peak_mm=1000 * scene.peak_lift)


def plans(features, models, reach):
    from .grasp_camera_evaluate import blend_weights

    predicted = {f"curve{n}": model(features) for n, model in models.items()}
    # A four-angle prediction alone has no trajectory. Apply its fixed correction to the
    # fitting-set mean movement. The hold and placement ramps agree through frame 61.
    mean = models[62].y_mean.expand(len(features), -1, -1)
    four = mean.clone()
    four[:, :, :4] += (reach(features) - mean[:, 32, :4])[:, None, :] * blend_weights(True)[:62].float()
    return dict(mean=mean, four_angle=four, **predicted)


def run_one(task, seed, models, reach):
    from .so101 import LIMITS
    from .synthetic_scene import SyntheticScene

    with SyntheticScene(task, seed) as scene:
        state, start = scene.state, scene.object_xyz
        image = scene.wrist_image()
        features = camera_inputs(state[None], image[None])
        predicted = {key: value[0].double().numpy() for key, value in plans(features, models, reach).items()}
        teacher = np.array(list(islice(scene.expert_targets(), 62)))
        if teacher.shape != (62, 6):
            raise ValueError("Expected the first 62 teacher commands")
        trials = {}
        for method, raw in dict(teacher=teacher, **predicted).items():
            scene.reset_episode(seed)
            if not np.array_equal(state, scene.state) or not np.array_equal(start, scene.object_xyz):
                raise RuntimeError("Pickup methods did not start from the same simulator state")
            commands = np.clip(raw, *np.asarray(LIMITS).T)
            if commands.shape not in ((50, 6), (62, 6)) or not np.isfinite(commands).all():
                raise ValueError(f"Invalid simulated pickup commands for {method}")
            outcomes = {}
            for count, command in enumerate(commands, start=1):
                scene.step(command)
                if count in LENGTHS:
                    outcomes[str(count)] = dict(
                        measure(scene), mae_rad=float(np.abs(raw[:count] - teacher[:count]).mean()),
                        clipped=int(np.count_nonzero(commands[:count] != raw[:count])),
                    )
            trials[method] = outcomes
    return dict(id=task["id"], family=task["group"], seed=seed, outcomes=trials,
                image_sha256=sha256(image.tobytes()).hexdigest(), initial_rad=state.tolist())


def summarize(records):
    result = {}
    for n in LENGTHS:
        methods = {}
        for name in records[0]["outcomes"]:
            if name == "curve50" and n == 62:
                continue
            rows = [r["outcomes"][name][str(n)] for r in records]
            counts = {k: sum(row[k] for row in rows)
                      for k in ("both_now", "both_ever", "raised_3cm_now", "raised_3cm_ever", "clipped")}
            methods[name] = dict(**counts, trials=len(rows),
                                 median_height_mm=float(np.median([r["height_mm"] for r in rows])),
                                 mae_rad=float(np.mean([r["mae_rad"] for r in rows])))
        result[str(n)] = methods
    return result


@torch.no_grad()
def evaluate(accepted, episodes, reach_checkpoint, output):
    """Compare the stored models on the disjoint diagnostic settings."""
    report_path = output / "pickup-curve.json"
    if report_path.exists():
        raise FileExistsError(f"Evaluation result already exists: {report_path}")
    groups = partition(accepted)
    accepted_hash = sha256(accepted.read_bytes()).hexdigest()
    reach_hash = sha256(reach_checkpoint.read_bytes()).hexdigest()
    reach = _verified_reach(reach_checkpoint, groups, accepted_hash)
    tasks = {row["id"]: row for row in (
        json.loads(line) for line in accepted.read_text().splitlines() if line.strip()
    )}
    names = sorted(name for members in groups["diagnostic"].values() for name in members)
    models = {}
    for frames in LENGTHS:
        saved = torch.load(checkpoint(output, frames), weights_only=True, map_location="cpu")
        if (saved.get("frames") != frames or saved.get("groups") != groups or saved.get("seed") != SEED
                or saved.get("accepted_sha256") != accepted_hash
                or saved.get("reach_sha256", reach_hash) != reach_hash):
            raise ValueError("Pickup checkpoint does not match its length or the admitted training inputs")
        models[frames] = _load_pickup(saved)
    x, y, _, fingerprints = samples(episodes, groups["diagnostic"])
    recorded = {}
    for name, commands in plans(x, models, reach).items():
        recorded[name] = {}
        for n in LENGTHS:
            if commands.size(1) < n:
                continue
            err = (commands[:, :n] - y[:, :n]).abs()
            recorded[name][str(n)] = dict(
                mae_rad=float(err.mean()), joint_mae_rad=err.mean((0, 1)).tolist(),
                grip4_mae_rad=float(err[:, 32, :4].mean()),
            )
    records = [run_one(tasks[name], SEED_BASE + index, models, reach) for index, name in enumerate(names)]
    report = dict(
        split="diagnostic within admitted training IDs", fit=144, tune=24, diagnostic=24,
        recorded_images=len(x), diagnostic_sha256=fingerprints, recorded_errors=recorded,
        files_sha256={
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in [*(checkpoint(output, n) for n in LENGTHS), reach_checkpoint]
        },
        method="Separate 50/62 prediction from first wrist and state only. Teacher, mean training path "
               "and mean path with four-angle correction at frame 32 are matched controls.",
        endpoint="After exactly N commands. both_now and raised_3cm_now require contact at that instant. "
                 "Only pickup is tested. No placement, generator or later camera feedback.",
        seeds="706130100 + sorted diagnostic skill index. One fresh start per skill without rejection.",
        overall=summarize(records),
        families={f: summarize([r for r in records if r["family"] == f]) for f in groups["diagnostic"]},
        records=records,
    )
    with report_path.open("x") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("accepted", type=Path, help="JSONL of admitted training skills")
    parser.add_argument("episodes", type=Path, help="Folder with the original 50 recordings per training skill")
    parser.add_argument("reach_checkpoint", type=Path, help="Existing four-angle reach checkpoint")
    parser.add_argument("output", type=Path, help="Folder for the two pickup checkpoints and evaluation report")
    args = parser.parse_args(argv)
    inputs = (args.accepted, args.episodes, args.reach_checkpoint, args.output)
    if args.mode == "train":
        train(*inputs)
    else:
        result = evaluate(*inputs)
        print(json.dumps(dict(recorded_errors=result["recorded_errors"], overall=result["overall"]), indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    main()
