"""Training-only check for a late wrist correction of the command-side transfer."""
import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch

from .grasp_camera import camera_inputs, partition
from .grasp_pickup import load_pickup
from .grasp_transfer import command_direction, predict
from .policy import LOW, HIGH
from .synthetic_scene import SyntheticScene

OBSERVE = 88
RIDGE = (10, 100, 1000)
MAX_CORRECTION = 0.30


def make_path(model, transfer, sim, task, seeds):
    inputs = []
    for seed in seeds:
        sim.reset_episode(seed)
        inputs.append((sim.state.copy(), sim.wrist_image().copy()))
    pickup = model(camera_inputs(*map(np.stack, zip(*inputs)))).double()
    side = command_direction(task["command"])
    tail = predict(transfer["models"], pickup, torch.full((len(seeds),), float(side)))
    return np.clip(torch.cat((pickup, tail), dim=1).detach().numpy(), LOW, HIGH), side


def view(sim, side):
    small = sim.wrist_image().reshape(16, 16, 16, 16, 3).mean((1, 3)) / 255.
    return np.r_[sim.state, side, small.ravel()]


def feature_rows(split, names, tasks, model, transfer, starts, seed_base):
    results = []
    for i, name in enumerate(names):
        task = tasks[name]
        seeds = [seed_base + 100 * i + j for j in range(starts)]
        with SyntheticScene(task, seeds[0]) as sim:
            paths, side = make_path(model, transfer, sim, task, seeds)
            for seed, path in zip(seeds, paths, strict=True):
                sim.reset_episode(seed)
                target = None
                if split != "diagnostic":
                    # The scripted teacher supplies labels on fit/tune only.
                    # Its geometry is inaccessible to the correction policy.
                    reference = np.stack(list(sim.expert_targets()))
                    target = float((reference[88:114, 0] - path[88:114, 0]).mean())
                    sim.reset_episode(seed)
                for action in path[:OBSERVE]:
                    sim.step(action)
                features = view(sim, side) if side else None
                for action in path[OBSERVE:]:
                    sim.step(action)
                results.append(dict(
                    id=name, seed=seed, task=task, path=path, inputs=features,
                    side=side, target=target, baseline=sim.metrics(),
                ))
        if i % 12 == 0 or i + 1 == len(names):
            print(f"{split}: {i+1}/{len(names)} skills", flush=True)
    return results


def fit(rows, penalty):
    x = torch.from_numpy(np.stack([row["inputs"] for row in rows])).double()
    y = torch.tensor([row["target"] for row in rows], dtype=torch.float64)
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(0.03)
    design = (x - center) / scale
    gram = design.T @ design
    gram.diagonal().add_(penalty)
    rhs = design.T @ (y - y.mean())
    if not all(torch.isfinite(values).all() for values in (design, gram, rhs)):
        raise ValueError("Nonfinite camera features or regression inputs")
    coef = torch.linalg.solve(gram, rhs)
    relative_residual = ((gram @ coef - rhs).norm() / rhs.norm().clamp_min(1e-9)).item()
    if not torch.isfinite(coef).all() or not relative_residual < 1e-10:
        raise ValueError("Unreliable camera correction solution")
    return (center, scale, y.mean(), coef), relative_residual


def correction(model, inputs):
    center, scale, intercept, coefficients = model
    value = intercept + torch.dot((torch.from_numpy(inputs) - center) / scale, coefficients)
    if not torch.isfinite(value):
        raise ValueError("Nonfinite predicted correction")
    return value.clamp(-MAX_CORRECTION, MAX_CORRECTION).item()


def adjusted(row, model, sim):
    if not row["side"]:
        return 0.0, row["baseline"]
    delta = correction(model, row["inputs"])
    paths = row["path"].copy()
    ramp = np.linspace(0, 1, 13)
    paths[OBSERVE:, 0] += delta * np.r_[ramp, np.ones(len(paths) - OBSERVE - len(ramp))]
    sim.reset_episode(row["seed"])
    for action in np.clip(paths, LOW, HIGH):
        sim.step(action)
    metrics = sim.metrics()
    if any(metrics[k] != row["baseline"][k] for k in ("start_xyz_m", "goal_xy_m")):
        raise ValueError("Compared trials require identical layouts")
    return delta, metrics


def evaluate(rows, model):
    results = []
    for name in sorted({row["id"] for row in rows}):
        group = [row for row in rows if row["id"] == name]
        with SyntheticScene(group[0]["task"], group[0]["seed"]) as sim:
            for row in group:
                delta, metrics = adjusted(row, model, sim)
                results.append({key: row[key] for key in ("id", "seed", "side", "target", "baseline")}
                               | dict(delta=delta, corrected=metrics))
    return results


def totals(rows):
    return {
        label: {key: sum(row[label][key] for row in rows)
                for key in ("both_jaws_contact", "grasped_lift_3cm", "success")}
        for label in ("baseline", "corrected")
    }


@torch.no_grad()
def run(accepted, pickup, placement, output):
    started = time.monotonic()
    torch.set_num_threads(1)
    model = load_pickup(pickup)
    transfer = torch.load(placement, weights_only=True, map_location="cpu")
    groups = partition(accepted)
    if groups != transfer["groups"] or model.frames != 62:
        raise ValueError("Expected the original transfer split and the 62-command pickup")
    tasks = {r["id"]: r for r in map(json.loads, filter(str.strip, accepted.read_text().splitlines()))}
    names = {split: sorted(n for values in table.values() for n in values) for split, table in groups.items()}
    output.mkdir(parents=True, exist_ok=False)
    placements = {k: [name for name in names[k] if command_direction(tasks[name]["command"])]
                  for k in ("fit", "tune")}
    fit_rows = feature_rows("fit", placements["fit"], tasks, model, transfer, 3, 94_000_000)
    tune_rows = feature_rows("tune", placements["tune"], tasks, model, transfer, 3, 95_000_000)
    candidates = {}
    tuning = {}
    for penalty in RIDGE:
        candidate, relative_residual = fit(fit_rows, penalty)
        compared = evaluate(tune_rows, candidate)
        delta_error = np.array([r["target"] - r["delta"] for r in compared])
        candidates[penalty] = candidate
        tuning[penalty] = dict(totals=totals(compared), residual_rad_mae=float(np.mean(np.abs(delta_error))),
                               relative_normal_equation_residual=relative_residual)
    winner = max(RIDGE, key=lambda p: (tuning[p]["totals"]["corrected"]["success"], -tuning[p]["residual_rad_mae"]))
    center, scale, intercept, coefficients = candidates[winner]
    torch.save(dict(
        center=center, scale=scale, intercept=intercept, coefficients=coefficients,
        ridge=winner, observation_frame=OBSERVE, max_correction=MAX_CORRECTION,
        fit_ids=placements["fit"], tune_ids=placements["tune"], image_grid=16,
    ), output / "aim-goal-model.pt")
    report = dict(fit_rows=len(fit_rows), tune_rows=len(tune_rows), tune=tuning, selected_ridge=winner,
                  tune_baseline_rad_mae=float(np.mean([abs(r["target"]) for r in tune_rows])))
    result = output / "aim-goal-results.json"
    for label, seed in (("diagnostic", 96_000_000), ("confirmation", 98_000_000)):
        rows = feature_rows("diagnostic", names["diagnostic"], tasks, model, transfer, 5, seed)
        measurements = evaluate(rows, candidates[winner])
        report[label] = totals(measurements)
        report[label + "_trials"] = measurements
        report["seconds"] = time.monotonic() - started
        result.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(label, report[label], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("accepted", "pickup", "placement", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
