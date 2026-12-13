"""Collect fresh demonstrations only for the eight missed original training tasks."""

import json
from pathlib import Path

import numpy as np
import torch

from .grasp_camera import camera_inputs
from .grasp_table import saturation_filter
from .hybrid_evaluate import _settings
from .movement_benchmark import CAPABILITIES, ROOT
from .synthetic_scene import FRAMES, SyntheticScene, _run_episode

REPORT = Path(".runs/expanded592/benchmark/fit.json")
OUTPUT = Path(".runs/retry592/original.pt")
FIRST_SEED = 510_000_000


def missed_tasks(report):
    """Keep the benchmark order, but take scene definitions from the original fit data."""
    if report["split"] != "fit":
        raise ValueError("Expected the original training benchmark")
    tasks, _ = _settings("fit", ROOT / "data", CAPABILITIES)
    by_id = {task["id"]: task for task in tasks}
    rows = report["tasks"]
    if len(rows) != len(by_id) or {row["id"] for row in rows} != by_id.keys():
        raise ValueError("Benchmark and training tasks differ")
    missed = []
    for row in rows:
        task = by_id[row["id"]]
        if (row["description"] != task["capability_description"] or row["group"] != task["group"]
                or len(row["trials"]) != 1 or row["trials"][0]["id"] != task["id"]):
            raise ValueError(f"Invalid original benchmark entry for {task['id']}")
        if row["trials"][0]["methods"]["expanded"]["success"] is False:
            missed.append(task)
    if len(missed) != 8:
        raise ValueError("Expected exactly eight missed original training tasks")
    return missed


def _examples(sim, first, count):
    """Take the first successes in one split's reserved 500-seed interval."""
    accepted = []
    for seed in range(first, first + 500):
        sim.reset_episode(seed)
        recording, metrics = _run_episode(sim, render=True)
        if not metrics["success"]:
            continue
        if metrics["frames"] != FRAMES:
            raise ValueError("Incomplete demonstration")
        accepted.append((seed, recording["states_rad"][0], saturation_filter(recording["wrist"][0]),
                         recording["targets_rad"]))
        if len(accepted) == count:
            return accepted
    raise RuntimeError(f"Only {len(accepted)} successes for {sim.task['id']} starting at {first}")


def collect(tasks):
    seeds, observations, targets = [], [], []
    for i, task in enumerate(tasks):
        first = FIRST_SEED + i * 1000
        with SyntheticScene(task, first) as sim:
            examples = _examples(sim, first, 8) + _examples(sim, first + 500, 2)
        selected, states, wrists, commands = zip(*examples, strict=True)
        seeds.append(selected)
        observations.append(camera_inputs(np.stack(states), np.stack(wrists)))
        targets.append(torch.as_tensor(np.stack(commands), dtype=torch.float32))
    x, y = torch.stack(observations), torch.stack(targets)
    if not x.isfinite().all() or not y.isfinite().all():
        raise ValueError("Expected finite observations and targets")
    return dict(ids=[task["id"] for task in tasks], tasks=tasks,
                seeds=torch.tensor(seeds, dtype=torch.long), x=x, y=y)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = collect(missed_tasks(json.loads(REPORT.read_text())))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("xb") as handle:
        torch.save(data, handle)
    print(f"Saved {data['seeds'].numel()} demonstrations to {OUTPUT}")
