"""Fresh per-task training and validation demonstrations for missed benchmark tasks."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .grasp_camera import camera_inputs
from .grasp_table import saturation_filter
from .skill_collect import record, task_list
from .skill_scene import BEHAVIORS, family
from .synthetic_scene import FRAMES

BENCHMARK = Path(".runs/expanded592/benchmark/new.json")
OUTPUT = Path(".runs/retry592/demos.pt")
SEED_BASE = 500_000_000


def missed_tasks(report):
    """Preserve benchmark order. One failed attempt qualifies a task for retraining."""
    if report["split"] != "new":
        raise ValueError("Expected the new skill benchmark")
    catalog = {t["id"]: t for b in BEHAVIORS for t in task_list(b)}
    selected = []
    for row in report["tasks"]:
        if any(not r["methods"]["expanded"]["success"] for r in row["trials"]):
            task = catalog[row["id"]]
            if task["behavior"] != row["group"] or task["capability_description"] != row["description"]:
                raise ValueError(f"Benchmark disagrees with current task {row['id']}")
            selected.append(task)
    return selected


def _successful(scene, start, count):
    """Draw within this split's 500-seed range, never borrowing from the next split."""
    episodes, seeds = [], []
    for seed in range(start, start + 500):
        scene.reset_episode(seed)
        try:
            data, metrics = record(scene)
        except RuntimeError as error:
            if not str(error).startswith("Could not reach target point "):
                raise
            continue
        if metrics["success"]:
            episodes.append(data)
            seeds.append(seed)
            if len(episodes) == count:
                return episodes, seeds
    raise RuntimeError(f"Not enough successful demonstrations starting at seed {start}")


def collect_one(index, task):
    torch.set_num_threads(1)
    first = SEED_BASE + index * 1000
    with family(task["behavior"]).Scene(task, first) as scene:
        train, fit_seeds = _successful(scene, first, 8)
        validation, val_seeds = _successful(scene, first + 500, 2)
    episodes = train + validation
    x, y = [], []
    for segment in range(2 if task["behavior"] == "sort" else 1):
        start = segment * FRAMES
        states = np.stack([ep["qpos"][start, :6] for ep in episodes])
        views = np.stack([saturation_filter(ep["wrist"][segment]) for ep in episodes])
        x.append(camera_inputs(states, views).numpy())
        y.append(np.stack([ep["targets_rad"][start:start + FRAMES] for ep in episodes]))
    return np.stack(x), np.stack(y), fit_seeds + val_seeds


def collect():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = perf_counter()
    tasks = missed_tasks(json.loads(BENCHMARK.read_text()))
    ids = [task["id"] for task in tasks]
    if len(ids) != 255 or len(set(ids)) != 255 or sum(t["behavior"] == "sort" for t in tasks) != 64:
        raise ValueError("Expected 255 distinct missed tasks including 64 sorting tasks")
    rows = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, row in enumerate(pool.map(collect_one, range(len(tasks)), tasks), 1):
            rows.append(row)
            if i % 16 == 0:
                print(f"{i}/{len(tasks)} policies after {perf_counter() - started:.1f}s", flush=True)
    features, commands, accepted = zip(*rows, strict=True)
    x = torch.from_numpy(np.concatenate(features))
    y = torch.from_numpy(np.concatenate(commands))
    seeds = torch.tensor(accepted, dtype=torch.int64)
    offsets = seeds - (SEED_BASE + 1000 * torch.arange(len(ids))[:, None])
    if (x.shape != (319, 10, 18) or y.shape != (319, 10, FRAMES, 6)
            or x.dtype != torch.float32 or y.dtype != torch.float32
            or not x.isfinite().all() or not y.isfinite().all()
            or seeds.shape != (255, 10) or seeds.unique().numel() != 2550
            or offsets.min() < 0 or offsets[:, :8].max() >= 500
            or offsets[:, 8:].min() < 500 or offsets.max() >= 1000):
        raise ValueError("Invalid retry demonstrations or overlapping seed ranges")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("xb") as stream:
        torch.save(dict(ids=ids, tasks=tasks, seeds=seeds, x=x, y=y), stream)
    print(f"Saved {OUTPUT} after {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    collect()
