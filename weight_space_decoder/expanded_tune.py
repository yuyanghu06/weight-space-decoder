"""Collect two fresh successful demonstrations per skill for early stopping only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .grasp_camera import camera_inputs
from .grasp_table import saturation_filter
from .skill_collect import record, task_list
from .skill_scene import BEHAVIORS, family
from .synthetic_scene import FRAMES


OUTPUT = Path(".runs/expanded592/tune.pt")
SEED_BASE = 330_000_000


def collect_one(index, task):
    """Keep each sorting episode intact before splitting it at its second wrist view."""
    torch.set_num_threads(1)
    first = SEED_BASE + index * 1000
    episodes, seeds = [], []
    with family(task["behavior"]).Scene(task, first) as scene:
        for seed in range(first, first + 1000):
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
                if len(episodes) == 2:
                    break
    if len(episodes) != 2:
        raise RuntimeError(f"Could not collect two successful starts for {task['id']}")
    x, y = [], []
    for segment in range(2 if task["behavior"] == "sort" else 1):
        start = segment * FRAMES
        states = np.stack([ep["qpos"][start, :6] for ep in episodes])
        views = np.stack([saturation_filter(ep["wrist"][segment]) for ep in episodes])
        x.append(camera_inputs(states, views).numpy())
        y.append(np.stack([ep["targets_rad"][start:start + FRAMES] for ep in episodes]))
    return task["id"], np.stack(x), np.stack(y), seeds


def collect():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = perf_counter()
    tasks = [task for behavior in BEHAVIORS for task in task_list(behavior)]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        # map preserves input order, independent of rendering and simulation time.
        for i, row in enumerate(pool.map(collect_one, range(len(tasks)), tasks), 1):
            rows.append(row)
            if i % 32 == 0:
                print(f"{i}/{len(tasks)} policies after {perf_counter() - started:.1f}s", flush=True)
    ids, features, commands, accepted = zip(*rows, strict=True)
    x = torch.from_numpy(np.concatenate(features))
    y = torch.from_numpy(np.concatenate(commands))
    seeds = torch.tensor(accepted, dtype=torch.int64)
    if (len(set(ids)) != 448 or list(ids) != [task["id"] for task in tasks]
            or x.shape != (512, 2, 18) or y.shape != (512, 2, FRAMES, 6)
            or x.dtype != torch.float32 or y.dtype != torch.float32
            or not x.isfinite().all() or not y.isfinite().all()
            or seeds.shape != (448, 2) or seeds.unique().numel() != 896):
        raise ValueError("Incomplete tuning data or invalid observations")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("xb") as stream:
        torch.save(dict(ids=list(ids), x=x, y=y, seeds=seeds), stream)
    print(f"Saved {OUTPUT} after {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    collect()
