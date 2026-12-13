"""Test how often one fixed demonstration works on the same starts as each policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .skill_collect import ROOT, TRIALS, digest, task_list, task_seed
from .skill_scene import BEHAVIORS, family


def replay(job):
    root, task, index = job
    key = task["behavior"]
    folder = root / key / task["id"]
    record = json.loads((folder / "collection.json").read_text())
    if record["task"] != task or digest(folder / "demos.npz") != record["demos_sha256"]:
        raise ValueError(f"Changed task or demonstration in {folder}")
    with np.load(folder / "demos.npz", allow_pickle=False) as data:
        fixed, source = data["targets_rad"][0], int(data["seeds"][0])
    first = task_seed(key, index, evaluation=True)
    results = []
    with family(key).Scene(task, first) as scene:
        for seed in range(first, first + TRIALS):
            scene.reset_episode(seed)
            for action in fixed:
                scene.step(action)
            results.append(scene.metrics()["success"])
    return dict(id=task["id"], behavior=key, demo_seed=source, first_seed=first, outcomes=results)


def control(root, workers):
    jobs = [(root, task, i) for key in BEHAVIORS for i, task in enumerate(task_list(key))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(replay, jobs))
    scores = {key: sum(sum(r["outcomes"]) for r in rows if r["behavior"] == key)
              for key in BEHAVIORS}
    results = dict(successes=sum(scores.values()), trials=len(rows) * TRIALS, by_behavior=scores)
    (root / "fixed-control.json").write_text(json.dumps(dict(results, runs=rows), indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(control(args.output, args.workers), indent=2))
