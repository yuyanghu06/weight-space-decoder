"""Evaluate saved SO-101 skills on five fresh starts, using no expert actions."""

import json
from pathlib import Path

import numpy as np
import torch

from .generated_movement import plan
from .skill_collect import TRIALS, digest, run, task_list, task_seed
from .skill_scene import family
from .skill_train import load_movements
from .so101 import LIMITS
from .synthetic_scene import FRAMES


def rollout(scene, weights):
    if len(weights) * FRAMES != scene.horizon:
        raise ValueError("Policy and scene lengths disagree")
    low, high = np.asarray(LIMITS).T
    clipped = 0
    for part in weights:
        path = plan(part, scene.state, scene.wrist_image())
        clipped += int(((path < low) | (path > high)).sum())
        for action in np.clip(path, low, high):
            scene.step(action)
    return dict(seed=scene.seed, clipped=clipped, **scene.metrics())


def evaluate_one(root, behavior, index):
    """Evaluate reloaded movement policies in MuJoCo on independent starts."""
    torch.set_num_threads(1)
    task = task_list(behavior)[index]
    folder = root / behavior / task["id"]
    training = json.loads((folder / "training.json").read_text())
    data = json.loads((folder / "collection.json").read_text())
    policy = folder / "policy.safetensors"
    module = family(behavior)
    if (task != data["task"] or training["id"] != task["id"]
            or training["demos_sha256"] != data["demos_sha256"]
            or training["policy_sha256"] != digest(policy)
            or digest(Path(module.__file__)) != data["source_sha256"]):
        raise ValueError("Training records, weights or scene changed")
    weights = load_movements(policy)
    first = task_seed(behavior, index, evaluation=True)
    results = []
    with module.Scene(task, first) as scene:
        for seed in range(first, first + TRIALS):
            scene.reset_episode(seed)
            results.append(rollout(scene, weights))
    successes = sum(int(r["success"]) for r in results)
    report = dict(id=task["id"], policy_sha256=training["policy_sha256"],
                  successes=successes, trials=results)
    (folder / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return task["id"], successes, "of", TRIALS


if __name__ == "__main__":
    run(evaluate_one)
