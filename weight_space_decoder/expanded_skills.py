"""Join the seven new skill families and their original training demonstrations.

IDs, tasks and seeds have one row per skill. Weights, x and y have one row per
movement, with the two halves of a sorting task always adjacent in execution order.
"""

import argparse
import json
from pathlib import Path

import torch

from .generated_movement import flat_size
from .skill_collect import DEMOS, ROOT, digest, task_list, task_seed
from .skill_scene import BEHAVIORS
from .skill_train import examples, load_movements
from .synthetic_scene import FRAMES


OUTPUT = Path(".runs/expanded592/skills.pt")


def _check(tensor, shape, name, folder):
    if tensor.shape != shape or tensor.dtype != torch.float32 or not tensor.isfinite().all():
        raise ValueError(f"Expected finite float32 {name} of shape {shape} in {folder}")


def _read_skill(folder, task, index):
    collection = json.loads((folder / "collection.json").read_text())
    training = json.loads((folder / "training.json").read_text())
    policy = folder / "policy.safetensors"
    segments = 2 if task["behavior"] == "sort" else 1
    if (collection["task"] != task or training["id"] != task["id"]
            or training["behavior"] != task["behavior"] or len(training["segments"]) != segments
            or training["policy_sha256"] != digest(policy)
            or training["demos_sha256"] != collection["demos_sha256"]):
        raise ValueError(f"Inconsistent training records or checksums in {folder}")

    attempts = collection["attempts"]
    first = task_seed(task["behavior"], index)
    seeds = [row["seed"] for row in attempts if row["success"] is True]
    if (not len(seeds) == collection["accepted"] == training["demos"] == DEMOS
            or any(type(row["seed"]) is not int or row["seed"] != first + i
                   for i, row in enumerate(attempts))):
        raise ValueError(f"Invalid demonstration count or seed sequence in {folder}")

    weights = load_movements(policy)
    _check(weights, (segments, flat_size()), "V1 weights", folder)
    # examples verifies the scene source and demos.npz against collection.json,
    # including exact accepted seed order. It reads the wrist at each segment start.
    pairs = list(examples(folder, task, index))
    if len(pairs) != segments:
        raise ValueError(f"Unexpected segment count in {folder}")
    for x, y in pairs:
        _check(x, (DEMOS, 18), "observations", folder)
        _check(y, (DEMOS, FRAMES, 6), "joint targets", folder)
    return weights, pairs, seeds


def load_skills(root=ROOT):
    """Read training files in behavior, task and segment order, without evaluation results."""
    tasks, weights, x, y, seeds = [], [], [], [], []
    for behavior in BEHAVIORS:
        for index, task in enumerate(task_list(behavior)):
            folder = root / behavior / task["id"]
            w, pairs, accepted = _read_skill(folder, task, index)
            tasks.append(task)
            seeds.append(accepted)
            weights.append(w)
            for observations, targets in pairs:
                x.append(observations)
                y.append(targets)
    for field in ("id", "capability_description"):
        if len({task[field] for task in tasks}) != len(tasks):
            raise ValueError(f"Repeated skill {field}")
    return dict(ids=[task["id"] for task in tasks], tasks=tasks,
                weights=torch.cat(weights), x=torch.stack(x), y=torch.stack(y),
                seeds=torch.tensor(seeds, dtype=torch.long))


def prepare(root=ROOT, output=OUTPUT):
    """Build a new offline training cache without changing source files or existing caches."""
    if output.exists():
        raise FileExistsError(output)
    result = load_skills(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        torch.save(result, handle)
    print(f"Saved {len(result['ids'])} skills and {len(result['weights'])} movements to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    torch.set_num_threads(1)
    prepare(**vars(parser.parse_args()))
