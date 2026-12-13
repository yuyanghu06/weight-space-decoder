"""Score generated movement weights using the measured SO-101 simulation."""

import argparse
from hashlib import sha256
import json
from math import dist
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
import torch

from . import generated_movement
from .generated_movement import OBSERVE, flat_size, flatten, plan
from .so101 import LIMITS
from .synthetic_scene import FRAMES, SyntheticScene


LOW, HIGH = np.asarray(LIMITS).T


def _score(metrics, hold, touched):
    """Grade progress without letting a near miss earn a positive reward."""
    xyz = metrics["object_xyz_m"]
    start = metrics["start_xyz_m"]
    goal = start[:2] if hold else metrics["goal_xy_m"]
    distance = dist(xyz[:2], goal)
    grasp = float(metrics["both_jaws_contact"])
    lift = grasp * min(1., metrics["peak_lift_m"] / .03)
    if hold:
        # A dropped object sitting at its starting spot earns no hold credit.
        raised = grasp * np.clip((xyz[2] - start[2]) / .03, 0., 1.)
        proximity = raised * max(0., 1. - distance / .04)
        duration = min(1., metrics["hold_seconds"] / 1.)
    else:
        travel = max(dist(start[:2], goal), 1e-6)
        proximity = max(0., 1. - distance / travel)
        # A push can approach the goal, but a measured lift earns more.
        proximity *= .4 + .6 * metrics["grasped_lift_3cm"]
        duration = min(1., metrics["settled_seconds"] / .30)
    progress = .05 * touched + .1 * grasp + .2 * lift + .45 * proximity + .2 * duration
    reward = (.1 if metrics["success"] else -1.) + .9 * progress
    return distance, float(reward)


def _replay(sim, flat, path, frames):
    """Run the bounded plan, optionally correcting it from this candidate's own wrist view."""
    bounded = np.clip(path, LOW, HIGH)
    clipped = path != bounded
    first = 0
    if flat.numel() == flat_size(True) and frames > OBSERVE:
        first = OBSERVE
        for angles in bounded[:first]:
            sim.step(angles)
        adjusted = generated_movement.adjust(flat, bounded, sim.state, sim.wrist_image())
        bounded = np.clip(adjusted, LOW, HIGH)
        # Count an angle limited both before and after adjustment only once.
        clipped |= adjusted != bounded
    for angles in bounded[first:frames]:
        sim.step(angles)
    extra = max(0, frames - FRAMES)
    for _ in range(extra):
        sim.step(bounded[-1])
    return int(np.count_nonzero(clipped[:frames]) + extra * np.count_nonzero(clipped[-1]))


@torch.inference_mode()
def evaluate_group(task: dict, seed: int, flats: torch.Tensor | list[torch.Tensor],
                   *, frames=FRAMES) -> list[dict]:
    """Share one start and first wrist view across a batch or list of different policy sizes."""
    if (isinstance(flats, torch.Tensor) and flats.ndim != 2) or not len(flats):
        raise ValueError("Expected a nonempty batch of flat policy weights")
    for flat in flats:
        if flat.ndim != 1 or flat.numel() not in (flat_size(), flat_size(True)):
            raise ValueError("Expected a standard or feedback movement policy")
    if type(frames) is not int or frames <= 0:
        raise ValueError("Expected a positive number of simulation frames")
    results = []
    with SyntheticScene(task, seed) as sim:
        state, wrist = sim.state, sim.wrist_image()
        for index, flat in enumerate(flats):
            if index:
                # Keep the exact object pose, target, arm and camera. Reset all
                # physics, contact and timing measurements between candidates.
                sim.reset(state)
            path = plan(flat, state, wrist)
            clipped = _replay(sim, flat, path, frames)
            metrics = sim.metrics()
            distance, reward = _score(metrics, sim.kind == "hold", sim.touched)
            results.append(dict(metrics, jaw_contact=sim.touched, final_distance_m=distance,
                                clipped=clipped, reward=reward))
    return results


def trial(task: dict, seed: int, flat: torch.Tensor, *, frames=FRAMES) -> dict:
    """Evaluate one set of weights using only joint angles and wrist pixels for planning."""
    return evaluate_group(task, seed, flat.unsqueeze(0), frames=frames)[0]


def check_specialists(data: Path, teachers: Path, output: Path, seed: int):
    """Record one new simulated start per specialist, in the dataset's row order."""
    batch = torch.load(data, map_location="cpu", weights_only=True)
    if seed < 9_000_000:
        raise ValueError("Use evaluation seeds outside the demonstration range")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    successes = 0
    with output.open("x") as handle:
        for i, (name, task) in enumerate(zip(batch["ids"], batch["tasks"], strict=True)):
            if task["id"] != name:
                raise ValueError("Task and specialist IDs must match")
            weights = teachers / f"{name}.safetensors"
            result = trial(task, seed + i, flatten(load_file(weights)))
            record = dict(id=name, group=task["group"], seed=seed + i,
                          sha256=sha256(weights.read_bytes()).hexdigest(), **result)
            print(json.dumps(record, allow_nan=False), file=handle, flush=True)
            successes += result["success"]
            if (i + 1) % 24 == 0 or i + 1 == len(batch["ids"]):
                print(f"{successes}/{i + 1} succeeded in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("teachers", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    torch.set_num_threads(1)
    check_specialists(**vars(parser.parse_args()))
