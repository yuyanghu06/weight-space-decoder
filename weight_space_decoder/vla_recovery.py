"""Additional offline training examples for the approach to an object.

Temporarily disturb the demonstration arm before it reaches the object. Record
both views before each action, paired with the original desired absolute joint
angles. A full replay must still succeed after the disturbance ends. Never
apply disturbances or demonstration actions in a model evaluation.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from . import general_layouts, vla_boxes, vla_contrast, vla_language
from .so101 import LIMITS
from .vla_cache import ALL, ROOT, _encode, _save, _setup
from .vla_data import Cameras, _labels
from .vla_encoder import SCHEMA


def demonstration(stack, group, index, labels, reverse=False):
    """Only sample training layouts. Pad examples make the desired order explicit."""
    if group == "sort_boxes":
        task = vla_boxes.task_for("train", index)
        seed = task["seed"]
        sim = stack.enter_context(vla_boxes.simulation(task, seed))
        return sim, seed, sim.expert_targets(), (), 30
    task = general_layouts.task_for(group, "train", index)
    seed = general_layouts.seed_for(group, "train", index)
    sim = stack.enter_context(general_layouts.scene(task, seed))
    actions = labels[index]
    order = tuple(task["colors"]) if group in ("sort", "sort_three") else ()
    if order and reverse:
        actions = vla_contrast.reverse_actions(actions, order)
        order = order[::-1]
    return sim, seed, actions, order, 450 - len(actions)


def complete(sim, actions, order, settle):
    for _ in range(settle):
        sim.step(actions[-1])
    metrics = sim.metrics()
    return bool(vla_contrast.completed(metrics, order) if order else metrics["success"])


def disturb(actions, seed, direction):
    """Perturb the approach in opposite directions on the same training layout."""
    rng = np.random.default_rng(seed)
    applied = actions.copy()
    offset = rng.uniform(-1, 1, 6) * [0, .06, .06, .06, .025, .035]
    offset[0] = rng.uniform(.06, .15)
    window = np.sin(np.linspace(0, np.pi, 24))[:, None]
    applied[:24] = np.clip(actions[:24] + direction * offset * window, *np.asarray(LIMITS).T)
    return applied


@torch.inference_mode()
def collect(group, start, count, root=ROOT):
    """Record the first 48 turns, including the return to normal demonstration control."""
    encoder, channels, digest = _setup(root)
    labels = _labels(group, "train")
    output = root / "dense" / "features"
    output.mkdir(exist_ok=True)
    cameras = None
    with ExitStack() as stack:
        for index in range(start, start + count):
            for direction in (-1, 1):
                path = output / f"{group}-train-{index:05d}-offset{direction:+d}.pt"
                if path.exists():
                    continue
                with ExitStack() as episode:
                    sim, seed, actions, order, settle = demonstration(
                        episode, group, index, labels, reverse=index % 2 == 1
                    )
                    applied = disturb(actions, seed, direction)
                    if cameras is None:
                        cameras = stack.enter_context(Cameras(sim))
                    views = []
                    for t, action in enumerate(applied):
                        if t < 48:
                            views.append(cameras.read(sim))
                        sim.step(action)
                    success = complete(sim, actions, order, settle)
                front, wrist = [np.stack(x) for x in zip(*views)]
                data = {
                    "images": _encode(encoder, channels, front, wrist, 48),
                    "steps": torch.arange(len(views)), "command": vla_language.commands(group, order)[0],
                    "success": success, "order": order,
                    "actions": torch.tensor(actions[:len(views)], dtype=torch.float32),
                    "channels_sha256": digest, "encoder": SCHEMA, "direction": direction, "seed": seed,
                }
                _save(path, data)
                print(path, len(views), "pairs, recovery", success, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=ALL, default="hold")
    parser.add_argument("--start", type=int, default=32)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--root", type=Path, default=ROOT)
    collect(**vars(parser.parse_args()))
