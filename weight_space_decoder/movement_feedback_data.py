"""Collect a second camera view and a shoulder correction label on fit tasks only."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .generated_movement import PICKUP_FRAMES, plan
from .movement_generator import load_generator
from .so101 import LIMITS
from .synthetic_scene import SyntheticScene


ROOT = Path(".runs/weightgen")
STARTS = 6
FIRST_SEED = 193_610_000
OBSERVE = 88
PAN_INDEX = 100  # Command 101
LOW, HIGH = np.asarray(LIMITS).T


def turn_offsets(count):
    """Keep one baseline, then five Gaussian draws centered per skill."""
    rng = np.random.default_rng(41377)
    n = STARTS - 1
    offsets = rng.normal(size=(count, n))
    offsets -= offsets.mean(axis=1, keepdims=True)
    # Centering shrinks the marginal variance by (n - 1) / n.
    offsets *= .14 * np.sqrt(n / (n - 1))
    return np.column_stack((np.zeros(count), offsets))


def perturb(path, offset):
    """Smoothly turn during transport and keep the offset through release."""
    changed = path.copy()
    phase = np.linspace(0., np.pi, OBSERVE - PICKUP_FRAMES + 1)[1:]
    changed[PICKUP_FRAMES:OBSERVE, 0] += offset * (.5 - .5 * np.cos(phase))
    changed[OBSERVE:, 0] += offset
    return changed


def observe(sim, seed, policy, offset):
    """Only the generated policy controls the arm. Measure before computing the label."""
    sim.reset_episode(seed)
    path = perturb(plan(policy, sim.state, sim.wrist_image()), offset)
    for action in np.clip(path[:OBSERVE], LOW, HIGH):
        sim.step(action)
    grid = sim.wrist_image().reshape(16, 16, 16, 16, 3).mean((1, 3)) / 255.
    pan = path[PAN_INDEX, 0]
    x = np.r_[sim.state, pan, grid.ravel()].astype(np.float32)

    # The expert sees the original seeded layout solely to produce the label.
    sim.reset_episode(seed)
    reference = np.stack(list(sim.expert_targets()))
    return x, float(reference[PAN_INDEX, 0] - pan)


@torch.inference_mode()
def collect(root=ROOT):
    started = perf_counter()
    fit = torch.load(root / "data/fit.pt", map_location="cpu", weights_only=True)
    ids, tasks = fit["ids"], fit["tasks"]
    if (len(set(ids)) != 144 or ids != [t["id"] for t in tasks]
            or fit["texts"] != [t["capability_description"] for t in tasks]
            or any(t["split"] != "train" for t in tasks)):
        raise ValueError("Expected 144 distinct fit tasks with matching descriptions")
    cache = torch.load(root / "text/embeddings.pt", map_location="cpu", weights_only=True)
    checkpoint = root / "supervised/action.pt"
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    policies = load_generator(checkpoint)(torch.stack([cache[text] for text in fit["texts"]]))
    seeds = FIRST_SEED + torch.arange(len(ids) * STARTS).reshape(len(ids), STARTS)
    offsets = turn_offsets(len(ids))
    x = torch.empty(len(ids), STARTS, 775, dtype=torch.float32)
    y = torch.empty(len(ids), STARTS, dtype=torch.float32)
    for i, task in enumerate(tasks):
        with SyntheticScene(task, int(seeds[i, 0])) as sim:
            for j in range(STARTS):
                row, y[i, j] = observe(sim, int(seeds[i, j]), policies[i], offsets[i, j])
                x[i, j] = torch.from_numpy(row)
        if (i + 1) % 24 == 0:
            print(f"{i+1}/{len(ids)} fit tasks in {perf_counter() - started:.1f}s", flush=True)
    if not x.isfinite().all() or not y.isfinite().all():
        raise ValueError("Nonfinite camera observations or correction targets")
    path = root / "feedback-data/fit.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(dict(ids=ids, x=x, y=y, seeds=seeds, generator_sha256=digest), stream)
    print(f"Saved {y.numel()} starts to {path}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    collect()
