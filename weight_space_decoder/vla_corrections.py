"""Collect assisted training demonstrations. Never use this path for evaluation.

The live VLA watches every turn, including turns when an archived demonstration
moves the arm. Short stretches of its own actions produce new observations for
the next corrections. The supervised targets always come from the demonstration.
"""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import vla_language, vla_policy
from .so101 import LIMITS
from .sorting_layouts import COUNTS as BOX_COUNTS
from .synthetic_scene import FRAMES
from .vla_cache import ALL, ROOT, _save, _setup
from .vla_data import Cameras, _labels
from .vla_encoder import SCHEMA
from .vla_recovery import complete, demonstration

_WINDOW = FRAMES // 3
_RECOVERY = 8


def _starts(seed, length, burst):
    """One exposure in each third of every movement, leaving time to recover."""
    rng = np.random.default_rng(seed)
    return [
        offset + int(rng.integers(0, _WINDOW - burst - _RECOVERY + 1))
        for offset in range(0, length, _WINDOW)
    ]


def _record(group, rows, weights, encoder, channels, burst):
    """Replay synchronized, equal-length examples with independent policy memories."""
    sims, seeds, desired, orders, settles = zip(*rows)
    length = len(desired[0])
    commands = [vla_language.commands(group, order)[0] for order in orders]
    text = encoder.text([vla_policy.DEFAULT_SYSTEM, *commands])
    policy = vla_policy.Policy([weights] * len(sims), text[0].expand(len(sims), -1), text[1:])
    starts = [_starts(seed, length, burst) for seed in seeds]
    expose = np.zeros((len(sims), length), dtype=bool)
    for i, times in enumerate(starts):
        for start in times:
            expose[i, start:start + burst] = True

    features = []
    with Cameras(sims[0]) as cameras:
        for t in range(length):
            front, wrist = (np.stack(v) for v in zip(*(cameras.read(s) for s in sims)))
            vision = encoder.images(front, wrist)
            features.append(vision @ channels)
            predictions = policy.step(vision).numpy()
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite joint command during assisted training")
            actions = np.clip(predictions, *np.asarray(LIMITS).T)
            for i, sim in enumerate(sims):
                sim.step(actions[i] if expose[i, t] else desired[i][t])

    images = torch.stack(features, dim=1)
    for i, sim in enumerate(sims):
        success = complete(sim, desired[i], orders[i], settles[i])
        info = {
            "seed": int(seeds[i]), "order": orders[i], "command": commands[i],
            "system": vla_policy.DEFAULT_SYSTEM, "burst_starts": starts[i], "burst": burst,
            "active_steps": length, "settle_steps": settles[i], "success": success,
        }
        yield info, images[i], desired[i]


@torch.inference_mode()
def collect(policy, group, start, count, root=ROOT, *, burst=2, batch=8):
    """Write successful training rows and keep a separate audit of every attempt."""
    if group not in ALL or start < 0 or count < 1 or batch < 1:
        raise ValueError("Expected a training range and a positive batch size")
    if not 1 <= burst <= _WINDOW - _RECOVERY:
        raise ValueError("Exposure must leave at least eight demonstration steps per window")
    labels = _labels(group, "train")
    if group == "sort_boxes":
        available = BOX_COUNTS["train"]
    elif labels is not None:
        available = len(labels)
    else:
        raise ValueError(f"Missing training archive for {group}")
    if start + count > available:
        raise ValueError("Requested layouts outside the archived training set")
    weights = vla_policy.load(policy)
    model_id = sha256(policy.read_bytes()).hexdigest()
    encoder, channels, digest = _setup(root)
    if not torch.equal(weights["channels"], channels):
        raise ValueError("Mismatched projection for assisted demonstrations")
    cache = root / "dense" / "features"
    reports = root / "dense" / "corrections"
    for folder in (cache, reports):
        folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for index in range(start, start + count):
        name = f"{group}-train-{index:05d}-correction-{model_id[:12]}-{burst}"
        report = reports / f"{name}.json"
        target = cache / f"{name}.pt"
        if report.exists() and (target.exists() or not json.loads(report.read_text())["success"]):
            continue
        pending.append((index, report, target))

    saved = 0
    for first in range(0, len(pending), batch):
        with ExitStack() as stack:
            # Box layouts can have either two or three items in a single batch.
            by_length = defaultdict(list)
            for entry in pending[first:first + batch]:
                index = entry[0]
                demo = demonstration(stack, group, index, labels, reverse=bool(index % 2))
                by_length[len(demo[2])].append((entry, demo))
            for entries in by_length.values():
                paths, rows = zip(*entries)
                trials = _record(group, rows, weights, encoder, channels, burst)
                for (index, report, target), (info, images, desired) in zip(paths, trials, strict=True):
                    info.update(
                        group=group, split="train", index=index, assisted=True,
                        starting_policy=model_id, channels_sha256=digest, encoder=SCHEMA,
                    )
                    if info["success"]:
                        _save(target, dict(
                            **info, images=images.clone(), steps=torch.arange(len(desired)),
                            actions=torch.tensor(desired, dtype=torch.float32),
                        ))
                        saved += 1
                    tmp = report.with_suffix(".tmp")
                    tmp.write_text(json.dumps(info, indent=2) + "\n")
                    tmp.replace(report)
                    print(report.stem, "assisted completion", info["success"], flush=True)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--group", choices=ALL, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--burst", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    collect(**vars(parser.parse_args()))
