"""Collect supervised corrections after a neural policy starts a training demonstration.

All prefix actions are chosen from cameras and language. The archived labels
are consulted only for offline supervision and a separate recovery segment.
This is a training data collector. It never evaluates a model for success.
"""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import vla_language, vla_policy
from .so101 import LIMITS
from .vla_cache import ALL, ROOT, _save, _setup
from .vla_data import Cameras, _labels
from .vla_encoder import SCHEMA
from .vla_recovery import complete, demonstration


@torch.inference_mode()
def collect(policy, group, start, count, prefix, length, root=ROOT):
    labels = _labels(group, "train")
    if not 0 < prefix < length <= 150 or start < 0 or start+count > (len(labels) if labels is not None else 10000):
        raise ValueError("Expected an approach within the archived training set")
    weights = vla_policy.load(policy)
    model_id = sha256(policy.read_bytes()).hexdigest()
    encoder, channels, digest = _setup(root)
    if not torch.equal(weights["channels"], channels):
        raise ValueError("Mismatched projection for correction examples")
    cache = root / "dense" / "features"
    for first in range(start, start+count, 8):
        indices = list(range(first, min(first+8, start+count)))
        paths = [cache / f"{group}-train-{index:05d}-recover-{model_id[:12]}-{prefix}-{length}.pt"
                 for index in indices]
        if all(path.exists() for path in paths):
            continue
        with ExitStack() as stack:
            demos = [demonstration(stack, group, i, labels, reverse=i % 2 == 1)
                     for i in indices]
            sims, seeds, desired, orders, settles = zip(*demos)
            commands = [vla_language.commands(group, order)[0] for order in orders]
            text = encoder.text([vla_policy.DEFAULT_SYSTEM, *commands])
            cameras = stack.enter_context(Cameras(sims[0]))
            model = vla_policy.Policy([weights]*len(sims), text[0].expand(len(sims), -1), text[1:])
            features = []
            for t in range(length):
                front, wrist = [np.stack(v) for v in zip(*(cameras.read(s) for s in sims))]
                vision = encoder.images(front, wrist)
                features.append(vision @ channels)
                if t < prefix:
                    applied = np.clip(model.step(vision).numpy(), *np.asarray(LIMITS).T)
                else:
                    applied = [actions[t] for actions in desired]
                for sim, action in zip(sims, applied, strict=True):
                    sim.step(action)
            features = torch.stack(features, dim=1)
            for j, (sim, path) in enumerate(zip(sims, paths, strict=True)):
                for action in desired[j][length:]:
                    sim.step(action)
                success = complete(sim, desired[j], orders[j], settles[j])
                _save(path, {
                    "images": features[j].clone(), "steps": torch.arange(length),
                    "command": commands[j], "order": orders[j],
                    "actions": torch.tensor(desired[j][:length], dtype=torch.float32),
                    "success": success, "channels_sha256": digest, "encoder": SCHEMA, "seed": seeds[j],
                    "prefix": prefix, "starting_policy": model_id,
                })
                print(path, "recovered in demonstration", success, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--group", choices=ALL, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--prefix", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    collect(**vars(parser.parse_args()))
