"""Generate offline motion targets for the simulator's object-tracking policy."""

import argparse
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import general_motor, general_policy
from .general_layouts import GROUPS, scene, seed_for, task_for

ROOT = Path(".runs/general")
# The pad layouts produce multiple movements per scene.
COUNTS = {"ball": 1024, "push": 1024, "sort": 256, "sort_three": 192}


def _sample(request):
    group, index = request
    with scene(task_for(group, "train", index), seed_for(group, "train", index)) as sim:
        return general_policy.demonstrations(sim)


def prepare(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for group in GROUPS:
            path = root / f"{group}.npz"
            if path.exists():
                continue
            count = COUNTS.get(group, 512)
            samples = pool.map(_sample, ((group, i) for i in range(count)), chunksize=4)
            x, y = map(
                np.stack,
                zip(*(row for sample in samples for row in sample), strict=True),
            )
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"Nonfinite demonstration in {group}")
            motor = general_motor.fit(x, y)
            pending = path.with_suffix(".tmp")
            with pending.open("wb") as stream:
                np.savez(stream, x=x, y=y, motor=motor, count=count)
            pending.replace(path)
            print(
                group,
                count,
                len(x),
                hashlib.sha256(path.read_bytes()).hexdigest(),
                "command RMS",
                np.mean((x @ motor - y) ** 2) ** 0.5,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    prepare(**vars(parser.parse_args()))
