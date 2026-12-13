"""Prepare original successful demonstrations for text-conditioned movement training.

The skill order matches grasp_camera.partition. Each row keeps its unedited
capability description, task record, and demonstrations sorted by filename.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .grasp_camera import RECORDINGS, camera_inputs, partition
from .grasp_table import saturation_filter
from .synthetic_scene import FRAMES


def _recordings(folder):
    """Match each saved recording to its successful attempt in the simulator log."""
    logs = (folder / "episodes.jsonl").read_text().splitlines()
    attempts = [json.loads(line) for line in logs if line.strip()]
    successes = [row for row in attempts if row["metrics"]["success"] is True]
    seeds = {row["file"]: row["seed"] for row in successes}
    paths = sorted(folder.glob("*.npz"))
    if (len(successes) != RECORDINGS or len(paths) != RECORDINGS
            or set(seeds) != {path.name for path in paths}
            or any(row["metrics"]["frames"] != FRAMES for row in successes)):
        raise ValueError(f"Expected {RECORDINGS} matching successful recordings in {folder}")
    return [(path, seeds[path.name]) for path in paths]


def _skill(recordings):
    states, images, targets = [], [], []
    for path, seed in recordings:
        with np.load(path, allow_pickle=False) as data:
            if ("recovery_frame" in data or data["success"].item() is not True
                    or data["seed"].item() != seed):
                raise ValueError(f"Expected a successful original demonstration matching the log: {path}")
            state, wrist, target = data["states_rad"], data["wrist"], data["targets_rad"]
            if (state.shape != (FRAMES, 6) or target.shape != state.shape
                    or wrist.shape != (3, 256, 256, 3) or wrist.dtype != np.uint8
                    or not np.isfinite(state).all() or not np.isfinite(target).all()):
                raise ValueError(f"Invalid joint values or wrist recording: {path}")
            states.append(state[0])
            images.append(saturation_filter(wrist[0]))
            targets.append(target)
    x = camera_inputs(np.stack(states), np.stack(images))
    y = torch.as_tensor(np.stack(targets), dtype=torch.float32)
    if not x.isfinite().all() or not y.isfinite().all():
        raise ValueError("Expected finite float32 observations and commands")
    return x, y


def prepare(accepted, episodes, output):
    """Check split membership and seeds before writing one CPU tensor file per split."""
    groups = partition(accepted)
    rows = [json.loads(line) for line in accepted.read_text().splitlines() if line.strip()]
    tasks = {row["id"]: row for row in rows}
    texts = [row["capability_description"] for row in rows]
    if len(set(texts)) != len(rows) or not all(text.strip() for text in texts):
        raise ValueError("Expected distinct nonempty capability descriptions")
    recordings = {name: _recordings(episodes / name) for name in tasks}
    seeds = [seed for pairs in recordings.values() for _, seed in pairs]
    if len(seeds) != len(set(seeds)) or any(type(s) is not int or not 0 < s < 9_000_000 for s in seeds):
        raise ValueError("Expected unique training seeds across all splits")

    output.mkdir(parents=True, exist_ok=True)
    for split, families in groups.items():
        ids = [name for names in families.values() for name in names]
        ordered = [tasks[name] for name in ids]
        x, y = zip(*(_skill(recordings[name]) for name in ids))
        data = dict(ids=ids, texts=[row["capability_description"] for row in ordered],
                    tasks=ordered, x=torch.stack(x), y=torch.stack(y),
                    seeds=torch.tensor([[s for _, s in recordings[name]] for name in ids], dtype=torch.int64))
        path = output / f"{split}.pt"
        with path.open("xb") as handle:
            torch.save(data, handle)
        print(f"{path}  {len(ids)} skills, {data['seeds'].numel()} recordings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("episodes", type=Path)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare(**vars(parser.parse_args()))
