"""Read the 592 training settings for camera replay, without the old policy inputs."""

from dataclasses import dataclass
from pathlib import Path

import torch

from . import general_layouts
from .synthetic_scene import FRAMES

_GROUPS = {label: group for group, label in general_layouts._ORIGINAL.items()}


@dataclass(frozen=True)
class Record:
    """The scene recipe is for offline rendering. Only actions are learning targets."""

    id: str
    group: str
    task: dict
    seeds: tuple[int, ...]
    actions: torch.Tensor


def _read(path, settings, segments):
    # Map tensor storage on demand so the old observations and policies stay on disk.
    table = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    ids, tasks, seeds, y = (table[key] for key in ("ids", "tasks", "seeds", "y"))
    if (len(ids) != settings or seeds.shape != (settings, 50) or seeds.dtype != torch.int64
            or y.shape != (segments, 50, FRAMES, 6) or y.dtype != torch.float32):
        raise ValueError(f"Unexpected training archive dimensions in {path}")

    segment = 0
    for name, task, starts in zip(ids, tasks, seeds.tolist(), strict=True):
        if name != task["id"] or task.get("split", "train") != "train":
            raise ValueError(f"Expected training task {name} in {path}")
        group = task["behavior"] if "behavior" in task else _GROUPS[task["group"]]
        # Each sorting pickup occupies its own row. Join the two time axes for
        # each of the 50 starts without interleaving demonstrations.
        actions = y[segment]
        segment += 1
        if group == "sort":
            actions = torch.cat((actions, y[segment]), dim=1)
            segment += 1
        yield Record(name, group, task, tuple(starts), actions)
    if segment != len(y):
        raise ValueError(f"Unused movement segments in {path}")


def records(root=Path(".runs")) -> list[Record]:
    """Return fit tasks then skills, in archive order. Keep all other splits separate."""
    rows = [
        *_read(root / "weightgen/data/fit.pt", 144, 144),
        *_read(root / "expanded592/skills.pt", 448, 512),
    ]
    if len({r.id for r in rows}) != 592 or len({s for r in rows for s in r.seeds}) != 29_600:
        raise ValueError("Expected distinct training tasks and demonstration seeds")
    return rows


def scene(record: Record, seed: int):
    """Recreate an archived start, or use a fresh seed to validate the same setting."""
    return general_layouts.scene(record.task, seed)
