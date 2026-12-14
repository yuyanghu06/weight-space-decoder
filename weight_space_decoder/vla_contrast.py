"""Prepare opposite pickup orders for offline demonstrations on identical pad layouts."""

import itertools

import numpy as np

from .synthetic_scene import FRAMES


def reverse_actions(actions, order):
    """Reverse complete pick/place examples, retaining each example's time direction.

    Each archived pad pickup starts and ends at the same arm pose. The collector
    must render the new sequence from reset, because after the first pickup the
    scene no longer matches the original recording.
    """
    actions = np.asarray(actions)
    if len(order) not in (2, 3) or actions.shape != (len(order) * FRAMES, 6):
        raise ValueError("Expected one complete pad pickup per color")
    return actions.reshape(len(order), FRAMES, 6)[::-1].copy().reshape(-1, 6)


def completed(metrics, order):
    """Require every stable placement and the requested order of measured lifts."""
    rows = metrics["objects"]
    if len(rows) != len(order) or not all(row["success"] for row in rows):
        return False
    times = {row["color"]: row["lifted_at_frame"] for row in rows}
    if any(times.get(color) is None for color in order):
        return False
    return all(times[a] < times[b] for a, b in itertools.pairwise(order))
