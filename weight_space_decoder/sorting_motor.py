"""Learn one five-second SO-101 movement from a pair of measured table positions."""

import math

import numpy as np

from .so101 import HOME, LIMITS
from .synthetic_scene import FRAMES, _table_xy

DIM = 1 + 2 * 5 + 6  # Bias, two polar positions and six starting joint readings.
_LOW, _HIGH = np.asarray(LIMITS, dtype=np.float32).T
_SHOULDER = _table_xy(0.0, 0.0)


def _polar(xy):
    x, y = xy - _SHOULDER
    # Center and scale distances so that all four powers span similar ranges.
    r = (math.hypot(x, y) - 0.205) / 0.016
    return math.atan2(y, x), r, r**2, r**3, r**4


def features(item_xy, box_xy, state):
    """Use measured positions in meters and initial joint angles in radians."""
    joints = (np.asarray(state) - HOME) / 0.02
    return np.array([1.0, *_polar(item_xy), *_polar(box_xy), *joints], dtype=np.float32)


def predict(weights_numpy, item_xy, box_xy, state):
    """Predict all commands from the supplied weights without a simulator or solver."""
    movement = features(item_xy, box_xy, state) @ weights_numpy
    return np.clip(movement.reshape(FRAMES, 6), _LOW, _HIGH)


def _demonstration(sim, item_xy, box_xy, state):
    """Generate offline training targets using the sorting expert's arm solver."""
    # The gripped object sits about 10 mm inward of the gripper's reference point.
    direction = box_xy - _SHOULDER
    drop_xy = box_xy + 0.010 * direction / np.linalg.norm(direction)
    opened, closed = 0.56, 0.055
    high = sim._pose(np.r_[item_xy, 0.079], opened)
    pickup = sim._pose(np.r_[item_xy, 0.015], opened)
    above = sim._pose(np.r_[drop_xy, 0.079], closed)
    release = sim._pose(np.r_[drop_xy, 0.046], closed)
    path = (
        (20, high),
        (14, pickup),
        (12, np.r_[pickup[:5], closed]),
        (18, np.r_[high[:5], closed]),
        (28, above),
        (13, release),
        (14, np.r_[release[:5], opened]),
        (11, np.r_[above[:5], opened]),
        (20, np.asarray(HOME)),
    )
    previous = np.asarray(state)
    segments = []
    for count, target in path:
        blend = (1 - np.cos(np.linspace(0, np.pi, count + 1)[1:]))[:, None] / 2
        segments.append(previous + blend * (target - previous))
        previous = target
    return np.concatenate(segments)


def fit(samples=1024, seed=17):
    """Fit all 900 outputs together on independently sampled demonstration motions."""
    from .skill_sort import Scene, tasks

    rng = np.random.default_rng(seed)
    x = np.empty((samples, DIM))
    y = np.empty((samples, FRAMES * 6))
    # Only the arm model is needed from this scene. No task or evaluation layout
    # supplies the positions for these training examples.
    with Scene(tasks()[0], seed) as sim:
        for i in range(samples):
            item = _table_xy(rng.uniform(-0.58, 0.58), rng.uniform(0.191, 0.221))
            box = _table_xy(rng.choice((-1, 1)) * rng.uniform(0.90, 1.63), rng.uniform(0.19, 0.22))
            state = HOME + rng.uniform(-0.02, 0.02, 6)
            x[i] = features(item, box, state)
            y[i] = _demonstration(sim, item, box, state).ravel()
    return np.linalg.lstsq(x, y, rcond=None)[0].astype(np.float32)
