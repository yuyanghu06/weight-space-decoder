"""Fit a five-second SO-101 movement to tracked geometry and starting joint angles."""

from math import atan2, cos, hypot, sin

import numpy as np

from .so101 import HOME

DIM = 67
_SHOULDER_X = 0.0388353


def _difference(end, start):
    """Signed angle across the wrap from +pi to -pi."""
    return atan2(sin(end - start), cos(end - start))


def _contact(x, y, tx, ty, width, heading):
    """Describe the rear edge of the object along its line of travel."""
    # A fingertip touches the back of a sliding or rolling piece. Express the
    # same edge at the start, midpoint and end in shoulder-centered coordinates.
    # These are geometric measurements, independent of the arm or finger motion.
    dx, dy = width * cos(heading), width * sin(heading)
    values = []
    for px, py in ((x, y), ((x + tx) / 2, (y + ty) / 2), (tx, ty)):
        angle = atan2(py - dy, px - dx)
        radius = (hypot(px - dx, py - dy) - 0.21) / 0.085
        values.extend((angle, radius, radius**2, radius**3))
    # Near maximum extension the same change in reach has a larger effect.
    # Include higher powers at the far edge and the direction at both ends.
    values.extend((radius**4, radius**5))
    for bearing in (values[0], angle):
        values.extend((cos(heading - bearing), sin(heading - bearing)))
    return values


def features(item, target, state):
    """Encode XYZ, local half-sizes, yaw and the measured six starting angles.

    Colors select the pair before this call. A hold has no target. Coordinates
    are in meters and all angles are in radians.
    """
    x, y, z, width, depth, height, yaw = map(float, item[:7])
    x -= _SHOULDER_X
    angle = atan2(y, x)
    # Scale lengths before taking powers. This keeps millimeter changes visible
    # in the regression while avoiding inverse distances or angle divisions.
    r = (hypot(x, y) - 0.20) / 0.05
    z = (z - 0.015) / 0.015
    w = (width - 0.014) / 0.008
    joints = (np.asarray(state, dtype=np.float64) - HOME) / 0.02
    row = [
        1.0,
        *joints,
        angle,
        r,
        r**2,
        r**3,
        r**4,
        z,
        z**2,
        w,
        depth / 0.025,
        height / 0.015,
        w * r,
        z * r,
        z * r**2,
        w * z,
        _difference(yaw, angle),
    ]
    if target is None:
        return np.pad(np.asarray(row), (0, DIM - len(row)))

    tx, ty, tz, tw, td, th, target_yaw = map(float, target[:7])
    tx -= _SHOULDER_X
    t = (hypot(tx, ty) - 0.22) / 0.09
    top = (tz + th) / 0.03
    heading = atan2(ty - y, tx - x)
    turn = _difference(target_yaw, yaw)
    # Separation also measures drawer depth from the handle to the back wall.
    distance = hypot(tx - x, ty - y) / 0.15
    row.extend(
        (
            atan2(ty, tx),
            t,
            t**2,
            t**3,
            t**4,
            t**5,
            top,
            top**2,
            top * t,
            top * t**2,
            z * top,
            z * t,
            z * t**2,
            w * t,
            w * t**2,
            tw / 0.05,
            td / 0.05,
            r * t,
            r**2 * t,
            r * t**2,
            r * t * z,
            turn,
            sin(turn),
            cos(turn),
            distance,
            heading,
            1.0,
        )
    )
    row.extend(_contact(x, y, tx, ty, width, heading))
    return np.asarray(row, dtype=np.float64)


def fit(x, y):
    """Learn all 150 × 6 outputs jointly, leaving the constant term unpenalized."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or not len(x) or x.shape[1] != DIM or y.shape != (len(x), 900):
        raise ValueError(f"Expected matching nonempty [N,{DIM}] and [N,900] arrays")
    center = x[:, 1:].mean(axis=0)
    values = x[:, 1:] - center
    mean = y.mean(axis=0)
    # Some sizes never vary within a set of examples, and a hold has no
    # target columns. A small ridge penalty keeps both cases well defined.
    gram = values.T @ values
    gram[np.diag_indices_from(gram)] += len(x) * 1e-7
    coefficients = np.linalg.solve(gram, values.T @ (y - mean))
    return np.vstack((mean - center @ coefficients, coefficients)).astype(np.float32)
