"""Read tracked geometry directly from MuJoCo for the simulation beta."""

from math import atan2

import numpy as np


def _tracked(model):
    """Locate the parts we measure. Names and simulator indices stay here."""
    items, targets = [], []
    surfaces = {}
    # Group zero contains the table and its objects. Other groups belong to the arm.
    for i in np.flatnonzero(model.geom_group == 0):
        name = model.geom(i).name
        body = model.body(model.geom_bodyid[i]).name
        if name in ("object_0", "slider", "payload", "handle") or name.startswith("cube_"):
            items.append(i)
        elif name in ("mark", "cap") or body == "support" or body.startswith("pad_"):
            targets.append(i)
        elif body in ("slot", "mount", "cabinet"):
            surfaces.setdefault(body, []).append(i)

    # Some parts have no names. Identify them by their position on the fixture.
    for body, parts in surfaces.items():
        local = model.geom_pos
        if body == "slot":  # Floor of a container, flat pad or painted square.
            targets.append(min(parts, key=lambda i: local[i, 2]))
        elif body == "mount":  # The gold mark sits off the dial axis.
            targets.append(max(parts, key=lambda i: np.hypot(*local[i, :2])))
        else:  # The cabinet's back wall is farthest along its local x axis.
            targets.append(max(parts, key=lambda i: local[i, 0]))
    return items, targets


def _rows(model, data, parts):
    from mujoco import mjtGeom

    rows = []
    for i in parts:
        # On composite pieces the body origin marks the grasp center. Use the
        # primary part's dimensions, e.g. the handle without the screwdriver shaft.
        if model.geom(i).name == "object_0":
            center = data.xpos[model.geom_bodyid[i]]
        else:
            center = data.geom_xpos[i]
        half = model.geom_size[i]
        if model.geom_type[i] == mjtGeom.mjGEOM_CYLINDER:
            half = (half[0], half[0], half[1])
        elif model.geom_type[i] == mjtGeom.mjGEOM_SPHERE:
            half = (half[0],) * 3
        rotation = data.geom_xmat[i].reshape(3, 3)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        rows.append((*center, *half, yaw, *model.geom_rgba[i, :3]))
    rows.sort(key=lambda row: row[:2])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 10)


def observe(sim) -> tuple[np.ndarray, np.ndarray]:
    """Return items and landmarks sorted independently by world x, then y.

    Each row holds world XYZ, local half-sizes in meters, world yaw in radians
    and RGB in [0, 1]. Holds have no landmark. Placed pieces remain observable.
    """
    items, targets = _tracked(sim.model)
    return _rows(sim.model, sim.data, items), _rows(sim.model, sim.data, targets)
