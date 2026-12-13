"""Run a saved color sorter from overhead RGB images and measured arm angles."""

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

from .sorting_motor import DIM, features, predict
from .sorting_vision import detect
from .synthetic_scene import FPS, FRAMES

KIND = "generated-color-sort-v1"
_SHAPES = {"selector": (8,), "calibration": (4,), "motor": (DIM, FRAMES * 6)}


def _validate(weights):
    if weights.keys() != _SHAPES.keys():
        raise ValueError("Expected exactly selector, calibration and motor weights")
    for name, shape in _SHAPES.items():
        value = weights[name]
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.float32
            or value.shape != shape
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Expected finite float32 {name} weights of shape {shape}")


def save(path, weights):
    _validate(weights)
    save_file(weights, path, metadata={"kind": KIND})


def load(path):
    try:
        with safe_open(path, framework="numpy") as file:
            if file.metadata() != {"kind": KIND} or set(file.keys()) != _SHAPES.keys():
                raise ValueError("Wrong sorting policy format")
            weights = {name: file.get_tensor(name) for name in _SHAPES}
    except SafetensorError as error:
        raise ValueError("Invalid sorting policy file") from error
    _validate(weights)
    return weights


def _pairs(items, boxes):
    """Encode any broadcastable pairs of [x, y, R, G, B] measurements."""
    delta = np.abs(items - boxes)
    rgb = delta[..., 2:]
    distance = np.linalg.norm(delta[..., :2], axis=-1, keepdims=True)
    return np.concatenate((np.ones_like(distance), rgb, rgb**2, distance), axis=-1)


def fit_selector():
    """Learn positive and negative pair scores from the training palettes only."""
    from .sorting_layouts import COUNTS, layout

    rows = []
    for i in range(COUNTS["train"]):
        task = layout("train", i)
        rows.extend((*a["xy"], *a["rgb"], *b["xy"], *b["rgb"]) for a in task["items"] for b in task["boxes"])
    pairs = np.asarray(rows).reshape(-1, 2, 5)
    rgb = pairs[..., 2:]
    matches = (rgb[:, 0] == rgb[:, 1]).all(axis=1)
    # Model the detector's exposure normalization and small RGB measurement errors.
    rgb /= rgb.max(axis=-1, keepdims=True)
    rgb += np.random.default_rng(53).normal(0.0, 0.01, rgb.shape)
    x = _pairs(pairs[:, 0], pairs[:, 1])
    # Teach a preference for shorter moves among equally good color matches.
    y = np.where(matches, 1.0, -1.0) - 0.4 * x[:, -1]
    return np.linalg.lstsq(x, y, rcond=None)[0].astype(np.float32)


def _select(image, weights):
    items, boxes = detect(image)
    if not len(items) or not len(boxes):
        return None
    scores = _pairs(items[:, None], boxes[None]) @ weights["selector"]
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    if scores[i, j] <= 0:
        return None
    offset = weights["calibration"]
    return items[i, :2] + offset[:2], boxes[j, :2] + offset[2:]


def rollout(sim, weights, record=None):
    """Reobserve after each pick. Read the simulator's score only after stopping."""
    if record is not None:
        record.update(
            targets_rad=[],
            states_rad=[],
            camera_frames=[],
            planned_steps=0,
            clipped_joint_values=0,
        )

    def step(action):
        if record is not None:
            record["targets_rad"].append(action.tolist())
            record["states_rad"].append(sim.state.tolist())
        sim.step(action)

    hold = sim.state
    for _ in range(6):
        if record is not None:
            record["camera_frames"].append(record["planned_steps"])
        pair = _select(sim.image(), weights)
        if pair is None:
            break
        state = sim.state
        path = predict(weights["motor"], *pair, state)
        if record is not None:
            raw = features(*pair, state) @ weights["motor"]
            record["clipped_joint_values"] += int(np.count_nonzero(raw != path.ravel()))
            record["planned_steps"] += len(path)
        for action in path:
            step(action)
        hold = path[-1]
    for _ in range(FPS):
        step(hold)
    return sim.metrics()


def reward(metrics):
    """Keep all failures negative. Reward faster, more centered successful placements."""
    distance = metrics["distance"]
    if metrics["success"]:
        return 1.0 + 0.2 / (1.0 + distance / 0.005) + 0.05 / (1.0 + metrics["frames"] / FRAMES)
    progress = 0.6 * metrics["placed"] + 0.2 * metrics["lifted"] - 0.3 * metrics["wrong"]
    return -1.0 + progress / metrics["total"] - distance
