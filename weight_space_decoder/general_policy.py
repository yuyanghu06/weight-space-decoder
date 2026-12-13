"""Run generated SO-101 policies using tracked simulator geometry and measured joint angles."""

from math import dist

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

from .general_motor import DIM, features
from .general_observation import observe
from .so101 import LIMITS
from .sorting_policy import _pairs
from .synthetic_scene import COLORS, FRAMES

KIND = "generated-general-v1"
_SHAPES = {"selector": (8,), "calibration": (4,), "motor": (DIM, FRAMES * 6)}
_LOW, _HIGH = np.asarray(LIMITS).T
_MAX_MOVES = 3


def _validate(weights):
    shapes = dict(_SHAPES)
    if "priority" in weights:
        shapes["priority"] = (_MAX_MOVES, 3)
    if weights.keys() != shapes.keys():
        raise ValueError(
            "Expected selector, calibration, motor and optional color priority"
        )
    for name, shape in shapes.items():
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
            if file.metadata() != {"kind": KIND}:
                raise ValueError("Wrong general policy format")
            names = file.keys()
            weights = {name: file.get_tensor(name) for name in names}
    except SafetensorError as error:
        raise ValueError("Invalid general policy file") from error
    _validate(weights)
    return weights


def _match(items, targets, weights):
    """Score visible color pairs, skipping pieces that already fit on their matching pads."""

    # The color scorer takes xy and relative RGB, with the brightest channel equal to one.
    def colors(rows):
        values = rows[:, [0, 1, 7, 8, 9]]
        values[:, 2:] /= values[:, 2:].max(axis=1, keepdims=True)
        return values

    scores = _pairs(colors(items)[:, None], colors(targets)[None]) @ weights["selector"]
    best = scores.argmax(axis=1)
    candidate = targets[best]
    clearance = candidate[:, 3:5] - np.linalg.norm(items[:, 3:6], axis=1, keepdims=True)
    placed = (abs(items[:, :2] - candidate[:, :2]) < clearance).all(axis=1)
    scores[placed] = -np.inf

    # A requested order selects a source. Its destination still comes from the scorer.
    for rgb in weights.get("priority", ()):
        if np.any(rgb):
            i = np.linalg.norm(items[:, 7:] - rgb, axis=1).argmin()
            if not placed[i]:
                if scores[i, best[i]] <= 0:
                    return None
                return items[i], candidate[i]
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    if scores[i, j] <= 0:
        return None
    return items[i], targets[j]


def _select(items, targets, weights):
    if not len(items):
        return None
    if len(items) == 1:
        # Holds have no target. A single push or placement can use unlike colors.
        item, target = items[0], targets[0] if len(targets) else None
    else:
        pair = _match(items, targets, weights)
        if pair is None:
            return None
        item, target = pair
    item = item.copy()
    item[:2] += weights["calibration"][:2]
    if target is not None:
        target = target.copy()
        target[:2] += weights["calibration"][2:]
    return item, target


def demonstrations(sim):
    """Pair measured inputs with offline solver commands. Replay only between moves."""
    commands = np.asarray(list(sim.expert_targets())).reshape(-1, FRAMES, 6)
    examples = []
    for index, segment in enumerate(commands):
        items, targets = observe(sim)
        if len(commands) == 1:
            item, target = items[0], targets[0] if len(targets) else None
        else:
            # Solver order is a training label. Observation rows have independent orders.
            rgb = COLORS[sim.task["colors"][index]]
            item = items[np.linalg.norm(items[:, 7:] - rgb, axis=1).argmin()]
            target = targets[np.linalg.norm(targets[:, 7:] - rgb, axis=1).argmin()]
        examples.append((features(item, target, sim.state), segment.ravel()))
        if index + 1 < len(commands):
            for action in segment:
                sim.step(action)
    return examples


def score(metrics, *, ordered=False):
    """A broad pad-sorting request accepts all pickup orders. Keep the ordered result too."""
    if "objects" not in metrics:
        return metrics
    rows = metrics["objects"]
    placed = sum(row["success"] for row in rows)
    return dict(
        metrics,
        placed=placed,
        total=len(rows),
        lifted=sum(row["grasped_lift_3cm"] for row in rows),
        distance=sum(row["final_distance_m"] for row in rows) / len(rows),
        ordered_success=metrics["success"],
        success=metrics["success"] if ordered else placed == len(rows),
    )


def measure(sim, *, ordered=False):
    """Read final physics for a run or recorded replay, after the policy stops."""
    result = score(sim.metrics(), ordered=ordered)
    # SyntheticScene samples a point even when no target exists in the scene.
    if getattr(sim, "kind", None) == "hold":
        result = dict(result, goal_xy_m=None)
    return result


def rollout(sim, weights, record=None):
    """Plan from measurements alone. Hold the last command through the 450-frame preview."""
    ordered = bool(np.any(weights.get("priority", ())))
    if record is not None:
        record.update(
            targets_rad=[],
            states_rad=[],
            camera_frames=[],
            planned_steps=0,
            clipped_joint_values=0,
            ordered=ordered,
        )
        if hasattr(sim, "object_xyz"):
            record["object_xyz"] = []

    def step(command):
        if record is not None:
            record["targets_rad"].append(command.tolist())
            record["states_rad"].append(sim.state.tolist())
            if "object_xyz" in record:
                record["object_xyz"].append(sim.object_xyz.tolist())
        sim.step(command)

    hold = sim.state
    planned = 0
    for move in range(_MAX_MOVES):
        items, targets = observe(sim)
        if record is not None:
            record["camera_frames"].append(planned)
        pair = _select(items, targets, weights)
        if pair is None:
            break
        raw = (features(*pair, sim.state) @ weights["motor"]).reshape(FRAMES, 6)
        path = np.clip(raw, _LOW, _HIGH)
        if record is not None:
            record["clipped_joint_values"] += int(np.count_nonzero(path != raw))
        for action in path:
            step(action)
        hold = path[-1]
        planned += FRAMES
        if move + 1 >= len(items):
            break
    for _ in range(_MAX_MOVES * FRAMES - planned):
        step(hold)
    result = measure(sim, ordered=ordered)
    if record is not None:
        record.update(planned_steps=planned, metrics=result)
    return result


def reward(metrics):
    """Prefer completed trials, then closer placements or more progress on the task."""
    m = metrics

    def fraction(value, goal):
        return min(1.0, max(0.0, value / goal))

    def near(distance):
        return 1.0 / (1.0 + distance / 0.01)

    if "objects" in m:
        values = [
            0.2 * row["grasped_lift_3cm"]
            + 0.4 * row["success"]
            + 0.4 * near(row["final_distance_m"])
            for row in m["objects"]
        ]
        progress = sum(values) / len(values)
    elif "hold_seconds" in m:
        target = m["goal_xy_m"]
        if target is None:
            progress = (
                0.2 * m["both_jaws_contact"]
                + 0.3 * m["grasped_lift_3cm"]
                + 0.5 * fraction(m["hold_seconds"], 1.0)
            )
        else:
            progress = (
                0.3 * m["grasped_lift_3cm"]
                + 0.5 * near(dist(m["object_xyz_m"][:2], target))
                + 0.2 * fraction(m["settled_seconds"], 0.3)
            )
    elif "center_error_m" in m:
        progress = (
            0.2 * m["grasped_lift_3cm"]
            + 0.4 * near(m["center_error_m"])
            + 0.2 * near(m["base_drift_m"])
            + 0.2 * (m["supported"] and m["released"])
        )
    elif "displacement_m" in m:
        # Rolling and sliding have separate requirements even when the targets coincide.
        movement = (
            fraction(m["rolled_toward_goal_m"], 0.03)
            if "rolled_toward_goal_m" in m
            else fraction(m["displacement_m"], 0.045)
        )
        clean = (
            m["jaw_contact"] and not m["both_jaws_contact"] and m["peak_lift_m"] < 0.002
        )
        progress = (
            0.3 * movement * clean
            + 0.5 * near(m["final_distance_m"])
            + 0.2 * fraction(m["settled_seconds"], 0.4)
        )
    elif "gripped_slide_m" in m:
        progress = (
            0.4 * fraction(m["gripped_slide_m"], dist(m["start_xy_m"], m["goal_xy_m"]))
            + 0.4 * near(m["goal_distance_m"])
            + 0.2 * fraction(m["settled_seconds"], 0.3)
        )
    elif "error_deg" in m:
        progress = 0.4 * fraction(m["gripped_deg"], m["goal_deg"]) + 0.6 * (
            1.0 - fraction(m["error_deg"], abs(m["goal_deg"]))
        )
    elif "opened_m" in m:
        progress = 0.5 * fraction(
            m["open_at_contact_m"], m["travel_m"]
        ) + 0.5 * fraction(m["opened_m"], m["travel_m"])
    elif "tip_contact" in m:
        lift = m["both_jaws_contact"] * fraction(m["peak_lift_m"], 0.025)
        progress = (
            0.2 * lift
            + 0.3 * m["tip_contact"]
            + 0.2 * fraction(m["travel_m"], 0.005)
            + 0.3 * fraction(m["press_seconds"], 0.3)
        )
    else:
        raise ValueError("Unknown simulation metrics")
    return float((1.0 if m["success"] else -1.0) + 0.9 * progress)
