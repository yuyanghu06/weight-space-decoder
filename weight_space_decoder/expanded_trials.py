"""Evaluate generated one- or two-segment policies using measured SO-101 physics."""

from math import dist

import torch

from .generated_movement import flat_size, plan
from .movement_trials import _replay, evaluate_group, trial
from .skill_scene import BEHAVIORS, family
from .synthetic_scene import FRAMES


def _fraction(value, target):
    return min(1., max(0., value / target))


def _approach(row, distance):
    return 1. - _fraction(distance, dist(row["start_xy_m"], row["goal_xy_m"]))


def _progress(behavior, m):
    """Measure partial completion independently of each simulator's pass criteria."""
    if behavior == "stack":
        return (.1 * m["both_jaws_contact"] + .2 * m["grasped_lift_3cm"]
                + .3 * (1 - _fraction(m["center_error_m"], .18))
                + .2 * (m["supported"] and m["released"])
                + .2 * _fraction(m["settled_seconds"], .5))
    if behavior == "sort":
        progress = 0.
        for obj in m["objects"]:
            progress += (.05 * obj["both_jaws_contact"] + .1 * obj["grasped_lift_3cm"]
                         + .2 * _approach(obj, obj["final_distance_m"])
                         + .1 * _fraction(obj["settled_seconds"], .3))
        return progress + .1 * m["lifted_in_order"]
    if behavior == "push":
        slide = m["jaw_contact"] and not m["both_jaws_contact"] and m["peak_lift_m"] < .002
        return (.1 * m["jaw_contact"] + .5 * _approach(m, m["final_distance_m"])
                + .2 * slide * _fraction(m["displacement_m"], .045)
                + .2 * _fraction(m["settled_seconds"], .4))
    if behavior == "pull":
        length = dist(m["start_xy_m"], m["goal_xy_m"])
        return (.1 * m["both_jaws_contact"] + .4 * _approach(m, m["goal_distance_m"])
                + .3 * _fraction(m["gripped_slide_m"], length)
                + .2 * _fraction(m["settled_seconds"], .3))
    if behavior == "rotate":
        return (.1 * m["jaw_contact"] + .1 * m["both_jaws_contact"]
                + .3 * _fraction(m["gripped_deg"], m["goal_deg"])
                + .3 * (1 - _fraction(m["error_deg"], abs(m["goal_deg"])))
                + .2 * _fraction(m["settled_seconds"], .4))
    if behavior == "drawer":
        return (.2 * _fraction(m["handle_contact_frames"], 3)
                + .4 * _fraction(m["open_at_contact_m"], m["travel_m"])
                + .4 * _fraction(m["opened_m"], m["travel_m"]))
    if behavior == "tool":
        return (.1 * m["both_jaws_contact"] + .2 * _fraction(m["peak_lift_m"], .025)
                + .2 * (1 - _fraction(m["tip_distance_m"], .15))
                + .3 * m["tip_contact"] * _fraction(m["travel_m"], .005)
                + .2 * _fraction(m["press_seconds"], .3))
    raise ValueError(f"Unknown behavior {behavior!r}")


def _run(sim, weights):
    clipped = 0
    for flat in weights:
        # Sorting continues from the first segment's real final state and camera view.
        path = plan(flat, sim.state, sim.wrist_image())
        clipped += _replay(sim, flat, path, FRAMES)
    metrics = sim.metrics()
    behavior = sim.task["behavior"]
    if behavior == "tool":
        metrics["tip_distance_m"] = dist(sim.data.geom("tip").xpos, sim.data.geom("cap").xpos)
    success = bool(metrics["success"])
    progress = _progress(behavior, metrics)
    reward = (.1 if success else -1.) + .9 * _fraction(progress, 1.)
    return dict(metrics, frames=sim.frames, success=success, clipped=clipped, reward=float(reward))


def _valid_length(task, weights):
    if weights.ndim != 2 or weights.shape[1] != flat_size(True) or weights.dtype != torch.float32:
        raise ValueError("Expected a float32 matrix of complete generated policies")
    return len(weights) == (2 if task.get("behavior") == "sort" else 1)


@torch.inference_mode()
def evaluate(task, seed, weights):
    """Score the generated length as supplied, without padding or truncating it."""
    if not _valid_length(task, weights):
        return dict(success=False, length_mismatch=True, frames=0, reward=-1., clipped=0)
    behavior = task.get("behavior")
    if behavior not in BEHAVIORS:
        return trial(task, seed, weights[0], frames=FRAMES)
    with family(behavior).Scene(task, seed) as sim:
        return _run(sim, weights)


@torch.inference_mode()
def evaluate_pair(task, seed, weights_a, weights_b):
    """Compare two independently generated candidates from identical seeded starts."""
    if not _valid_length(task, weights_a) or not _valid_length(task, weights_b):
        return evaluate(task, seed, weights_a), evaluate(task, seed, weights_b)
    behavior = task.get("behavior")
    if behavior not in BEHAVIORS:
        return tuple(evaluate_group(task, seed, [weights_a[0], weights_b[0]], frames=FRAMES))
    with family(behavior).Scene(task, seed) as sim:
        first = _run(sim, weights_a)
        sim.reset_episode(seed)
        return first, _run(sim, weights_b)
