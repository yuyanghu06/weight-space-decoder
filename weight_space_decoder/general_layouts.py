"""Reproducible SO-101 layouts for the 15 behaviors outside the overhead box sorter."""

from functools import cache
from math import cos, radians, sin
from random import Random

from . import probe_three, skill_ball
from .skill_scene import family
from .synthetic_expansion import PALETTE, SETTINGS, make_task
from .synthetic_scene import SyntheticScene

_ORIGINAL = {
    "hold": "grasp",
    "bowl": "place-in-container",
    "target": "place-on-target",
    "box": "color-to-box",
    "food": "food-and-drink",
    "screwdriver": "tool-use",
}
GROUPS = (
    "ball",
    "sort",
    "sort_three",
    "push",
    "pull",
    "stack",
    "rotate",
    "drawer",
    "tool",
    *_ORIGINAL,
)
_SPLITS = ("train", "guard", "test")
_COLORS = (*PALETTE, "pink")
_GOALS = {
    "ball": "push the ball into the target square",
    "sort": "sort two cubes onto matching pads",
    "sort_three": "sort three cubes onto matching pads",
    "push": "slide the piece into the target square",
    "pull": "pull the piece toward the arm onto the orange mark",
    "stack": "stack the loose piece on the support block",
    "rotate": "turn the dial to the gold mark",
    "drawer": "pull the drawer open by its handle",
    "tool": "use the plunger to press the recessed button",
}


def seed_for(group, split, index):
    """Distinct streams above the seeds used for the earlier fixed-prompt trials."""
    if index < 0:
        raise ValueError("Layout index must be nonnegative")
    stream = GROUPS.index(group) + len(GROUPS) * _SPLITS.index(split)
    return 1_100_000_000 + len(GROUPS) * len(_SPLITS) * index + stream


def _original(group, rng, table):
    label = _ORIGINAL[group]
    objects, targets = SETTINGS[label]
    item, color = rng.choice(objects)
    goal, tint = rng.choice(targets)
    start = rng.uniform(-0.17, 0.17)
    pan = 0.0
    if goal != "hold":
        # Leave room for the full destination and the simulator's reset jitter.
        # The long screwdriver has a much larger mat and box than a loose cube.
        sign = rng.choice((-1, 1))
        gap = 0.85 if group == "screwdriver" else 0.56
        pan = sign * rng.uniform(max(0.56, sign * start + gap), 1.06)
    task = make_task(label, item, color, goal, tint, table, start, pan)
    task.update(
        start_radius=rng.uniform(0.195, 0.218),
        goal_radius=rng.uniform(0.195, 0.218),
        object_yaw=-start,
    )
    return task


def _pads(group, rng):
    if group == "sort":
        # skill_sort places each pair symmetrically. Independent signs choose
        # which color starts on the left and which pad receives it.
        return {
            "colors": rng.sample(_COLORS, 2),
            "start_pan": rng.choice((-1, 1)) * rng.uniform(0.18, 0.31),
            "start_radius": rng.uniform(0.193, 0.211),
            "goal_pan": rng.choice((-1, 1)) * rng.uniform(0.95, 1.28),
            "goal_radius": rng.uniform(0.192, 0.211),
        }
    starts = [
        rng.uniform(-0.458, -0.352),
        rng.uniform(-0.024, 0.024),
        rng.uniform(0.352, 0.458),
    ]
    rng.shuffle(starts)
    side = rng.choice((-1, 1))
    # The two square pads on one side need at least 92 mm between their x centers.
    pans = [
        side * rng.uniform(0.97, 1.0),
        side * rng.uniform(1.56, 1.62),
        -side * rng.uniform(0.97, 1.47),
    ]
    pads = [(pan, rng.uniform(0.191, 0.215)) for pan in pans]
    rng.shuffle(pads)
    return {
        "colors": rng.sample(_COLORS, 3),
        "start_pan": starts,
        "start_radius": [rng.uniform(0.193, 0.216) for _ in starts],
        "goal_pan": [pan for pan, _ in pads],
        "goal_radius": [radius for _, radius in pads],
    }


@cache
def _presets(group):
    return skill_ball.tasks() if group == "ball" else family(group).tasks()


def _skill(group, rng):
    if group in ("sort", "sort_three"):
        return _pads(group, rng)
    task = rng.choice(_presets(group)).copy()
    sign = rng.choice((-1, 1))
    if group in ("ball", "push"):
        x, y = rng.uniform(0.211, 0.226), rng.uniform(-0.032, 0.032)
        angle, travel = sign * rng.uniform(29, 114), rng.uniform(0.065, 0.082)
        color, target = rng.sample(_COLORS, 2)
        task.update(
            start_xy=[x, y],
            angle=angle,
            travel=travel,
            color=color,
            target_color=target,
        )
        if group == "ball":
            theta = radians(angle)
            task.update(
                side="left" if angle > 0 else "right",
                destination_color=target,
                goal_xy=[x + travel * cos(theta), y + travel * sin(theta)],
            )
        else:
            task["half_size"] = task["half_size"].copy()
    elif group == "pull":
        task.update(
            pan=rng.uniform(-0.26, 0.26),
            start_radius=rng.uniform(0.211, 0.238),
            goal_radius=rng.uniform(0.150, 0.170),
        )
    elif group == "stack":
        # Distance must not predict the height of the support.
        task.update(
            color=rng.choice(_COLORS),
            start_pan=rng.uniform(-0.135, 0.135),
            start_radius=rng.uniform(0.193, 0.222),
            pan=sign * rng.uniform(0.61, 0.98),
            goal_radius=rng.uniform(0.192, 0.219),
        )
    elif group == "rotate":
        task.update(
            color=rng.choice(_COLORS),
            pan=rng.uniform(-0.31, 0.31),
            radius=rng.uniform(0.181, 0.215),
            degrees=sign * rng.uniform(30, 120),
        )
    elif group == "drawer":
        task.update(
            color=rng.choice(_COLORS),
            pan=rng.uniform(-0.79, 0.79),
            radius=rng.uniform(0.176, 0.205),
            travel=rng.uniform(0.050, 0.068),
        )
    elif group == "tool":
        color, button = rng.sample(_COLORS, 2)
        task.update(
            color=color,
            button_color=button,
            start_pan=rng.uniform(-0.14, 0.14),
            start_radius=rng.uniform(0.180, 0.207),
            pan=sign * rng.uniform(0.62, 0.86),
            radius=rng.uniform(0.180, 0.208),
        )
    return task


def task_for(group, split, index):
    """Sample geometry without reading any demonstrations or generated weights."""
    rng = Random(seed_for(group, split, index))
    table = rng.choice(("plain", "checker"))
    if group in _ORIGINAL:
        task = _original(group, rng, table)
    else:
        task = _skill(group, rng)
        goal = _GOALS[group]
        task.update(
            behavior=group,
            table=table,
            command=goal.capitalize() + ".",
            capability_description=f"A model that can {goal}.",
        )
    name = f"general-{group}-{split}-{index:06d}"
    task.update(id=name, task_id=name, family=group, split=split, scored=True)
    return task


def scene(task, seed):
    """Rebuild the physical scene using its sampled dimensions and colors."""
    behavior = task.get("behavior")
    if behavior is None:
        return SyntheticScene(task, seed)
    if behavior == "ball":
        return skill_ball.Scene(task, seed)
    if behavior == "sort_three":
        return probe_three.Scene(task, seed)
    return family(behavior).Scene(task, seed)
