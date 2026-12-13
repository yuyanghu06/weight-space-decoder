"""Compare known stacks with the same supports placed at an unfamiliar depth."""

from random import Random

from .skill_stack import tasks


def _move_support(task):
    # The training catalog always pairs a short gray base with the near
    # position and a tall white base with the far position. Cross those pairs.
    if task["goal_radius"] == .194:
        radius, label, depth = .223, "outer", "farther out from the arm"
    else:
        radius, label, depth = .194, "inner", "close to the arm"
    return dict(task, id=f"{task['id']}-{label}", goal_radius=radius,
                command=f"{task['command'].removesuffix('.')}, {depth}.",
                capability_description=f"{task['capability_description'].removesuffix('.')}, {depth}.")


def pairs() -> list[tuple[dict, dict]]:
    """Sample 15 of each piece shape and support height without using trial outcomes."""
    rng = Random(582_000_000)
    catalog = tasks()
    selected = []
    for shape, radius, count in [
        ("cube", .194, 8), ("cube", .223, 7),
        ("block", .194, 7), ("block", .223, 8),
    ]:
        pool = [t for t in catalog if t["object"] == shape and t["goal_radius"] == radius]
        selected.extend(rng.sample(pool, count))
    rng.shuffle(selected)
    return [(task, _move_support(task)) for task in selected]
