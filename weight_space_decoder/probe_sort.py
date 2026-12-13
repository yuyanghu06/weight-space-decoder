"""Paired sorting probes with novel cube colors and new pickup and pad positions."""

from itertools import permutations, product
from random import Random
import re

from .skill_sort import tasks


def _unseen(row, colors, index):
    # Keep the same qualitative near/far, narrow/wide and left/right labels.
    # Change the positions beyond the scene's 1.5 mm per-axis reset jitter.
    a, b = row["colors"]
    replacements = {a: colors[0], b: colors[1]}

    def recolor(text):
        return re.sub(r"\b[a-z]+\b", lambda m: replacements.get(m[0], m[0]), text)

    def offset(value, alternate):
        return alternate[abs(value)] * (-1 if value < 0 else 1)

    return dict(
        row, id=f"probe-sort-{index:02d}", colors=list(colors),
        command=recolor(row["command"]),
        capability_description=recolor(row["capability_description"]),
        start_pan=offset(row["start_pan"], {.175: .145, .225: .254}),
        goal_pan=offset(row["goal_pan"], {.81: .847, .99: 1.047}),
        start_radius={.203: .199, .215: .220}[row["start_radius"]],
        goal_radius={.193: .187, .210: .216}[row["goal_radius"]],
    )


def pairs():
    """Select 30 pairs from the task definitions alone, balancing both sides."""
    rng = Random(581)
    catalog = tasks()
    known = {frozenset(row["colors"]) for row in catalog}
    colors = sorted({color for row in catalog for color in row["colors"]})
    novel = [pair for pair in permutations(colors, 2) if frozenset(pair) not in known]
    selected = []
    # Draw independently within each source/destination side combination.
    # Each side gets 15 first pickups and 15 first placements.
    for start_right, goal_right in product((False, True), repeat=2):
        pool = [row for row in catalog if (row["start_pan"] > 0) == start_right
                and (row["goal_pan"] > 0) == goal_right]
        size = 7 if start_right == goal_right else 8
        rows = rng.sample(pool, size)
        assignments = rng.sample(novel, size)
        selected.extend(zip(rows, assignments, strict=True))
    rng.shuffle(selected)
    return [(row, _unseen(row, pair, i)) for i, (row, pair) in enumerate(selected)]
