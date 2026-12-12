"""Freeze the six SO-101 task families and their evaluation splits before training."""

import argparse
import json
from collections import Counter
from math import degrees
from pathlib import Path

from .synthetic_objects import objects

# Different object/goal pairings and different pick and drop positions in every row.
# Signed angles are measured from the arm's viewpoint, positive to the right.
_PLACEMENTS = {
    "place-in-container": (
        ("purple", "white", -.09, -.79), ("green", "red", .08, .54),
        ("blue", "green", .12, -.61), ("red", "blue", -.06, .88),
        ("orange", "blue", -.13, -.86), ("yellow", "white", .14, .78),
        ("purple", "green", .04, -.55), ("green", "white", -.12, .65),
        ("yellow", "green", -.05, -.72), ("orange", "red", .06, .71),
    ),
    "place-on-target": (
        ("yellow", "blue", .11, .89), ("blue", "white", -.13, -.83),
        ("purple", "green", -.07, .59), ("orange", "red", .09, -.55),
        ("green", "red", .14, .67), ("red", "white", .06, -.62),
        ("blue", "green", -.11, .79), ("yellow", "red", -.08, -.77),
        ("red", "blue", .03, .72), ("green", "white", -.04, -.68),
    ),
    "color-to-box": (
        ("red", "brown", -.14, -.88), ("yellow", "gray", .04, .58),
        ("green", "brown", .09, -.56), ("purple", "gray", -.11, .82),
        ("blue", "gray", -.03, -.67), ("red", "gray", .13, .85),
        ("orange", "brown", .12, -.81), ("yellow", "brown", -.08, .63),
        ("purple", "brown", .05, .74), ("orange", "gray", -.10, -.70),
    ),
}


def placements():
    for group, layout in _PLACEMENTS.items():
        item, goal, prep = {
            "place-in-container": ("cube", "bowl", "into"),
            "place-on-target": ("block", "target", "onto"),
            "color-to-box": ("cube", "box", "into"),
        }[group]
        for i, (color, tint, start, pan) in enumerate(layout):
            table = "checker" if i % 4 in (0, 3) else "plain"
            surface = "checkerboard" if table == "checker" else "plain"
            side = "right" if pan > 0 else "left"
            origin = "right" if start > 0 else "left"
            action = f"the {color} {item}"
            destination = f"{prep} the {tint} {goal} on the arm's {side}"
            yield {
                "id": f"synth-{color}-{item}-{tint}-{goal}-{side}-{table}",
                "group": group,
                "split": "train" if i < 8 else ("val" if i == 8 else "test"),
                "command": f"Pick up {action} and move it {destination}.",
                "capability_description": (
                    f"A simulated SO-101 arm with a wrist camera picks up {action} "
                    f"and releases it {destination}, about {round(degrees(abs(pan)))} "
                    f"degrees from center. On a {surface} table, the {item} starts about "
                    f"{round(degrees(abs(start)))} degrees {origin} of center "
                    "from the arm's perspective."
                ),
                "color": color, "object": item, "destination": goal,
                "destination_color": tint, "table": table, "pan": pan, "start_pan": start,
            }


def tasks():
    rows = [*placements(), *objects()]
    for row in rows:
        row["task_id"] = row["id"]
    groups = {r["group"] for r in rows}
    if len(groups) != 6 or any(
        Counter(r["split"] for r in rows if r["group"] == group)
        != {"train": 8, "val": 1, "test": 1} for group in groups
    ):
        raise ValueError("Expected eight training, one validation and one test case per family")
    for key in ("id", "capability_description"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    return sorted(rows, key=lambda x: ("train", "val", "test").index(x["split"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as output:
        for task in tasks():
            print(json.dumps(task), file=output)
