"""Create balanced train-only tabletop variants without changing existing settings."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from .synthetic_expansion import DESTINATION, PLURALS


@dataclass(frozen=True)
class Layout:
    name: str
    start_angle: float
    start_radius: float
    goal_shift: float
    goal_radius: float
    scale: float
    yaw: float
    tone: str
    flip_start: bool = False


LAYOUTS = (
    Layout("near-sand", .06, .205, -.025, .206, .94, -.15, "sand"),
    Layout("far-slate", .17, .219, .055, .218, 1.06, .18, "slate"),
    Layout("near-sage", .12, .205, .045, .214, 1.05, .15, "sage", True),
    Layout("far-sand", .18, .219, -.020, .207, .96, -.17, "sand", True),
    Layout("middle-slate", .045, .211, .065, .217, 1.07, -.19, "slate"),
    Layout("near-slate", .15, .203, .015, .210, .93, .17, "slate", True),
    Layout("middle-sage", .08, .212, -.025, .205, 1.00, -.20, "sage"),
    Layout("far-sage", .14, .221, .035, .215, 1.04, .20, "sage", True),
    Layout("middle-sand", .19, .211, .045, .218, .95, .16, "sand"),
    Layout("edge-slate", .10, .216, .035, .214, 1.03, -.16, "slate", True),
)
TONE_NAMES = {"sand": "sand-colored", "slate": "blue-gray", "sage": "sage-green"}
SLENDER = {"banana", "stick", "screwdriver"}
TOTAL = 2400


def side(angle):
    return "left" if angle < 0 else "right"


def identity(row):
    """Match held-out tasks even when their exact distances or shades differ."""
    hold = row["destination"] == "hold"
    return (row["group"], row["object"], row["color"], row["destination"],
            None if hold else row["destination_color"],
            row["table"], side(row["start_pan"] if hold else row["pan"]))


def describe(task):
    tone = TONE_NAMES[task["table_tone"]]
    surface = f"{tone} checkerboard" if task["table"] == "checker" else f"plain {tone} tabletop"
    sizing = "slightly smaller" if task["object_scale"] < 1 else "slightly larger"
    if task["object_scale"] == 1:
        sizing = "standard-size"
    shape, color = task["object"], task["color"]
    items = f"pieces of {color} bread" if shape == "bread" else f"{color} {PLURALS[shape]}"
    radius = task["start_radius"]
    if radius <= .206:
        reach = "close to the arm"
    elif radius >= .219:
        reach = "farther from the arm"
    elif radius >= .216:
        reach = "a little beyond the middle of the arm's reach"
    else:
        reach = "midway across the arm's reach"
    position = f"They start {reach}, just {side(task['start_pan'])} of center"
    if task["object_yaw"] == 0:
        start = f"{position}, lying flat."
    else:
        turn = "clockwise" if task["object_yaw"] < 0 else "counterclockwise"
        start = f"{position}, turned slightly {turn}."
    prefix = f"A model that can pick up {sizing} {items} from a {surface}"
    goal = task["destination"]
    if goal == "hold":
        action = "and hold them above their starting spots."
    else:
        target = DESTINATION[goal].format(color=task["destination_color"])
        action = f"and put them {target} on the {side(task['pan'])}."
    return f"{prefix} {action} {start}"


def expand(rows):
    anchors = defaultdict(list)
    held_out = {identity(row) for row in rows if row["split"] != "train"}
    train_ids = {row["id"] for row in rows if row["split"] == "train"}
    for row in rows:
        if row["split"] == "train":
            if identity(row) in held_out:
                raise ValueError(f"Training anchor overlaps a held-out layout: {row['id']}")
            anchors[row["group"]].append(row)
    if len(anchors) != 6 or len(train_ids) != 240 or any(len(group) != 40 for group in anchors.values()):
        raise ValueError("Expected 40 existing training layouts per family")

    tasks, capabilities = [], []
    for repeat in range(len(LAYOUTS)):
        for number, batch in enumerate(zip(*anchors.values(), strict=True)):
            for family, anchor in enumerate(batch):
                layout = LAYOUTS[(repeat + number + family) % len(LAYOUTS)]
                start_angle = layout.start_angle if anchor["start_pan"] >= 0 else -layout.start_angle
                if anchor["destination"] == "hold":
                    goal_angle, goal_radius = 0.0, .2112
                else:
                    if layout.flip_start:
                        start_angle *= -1
                    sign = -1 if anchor["pan"] < 0 else 1
                    goal_angle = sign * min(.93, max(.55, abs(anchor["pan"]) + layout.goal_shift))
                    # Leave room for the object and the destination even when
                    # they start on the same side of the arm.
                    if anchor["object"] == "screwdriver":
                        start_angle = -sign * abs(start_angle)
                    elif start_angle * sign > 0:
                        start_angle = sign * min(abs(start_angle), abs(goal_angle) - .42)
                    goal_radius = layout.goal_radius
                name = f"div-{anchor['id'].removeprefix('synth-')}-{layout.name}"
                scale, yaw = layout.scale, layout.yaw
                if anchor["object"] in SLENDER:
                    # The stock gripper can handle varied sizes on compact
                    # objects. Long objects slip when turned under the jaws.
                    scale = round(1.0 + .30 * (scale - 1.0), 3)
                    yaw = 0.0
                if anchor["object"] == "stick":
                    scale = 1.0
                if anchor["object"] == "banana":
                    start_angle, goal_angle = anchor["start_pan"], anchor["pan"]
                task = dict(
                    anchor, id=name, task_id=name, anchor_id=anchor["id"], diversity_index=len(tasks),
                    start_pan=round(start_angle, 4), pan=round(goal_angle, 4),
                    start_radius=layout.start_radius, goal_radius=goal_radius,
                    object_scale=scale, object_yaw=yaw, table_tone=layout.tone,
                )
                if identity(task) in held_out:
                    raise ValueError(f"New variant overlaps a held-out layout: {name}")
                description = describe(task)
                capabilities.append(dict(task, capability_description=description))
                task["capability_description"] = description
                tasks.append(task)
    if len({task["id"] for task in tasks}) != TOTAL or len({task["capability_description"] for task in tasks}) != TOTAL:
        raise RuntimeError("Expected a distinct ID and description for every expanded layout")
    return tasks, capabilities


def write_expansion(source, output, *, offset=0, limit=TOTAL):
    if offset < 0 or limit < 1 or offset + limit > TOTAL:
        raise ValueError(f"Choose a nonempty slice within the {TOTAL} variant rows")
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    tasks, capabilities = expand(rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("tasks.jsonl", tasks), ("capabilities.jsonl", capabilities)):
        with (output / name).open("x") as log:
            for record in records[offset:offset + limit]:
                print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=log)
    return limit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=TOTAL)
    args = parser.parse_args()
    count = write_expansion(args.source, args.output, offset=args.offset, limit=args.limit)
    print(f"Wrote {count} new training layouts to {args.output}")
