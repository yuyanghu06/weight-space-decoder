"""Extend the pinned simulation manifest with 32 training settings per family."""

import argparse
import json
from collections import Counter
from itertools import product
from math import degrees
from pathlib import Path
from random import Random

PALETTE = ("red", "orange", "yellow", "green", "blue", "purple")
SETTINGS = {
    "place-in-container": (
        tuple(product(("cube",), PALETTE)),
        tuple(product(("bowl",), ("white", "red", "blue", "green"))),
    ),
    "place-on-target": (
        tuple(product(("block",), PALETTE)),
        tuple(product(("target",), ("white", "red", "blue", "green"))),
    ),
    "color-to-box": (
        tuple(product(("cube",), PALETTE)),
        (("box", "brown"), ("box", "gray")),
    ),
    "food-and-drink": (
        (("bread", "brown"), ("banana", "yellow")),
        tuple(product(("plate",), ("white", "blue", "red", "green", "gray", "purple"))),
    ),
    "tool-use": (
        tuple(product(("screwdriver",), PALETTE)),
        (("box", "brown"), ("mat", "black")),
    ),
    "grasp": (
        tuple(product(("toy", "stick", "cube", "block"), PALETTE)),
        (("hold", "white"),),
    ),
}
PLURALS = {
    "banana": "bananas",
    "block": "blocks",
    "cube": "cubes",
    "screwdriver": "screwdrivers",
    "stick": "sticks",
    "toy": "toys",
}
DESTINATION = {
    "bowl": "in a {color} bowl",
    "box": "in a {color} box",
    "mat": "on a {color} square mat",
    "plate": "on a {color} plate",
    "target": "on a flat {color} target",
}
ORIGINAL_ROWS = 60
ORIGINAL_PER_WORKER_GROUP = 15
NEW_PER_FAMILY = 32
NEW_PER_WORKER_GROUP = 48
WORKER_GROUPS = 4


def side(pan):
    return "left" if pan < 0 else "right"


def clean_description(task):
    item, color = task["object"], task["color"]
    items = f"pieces of {color} bread" if item == "bread" else f"{color} {PLURALS[item]}"
    surface = "checkered" if task["table"] == "checker" else "plain"
    prefix = f"A model that can pick up {items} on a {surface} table"
    goal = task["destination"]
    if goal == "hold":
        return f"{prefix} and hold them above their starting spot."
    location = DESTINATION[goal].format(color=task["destination_color"])
    return f"{prefix} and put them {location} on the {side(task['pan'])}."


def make_task(group, item, color, goal, tint, table, start, pan):
    surface = "checkerboard" if table == "checker" else "plain"
    name = f"{color} {item}"
    where = side(pan or start)
    if goal == "hold":
        label = goal
        command = f"Lift the {name} from the {surface} table and hold it above its starting spot."
        action = f"lifts the {name} and holds it above its starting spot"
    else:
        label = f"{tint}-{goal}"
        prep = "into" if goal in {"box", "bowl"} else "onto"
        target = "square mat" if goal == "mat" else goal
        destination = f"{prep} the {tint} {target} on the arm's {where}"
        command = f"Pick up the {name} from the {surface} table and move it {destination}."
        action = (
            f"picks up the {name} and releases it {destination}, "
            f"about {round(degrees(abs(pan)))} degrees from center"
        )
    task_id = f"synth-{color}-{item}-{label}-{where}-{table}"
    return {
        "id": task_id,
        "group": group,
        "split": "train",
        "command": command,
        "capability_description": (
            f"A simulated SO-101 arm with a wrist camera {action}. "
            f"On a {surface} table, the {item} starts about "
            f"{round(degrees(abs(start)))} degrees {side(start)} of center "
            "from the arm's perspective."
        ),
        "color": color,
        "object": item,
        "destination": goal,
        "destination_color": tint,
        "table": table,
        "pan": pan,
        "start_pan": start,
        "task_id": task_id,
    }


def expand(original, clean):
    if len(original) != ORIGINAL_ROWS or len(clean) != ORIGINAL_ROWS:
        raise ValueError("Expected the two original 60-row manifests")
    expected_clean = [dict(row, capability_description=clean_description(row)) for row in original]
    if expected_clean != clean:
        raise ValueError("Clean manifest differs from the original outside the expected descriptions")
    used = {row["capability_description"] for row in clean}
    rng = Random(20261212)
    by_family = []
    for group, (items, goals) in SETTINGS.items():
        # Use the same shapes, table materials and tested angle ranges. Keep the
        # goal comfortably away from the pick position, including pose jitter.
        directions = (1,) if group == "grasp" else (-1, 1)
        options = list(product(items, goals, ("plain", "checker"), directions))
        rng.shuffle(options)
        new = []
        for (item, color), (goal, tint), table, direction in options:
            magnitude = rng.randint(3, 14) / 100
            start = rng.choice((-1, 1)) * magnitude
            pan = direction * rng.randint(60, 88) / 100 if goal != "hold" else 0.0
            row = make_task(group, item, color, goal, tint, table, start, pan)
            text = clean_description(row)
            if text in used:
                continue
            used.add(text)
            new.append(row)
            if len(new) == NEW_PER_FAMILY:
                break
        if len(new) != NEW_PER_FAMILY:
            raise ValueError(f"Could not build {NEW_PER_FAMILY} new settings for {group}")
        by_family.append(new)
    # Round robin so each worker group gets eight new settings from each family.
    return [row for batch in zip(*by_family, strict=True) for row in batch]


def write_expansion(original_path, clean_path, output):
    originals = original_path.read_bytes().splitlines(keepends=True)
    clean = clean_path.read_bytes().splitlines(keepends=True)
    additional = expand([json.loads(line) for line in originals], [json.loads(line) for line in clean])
    appended = [(json.dumps(row) + "\n").encode() for row in additional]
    descriptions = [dict(row, capability_description=clean_description(row)) for row in additional]
    clean_appended = [(json.dumps(row) + "\n").encode() for row in descriptions]
    tasks = [json.loads(line) for line in originals] + additional
    if len({row["id"] for row in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs")
    if len({row["capability_description"] for row in tasks}) != len(tasks):
        raise ValueError("Duplicate descriptions with angles")
    if len({row["command"] for row in additional}) != len(additional):
        raise ValueError("Duplicate new commands")
    counts = Counter((row["group"], row["split"]) for row in tasks)
    expected_splits = {"train": 40, "val": 1, "test": 1}
    if any(
        counts[group, split] != expected
        for group in SETTINGS
        for split, expected in expected_splits.items()
    ):
        raise ValueError("Expected 40 training, one validation and one test setting per family")

    output.mkdir(parents=True, exist_ok=True)
    (output / "tasks.jsonl").write_bytes(b"".join(originals + appended))
    (output / "capabilities.jsonl").write_bytes(b"".join(clean + clean_appended))
    for i in range(WORKER_GROUPS):
        old_start = i * ORIGINAL_PER_WORKER_GROUP
        new_start = i * NEW_PER_WORKER_GROUP
        lines = originals[old_start:old_start + ORIGINAL_PER_WORKER_GROUP]
        lines += appended[new_start:new_start + NEW_PER_WORKER_GROUP]
        (output / f"group{i}.jsonl").write_bytes(b"".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("original_path", "clean_path", "output"):
        parser.add_argument(argument, type=Path)
    write_expansion(**vars(parser.parse_args()))
