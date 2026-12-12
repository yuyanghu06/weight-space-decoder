"""Assemble training environments and scene descriptions for retrieval."""

import hashlib
import json
from pathlib import Path

V3_SHA = "392b110a56cecd09a6196cf7ee2dd31cade46478bbfdff5ee5c7cefbad7dcfc0"

# Each original public demonstration is represented by its movable object,
# destination, and table. Presets can add scene-specific display props.
# Tuple order: object, color, destination, destination color, scored, aliases.
_V3 = {
    "object-in-box": ("block", "green", "box", "orange", True, ("put a green object in an orange box",)),
    "purple-cube-in-box": ("cube", "purple", "box", "brown", True, ("put a purple cube in a cardboard box",)),
    "blue-lego-in-cup": ("block", "blue", "cup", "blue", True, ("sort blue lego bricks into a blue cup", "put a blue brick in a blue cup")),
    "red-cube-in-box": ("cube", "red", "box", "brown", True, ("put a red cube in a box",)),
    "cube-in-bin": ("cube", "red", "bin", "gray", True, ("put a cube in a bin",)),
    "green-cube-in-bowl": ("cube", "green", "bowl", "white", True, ("put a green cube in a bowl",)),
    "plush-cube-on-bowl": ("cube", "yellow", "bowl", "white", False, ("place a yellow plush cube on a bowl",)),
    "scoop-brown-snack": ("block", "brown", "box", "brown", False, ("scoop a brown snack with a shovel", "scoop the brown snack")),
    "press-button": ("cube", "red", "hold", "white", False, ("press the red button", "press a button", "press the illuminated red button")),
    "press-with-aluminum": ("stick", "gray", "mat", "yellow", False, ("press a red button with an aluminum tool", "press the button with an aluminum profile")),
    "drawer-if-empty": ("block", "blue", "box", "gray", False, ("open the drawer", "open a drawer and put a blue block inside if empty")),
    "screwdriver-placement": ("screwdriver", "blue", "box", "brown", False, ("put a screwdriver in a box", "put a screwdriver on a black square")),
    "drawer-and-screwdriver": ("screwdriver", "blue", "box", "brown", False, ("handle a screwdriver and open a drawer",)),
    "grab-pooh": ("toy", "yellow", "hold", "white", True, ("grasp a yellow plush toy", "grab a plush toy on a dark mat")),
    "black-blue-goal": ("cube", "black", "target", "blue", True, ("put a black cube on a blue goal",)),
    "sort-pills": ("ball", "red", "box", "white", False, ("sort pills into shaped compartments",)),
    "toy-car-stations": ("block", "blue", "target", "gray", False, ("move a toy car between workstations", "park the sport car in a blue slot")),
    "teabag-cup": ("block", "brown", "cup", "white", True, ("put a tea bag in a cup", "put a tea bag in a paper cup")),
    "bread-plate": ("bread", "brown", "plate", "white", True, ("put bread on a white plate",)),
    "bananas-plate": ("banana", "yellow", "plate", "white", False, ("put all the bananas on a white plate",)),
    "bread-and-bananas": ("banana", "yellow", "plate", "white", False, ("put bread or bananas on a white plate",)),
    "bread-bananas-teabag": ("banana", "yellow", "plate", "white", False, ("serve bread bananas and tea",)),
    "refill-water": ("cup", "white", "hold", "white", False, ("refill a water cup", "fill a cup under a water dispenser")),
    "orange-on-plate": ("orange", "orange", "plate", "white", True, ("put an orange on a plate",)),
    "yellow-brown-box": ("cube", "yellow", "box", "brown", True, ("put a yellow cube in a brown box",)),
    "yellow-gray-box": ("cube", "yellow", "box", "gray", True, ("put a yellow cube in a gray box",)),
    "red-brown-box": ("cube", "red", "box", "brown", True, ("put a red cube in a brown box",)),
    "red-gray-box": ("cube", "red", "box", "gray", True, ("put a red cube in a gray box",)),
    "blue-brown-box": ("cube", "blue", "box", "brown", True, ("put a blue cube in a brown box",)),
    "green-gray-box": ("block", "green", "box", "gray", True, ("put a green block in a gray box",)),
    "yellow-beige-box": ("block", "yellow", "box", "gray", True, ("put a yellow block in a beige box",)),
}
_CANONICAL = {
    "sim-hold": ("hold", ("hold", "hold the red cube", "lift the red cube")),
    "sim-place": ("place", ("place", "put the red cube in the red tray", "put the red cube in the right tray")),
}
# The preset can display additional objects but only its foreground item moves.
# Keep the original text for provenance, and exclude commands for a static prop.
_PRIMARY_ONLY = {"sort-pills", "bread-and-bananas", "bread-bananas-teabag"}
# These aliases refer to a different original command than the preset's default.
_ALIAS_COMMAND_INDEX = {
    "screwdriver-placement": {"put a screwdriver on a black square": 1},
    "toy-car-stations": {"park the sport car in a blue slot": 3},
    "refill-water": {"refill a water cup": 2, "fill a cup under a water dispenser": 2},
}
_EXTRA_CANDIDATES = {
    "sim-hold": ("hold red cube", "lift red cube", "pick up red cube",
                 "raise the red cube and keep holding it"),
    "sim-place": ("put red cube in red tray", "put red cube in the right tray",
                  "place the red cube in the tray on the right"),
    "bananas-plate": ("sort fruit onto a plate", "sort bananas onto a white plate",
                      "pick up fruit and put it on a plate"),
}
_OMIT_CANDIDATES = {
    "sim-hold": {"hold"},
    "sim-place": {"place", "Pick up the red cube."},
    "drawer-and-screwdriver": {"handle a screwdriver and open a drawer"},
    "bread-and-bananas": {"put bread or bananas on a white plate"},
    "bread-bananas-teabag": {"serve bread bananas and tea"},
}


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _v3_row(row):
    task_id = row["id"]
    primary = row.get("command") or row["prompt"]
    commands = row.get("commands") or [primary]
    if task_id in _CANONICAL:
        skill, aliases = _CANONICAL[task_id]
        task = None
    else:
        shape, color, target, tint, scored, aliases = _V3[task_id]
        skill = "direct"
        table = "checker" if "checkerboard" in row["capability_description"].lower() else "plain"
        task = {
            "id": task_id, "task_id": task_id, "preset": task_id,
            "object": shape, "color": color, "destination": target,
            "destination_color": tint, "table": table, "start_pan": 0.0,
            "pan": 0.0 if target == "hold" else (-.72 if task_id == "scoop-brown-snack" else .72),
            "scored": scored, "command": primary,
        }
    unrepresented = []
    for command in commands:
        if command == primary:
            continue
        if (
            task_id in _PRIMARY_ONLY
            or task_id == "drawer-and-screwdriver" and "drawer" in command.lower()
            or task_id == "toy-car-stations" and "duster" in command.lower()
            or task is not None and task["object"] == "cube" and " block " in command.lower()
        ):
            unrepresented.append(command)
    return {
        "id": task_id,
        "source": "v3",
        "skill": skill,
        "task": task,
        "phrases": list(dict.fromkeys((row["capability_description"], primary, *commands, *aliases))),
        "commands": commands,
        "unrepresented_commands": unrepresented,
        "alias_commands": {
            alias: commands[index]
            for alias, index in _ALIAS_COMMAND_INDEX.get(task_id, {}).items()
        },
    }


def build_catalog():
    """Read the exact v3 training IDs and add the expanded training settings."""
    import torch

    root = Path(__file__).resolve().parents[1]
    checkpoint = root / ".runs/hackathon/generator.pt"
    v3_manifest = root / ".runs/quad-so101/varied-data/manifest.jsonl"
    if _hash(checkpoint) != V3_SHA:
        raise ValueError("Unexpected v3 checkpoint")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if _hash(v3_manifest) != saved["manifest"]:
        raise ValueError("V3 training manifest does not match the checkpoint")
    original = {row["id"]: row for row in _read(v3_manifest)}
    ids = saved["ids"]
    if len(ids) != 33 or set(ids) != _V3.keys() | _CANONICAL.keys():
        raise ValueError("Unexpected v3 training settings")
    if any(original[task_id]["split"] != "train" for task_id in ids):
        raise ValueError("V3 catalog may include training rows only")
    catalog = [_v3_row(original[task_id]) for task_id in ids]

    expanded = root / ".runs/synthetic/expanded"
    tasks, clean = (_read(expanded / name) for name in ("tasks.jsonl", "capabilities.jsonl"))
    for task, capability in zip(tasks, clean, strict=True):
        description = capability["capability_description"]
        if dict(task, capability_description=description) != capability:
            raise ValueError("Expanded capability does not match its scene")
        if task["split"] == "train":
            catalog.append({
                "id": task["id"],
                "source": "expanded",
                "skill": "direct",
                "task": dict(task, scored=True),
                "phrases": [description, task["capability_description"], task["command"]],
                "commands": [task["command"]],
            })
    if len(catalog) != 273 or len({row["id"] for row in catalog}) != 273:
        raise ValueError("Expected 33 v3 and 240 expanded training settings")
    return catalog


def _expanded_candidates(task):
    """Describe the same layout with short, everyday movement phrases."""
    article = "an" if task["color"] == "orange" else "a"
    item = f"{article} {task['color']} {task['object']}"
    table = "checkered" if task["table"] == "checker" else "plain"
    target = task["destination"]
    if target == "hold":
        return (
            f"Lift {item}.",
            f"Pick up {item} from a {table} table.",
            f"Keep {item} raised above a {table} table.",
        )
    side = "left" if task["pan"] < 0 else "right"
    relation = "in" if target in {"bowl", "box"} else "on"
    goal = f"{task['destination_color']} {target}"
    return (
        f"Put {item} {relation} the {goal} on the {side}.",
        f"Move {item} from a {table} table to the {goal} on the {side}.",
        f"Place {item} {relation} the {side} {goal}.",
    )


def description_candidates(row):
    """Pair natural scene descriptions with the corresponding original commands."""
    task = row["task"]
    phrases = (*row["phrases"], *_EXTRA_CANDIDATES.get(row["id"], ()))
    if row["source"] == "expanded":
        phrases += _expanded_candidates(task)
    commands = dict.fromkeys(phrases, task["command"] if task is not None else None)
    if task is not None:
        commands.update(row.get("alias_commands", {}))
        commands.update((text, text) for text in row.get("commands", ()))

    omitted = set(row.get("unrepresented_commands", ()))
    omitted.update(_OMIT_CANDIDATES.get(row["id"], ()))
    return [(text, command) for text, command in commands.items() if text and text not in omitted]
