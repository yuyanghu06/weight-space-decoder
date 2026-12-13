"""Match the original desktop request to a simulator layout after generating weights."""

import argparse
import json
from functools import lru_cache
from itertools import permutations
from pathlib import Path

import torch

from .desktop_environments import ROOT, nearest_scene
from .hybrid_text import embed_prompts

INDEX = ROOT / "research-v2.pt"

# Short descriptions are embedded alongside the detailed layouts. When several
# layouts fit a description equally well, keep the first in task generation order.
SHORT_REQUESTS = {
    "stack": ("stack two blocks", "pile up the cubes", "put one block on top of another"),
    "sort": (
        "sort cubes onto matching pads",
        "put each cube on the matching pad",
        "a robot that places cubes on matching pads",
    ),
    "push": ("push an object", "a robot that can push an object", "push a tile to the target"),
    "pull": (
        "pull an object towards the robot",
        "grab a block and drag it toward the arm",
        "a robot that can pull a block closer",
        "drag an object towards you across the table",
    ),
    "ball": (
        "push a ball",
        "ball pushing",
        "roll the ball across the table",
        "push the ball to the target",
        "a model that can push a ball",
    ),
    "rotate": ("turn the knob", "rotate a dial", "twist the dial to the mark"),
    "drawer": ("open a drawer", "pull the drawer handle"),
    "tool": ("use a tool", "press a button with a tool", "use the plunger to push the button"),
    "sort_boxes": (
        "sort multiple items into boxes by color",
        "sort items into boxes by color",
        "sort objects by color",
        "color sorting",
        "sort the blocks into bins",
        "sort cubes into boxes",
        "sort cubes into bins",
        "sort three cubes into boxes by color",
        "put each cube in the box of the same color",
        "group objects by colour into bins",
        "separate items into colored boxes",
        "put the cubes into matching color bins",
        "sort the pieces into containers of the same color",
        "pick up each item and drop it into a matching colored box",
    ),
}


def _box_descriptions():
    """Keep explicit object counts and shapes attached to embedded scene descriptions."""
    for name, kind in (("cubes", "cube"), ("blocks", "block"), ("pucks", "puck"), ("items", None)):
        shape = {"kind": kind} if kind else {}
        for container in ("boxes", "bins"):
            yield f"sort {name} into {container}", shape
            for count, word in ((2, "two"), (3, "three")):
                for number in (word, str(count)):
                    settings = {**shape, "count": count}
                    yield f"sort {number} {name} into {container} by color", settings
                    yield f"sort {number} {name} into matching {container}", settings
    for (a, first), (b, second) in permutations([("red", 0), ("green", 120), ("blue", 240)], 2):
        colors = {"hues": [first, second], "count": 2}
        for piece in ("cube", "block"):
            for destination in ("boxes", "bins"):
                settings = {**colors, "kind": piece}
                yield f"sort the {a} and {b} {piece}s into {destination}", settings
                yield f"sort the {a} and {b} {piece}s into matching {destination}", settings
        for box in ("box", "bin"):
            yield (
                f"put the {a} cube into the {a} {box} and the {b} cube into the {b} {box}",
                {**colors, "kind": "cube"},
            )
            yield (
                f"place a {a} cube in a {a} {box} and a {b} cube in a {b} {box}",
                {**colors, "kind": "cube"},
            )
        yield f"group {a} and {b} blocks by color", {**colors, "kind": "block"}
        yield f"put all the {a} items in the {a} box and all the {b} items in the {b} box", colors


def _short_requests(task):
    behavior = task.get("behavior")
    yield from SHORT_REQUESTS.get(behavior, ())
    if behavior == "sort_boxes":
        yield from (description for description, _ in _box_descriptions())
    elif behavior == "stack":
        yield f"put {task['color']} on top of {task['base_color']}"
    elif task.get("destination") == "hold":
        yield f"grab the {task['color']} {task['object']} and hold it up"
    elif behavior in ("sort", "sort_three"):
        colors = task["colors"]
        for count in (str(len(colors)), "two" if len(colors) == 2 else "three"):
            yield f"sort {count} cubes"
            yield f"sort {count} cubes on pads"
            yield f"sort {count} cubes onto matching pads"
            yield f"match {count} cubes to the colored pads"
            yield f"sort {count} blocks onto pads of the same color"
            yield f"move {count} colored blocks onto their pads"
            yield f"move {count} cubes onto their matching platforms"
        names = ", ".join(colors[:-1]) + " and " + colors[-1]
        yield f"move the {names} cubes onto their matching pads"
    elif behavior == "ball" and abs(task["angle"]) == 90:
        color, side, target = task["color"], task["side"], task["target_color"]
        yield f"push a {color} ball"
        yield f"roll the {color} ball across the table"
        yield f"push the ball to the {side}"
        yield f"roll the ball to the {side} side of the table"
        yield f"roll a ball to the {side}"
        yield f"push a ball toward the {side} side"
        yield f"push the {color} ball to the {side}"
        yield f"roll the {color} ball {side}"
        yield f"push the {color} ball to the {target} square on the {side}"
    elif behavior == "rotate":
        degrees = task["degrees"]
        direction = "clockwise" if degrees < 0 else "counterclockwise"
        yield f"rotate the dial {abs(degrees)} degrees"
        yield f"twist a knob {direction}"
        yield f"turn the {task['color']} dial {abs(degrees)} degrees {direction}"
    elif behavior == "push":
        # For example a "round puck" is often just called a "puck".
        piece = task["object"].split()[-1]
        yield f"push a {task['object']}"
        yield f"push a {piece}"
        yield f"push a {task['color']} {piece}"
        if abs(task["angle"]) == 90:
            side = "left" if task["angle"] > 0 else "right"
            yield f"push the {task['color']} {piece} to the {side}"
        if piece == "puck":
            yield f"slide the {task['color']} disc across the table"
    elif behavior == "pull":
        from .skill_pull import SHAPES

        name = task["object"]
        color = SHAPES[name][2]
        yield f"pull a {name}"
        yield f"pull the {color} {name} closer"
        yield f"pull the {color} {name} toward you"
        yield f"pull the {name} back toward the arm"


def _scenes(root):
    """Read only descriptions and scene settings. No movement files are needed."""
    from . import probe_three, skill_ball
    from .expanded_prompts import variations
    from .skill_collect import task_list
    from .skill_scene import BEHAVIORS

    def wordings(path):
        data = torch.load(root.parent / path, weights_only=True, map_location="cpu", mmap=True)
        return dict(zip(data["ids"], data["texts"], strict=True))

    # These IDs distinguish the 144 trained layouts from the other desktop presets.
    original = wordings("weightgen/text/augmented.pt")
    catalog = {row["id"]: row for row in json.loads((root / "catalog.json").read_text())}
    extra = wordings("language263/train.pt")
    for name, phrases in original.items():
        row = catalog[name]
        task = dict(row["task"], capability_description=row["phrases"][0])
        yield task, row["description"], [*row["phrases"], *phrases, *extra.get(name, ())]

    # A box request selects the task. The desktop job then samples a fresh layout.
    boxes = {
        "id": "sort-boxes",
        "behavior": "sort_boxes",
        "scored": True,
        "command": "Sort the items into boxes by color.",
        "capability_description": "A model that can sort multiple items into boxes by color.",
    }
    groups = [task_list(behavior) for behavior in BEHAVIORS]
    for tasks in (*groups, skill_ball.tasks(), probe_three.tasks(), [boxes]):
        for task in tasks:
            description = task["capability_description"]
            yield task, description, [*variations(description), *extra.get(task["id"], ())]


def build_index(path=INDEX):
    """Embed the development tasks once without changing earlier desktop indexes."""
    catalog, entries = {}, []
    seen = set()
    for task, description, phrases in _scenes(path.parent):
        name, command = task["id"], task["command"]
        catalog[name] = {
            "id": name,
            "skill": "direct",
            "task": dict(task, scored=True),
            "description": description,
        }
        for text in _short_requests(task):
            if text not in seen:
                seen.add(text)
                phrases.append(text)
        for text in dict.fromkeys((description, command, *phrases)):
            entries.append((name, text, command))
    if len(catalog) != 663:
        raise ValueError("Expected 592 prior layouts, 64 balls, six three-cube tasks and one box sorter")

    entries.sort(key=lambda entry: len(entry[1]))
    vectors = embed_prompts([text for _, text, _ in entries])
    index = {"catalog": catalog, "entries": entries, "vectors": vectors, "demos": dict(_box_descriptions())}
    return _save(index, path)


def _save(index, path):
    temporary = path.with_suffix(".tmp")
    torch.save(index, temporary)
    temporary.replace(path)
    return index


def add_general_prompts(source: Path, output: Path):
    """Extend a prepared index offline. Playback needs only the resulting file."""
    from .general_layouts import _ORIGINAL, GROUPS
    from .general_prompts import prompts

    index = torch.load(source, weights_only=True, map_location="cpu")
    entries = index["entries"]
    known = {text.casefold() for _, text, _ in entries}
    original = {label: group for group, label in _ORIGINAL.items()}
    groups = {}
    for i, (name, _, _) in enumerate(entries):
        task = index["catalog"][name]["task"]
        group = task.get("behavior") or original[task["group"]]
        groups.setdefault(group, []).append(i)

    # Pick the closest existing wording within the intended family. This keeps
    # a request for a puck on a puck scene and preserves its original command.
    additions = []
    for group in (*GROUPS, "sort_boxes"):
        texts = [text for text in prompts(group, "train") if text.casefold() not in known]
        if not texts:
            continue
        vectors = embed_prompts(texts)
        rows = groups[group]
        best = (vectors @ index["vectors"][rows].T).argmax(dim=1)
        for text, match in zip(texts, best.tolist(), strict=True):
            name, _, command = entries[rows[match]]
            entries.append((name, text, command))
            if group == "sort_boxes":
                for kind in ("cube", "block", "puck"):
                    if kind + "s" in text.split():
                        index["demos"][text] = {"kind": kind}
        additions.append(vectors)
    index["vectors"] = torch.cat([index["vectors"], *additions])
    return _save(index, output)


@lru_cache(maxsize=1)
def _index(path):
    if not path.exists():
        return build_index(path)
    return torch.load(path, weights_only=True, map_location="cpu")


def select_scene(prompt: str, *, overhead=None) -> dict:
    """Use the raw request, independently of the generator's rewritten sentence."""
    index = _index(INDEX)
    if overhead is not None:
        # Restrict playback to scenes that can supply the saved policy's camera view.
        compatible = {
            name
            for name, row in index["catalog"].items()
            if (row["task"].get("behavior") == "sort_boxes") == overhead
        }
        rows = [i for i, (name, _, _) in enumerate(index["entries"]) if name in compatible]
        index = dict(index, vectors=index["vectors"][rows], entries=[index["entries"][i] for i in rows])
    scene = nearest_scene(embed_prompts([prompt]), index)
    if scene["task"].get("behavior") == "sort_boxes":
        scene["demo"] = index["demos"].get(scene["matched_description"])
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--add-general",
        type=Path,
        metavar="OUTPUT",
        help="Add general training requests to the existing index and save a copy.",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    output = args.add_general or INDEX
    index = add_general_prompts(INDEX, output) if args.add_general else build_index()
    print(f"Saved {len(index['entries'])} descriptions for {len(index['catalog'])} scenes to {output}")
