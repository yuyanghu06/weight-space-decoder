"""Prepare training layouts once. Each desktop run still computes fresh physics."""

from collections import Counter
import json
from pathlib import Path
import re

from .so101 import _scene
from .synthetic_scene import OBJECTS, SyntheticScene, _model_xml, _table_xy

ROOT = Path(".runs/desktop-scenes")


def build(root=ROOT):
    from .desktop_catalog import build_catalog
    from .desktop_props import decorate
    from .desktop_expanded import describe_expanded
    from .desktop_original import describe_original

    root.mkdir(parents=True, exist_ok=True)
    catalog = build_catalog()
    for row in catalog:
        describe = describe_original if row["source"] == "v3" else describe_expanded
        row["description"] = describe(row)
        name = row["id"]
        task = row["task"]
        if task is None:
            # The two original policies were both trained in this exact scene.
            xml = _scene("red")
        else:
            start = _table_xy(task["start_pan"], .2112)
            goal = _table_xy(task["pan"], .2112)
            xml, inner, floor = _model_xml(task, (*start, OBJECTS[task["object"]][1]), goal, 0.)
            if task.get("preset"):
                xml = decorate(xml, task)
            task.update(scene_id=name, inner=inner, floor=floor)
        (root / f"{name}.xml").write_text(xml)
    (root / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    return catalog


def index_scenes(catalog, root=ROOT):
    """Embed each scene and its shorter descriptions once, before app startup."""
    import torch
    from .desktop_catalog import description_candidates
    from .study import embed
    from .text import TextConfig

    entries = []
    for row in catalog:
        command = row["task"]["command"] if row["task"] else None
        entries.append((row["id"], row["description"], command))
        entries.extend((row["id"], text, action) for text, action in description_candidates(row))
    texts = sorted({text for _, text, _ in entries}, key=lambda t: (len(t), t))
    vectors = embed([{"capability_description": t} for t in texts], TextConfig(representation="pooled"))
    positions = {text: i for i, text in enumerate(texts)}
    index = {
        "catalog": {row["id"]: row for row in catalog},
        "entries": entries,
        "vectors": vectors[[positions[text] for _, text, _ in entries]],
    }
    temporary = root / "scenes.tmp"
    torch.save(index, temporary)
    temporary.replace(root / "scenes.pt")


def nearest_scene(vector, index):
    """Return the scene whose best description has the highest cosine similarity."""
    from torch.nn.functional import cosine_similarity

    scores = cosine_similarity(index["vectors"], vector.reshape(1, -1), dim=1)
    best = int(scores.argmax())
    name, phrase, command = index["entries"][best]
    row = index["catalog"][name]
    task = dict(row["task"], command=command) if row["task"] else None
    return dict(row, task=task, matched_description=phrase, similarity=scores[best].clamp(-1, 1).item())


def find_scene(vector, root=ROOT):
    import torch

    index = torch.load(root / "scenes.pt", map_location="cpu", weights_only=True)
    return nearest_scene(vector, index)


def movement_scene(scene, prompt):
    """Use the retrieved layout and choose one of the learned left, hold or right paths."""
    original = scene["task"]
    if original is None:
        # The two historical red-cube XML files use different body names and
        # scoring. Build their movement equivalents with the training simulator.
        hold = scene["skill"] == "hold"
        task = dict(id=scene["id"], task_id=scene["id"], table="checker",
                    object="cube", color="red", start_pan=0., scored=True,
                    destination="hold" if hold else "tray", destination_color="red",
                    pan=0. if hold else .72)
    else:
        task = dict(original)

    direction = 0 if task["destination"] == "hold" else (-1 if task["pan"] < 0 else 1)
    requested = direction
    words = prompt.lower()
    sides = re.findall(r"\b(left|right)\b", words)
    if re.search(r"\b(hold|holding|held)\b", words):
        requested = 0
    elif sides and (direction or re.search(r"\b(put|place|move|drop|carry)\b", words)):
        # In “from the left to the right”, only the destination picks the path.
        requested = -1 if sides[-1] == "left" else 1

    if bool(requested) != bool(direction):
        # A cached placement has a slot, a hold does not. Rebuild the changed
        # layout instead of reusing incompatible geometry or scoring a prop.
        for key in ("scene_id", "inner", "floor"):
            task.pop(key, None)
        task["destination"] = "hold" if not requested else "tray"
    task["pan"] = requested * (abs(task["pan"]) or .72)
    if original is None or requested != direction:
        if original is not None:
            task["original_command"] = original["command"]
        item = f"the {task['color']} {task['object']}"
        if requested:
            side = "left" if requested < 0 else "right"
            prep = "onto" if task["destination"] in ("plate", "target", "mat") else "into"
            goal = f"the {task['destination_color']} {task['destination']}"
            task["command"] = f"Pick up {item} and move it {prep} {goal} on the arm's {side}."
        else:
            task["command"] = f"Lift {item} and hold it above its starting spot."
    result = dict(scene, task=task, skill="direct")
    if requested != direction:
        # Keep matched_description for provenance. Don't describe a right-hand
        # target as the active layout once the prompt has moved it to the left.
        result["description"] = task["command"]
    return result, requested


def simulation(task, seed, root=ROOT):
    if "scene_id" not in task:
        return SyntheticScene(task, seed)
    xml = (root / f"{task['scene_id']}.xml").read_text()
    return SyntheticScene(task, seed, layout=(xml, task["inner"], task["floor"]))


if __name__ == "__main__":
    import torch

    torch.set_num_threads(4)
    catalog = build()
    index_scenes(catalog)
    print(dict(Counter(item["source"] for item in catalog)))
