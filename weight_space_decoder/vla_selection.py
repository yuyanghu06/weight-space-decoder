"""Measure the existing desktop scene lookup separately from VLA generation and control."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from .desktop_research_scenes import INDEX, select_scene
from .general_layouts import _ORIGINAL

GROUP = {setting: name for name, setting in _ORIGINAL.items()}


def measure(requests):
    """Only the text reaches the scene search. Its result cannot affect the policy."""
    rows = []
    for group, prompt in requests.items():
        scene = select_scene(prompt)
        task = scene["task"]
        match = task.get("behavior") or GROUP[task["group"]]
        rows.append({"prompt": prompt, "expected": group, "selected": match, "scene": scene["id"],
                         "correct": match == group})
    return {"correct": sum(row["correct"] for row in rows), "total": len(rows), "requests": rows}


def score(folder):
    """Read exactly the descriptions already tested after the generator was frozen."""
    report = json.loads((folder / "report.json").read_text())
    results = {name: measure(row["prompts"]) for name, row in report["results"].items()}
    selection = {"index_sha256": sha256(INDEX.read_bytes()).hexdigest(), "results": results}
    with (folder / "scene-selection.json").open("x") as stream:
        json.dump(selection, stream, indent=2)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(2)
    for name, result in score(parser.parse_args().folder).items():
        print(name, result["correct"], "/", result["total"])
