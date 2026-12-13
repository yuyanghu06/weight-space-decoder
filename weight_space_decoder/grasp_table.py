"""Compare two wrist masks on training layouts using the explicit command direction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .grasp_camera import camera_inputs
from .grasp_pickup import load_pickup
from .grasp_transfer import command_direction, predict
from .multilayer_evaluate import write_json
from .multilayer_generator import digest
from .policy import LOW, HIGH
from .synthetic_scene import SyntheticScene


def saturation_filter(wrist):
    """Keep strongly saturated foreground pixels above the gripper."""
    top = wrist[:172].astype(np.int32)
    peak = top.max(2)
    span = peak - top.min(2)
    selected = (span > 24) & (100 * span >= 61 * peak)
    filtered = wrist.copy()
    filtered[:172][~selected] = 0
    return filtered


def schedule(cohort, manifests, groups):
    rows = [json.loads(line) for path in manifests for line in path.read_text().splitlines() if line.strip()]
    by_name = {row["id"]: row for row in rows}
    if len(rows) != len(by_name) or any(row["split"] != "train" for row in rows):
        raise ValueError("Expected distinct training IDs")
    if cohort == "neutral":
        names = sorted(n for family in groups["diagnostic"].values() for n in family)
        return [(by_name[name], 96_000_000 + 100 * i + j)
                for i, name in enumerate(names) for j in range(5)]
    if len(rows) != 48 or not all(row.get("table_tone") for row in rows):
        raise ValueError("Expected all 48 additional training layouts")
    base = 97_000_000 if cohort == "original" else 99_000_000
    return [(by_name[name], base + i) for i, name in enumerate(sorted(by_name))]


@torch.no_grad()
def run(cohort, manifests, pickup, transfer, output):
    model = load_pickup(pickup)
    saved = torch.load(transfer, map_location="cpu", weights_only=True)
    if model.frames != 62 or output.exists():
        raise ValueError("Use a 62-command pickup and a new output path")
    records = []
    totals = dict(original=0, saturation=0)
    for task, seed in schedule(cohort, manifests, saved["groups"]):
        with SyntheticScene(task, seed) as scene:
            image = scene.wrist_image()
            inputs = camera_inputs(np.stack([scene.state] * 2), np.stack([image, saturation_filter(image)]))
            prefix = model(inputs).double()
            side = torch.full((2,), float(command_direction(task["command"])))
            paths = torch.cat((prefix, predict(saved["models"], prefix, side)), dim=1).numpy()
            if not np.isfinite(paths).all():
                raise ValueError("Expected finite arm commands")
            row = dict(id=task["id"], seed=seed, methods={})
            for name, path in zip(totals, paths, strict=True):
                scene.reset_episode(seed)
                bounded = np.clip(path, LOW, HIGH)
                for action in bounded:
                    scene.step(action)
                metrics = scene.metrics()
                totals[name] += int(metrics["success"])
                row["methods"][name] = dict(metrics=metrics, clipped_joint_values=int((bounded != path).sum()))
            records.append(row)
    write_json(output, dict(cohort=cohort, totals=totals, records=records,
                            pickup=digest(pickup), transfer=digest(transfer)))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("original", "repeat", "neutral"))
    for arg in ("pickup", "transfer", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("manifests", nargs="+", type=Path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(run(**vars(parser.parse_args())))
