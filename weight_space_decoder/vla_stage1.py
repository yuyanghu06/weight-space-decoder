"""Collect, fit and check individual camera policies. Resume at completed recordings or fits."""

import argparse
import json
from pathlib import Path

import torch

from . import (
    vla_cache,
    vla_corrections,
    vla_recovery,
    vla_rollin,
    vla_train,
    vla_validate,
)
from .vla_cache import ALL, ROOT


def prepare(group, root):
    """For pad tasks, the second half of the clips form pairs with opposite instructions."""
    for split, start, count in (("train", 0, 32), ("guard", 15_000, 8)):
        if group in ("sort", "sort_three"):
            vla_cache.prepare_dense(
                root,
                [group],
                split,
                start + count // 2,
                count // 4,
                batch=48,
                paired=True,
            )
            count //= 2
        vla_cache.prepare_dense(root, [group], split, start, count, batch=48)


def fit_and_check(root, folder, group, *, motion_weight=0.0, frame_balanced=False):
    report = folder / f"{group}.json"
    if not report.exists():
        vla_train.train(
            group,
            root=root / "dense",
            output=folder,
            motion_weight=motion_weight,
            frame_balanced=frame_balanced,
        )
    validation = folder / "simulation" / f"{group}.json"
    fit = json.loads(report.read_text())
    if not fit["converged"]:
        raise ValueError(
            f"Interrupted fit in {report}. Resume training before validation."
        )
    if (
        not validation.is_file()
        or json.loads(validation.read_text())["sha256"] != fit["sha256"]
    ):
        vla_validate.check(folder, group)
    result = json.loads(validation.read_text())["summary"]["normal"]
    print(group, folder, result, flush=True)
    return vla_validate.accepted(folder, group)


def _best_trial(folders, group):
    """Choose which already tested model to expose during further training."""
    candidates = []
    for folder in folders:
        path = folder / "simulation" / f"{group}.json"
        if path.exists():
            result = json.loads(path.read_text())["summary"]["normal"]
            candidates.append(
                (result["successes"] / result["trials"], result["mean_reward"], folder)
            )
    return max(candidates, key=lambda row: row[:2])[2] / f"{group}.safetensors"


def refine(group, root=ROOT):
    """Use full recordings and mix early and late examples of missed movements."""
    folders = [
        root / d for d in ("teachers", "recovery", "correction", "motion", "expanded")
    ]
    if not any(vla_validate.accepted(f, group) for f in folders):
        if not (folders[3] / "simulation" / f"{group}.json").exists():
            raise ValueError(
                "Finish the initial correction experiments before refinement"
            )
        balanced = root / "balanced"
        folders.append(balanced)
        if not fit_and_check(
            root, balanced, group, motion_weight=8.0, frame_balanced=True
        ):
            previous = _best_trial(folders, group)
            # Ball layouts 96 through 159 were used in the larger clean replay experiment.
            start = 160 if group == "ball" else 96
            assisted = root / "assisted"
            if not (assisted / f"{group}.json").exists():
                vla_corrections.collect(previous, group, start, 32, root=root, burst=1)
            fit_and_check(root, assisted, group, motion_weight=8.0, frame_balanced=True)
            folders.append(assisted)
    return vla_validate.assemble(folders, root / "selected")


def run(groups=ALL, root=ROOT, refine_failed=False):
    """Keep each round independent. Failed teachers do not enter the selected folder."""
    folders = [root / d for d in ("teachers", "recovery", "correction", "motion")]
    initial, disturbed, corrected, motion = folders
    for group in groups:
        if not (initial / f"{group}.json").is_file():
            prepare(group, root)
        if fit_and_check(root, initial, group):
            continue
        if not (disturbed / f"{group}.json").is_file():
            vla_recovery.collect(group, 32, 32, root)
        if fit_and_check(root, disturbed, group):
            continue
        if not (corrected / f"{group}.json").is_file():
            vla_rollin.collect(
                disturbed / f"{group}.safetensors", group, 64, 32, 23, 66, root
            )
        if not fit_and_check(root, corrected, group):
            fit_and_check(root, motion, group, motion_weight=8.0)
    if refine_failed:
        for group in groups:
            refine(group, root)
    return vla_validate.assemble(folders, root / "selected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", choices=ALL, nargs="+", default=ALL)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--refine-failed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print("Still need validation or improvement", run(**vars(args)), flush=True)
