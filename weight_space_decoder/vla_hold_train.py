"""Pair placements with demonstrated lifts on the same table to teach a choice of goals."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from . import (
    general_layouts,
    vla_archive,
    vla_archive_train,
    vla_cache,
    vla_data,
    vla_hold_eval,
    vla_train,
    vla_validate,
)
from .vla_encoder import SCHEMA

GROUPS = ("box", "bowl", "target", "food", "screwdriver")
ROOT = vla_cache.ROOT


def held_demo(sim, placement, cameras, encoder, channels):
    """Use the original synthetic grasp demonstration while keeping the destination visible."""
    # Changing this field only selects the alternate offline demonstration and its scorer.
    # The rendered table, object, target, lights and initial arm pose stay in place.
    sim.kind = "hold"
    targets = np.asarray(list(sim.expert_targets()), dtype=np.float64)
    if "archive_id" in placement:
        # Archived labels were stored and replayed at single precision.
        targets = targets.astype(np.float32)
    actions = torch.tensor(targets, dtype=torch.float32)
    different = torch.nonzero((actions != placement["actions"]).any(dim=1)).flatten()
    if not len(different) or different[0] == 0:
        raise ValueError("Expected the same pickup followed by two distinct goals")
    prefix = int(different[0])
    for action in targets[:prefix]:
        sim.step(action)
    tail = vla_data.record(
        sim,
        cameras,
        targets[prefix:],
        0,
        "",
        "",
        settle=450 - len(actions),
        dense=True,
    )
    images = vla_cache._encode(encoder, channels, tail["front"], tail["wrist"], 48)
    return {
        "images": torch.cat((placement["images"][:prefix], images)),
        "steps": torch.arange(len(actions)),
        "actions": actions,
        "hold_instead": True,
        "success": tail["success"],
        "shared_turns": prefix,
        "channels_sha256": placement["channels_sha256"],
        "encoder": SCHEMA,
    }


def redirect(sim, placement, hold, actions, *, want_hold, turns=12):
    """Check a correction using the other goal's actual camera history.

    The first part of the demonstration follows the wrong goal. The last
    cached observation is from just before the first corrective action.
    Continue physics to verify recovery, without reusing any later views.
    """
    kind = sim.kind
    sim.kind = "hold"
    lifts = np.asarray(list(sim.expert_targets()), dtype=np.float64)
    if not want_hold:
        sim.kind = kind
    for clip, path in ((placement, actions), (hold, lifts)):
        if not torch.equal(clip["actions"], torch.as_tensor(path).float()):
            raise ValueError("Camera history does not match the replayed demonstration")
    source, wrong, desired = (
        (placement, actions, lifts) if want_hold else (hold, lifts, actions)
    )
    switch = hold["shared_turns"] + turns
    for i, action in enumerate(desired):
        sim.step(wrong[i] if i < switch else action)
    for _ in range(450 - len(desired)):
        sim.step(desired[-1])
    return {
        "images": source["images"][:switch + 1].clone(),
        "actions": torch.tensor(desired[:switch + 1], dtype=torch.float32),
        "steps": torch.arange(switch + 1),
        "hold_instead": want_hold,
        "corrected_at": switch,
        "success": bool(sim.metrics()["success"]),
        "channels_sha256": source["channels_sha256"],
        "encoder": source["encoder"],
    }


def add_redirects(group, paired, output):
    """Use only paired training pickups, with no changes to validation."""
    labels = vla_data._labels(group, "train")
    features = output / "features"
    features.mkdir(exist_ok=True, parents=True)
    for file in sorted((paired / "features").glob(f"{group}-train-*-hold.pt")):
        name = file.name.removesuffix("-hold.pt")
        index = int(name.split("-")[2])
        task = general_layouts.task_for(group, "train", index)
        seed = general_layouts.seed_for(group, "train", index)
        placement = torch.load(file.with_name(name + ".pt"), weights_only=True)
        hold = torch.load(file, weights_only=True)
        for want_hold, goal in ((True, "holding"), (False, "placing")):
            path = features / f"{name}-redirect-{goal}.pt"
            if path.exists():
                continue
            with general_layouts.scene(task, seed) as sim:
                row = redirect(sim, placement, hold, labels[index], want_hold=want_hold)
            vla_cache._save(path, row)
            print(name, goal, "recovery", row["success"], flush=True)


@torch.inference_mode()
def collect(group, root=ROOT, record=None):
    """Use separate cache files so single-instruction experiments remain reproducible."""
    encoder, channels, digest = vla_cache._setup(root)
    folder = root / "two_goals"
    source_root = root / "dense"
    splits = (("train", range(32)), ("guard", range(15000, 15008)))
    if record is not None:
        folder /= record.id
        source_root = folder / "source"
        if len(list((source_root / "features").glob(f"{group}-*.pt"))) != 50:
            vla_archive_train.render(record, source_root, encoder, channels, digest)
        splits = (("train", range(40)), ("guard", range(40, 50)))
    folder /= "features"
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        cameras = None
        for split, indices in splits:
            for i in indices:
                name = f"{group}-{split}-{i:05d}"
                source = source_root / "features" / f"{name}.pt"
                placement = torch.load(source, weights_only=True)
                if (
                    placement["channels_sha256"] != digest
                    or placement["encoder"] != SCHEMA
                ):
                    raise ValueError("Different camera projection or encoder")
                if not placement["success"]:
                    continue
                path = folder / f"{name}-hold.pt"
                if path.exists():
                    continue
                if record is None:
                    task = general_layouts.task_for(group, split, i)
                    seed = general_layouts.seed_for(group, split, i)
                else:
                    task, seed = record.task, record.seeds[i]
                    if (
                        placement["archive_id"] != record.id
                        or placement["seed"] != seed
                    ):
                        raise ValueError("Different archived setting or starting table")
                with general_layouts.scene(task, seed) as sim:
                    if cameras is None:
                        cameras = stack.enter_context(vla_data.Cameras(sim))
                    hold = held_demo(sim, placement, cameras, encoder, channels)
                # Keep only true pairs. Neither goal can be inferred from the initial table.
                if hold["success"]:
                    if record is not None:
                        hold.update(archive_id=record.id, seed=seed)
                    vla_cache._save(folder / source.name, placement)
                    vla_cache._save(path, hold)
                print(
                    name,
                    "held",
                    hold["success"],
                    "shared turns",
                    hold["shared_turns"],
                    flush=True,
                )


def paired_fit(group, root=ROOT):
    """Fit both goals and wrong-goal corrections together from the common initialization."""
    from . import vla_expand

    paired = root / "two_goals"
    more = paired / "redirect"
    out = more / "fresh"
    path = out / f"{group}.safetensors"
    if not path.with_suffix(".json").exists():
        collect(group, root)
        target = more / "features"
        target.mkdir(parents=True, exist_ok=True)
        for source in (paired / "features").glob(f"{group}-*.pt"):
            vla_expand._link(source, target / source.name)
        # The first 32 placements are already present as paired recordings.
        for source in (root / "dense" / "features").glob(f"{group}-train-*.pt"):
            if int(source.stem.split("-")[2]) >= 32:
                vla_expand._link(source, target / source.name)
        add_redirects(group, paired, more)
        vla_train.train(
            group, root=more, channels=root / "dense" / "channels.pt", output=out,
            motion_weight=64.0, frame_balanced=True, switch_commands=True,
            hold_examples=root / "dense",
        )
    if not (out / "simulation" / f"{group}.json").exists():
        print(group, vla_validate.check(out, group), flush=True)
    study = out / f"{group}-switch.json"
    if not study.exists():
        vla_hold_eval.evaluate(path, group, study)
    report = json.loads(study.read_text())
    print(group, report["summary"], report["paired"], flush=True)
    return out


def run(group, root=ROOT, add_lifts=False, setting=None, switch_commands=False):
    folder = root / "two_goals"
    record = None
    if setting is not None:
        record = next(
            r for r in vla_archive.records() if r.id == setting and r.group == group
        )
        folder /= record.id
    output = folder / ("with_lifts" if add_lifts else "teachers")
    if switch_commands:
        output = folder / (output.name + "_switches")
    path = output / f"{group}.safetensors"
    if not path.with_suffix(".json").is_file():
        if not add_lifts and not switch_commands:
            collect(group, root, record)
        vla_train.train(
            group,
            root=folder,
            channels=root / "dense" / "channels.pt",
            output=output,
            motion_weight=8.0,
            hold_examples=root / "dense" if add_lifts else None,
            switch_commands=switch_commands,
        )
    if record is None and not (output / "simulation" / f"{group}.json").is_file():
        print(vla_validate.check(output, group), flush=True)
    comparison = (
        output if add_lifts or switch_commands else folder
    ) / f"{group}-switch.json"
    if not comparison.exists():
        vla_hold_eval.evaluate(path, group, comparison, record=record)
    report = json.loads(comparison.read_text())
    print(report["summary"], report["paired"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="box")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--add-lifts", action="store_true")
    parser.add_argument("--switch-commands", action="store_true")
    parser.add_argument(
        "--paired-fit", action="store_true",
        help="Train a broad policy with both goals, switches and corrective examples from the start",
    )
    parser.add_argument(
        "--setting", help="An archived placement setting for the paired study"
    )
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.paired_fit:
        if args.setting or args.switch_commands or args.add_lifts:
            parser.error("--paired-fit already includes lifts and switches for a broad task")
        torch.set_num_threads(1)
        paired_fit(args.group, args.root)
    else:
        del args.paired_fit
        run(**vars(args))
