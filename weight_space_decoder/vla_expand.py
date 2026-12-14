"""Expand broad policies with full demonstrations after the first correction rounds."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import vla_cache, vla_data, vla_hold_train, vla_train, vla_validate
from .vla_cache import ALL, ROOT


def _link(source, destination):
    if not destination.exists():
        destination.hardlink_to(source)
    elif not source.samefile(destination):
        raise ValueError(f"Source changed for {destination}")


def prepare(group, root):
    """Reuse the original observations without letting later work alter earlier fits."""
    more = root / "diverse"
    features = more / "dense" / "features"
    features.mkdir(parents=True, exist_ok=True)
    _link(root / "dense" / "channels.pt", more / "dense" / "channels.pt")
    originals = root / "dense" / "features"
    # New layouts are beyond all initial fits and offline correction sets.
    start = 192 if group == "ball" else 128
    for split in ("train", "guard"):
        for file in originals.glob(f"{group}-{split}-*.pt"):
            index = int(file.stem.split("-")[2])
            if split == "train" and index >= start:
                raise ValueError(f"Overlapping broad training index in {file}")
            _link(file, features / file.name)
    # Give pad tasks equal numbers of generic and explicitly ordered sequences.
    if group in ("sort", "sort_three"):
        vla_cache.prepare_dense(more, [group], "train", start, 32, batch=48)
        vla_cache.prepare_dense(
            more, [group], "train", start + 32, 16, batch=48, paired=True
        )
    else:
        vla_cache.prepare_dense(more, [group], "train", start, 64, batch=48)
    return more / "dense"


def expand(group, root=ROOT):
    """Train an independent fit. Keep unsuccessful prior trials and their reports."""
    if vla_validate.accepted(root / "selected", group):
        return
    if not (root / "assisted" / "simulation" / f"{group}.json").is_file():
        raise ValueError(f"Complete the correction rounds before expanding {group}")
    output = root / "diverse" / "teachers"
    report = output / f"{group}.json"
    if not report.is_file():
        training = prepare(group, root)
        vla_train.train(
            group,
            root=training,
            output=output,
            motion_weight=8.0,
            hold_examples=root / "dense" if group in vla_hold_train.GROUPS else None,
        )
    if not (output / "simulation" / report.name).exists():
        print(group, vla_validate.check(output, group), flush=True)
    result = json.loads((output / "simulation" / report.name).read_text())
    print(group, "diverse", result["summary"]["normal"], flush=True)
    vla_validate.assemble([output], root / "selected")


def _fill_recordings(group, root, scratch):
    """Complete the full-length clips for up to 512 training layouts of one task."""
    source = root / "diverse" / "dense"
    features = scratch / "dense" / "features"
    features.mkdir(parents=True)
    _link(source / "channels.pt", features.parent / "channels.pt")
    for split in ("train", "guard"):
        for file in (source / "features").glob(f"{group}-{split}-*.pt"):
            _link(file, features / file.name)
    # For boxes the layout archive supplies 10,000 training recipes. Other
    # groups must stay within the number of recorded joint sequences.
    size = 512 if group == "sort_boxes" else min(512, len(vla_data._labels(group, "train")))
    # Keep the paired recordings (16..23 and 160..175) and their original
    # color commands. For all other starts the collector skips complete files
    # and fills in clean demonstrations alongside the short correction clips.
    ranges = [(0, size)]
    if group in ("sort", "sort_three"):
        ranges = [(0, 16), (24, 160), (176, size)]
    for start, stop in ranges:
        vla_cache.prepare_dense(scratch, [group], "train", start, stop - start, batch=48)
    return features.parent


def extended(group, root=ROOT):
    """Keep the fitted weights and evidence. Reclaim temporary views after this task."""
    if vla_validate.accepted(root / "selected", group):
        return
    if not (root / "diverse" / "teachers" / "simulation" / f"{group}.json").exists():
        raise ValueError(f"Complete the 64-example expansion before extending {group}")
    output = root / "extended"
    output.mkdir(parents=True, exist_ok=True)
    if not (output / f"{group}.json").exists():
        with TemporaryDirectory(dir=output, prefix=f"{group}-views-") as scratch:
            data = _fill_recordings(group, root, Path(scratch))
            vla_train.train(
                group, root=data, output=output, motion_weight=64.0,
                frame_balanced=True, label_pad_order=group in ("sort", "sort_three"),
            )
    if not (output / "simulation" / f"{group}.json").exists():
        print(group, vla_validate.check(output, group), flush=True)
    vla_validate.assemble([output], root / "selected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=ALL, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--extended", action="store_true",
        help="Fill the remaining training recordings up to 512 layouts after the first expansion",
    )
    args = parser.parse_args()
    torch.set_num_threads(1 if args.extended else 2)
    for group in args.groups:
        (extended if args.extended else expand)(group, args.root)
