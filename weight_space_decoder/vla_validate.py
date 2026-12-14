"""Run independent simulations of each fitted VLA before using it as a weight target."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path

import torch

from . import general_layouts, vla_boxes, vla_evaluate
from .vla_cache import ALL, ROOT

# Reuse the project's individual-policy screen of four successes per five fresh starts.
START = 230_000
COUNT = 5


def _reserved(fit):
    return {int(row["file"].split("-")[2].split(".")[0]) for row in fit["guard"]}


def _seed(group, index):
    if group == "sort_boxes":
        return vla_boxes.task_for("guard", index)["seed"]
    return general_layouts.seed_for(group, "guard", index)


def check(folder, group, *, start=START, count=COUNT):
    """Load only a completed training run, then score its exact bytes in new scenes."""
    if count < COUNT or start < 0:
        raise ValueError("Use at least five validation layouts")
    policy = folder / f"{group}.safetensors"
    fit = json.loads(policy.with_suffix(".json").read_text())
    digest = sha256(policy.read_bytes()).hexdigest()
    if fit["group"] != group or not fit["converged"] or digest != fit["sha256"]:
        raise ValueError("Expected an unchanged policy that reached a validation plateau")
    if _reserved(fit).intersection(range(start, start + count)):
        raise ValueError("Simulation checks must use different layouts from joint validation")
    path = folder / "simulation" / f"{group}.json"
    report = vla_evaluate.evaluate(policy, group, path, start=start, count=count, split="guard")
    if report["sha256"] != digest:
        raise ValueError("Different policy was evaluated")
    return report["summary"]["normal"]


def accepted(folder, group):
    """Return the digest only when the paired training and physical reports agree."""
    policy = folder / f"{group}.safetensors"
    metadata = policy.with_suffix(".json")
    simulation = folder / "simulation" / f"{group}.json"
    if not all(p.exists() for p in (policy, metadata, simulation)):
        return None
    fit = json.loads(metadata.read_text())
    report = json.loads(simulation.read_text())
    digest = sha256(policy.read_bytes()).hexdigest()
    trials = report["trials"]
    reserved = _reserved(fit)
    if not (
        fit["group"] == report["group"] == group and fit["converged"]
        and fit["sha256"] == report["sha256"] == digest and report["split"] == "guard"
        and len({t["seed"] for t in trials}) == len(trials) >= COUNT
        and all(t["sha256"] == digest and t["condition"] == "normal"
                and t["index"] not in reserved and t["seed"] == _seed(group, t["index"])
                for t in trials)
        and sum(t["success"] for t in trials) * 5 >= 4 * len(trials)
    ):
        return None
    return digest


def verify(folder):
    """Publish the complete set together so an incomplete run cannot start stage two."""
    manifest = {group: accepted(folder, group) for group in ALL}
    missing = [group for group, digest in manifest.items() if not digest]
    if not missing:
        path = folder / "verified.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(path)
    return missing


def assemble(folders, destination):
    """Collect screened teacher files from successive fits, keeping original reports."""
    (destination / "simulation").mkdir(parents=True, exist_ok=True)
    for group in ALL:
        # Different recovery runs can both pass. Retain the first verified file.
        if accepted(destination, group):
            continue
        for folder in folders:
            digest = accepted(folder, group)
            if digest is None:
                continue
            for name in (f"{group}.safetensors", f"{group}.json", f"{group}.jsonl",
                         f"simulation/{group}.json"):
                source = folder / name
                target = destination / name
                if target.exists() and target.read_bytes() != source.read_bytes():
                    raise FileExistsError(f"Keep the selected set in a separate folder: {target}")
                shutil.copyfile(source, target)
            break
    return verify(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, default=ROOT / "teachers")
    parser.add_argument("--assemble", type=Path, nargs="+",
                        help="Collect screened fits into --teachers from the listed directories")
    parser.add_argument("--groups", choices=ALL, nargs="+", default=ALL)
    parser.add_argument("--start", type=int, default=START)
    parser.add_argument("--count", type=int, default=COUNT)
    args = parser.parse_args()
    if args.assemble:
        print("Still need validation or improvement", assemble(args.assemble, args.teachers))
        return
    torch.set_num_threads(1)
    for group in args.groups:
        result = check(args.teachers, group, start=args.start, count=args.count)
        print(group, result, flush=True)
    print("Still need validation or improvement", verify(args.teachers), flush=True)


if __name__ == "__main__":
    main()
