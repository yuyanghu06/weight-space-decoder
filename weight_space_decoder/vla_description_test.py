"""Test the frozen generator by changing only the capability used to produce each VLA."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
from safetensors.torch import load

from . import vla_generator, vla_language, vla_runtime
from .vla_climb import FAMILIES, ROOT, _archive, _digest, _write

# Separate from the ordinary frozen test (220000) and intervention runs (230000).
START = 240_000
# Fixed before observing any results. Each description is used once in each role.
_PAIRS = (
    ("ball", "push"),
    ("sort", "sort_three"),
    ("pull", "drawer"),
    ("stack", "hold"),
    ("rotate", "tool"),
    ("bowl", "food"),
    ("target", "screwdriver"),
    ("box", "sort_boxes"),
)
PARTNER = dict(_PAIRS + tuple((b, a) for a, b in _PAIRS))


def _exports(checkpoint, output):
    """Generate each held-out request once. On resume, reopen the same files."""
    folder = output / "policies"
    manifest = output / "manifest.json"
    texts = [vla_language.prompts(group, "test")[-1] for group in FAMILIES]
    if manifest.exists():
        records = json.loads(manifest.read_text())["policies"]
    else:
        writer = vla_generator.load(checkpoint)
        generated = vla_generator.generate(writer, texts)
        records = {}
        for group, text, tensors in zip(FAMILIES, texts, generated, strict=True):
            if not torch.equal(tensors["channels"], writer.channels):
                raise ValueError("The exported policy changed the shared camera projection")
            records[group] = {"prompt": text, "sha256": _archive(folder, tensors)}
    weights = {}
    for group, text in zip(FAMILIES, texts, strict=True):
        digest = records[group]["sha256"]
        path = folder / f"{digest}.safetensors"
        if records[group]["prompt"] != text or _digest(path) != digest:
            raise ValueError("Changed capability or policy in the description test")
        weights[group] = load(path.read_bytes())
    return records, weights


def _batch(group, indices, manifest, weights, path):
    """Run independent copies of each start, replacing only the frozen policy file."""
    instruction = manifest["instructions"][group]
    system = manifest["system"]
    wrong = PARTNER[group]
    trials = []
    for index in indices:
        trial = vla_runtime.Trial.sample(group, "test", index, weights[group], instruction)
        trials.extend((trial, replace(trial, weights=weights[wrong])))
    roles = {"correct": group, "wrong": wrong}
    if path.exists():
        pairs = json.loads(path.read_text())
    else:
        results = vla_runtime.evaluate_trials(trials, system=system)
        pairs = []
        for index, trial, right, other in zip(
            indices, trials[::2], results[::2], results[1::2], strict=True
        ):
            pair = {
                "group": group,
                "index": index,
                "seed": trial.seed,
                "correct": right,
                "wrong": other,
            }
            for side, key in roles.items():
                pair[side].update(capability=key, sha256=manifest["policies"][key]["sha256"])
            pairs.append(pair)
    for index, trial, pair in zip(indices, trials[::2], pairs, strict=True):
        if (pair["group"], pair["index"], pair["seed"]) != (group, index, trial.seed):
            raise ValueError("Changed layout in the description test")
        for side, key in roles.items():
            row = pair[side]
            if (
                (row["seed"], row["instruction"], row["system"]) != (trial.seed, instruction, system)
                or row["capability"] != key
                or row["sha256"] != manifest["policies"][key]["sha256"]
            ):
                raise ValueError("The matched runs must keep their assigned policy, layout and text")
    _write(path, pairs)
    return pairs


def _summary(pairs):
    correct = sum(p["correct"]["success"] for p in pairs)
    wrong = sum(p["wrong"]["success"] for p in pairs)
    both = sum(p["correct"]["success"] and p["wrong"]["success"] for p in pairs)
    return {
        "layouts": len(pairs),
        "correct_successes": correct,
        "wrong_successes": wrong,
        "only_correct": correct - both,
        "only_wrong": wrong - both,
        "both": both,
        "neither": len(pairs) - correct - wrong + both,
        "mean_reward_difference": fmean(p["correct"]["reward"] - p["wrong"]["reward"] for p in pairs),
    }


def evaluate(folder=ROOT / "climb", *, count=64, offset=0):
    """Measure generation separately from changing the live language or selecting a scene."""
    if count < 1 or offset < 0:
        raise ValueError("Expected a positive count and nonnegative offset")
    history = json.loads((folder / "history.json").read_text())
    if not history["converged"]:
        raise ValueError("Complete generator validation before opening the description test")
    checkpoint = folder / "best.pt"
    if _digest(checkpoint) != history["best_sha256"]:
        raise ValueError("Changed final generator")
    start = START + offset
    for previous in folder.glob("test-*-*"):
        _, first, size = previous.name.split("-")
        if start < int(first) + int(size) and int(first) < start + count:
            raise ValueError("Choose fresh layouts outside the ordinary frozen test")
    output = folder / f"description-test-{start}-{count}"
    config = json.loads((folder / "config.json").read_text())
    torch.set_num_threads(1)
    policies, weights = _exports(checkpoint, output)
    manifest = {
        "generator_sha256": history["best_sha256"],
        "split": "test",
        "start": start,
        "count": count,
        "system": config["system"],
        "instructions": config["instructions"],
        "policies": policies,
        "wrong_capability": PARTNER,
    }
    _write(output / "manifest.json", manifest)
    groups, all_pairs = {}, []
    for group in FAMILIES:
        pairs = []
        for lo in range(start, start + count, 8):
            # Keep each pair in the same inference batch. Save progress after 16 rollouts.
            path = output / group / f"{lo}.json"
            batch = _batch(group, range(lo, min(lo + 8, start + count)), manifest, weights, path)
            pairs.extend(batch)
        groups[group] = _summary(pairs)
        print(group, groups[group], flush=True)
        all_pairs.extend(pairs)
    report = {**manifest, "groups": groups, "overall": _summary(all_pairs)}
    _write(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "climb")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--offset", type=int, default=0)
    print(evaluate(**vars(parser.parse_args()))["overall"])
