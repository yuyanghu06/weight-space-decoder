"""Recover the original 294 trials and pair familiar and held-out tasks by group."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import torch

from . import expanded_eval
from .skill_collect import digest


RUNS = Path(".runs")


def _check_training(cases):
    """Check membership against training records, not the older catalog's split field."""
    def read(path):
        # The 448-skill table also contains large camera and policy tensors.
        # Only the IDs and descriptions are needed here.
        return torch.load(RUNS / path, weights_only=True, map_location="cpu", mmap=True)

    fit = {task["id"] for task, _ in cases["fit"]}
    held = [task for name in ("diagnostic", "test") for task, _ in cases[name]]
    held_ids = {task["id"] for task in held}
    held_texts = {task["capability_description"] for task in held}
    tune = read("weightgen/data/tune.pt")
    extra = read("expanded592/skills.pt")
    trained = fit.union(extra["ids"])
    if (extra["ids"] != [task["id"] for task in extra["tasks"]]
            or len(trained) != 592 or len(trained.union(tune["ids"])) != 616
            or held_ids.intersection(trained) or held_ids.intersection(tune["ids"])
            or held_texts.intersection(tune["texts"])
            or held_texts.intersection(t["capability_description"] for t in extra["tasks"])):
        raise ValueError("Unexpected or overlapping movement training and tuning records")

    retry_ids = read("retry592/original.pt")["ids"] + read("retry592/demos.pt")["ids"]
    wording = read("language263/train.pt")
    if (len(set(retry_ids)) != 263 or not trained.issuperset(retry_ids)
            or wording["ids"] != retry_ids
            or held_texts.intersection(text for row in wording["texts"] for text in row)):
        raise ValueError("Unexpected or overlapping retry and wording training records")


def original() -> dict[str, list[tuple[dict, tuple[int, ...]]]]:
    """Return original simulator tasks and their recorded seeds, without past outcomes."""
    cache_hash = digest(expanded_eval.HYBRID / "text.pt")
    cases, checkpoints = {}, set()
    for split in ("fit", "diagnostic", "test"):
        rows, source = expanded_eval._original(split, cache_hash)
        # _original retains the insertion order of the recorded trials per ID.
        cases[split] = [(task, tuple(starts)) for task, starts in rows]
        checkpoints.add(source["checkpoint_sha256"])
    tasks = [task for rows in cases.values() for task, _ in rows]
    if (len(checkpoints) != 1 or len({t["id"] for t in tasks}) != len(tasks)
            or len({t["capability_description"] for t in tasks}) != len(tasks)):
        raise ValueError("Expected one checkpoint and disjoint task IDs and prompts")
    _check_training(cases)
    return cases


def matched() -> list[tuple[dict, dict]]:
    """Pair in diagnostic then test order. Select five distinct fit IDs per group by hash."""
    cases = original()
    by_group = defaultdict(list)
    for task, _ in cases["fit"]:
        by_group[task["group"]].append(task)
    if len(by_group) != 6 or min(map(len, by_group.values())) < 5:
        raise ValueError("Expected at least five fit tasks per original group")
    for group in by_group.values():
        # Fixed hash ranking is independent of fit row order and all simulator scores.
        group.sort(key=lambda task: sha256(task["id"].encode()).digest(), reverse=True)
    pairs = []
    for split, count in (("diagnostic", 4), ("test", 1)):
        tasks = [task for task, _ in cases[split]]
        if Counter(t["group"] for t in tasks) != {group: count for group in by_group}:
            raise ValueError(f"Expected {count} {split} task(s) per original group")
        pairs.extend((by_group[task["group"]].pop(), task) for task in tasks)
    return pairs
