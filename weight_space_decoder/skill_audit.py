"""Check the 448 policy files and their training records and write a paired index."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .skill_collect import DEMOS, ROOT, TRIALS, digest, task_list, task_seed
from .skill_scene import BEHAVIORS, family
from .skill_train import load_movements
from .synthetic_scene import FRAMES


def verify(folder, task, index):
    def read(name):
        return json.loads((folder / name).read_text())

    collection, training, evaluation = map(read, ("collection.json", "training.json", "evaluation.json"))
    demos = folder / "demos.npz"
    policy = folder / "policy.safetensors"
    key = task["behavior"]
    source = digest(Path(family(key).__file__))
    segments = family(key).Scene.horizon // FRAMES
    if not (collection["task"] == task and collection["source_sha256"] == source
            and task["id"] == training["id"] == evaluation["id"]
            and training["behavior"] == key
            and digest(policy) == training["policy_sha256"] == evaluation["policy_sha256"]
            and digest(demos) == training["demos_sha256"] == collection["demos_sha256"]
            and len(load_movements(policy)) == segments == len(training["segments"])):
        raise ValueError(f"Mismatched training records in {folder}")

    attempts = collection["attempts"]
    first = task_seed(key, index)
    accepted = [a["seed"] for a in attempts if a["success"]]
    if ([a["seed"] for a in attempts] != list(range(first, first + len(attempts)))
            or not len(accepted) == collection["accepted"] == training["demos"] == DEMOS):
        raise ValueError(f"Missing or invalid accepted demonstrations in {folder}")
    with np.load(demos, allow_pickle=False) as data:
        targets = data["targets_rad"]
        if (data["seeds"].tolist() != accepted or targets.shape != (DEMOS, segments * FRAMES, 6)
                or not np.isfinite(targets).all()):
            raise ValueError(f"Invalid recorded trajectories in {folder}")
        hashes = [hashlib.sha256(path.tobytes()).digest() for path in targets]

    trials = evaluation["trials"]
    start = task_seed(key, index, evaluation=True)
    if ([r["seed"] for r in trials] != list(range(start, start + TRIALS))
            or sum(t["success"] for t in trials) != evaluation["successes"]):
        raise ValueError(f"Invalid independent trial records in {folder}")
    row = dict(task, policy=f"{key}/{task['id']}/{policy.name}", policy_sha256=training["policy_sha256"],
               demonstrations=f"{key}/{task['id']}/{demos.name}", demos_sha256=training["demos_sha256"],
               accepted=DEMOS, attempts=len(attempts), segments=segments,
               successes=evaluation["successes"], trials=TRIALS,
               clipped_commands=sum(r["clipped"] for r in trials))
    return row, hashes


def audit(root):
    records, motions, policies = [], set(), set()
    totals = {}
    for key in BEHAVIORS:
        rows = []
        for i, task in enumerate(task_list(key)):
            row, hashes = verify(root / key / task["id"], task, i)
            if (row["policy_sha256"] in policies or len(set(hashes)) != DEMOS
                    or motions.intersection(hashes)):
                raise ValueError(f"Repeated weights or demonstrations for {task['id']}")
            policies.add(row["policy_sha256"])
            motions.update(hashes)
            rows.append(row)
        records.extend(rows)
        totals[key] = dict(policies=len(rows), demonstrations=sum(t["accepted"] for t in rows),
                           attempts=sum(t["attempts"] for t in rows),
                           successes=sum(t["successes"] for t in rows), trials=sum(t["trials"] for t in rows),
                           clipped_commands=sum(t["clipped_commands"] for t in rows),
                           by_number_of_successes=dict(sorted(Counter(t["successes"] for t in rows).items())))
    for field in ("id", "capability_description"):
        if len({t[field] for t in records}) != len(records):
            raise ValueError(f"Repeated {field}")
    summary = {field: sum(t[field] for t in totals.values())
               for field in ("policies", "demonstrations", "attempts", "successes", "trials", "clipped_commands")}
    summary["behaviors"] = totals
    (root / "policies.jsonl").write_text("".join(json.dumps(t, allow_nan=False) + "\n" for t in records))
    (root / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    print(json.dumps(audit(parser.parse_args().output), indent=2))
