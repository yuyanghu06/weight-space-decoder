"""Check each passing specialist on ten more development starts in a single pass."""

import argparse
import json

import torch

from . import (
    vla_archive,
    vla_archive_eval,
    vla_archive_test,
    vla_archive_train,
    vla_policy,
)

COUNT = 10


def run(root=vla_archive_train.ROOT):
    """Reuse verified trial files, keeping the original Mac confirmation seeds."""
    source = root / "selected"
    output = root / "confirmation"
    records = vla_archive.records()
    used = {
        seed
        for record in records
        for seed in (*record.seeds, *vla_archive_eval._seeds(record))
    }
    counts = {"specialists": 0, "reused": 0, "new": 0, "successes": 0, "trials": 0}
    for record in vla_archive_train.schedule(records):
        passed = vla_archive_eval.accepted(source, record)
        if not passed:
            if (source / "simulation" / f"{record.id}.json").exists():
                raise ValueError(f"Unverified selected specialist {record.id}")
            continue
        digest, weights = vla_archive_eval._policy(source, record)
        if digest != passed:
            raise ValueError(f"Changed specialist weights for {record.id}")
        first = vla_archive_eval._seeds(record).stop
        seeds = list(range(first, first + COUNT))
        if used.intersection(seeds) or seeds[-1] >= 2_000_000_000:
            raise ValueError(
                f"Confirmation seeds overlap reserved starts for {record.id}"
            )
        used.update(seeds)

        path = output / f"{record.id}.json"
        status = "reused" if path.exists() else "new"
        # This rechecks the weights, exact seeds, instructions, rewards and
        # outcomes on resume, and only runs the simulator for a missing file.
        outcomes = vla_archive_test._simulate(
            path, record, seeds, vla_policy.DEFAULT_SYSTEM, weights, digest
        )
        wins = sum(outcomes)
        counts["specialists"] += 1
        counts[status] += 1
        counts["successes"] += wins
        counts["trials"] += len(outcomes)
        print(record.id, digest, status, wins, "of", len(outcomes), flush=True)
    print("Specialist confirmations", json.dumps(counts), flush=True)
    return counts


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    run()
