"""Resume the archived specialists assigned to this machine, one ID per line."""

import argparse
import json
import multiprocessing
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path

from . import vla_archive, vla_archive_eval, vla_archive_train


@cache
def _records():
    # Open the memory-mapped archives once per process. Only IDs cross the queue.
    return {record.id: record for record in vla_archive.records()}


def _status(output, record):
    if vla_archive_eval.accepted(output / "selected", record):
        return "accepted"
    if vla_archive_eval.failed_attempts(output, record) is not None:
        return "below"
    return None


def _work(name, output):
    record = _records()[name]
    status = _status(output, record)
    if status is None:
        # The training loop owns the per-setting file lock and resumes partial fits.
        vla_archive_train.run([record], output)
        status = _status(output, record)
    return status or "unfinished"


def run(ids_file, workers, limit=None, output=vla_archive_train.ROOT):
    """Apply the limit only to unfinished settings. Verify the results on every run."""
    if workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Expected positive worker and limit counts")
    lines = ids_file.read_text(encoding="utf-8-sig").splitlines()
    names = dict.fromkeys(line.strip() for line in lines if line.strip())
    records = _records()
    unknown = names.keys() - records.keys()
    if unknown:
        raise ValueError(f"Unknown specialist IDs in {ids_file}: {sorted(unknown)}")
    counts = {
        "reserved": len(names),
        "skipped_accepted": 0,
        "skipped_below": 0,
        "deferred": 0,
        "queued": 0,
        "accepted": 0,
        "below": 0,
        "unfinished": 0,
        "errors": 0,
    }
    pending = []
    for name in names:
        status = _status(output, records[name])
        if status is not None:
            counts[f"skipped_{status}"] += 1
        elif limit is not None and len(pending) >= limit:
            counts["deferred"] += 1
        else:
            pending.append(name)
    counts["queued"] = len(pending)
    print("Specialist queue", json.dumps(counts), flush=True)
    if not pending:
        return counts

    # Spawn on every platform so each process initializes its own graphics and
    # torch contexts, inheriting WSD_VLA_DEVICE from the invoking shell.
    with ProcessPoolExecutor(
        max_workers=min(workers, len(pending)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        jobs = {pool.submit(_work, name, output): name for name in pending}
        for job in as_completed(jobs):
            name = jobs[job]
            error = job.exception()
            if error is None:
                outcome = job.result()
            else:
                outcome = "errors"
                print("Specialist failed", name, file=sys.stderr, flush=True)
                traceback.print_exception(error)
            counts[outcome] += 1
            print("Specialist", name, outcome, json.dumps(counts), flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-file", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Maximum unfinished IDs to run")
    counts = run(**vars(parser.parse_args()))
    return int(bool(counts["errors"] or counts["unfinished"]))


if __name__ == "__main__":
    raise SystemExit(main())
