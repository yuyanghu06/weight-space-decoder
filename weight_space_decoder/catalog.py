"""Build the separate deployment set after evaluating the frozen research splits."""

import argparse
import json
import os
from pathlib import Path

from .study import rows


def prepare(primary, extra, simulation, output):
    records = []
    for root, manifest, sim_only in [(primary, "manifest.jsonl", False), (primary, "test.jsonl", False),
                                     (extra, "test.jsonl", False), (simulation, "manifest.jsonl", True)]:
        for row in rows(root / manifest):
            if sim_only and row["group"] != "simulation":
                continue
            records.append((root, dict(row, original_split=row["split"], split="train")))
    for key in ("id", "task_id", "adapter", "capability_description"):
        if len({row[key] for _, row in records}) != len(records):
            raise ValueError("Duplicate " + key)
    (output / "adapters").mkdir(parents=True, exist_ok=False)
    (output / "schema.json").write_bytes((primary / "schema.json").read_bytes())
    with (output / "manifest.jsonl").open("x") as file:
        for root, row in records:
            target = output / row["adapter"]
            target.symlink_to(os.path.relpath(root / row["adapter"], target.parent))
            print(json.dumps(row), file=file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "extra", "simulation", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(**vars(args))
