"""Compare expanded generators on the missed training tasks' reserved validation starts."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

import torch

from .expanded_eval import _generate, _simulate, _write
from .hybrid_text import WIDTH
from .skill_collect import digest


ROOT = Path(".runs/retry592")
SOURCES = (("original.pt", 8), ("demos.pt", 255))


def _inputs():
    cases = []
    for filename, count in SOURCES:
        data = torch.load(ROOT / filename, map_location="cpu", weights_only=True, mmap=True)
        tasks, seeds = data["tasks"], data["seeds"]
        ids = [task["id"] for task in tasks]
        if len(tasks) != count or data.get("ids", ids) != ids:
            raise ValueError(f"Unexpected task IDs in {filename}")
        if (seeds.shape != (count, 10) or seeds.dtype != torch.long
                or any(len(set(row)) != 10 for row in seeds.tolist())):
            raise ValueError(f"Expected eight training and two distinct validation starts in {filename}")
        cases.extend(zip(tasks, seeds[:, 8:10].tolist(), strict=True))

    prompts = torch.load(ROOT / "prompts.pt", map_location="cpu", weights_only=True)
    ids = [task["id"] for task, _ in cases]
    if len(set(ids)) != len(ids) or prompts["ids"] != ids:
        raise ValueError("Expected distinct prompt IDs in original then demos order")
    if "texts" in prompts and prompts["texts"] != [t["capability_description"] for t, _ in cases]:
        raise ValueError("Canonical descriptions do not match the tasks")
    vectors = prompts["vectors"], prompts["validation_vectors"]
    for text in vectors:
        if text.dtype != torch.float32 or text.shape != (len(cases), WIDTH) or not text.isfinite().all():
            raise ValueError("Expected a finite MiniLM vector for each prompt")
    return cases, torch.cat(vectors)


def _summary(rows):
    # Length is predicted once per wording, even when scored from two starts.
    lengths = {(row["id"], row["wording"]): row["segments"] == row["expected_segments"]
               for row in rows}
    successes = sum(row["success"] for row in rows)
    return dict(tasks=len({row["id"] for row in rows}), prompts=len(lengths), trials=len(rows),
                successes=successes, success_rate=successes / len(rows),
                mean_reward=fmean(row["reward"] for row in rows),
                length_correct=sum(lengths.values()), length_accuracy=fmean(lengths.values()),
                clipped=sum(row["clipped"] for row in rows),
                trials_with_clipping=sum(row["clipped"] > 0 for row in rows))


def _scores(rows):
    return {wording: _summary([r for r in rows if r["wording"] == wording])
            for wording in ("canonical", "alternate")}


def run(checkpoint, output, workers=4):
    if workers < 1:
        raise ValueError("Expected at least one worker")
    if output.exists():
        raise FileExistsError(output)
    cases, vectors = _inputs()
    checkpoint_info = dict(path=str(checkpoint), sha256=digest(checkpoint))
    # Only text enters the generator. Reuse the exact canonical policy for both starts.
    policies = _generate(checkpoint, vectors)
    jobs = []
    for i, (task, starts) in enumerate(cases):
        jobs.append((task, starts, policies[i]))
        jobs.append((task, starts[:1], policies[len(cases) + i]))

    if workers == 1:
        results = list(map(_simulate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            results = list(pool.map(_simulate, jobs))

    rollouts, groups = [], defaultdict(list)
    for (task, seeds, weights), metrics in zip(jobs, results, strict=True):
        group = task.get("behavior") or task["group"]
        for seed, result in zip(seeds, metrics, strict=True):
            row = dict(result, id=task["id"], group=group, seed=seed,
                       wording="canonical" if len(seeds) == 2 else "alternate",
                       segments=len(weights), expected_segments=2 if group == "sort" else 1)
            rollouts.append(row)
            groups[group].append(row)
    report = dict(checkpoint=checkpoint_info, summary=_summary(rollouts), **_scores(rollouts),
                  groups={k: dict(_summary(v), **_scores(v)) for k, v in groups.items()},
                  rollouts=rollouts)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, report)
    print(json.dumps(report["summary"]), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
