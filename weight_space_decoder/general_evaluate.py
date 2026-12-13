"""Generate one file per request, then test the files on shared fresh layouts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import general_policy, sorting_layouts, sorting_physics, sorting_policy
from .general_layouts import _ORIGINAL, GROUPS, scene, seed_for, task_for

FAMILIES = (*GROUPS, "sort_boxes")
_LEGACY = {label: group for group, label in _ORIGINAL.items()}
_POLICIES = {general_policy.KIND: general_policy, sorting_policy.KIND: sorting_policy}
_BOX_START = 81_000_000


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _export(output, group, number, request, generate, select_scene):
    """Only the prompt reaches the generator. Retrieve the desktop scene after export."""
    key = f"{group}-{number:02d}"
    prompt_path = output / "policies" / f"{key}.txt"
    policy_path = prompt_path.with_suffix(".safetensors")
    prompt_path.write_text(request)
    kind, weights = generate(request)
    policy = _POLICIES[kind]
    policy.save(policy_path, weights)
    restored = policy.load(policy_path)
    if restored.keys() != weights.keys() or any(
        not np.array_equal(value, restored[name]) for name, value in weights.items()
    ):
        raise ValueError(f"Saved weights changed for {key}")

    overhead = kind == sorting_policy.KIND
    selected = select_scene(request, overhead=overhead)
    task = selected["task"]
    matched = task.get("behavior") or _LEGACY.get(task.get("group"))
    return {
        "id": key,
        "group": group,
        "suite": "canonical" if number == 0 else "paraphrases",
        "prompt": request,
        "prompt_file": str(prompt_path.relative_to(output)),
        "prompt_sha256": _digest(prompt_path),
        "kind": kind,
        "file": str(policy_path.relative_to(output)),
        "sha256": _digest(policy_path),
        "format_match": overhead == (group == "sort_boxes"),
        "selected_scene": selected["id"],
        "selected_group": matched,
        "matched_description": selected["matched_description"],
        "similarity": selected["similarity"],
        "retrieval_match": matched == group,
    }


def _exports(checkpoint, output):
    # Keep torch and both generators out of the spawned physics processes.
    import torch

    from . import expanded_generator, general_generator
    from .desktop_research_scenes import select_scene
    from .general_prompts import prompts
    from .hybrid_text import embed_prompts
    from .paraphrase_generator import BASE

    torch.set_num_threads(1)
    movement = expanded_generator.load_generator(BASE)
    writer = general_generator.load(checkpoint)

    def generate(request):
        return general_generator.generate(movement, embed_prompts([request]), writer)

    exports = []
    for group in FAMILIES:
        train = prompts(group, "train")
        unseen = prompts(group, "test")[:5]
        if len(unseen) != 5 or len(set(unseen)) != 5 or set(train).intersection(unseen):
            raise ValueError(f"Expected five separate test requests for {group}")
        for i, request in enumerate([train[0], *unseen]):
            exports.append(_export(output, group, i, request, generate, select_scene))
    return exports


def _jobs(output, exports, count, offset):
    # Share the same first eight indices across all wordings of each goal.
    for entry in exports:
        n = count if entry["suite"] == "canonical" else 8
        for start in range(offset, offset + n, 8):
            yield output, entry, range(start, min(start + 8, offset + n))


def _trial(entry, index, weights):
    group = entry["group"]
    if group == "sort_boxes":
        task = sorting_layouts.layout("demo", _BOX_START + index)
        seed = task["seed"]
    else:
        task = task_for(group, "test", index)
        seed = seed_for(group, "test", index)
    row = {
        "prompt_id": entry["id"],
        "sha256": entry["sha256"],
        "index": index,
        "seed": seed,
        "task": task,
    }
    if not entry["format_match"]:
        return dict(
            row,
            success=False,
            failure="incompatible_format",
            actions_sha256=None,
            metrics=None,
        )

    # The requested family determines the physical trial independently of retrieval.
    world = sorting_physics.Scene(task) if group == "sort_boxes" else scene(task, seed)
    record = {}
    with world as sim:
        metrics = _POLICIES[entry["kind"]].rollout(sim, weights, record)
    actions = np.asarray(record["targets_rad"], dtype="<f8")
    return dict(
        row,
        success=metrics["success"],
        metrics=metrics,
        actions_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
        frames=len(actions),
        planned_steps=record["planned_steps"],
        clipped_joint_values=record["clipped_joint_values"],
        observations=record["camera_frames"],
    )


def _replay(job):
    output, entry, indices = job
    path = output / entry["file"]
    if _digest(path) != entry["sha256"]:
        raise ValueError(f"Policy hash changed for {entry['id']}")
    weights = _POLICIES[entry["kind"]].load(path)
    return [_trial(entry, index, weights) for index in indices]


def summarize(exports, trials):
    """Count camera/format and desktop matches per wording, physical outcomes per trial."""
    by_prompt = {entry["id"]: [] for entry in exports}
    for row in trials:
        by_prompt[row["prompt_id"]].append(row["success"])

    def totals(entries):
        return {
            "prompts": len(entries),
            "format_matches": sum(e["format_match"] for e in entries),
            "retrieval_matches": sum(e["retrieval_match"] for e in entries),
            "trials": sum(len(by_prompt[e["id"]]) for e in entries),
            "successes": sum(sum(by_prompt[e["id"]]) for e in entries),
            "successes_with_matching_retrieval": sum(
                sum(by_prompt[e["id"]]) for e in entries if e["retrieval_match"]
            ),
        }

    report = {}
    for suite in ("canonical", "paraphrases"):
        rows = [e for e in exports if e["suite"] == suite]
        report[suite] = {
            **totals(rows),
            "by_group": {
                group: totals([e for e in rows if e["group"] == group])
                for group in FAMILIES
            },
        }
    return report


def evaluate(checkpoint, output, workers=7, count=64, offset=1000):
    """Freeze all prompt outputs before any physical trial runs."""
    if count <= 0 or workers <= 0 or offset < 0:
        raise ValueError("Expected positive count and workers, and nonnegative offset")
    checkpoint, output = Path(checkpoint), Path(output)
    (output / "policies").mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _digest(checkpoint)
    exports = _exports(checkpoint, output)
    with (output / "prompts.jsonl").open("w") as stream:
        for entry in exports:
            print(json.dumps(entry, allow_nan=False), file=stream)
    print(f"Generated and reloaded {len(exports)} policies", flush=True)

    trials = []
    with (
        ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool,
        (output / "trials.jsonl").open("w") as stream,
    ):
        for batch in pool.map(_replay, _jobs(output, exports, count, offset)):
            for row in batch:
                print(json.dumps(row, allow_nan=False), file=stream)
            trials.extend(batch)
    report = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "offset": offset,
        "canonical_layouts_per_prompt": count,
        "paraphrase_layouts_per_prompt": 8,
        "box_demo_offset": _BOX_START,
        "actions_encoding": "little-endian float64, frames by six joint targets in radians",
        "prompts_sha256": _digest(output / "prompts.jsonl"),
        "trials_sha256": _digest(output / "trials.jsonl"),
        **summarize(exports, trials),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--offset", type=int, default=1000)
    result = evaluate(**vars(parser.parse_args()))
    for name in ("canonical", "paraphrases"):
        print(name, {k: v for k, v in result[name].items() if k != "by_group"})
