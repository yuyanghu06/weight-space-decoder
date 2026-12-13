"""Export raw prompt predictions and replay only the resulting files in MuJoCo."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from . import probe_pull, probe_rotate, probe_sort, probe_stack, probe_three
from .expanded_eval import _write
from .generated_movement import plan
from .hybrid_text import embed_prompts
from .movement_trials import _replay
from .paraphrase_generator import ROOT, BASE, load_generator
from .skill_collect import digest
from .skill_scene import family
from .skill_train import load_movements, save_movements
from .synthetic_scene import FRAMES, SyntheticScene


def cases(suite):
    from .probe_original import original, matched

    if suite == "legacy":
        for split, examples in original().items():
            for task, seeds in examples:
                yield split, "original", task, seeds
    elif suite == "pairs":
        builders = (matched, probe_sort.pairs, probe_stack.pairs, probe_pull.pairs, probe_rotate.pairs)
        for group, build in enumerate(builders):
            pairs = build()
            if len(pairs) != 30:
                raise ValueError("Each group must supply 30 pairs")
            for i, (seen, unseen) in enumerate(pairs):
                start = 580_000_000 + group * 1_000_000 + 1000 * i
                for split, task in (("seen", seen), ("unseen", unseen)):
                    yield split, seen.get("behavior", "original"), task, tuple(range(start, start + 5))
    elif suite == "three":
        for i, task in enumerate(probe_three.tasks()):
            start = 585_000_000 + 1000 * i
            yield "three", "sort_three", task, tuple(range(start, start + 5))
    else:
        raise ValueError("Unknown evaluation suite")


def scene(task):
    if "behavior" not in task:
        return SyntheticScene
    if task["behavior"] == "sort_three":
        return probe_three.Scene
    return family(task["behavior"]).Scene


def reference(task, seed):
    """Use a separate simulator. The reference never supplies actions to either generator."""
    with scene(task)(task, seed) as sim:
        try:
            for angles in sim.expert_targets():
                sim.step(angles)
        except RuntimeError as error:
            if not str(error).startswith("Could not reach target point"):
                raise
            return dict(success=False, reason=str(error))
        result = sim.metrics()
        return dict(success=bool(result["success"]), frames=sim.frames)


@torch.inference_mode()
def execute(task, seed, weights):
    # Even if the prompt needs three moves, run exactly the movements generated.
    with scene(task)(task, seed) as sim:
        clipped, steps = 0, []
        for flat in weights:
            path = plan(flat, sim.state, sim.wrist_image())
            clipped += _replay(sim, flat, path, FRAMES)
            if task.get("behavior") in ("sort", "sort_three"):
                steps.append([bool(obj["success"]) for obj in sim.metrics()["objects"]])
        result = sim.metrics()
        if sim.frames != FRAMES * len(weights):
            raise RuntimeError("Simulator executed the wrong number of controls")
        result.update(success=bool(result["success"]), clipped=clipped, steps=steps)
        return result


def _save(folder, name, weights):
    path = folder / name
    save_movements(path, weights)
    if not torch.equal(load_movements(path), weights):
        raise RuntimeError(f"Policy changed on export: {name}")
    return dict(file=name, sha256=digest(path), segments=len(weights))


@torch.inference_mode()
def export_cases(model, examples, folder):
    for i, (split, group, task, seeds) in enumerate(examples):
        prompt = task["capability_description"]
        # Match the single-prompt export path. Never pass the scene or an expected length.
        (weights, predicted), = model.generate_texts([prompt], include_descriptions=True)
        policy = _save(folder, f"{i:03d}.safetensors", weights)
        direct = policy
        if predicted != prompt:
            raw, = model.movement.generate(embed_prompts([prompt]))
            if not torch.equal(raw, weights):
                direct = _save(folder, f"{i:03d}-direct.safetensors", raw)
        yield dict(split=split, group=group, task=task, seeds=seeds, predicted=predicted,
                   policy=policy, direct=direct)


def replay(job):
    folder, row = job
    def read(entry):
        path = folder / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError("Policy hash changed")
        return load_movements(path)

    task = row["task"]
    weights = read(row["policy"])
    direct = read(row["direct"]) if row["direct"] != row["policy"] else None
    trials = []
    for seed in row["seeds"]:
        result = execute(task, seed, weights)
        other = execute(task, seed, direct) if direct is not None else result
        trials.append(dict(seed=seed, generated=result, direct=other,
                           reference=reference(task, seed)))
    return dict(row, trials=trials)


def summarize(rows):
    trials = [t for r in rows for t in r["trials"]]
    passed = [sum(t["generated"]["success"] for t in r["trials"]) for r in rows]
    summary = dict(tasks=len(rows), trials=len(trials), successes=sum(passed),
                   all_starts=sum(n == len(r["trials"]) for n, r in zip(passed, rows, strict=True)),
                   any_start=sum(n > 0 for n in passed),
                   exact_text=sum(r["predicted"] == r["task"]["capability_description"] for r in rows),
                   segments=dict(Counter(r["policy"]["segments"] for r in rows)),
                   direct=sum(t["direct"]["success"] for t in trials),
                   reference=sum(t["reference"]["success"] for t in trials),
                   clipped_trials=sum(t["generated"]["clipped"] > 0 for t in trials))
    if all("objects" in t["generated"] for t in trials):
        count = len(trials[0]["generated"]["objects"])
        summary["lifted"] = [sum(t["generated"]["objects"][i]["grasped_lift_3cm"]
                                 for t in trials) for i in range(count)]
        summary["placed"] = [sum(t["generated"]["objects"][i]["success"]
                                 for t in trials) for i in range(count)]
        summary["first_settled_after_first"] = sum(t["generated"]["steps"][0][0] for t in trials)
        summary["ordered"] = sum(t["generated"]["lifted_in_order"] for t in trials)
    return summary


def run(suite, output, workers, without_corrections=False):
    selection = json.loads((ROOT / "selection.json").read_text())
    checkpoint = ROOT / "words.pt"
    if digest(checkpoint) != selection["sha256"] or digest(BASE) != selection["base"]:
        raise ValueError("Expected the frozen language and movement weights")
    folder = output / "policies"
    folder.mkdir(parents=True, exist_ok=False)
    examples = list(cases(suite))
    if len(set(t["id"] for _, _, t, _ in examples)) != len(examples):
        raise ValueError("Duplicate task")
    model = load_generator(checkpoint)
    if without_corrections:
        # Isolate the updates learned on the 263 missed tasks. Leave wording,
        # the original movement writer and the on-disk checkpoint alone.
        with torch.no_grad():
            model.movement.update.weight.zero_()
    manifest = list(export_cases(model, examples, folder))
    del model
    _write(output / "manifest.json", manifest)
    print(f"Generated and verified {len(manifest)} policies", flush=True)
    rows = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=torch.set_num_threads,
                             initargs=(1,)) as pool:
        for row in pool.map(replay, ((folder, item) for item in manifest)):
            rows.append(row)
            if len(rows) % 30 == 0:
                print(f"Simulated {len(rows)}/{len(manifest)} requests", flush=True)
    summary = dict(language=selection["sha256"], movement=selection["base"], splits={})
    if without_corrections:
        summary["without_corrections"] = True
    for split in sorted({r["split"] for r in rows}):
        section = [r for r in rows if r["split"] == split]
        totals = summarize(section)
        totals["groups"] = {g: summarize([r for r in section if r["group"] == g])
                            for g in sorted({r["group"] for r in section})}
        summary["splits"][split] = totals
        _write(output / f"{split}.json", dict(summary=totals, rows=section))
        print(split, json.dumps(totals), flush=True)
    _write(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("legacy", "pairs", "three"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--without-corrections", action="store_true",
                        help="Disable the learned movement updates in memory for comparison.")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
