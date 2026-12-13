"""Hill climb three behaviors at a time with fixed-file regression checks."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import general_policy as policy
from . import sorting_policy
from .general_layouts import GROUPS, scene, seed_for, task_for
from .general_prompts import prompts
from .sorting_layouts import layout
from .sorting_physics import Scene as BoxScene

BOXES = "sort_boxes"
STAGES = tuple(GROUPS[i : i + 3] for i in range(0, len(GROUPS), 3))


@lru_cache(maxsize=80)
def _read(file, digest, box):
    if sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed policy file")
    return (sorting_policy if box else policy).load(file)


def _trial(request):
    group, split, i, files = request
    box = group == BOXES
    task = layout("demo", 80_000_000 + i) if box else task_for(group, split, i)
    results = []
    for file, digest in files:
        weights = _read(file, digest, box)
        runner = sorting_policy if box else policy
        with BoxScene(task) if box else scene(task, seed_for(group, split, i)) as sim:
            metrics = runner.rollout(sim, weights)
        results.append([bool(metrics["success"]), runner.reward(metrics)])
    return group, i, results


def _evaluate(pool, groups, policies, split, indices):
    jobs = [(g, split, i, [p[g] for p in policies]) for i in indices for g in groups]
    rows = {g: [] for g in groups}
    for g, i, results in pool.map(_trial, jobs):
        rows[g].append(results)
    return {g: np.asarray(v) for g, v in rows.items()}


def _report(rows, side=0):
    return {
        g: {
            "passed": int(v[:, side, 0].sum()),
            "total": len(v),
            "reward": float(v[:, side, 1].mean()),
        }
        for g, v in rows.items()
    }


def compare(before, after):
    """Reject regressions on individual layouts, even when the average improves."""
    losses = {g: int((before[g][:, 0, 0] > v[:, 0, 0]).sum()) for g, v in after.items()}
    gain = sum(
        float((v[:, 0, 1] - before[g][:, 0, 1]).mean()) for g, v in after.items()
    )
    return losses, gain


def _proposal(writer, inputs, round_id, rng, stage):
    """Change the shared output projection, never the exported movement file."""
    import torch

    layer = ("calibration", "pickup", "transfer")[round_id % 3]
    result = dict(writer)
    matrix = writer[layer].clone()
    z = inputs[layer][stage]
    # A small projection along the current minibatch's hidden activations
    # affects every prompt that shares them, including earlier behaviors.
    direction = z.mean(0)
    direction /= (z @ direction).mean().clamp_min(1.0)
    if layer == "calibration":
        drift = rng.normal(size=4) * [0.00023, 0.00023, 0.0006, 0.0006]
        matrix += direction[:, None] * torch.tensor(drift, dtype=matrix.dtype)
    else:
        view = matrix.view(len(matrix), writer["dim"], -1, 6)
        phase = torch.linspace(0, np.pi, view.size(2))
        curve = torch.sin(phase).square() * torch.cos(phase * int(rng.integers(0, 3)))
        noise = torch.tensor(
            rng.normal(size=6) * [0.002, 0.003, 0.003, 0.002, 0.002, 0.006],
            dtype=matrix.dtype,
        )
        view[:, 0] += direction[:, None, None] * curve[None, :, None] * noise
    result[layer] = matrix
    return result


def _export(root, movement, text, writer, groups):
    from .general_generator import generate

    result = {}
    for g in groups:
        kind, weights = generate(movement, text[g], writer)
        runner = sorting_policy if g == BOXES else policy
        if kind != runner.KIND:
            raise ValueError(f"Wrong sensor for training request {g}")
        tmp = root / "candidate.safetensors"
        runner.save(tmp, weights)
        digest = sha256(tmp.read_bytes()).hexdigest()
        path = root / (digest + ".safetensors")
        tmp.replace(path)
        result[g] = path, digest
    return result


def _save(path, value):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def run(root, rounds, batch, guard, workers):
    import torch

    from .expanded_generator import load_generator
    from .general_generator import BASE, decode, load
    from .hybrid_text import embed_prompts

    torch.set_num_threads(2)
    folder = root / "climb"
    folder.mkdir(parents=True, exist_ok=False)
    writer = load(root / "initial.pt")
    movement = load_generator(BASE)
    all_groups = (*GROUPS, BOXES)
    text = {g: embed_prompts([prompts(g, "train")[0]]) for g in all_groups}
    rng = np.random.default_rng(801745)
    config = {"rounds": rounds, "batch": batch, "guard": guard, "stages": STAGES}
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        baseline = _export(folder, movement, text, writer, all_groups)
        checks = _evaluate(pool, all_groups, [baseline], "guard", range(guard))
        history = [{"stage": 0, "reference": _report(checks)}]
        print(history[0], flush=True)
        for n, groups in enumerate(STAGES, 1):
            proposal = writer
            current = {g: baseline[g] for g in groups}
            active = (*GROUPS[: n * 3], BOXES)
            cycle = []
            for j in range(rounds):
                _, inputs = decode(
                    movement, torch.cat([text[g] for g in groups]), proposal
                )
                candidate = _proposal(proposal, inputs, j, rng, slice(None))
                new = _export(folder, movement, text, candidate, groups)
                start = 100_000 + j * batch
                rows = _evaluate(
                    pool, groups, [current, new], "train", range(start, start + batch)
                )
                losses, gain = compare(rows, {k: v[:, 1:] for k, v in rows.items()})
                accepted = not any(losses.values()) and gain > 1e-8
                cycle.append(
                    {
                        "round": j + 1,
                        "start": start,
                        "losses": losses,
                        "gain": gain,
                        "accepted": accepted,
                        "before": _report(rows),
                        "after": _report(rows, 1),
                        "hashes": {g: [current[g][1], new[g][1]] for g in groups},
                    }
                )
                if accepted:
                    proposal, current = candidate, new
                print(n, j + 1, groups, round(gain, 6), losses, accepted, flush=True)
            # Test *every* group including future ones on the same, separate
            # guard layouts. The final test split is never opened here.
            files = _export(folder, movement, text, proposal, all_groups)
            observed = _evaluate(pool, all_groups, [files], "guard", range(guard))
            losses, gain = compare(checks, observed)
            accepted = (
                not any(losses.values())
                and sum(
                    (observed[g][:, 0, 1] - checks[g][:, 0, 1]).mean() for g in groups
                )
                >= 0
            )
            if accepted:
                writer, checks, baseline = proposal, observed, files
            history.append(
                {
                    "stage": n,
                    "groups": groups,
                    "regression_groups": active,
                    "rounds": cycle,
                    "accepted": bool(accepted),
                    "losses": losses,
                    "gain": gain,
                    "candidate": _report(observed),
                    "reference": _report(checks),
                }
            )
            _save(folder / f"stage{n}.pt", writer)
            (folder / "history.json").write_text(
                json.dumps(history, indent=2, allow_nan=False)
            )
            print(
                "Stage",
                n,
                "kept",
                accepted,
                "losses",
                losses,
                "guard gain",
                gain,
                flush=True,
            )
    _save(folder / "best.pt", writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".runs/general"))
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--guard", type=int, default=16)
    parser.add_argument("--workers", type=int, default=7)
    run(**vars(parser.parse_args()))
