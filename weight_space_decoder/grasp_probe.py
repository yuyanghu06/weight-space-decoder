"""Test how much a frozen generator basis can fit by tuning one task's scores directly."""

import argparse
import json
import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch

from .adapters import AdapterSchema, save_adapter
from .full_adapter import FullAdapterSwap
from .grasp_behavior import NOISE_DRAWS, behavior_loss, load_batch
from .grasp_compare import SEED_STRIDE, compare_task, totals
from .grasp_decode import GraspDecoder
from .multilayer_evaluate import safe_name, write_json
from .multilayer_generator import decode, digest, network_from_checkpoint, read_inputs
from .policy import Profile, SO101Policy
from .study import rows
from .synthetic_rollout import DRAW_SEEDS
from .synthetic_scene import FPS, FRAMES

SEED_BASE = 72_000_000


@torch.no_grad()
def prepare(accepted, source, checkpoint, names, device):
    """Verify the training manifest without loading teachers, which the probe never uses."""
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if saved.get("size") != "billion" or "rl_step" in saved or "behavior_step" in saved:
        raise ValueError("Start the probe from the supervised billion-parameter generator")
    inputs = dict(accepted=accepted, tasks=source / "tasks.jsonl",
                  capabilities=source / "capabilities.jsonl", vectors=source / "capabilities.pt")
    hashes = {key: digest(path) for key, path in inputs.items()}
    if any(saved["hashes"].get(key) != value for key, value in hashes.items()):
        raise ValueError("Training inputs differ from the supervised checkpoint")
    descriptions, text = read_inputs(inputs["capabilities"], inputs["vectors"])
    original = rows(inputs["tasks"])
    admitted = {row["id"]: row for row in rows(accepted)}
    indices = {row["id"]: i for i, row in enumerate(descriptions)}
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose distinct admitted training tasks")
    selected = []
    for name in names:
        if not safe_name(name) or name not in admitted or name not in saved["train_ids"]:
            raise ValueError(f"Not an admitted training task: {name}")
        i = indices[name]
        task, row = original[i], admitted[name]
        if (row["split"] != "train" or task["split"] != "train"
                or row["adapter_sha256"] != saved["teacher_sha256"][name]
                or dict(task, capability_description=row["capability_description"]) != descriptions[i]):
            raise ValueError(f"Expected the original admitted task and plain description: {name}")
        selected.append((i, task))
    schema = AdapterSchema.from_dict(saved["schema"])
    space = [checkpoint.parent / "space" / f"{i:04d}.safetensors" for i in range(len(schema.layers))]
    if [digest(path) for path in space] != saved["space_sha256"]:
        raise ValueError("Saved generator basis changed")
    model = network_from_checkpoint(saved, device).eval()
    prompts = text[[i for i, _ in selected]].to(device) * math.sqrt(saved["text_width"])
    scores = model.decode_plan(model(prompts)).cpu()
    if scores.shape != (len(selected), len(space), saved["output_width"]) or not scores.isfinite().all():
        raise ValueError("Expected one finite set of layer scores per training task")
    return selected, scores, schema, space, dict(hashes, checkpoint=digest(checkpoint))


def optimize(initial, basis, runner, task, batches, *, lr, actions_per_observation, focus):
    """Hold camera views, targets and draw streams fixed for both loss measurements."""
    scores = initial.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([scores], lr=lr)

    def error(batch):
        return behavior_loss(scores, basis, runner, task, batch,
                             actions_per_observation=actions_per_observation, focus=focus)

    @torch.no_grad()
    def measure():
        return torch.stack([error(batch) for batch in batches]).mean().item()

    before = measure()
    losses = []
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = error(batch)
        loss.backward()
        if not loss.isfinite() or not scores.grad.isfinite().all():
            raise FloatingPointError("Nonfinite action loss or score gradient")
        optimizer.step()
        losses.append(loss.item())
    after = measure()
    if not math.isfinite(before) or not math.isfinite(after):
        raise FloatingPointError("Nonfinite paired action loss")
    fitted = scores.detach()
    return fitted, dict(before_mse_rad2=before, after_mse_rad2=after, step_mse_rad2=losses,
                        score_change_rms=(fitted - initial).square().mean().sqrt().item())


def run(accepted, source, checkpoint, output, *, task, profile, device="cpu", normal_root=None,
        actions_per_observation=50, starts=3, steps=32, view_count=2, noise_draws=2,
        lr=.05, focus=2., seed=17):
    if (not 1 <= starts <= SEED_STRIDE or steps < 1 or not math.isfinite(lr) or lr <= 0
            or actions_per_observation not in (10, 50) or not math.isfinite(focus) or focus < 1):
        raise ValueError("Choose positive steps and learning rate, 1–100 starts, 10 or 50 actions and focus >= 1")
    settings = Profile.load(profile)
    if (list(settings.cameras) != ["wrist"] or settings.units != "radians"
            or settings.fps != FPS or settings.chunk_size != 50):
        raise ValueError("Expected the 30 Hz wrist camera profile with 50-step radian chunks")
    normal_root = normal_root or source / "episodes"
    selected, scores, schema, space, hashes = prepare(accepted, source, checkpoint, task, device)
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        split="train", hashes=dict(hashes, profile=digest(profile)), selected_ids=task,
        normal_root=str(normal_root), seed=seed, steps=steps, lr=lr, focus=focus, grasp_views=True,
        actions_per_observation=actions_per_observation, view_count=view_count, noise_draws=noise_draws,
        frames=FRAMES, starts=starts, seed_base=SEED_BASE, seed_stride=SEED_STRIDE,
        alignment_before_action=33, rollout_draw_seeds=list(DRAW_SEEDS), training={}, trials=[],
    )
    runner = SO101Policy(settings, device=device, num_steps=1)
    runner.policy.eval().requires_grad_(False)
    swap = FullAdapterSwap(runner.policy)
    basis = GraspDecoder(schema, space, device=device)
    for (index, setting), predicted in zip(selected, scores, strict=True):
        name = setting["id"]
        paths = sorted((normal_root / name).glob("*.npz"))
        if not paths:
            raise ValueError(f"No recorded demonstrations for {name}")
        Random(seed).shuffle(paths)
        batches, inputs = [], []
        for i in range(steps):
            path = paths[i % len(paths)]
            batch = load_batch(path, seed=seed + i, actions_per_observation=actions_per_observation,
                               view_count=view_count, grasp_views=True, noise_draws=noise_draws)
            batches.append(batch)
            inputs.append(dict(episode=path.name, sha256=digest(path), episode_seed=batch.episode_seed,
                               rows=batch.rows.tolist(), noise_seed=seed + i))
        fitted, metrics = optimize(predicted.to(device), basis, runner, setting, batches,
                                   lr=lr, actions_per_observation=actions_per_observation, focus=focus)
        variants = dict(generated=predicted, optimized=fitted.cpu())
        score_path = output / f"{name}.pt"
        torch.save(variants, score_path)
        summary["training"][name] = dict(metrics, batches=inputs, scores_sha256=digest(score_path))
        first = SEED_BASE + index * SEED_STRIDE
        with TemporaryDirectory(dir=output) as temporary:
            adapters = {}
            for label, values in variants.items():
                adapters[label] = Path(temporary) / f"{label}.safetensors"
                save_adapter(adapters[label], decode(values, schema, space), schema=schema)
            trials = compare_task(runner, swap, setting, list(range(first, first + starts)), adapters,
                                  [actions_per_observation], output)
        summary["trials"].extend(trials)
        summary["totals"] = {
            key: totals([t for t in summary["trials"] if t["method"] == key]) for key in variants
        }
        write_json(output / "summary.json", summary)
        print(json.dumps(dict(id=name, before=metrics["before_mse_rad2"], after=metrics["after_mse_rad2"],
                              totals=summary["totals"])), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("accepted", "source", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--task", action="extend", nargs="+", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--normal-root", type=Path)
    parser.add_argument("--actions-per-observation", type=int, choices=(10, 50), default=50)
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--view-count", type=int, default=2)
    parser.add_argument("--noise-draws", type=int, choices=NOISE_DRAWS, default=2)
    parser.add_argument("--lr", type=float, default=.05)
    parser.add_argument("--focus", type=float, default=2.)
    parser.add_argument("--seed", type=int, default=17)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
