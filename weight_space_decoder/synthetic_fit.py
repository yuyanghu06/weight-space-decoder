"""Fit one SmolVLA action projection per task from saved SO-101 demonstrations."""

import argparse
import json
import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .adapters import load_adapter
from .policy import Profile, SO101Policy
from .sim_fit import HEAD, SOURCE
from .sim_skills import fit
from .smolvla import smolvla_schema
from .synthetic_baseline import (
    ACTION_ROWS,
    ACTIONS_PER_VIEW,
    ADAPTER_RANK,
    DRAWS,
    NOISE_SEED,
    POLICY_STEPS,
    RIDGE,
    WRIST_VIEWS,
)

SOURCE_PATH = Path(f".runs/quad-so101/varied-data/adapters/{SOURCE}.safetensors")
PROFILE_PATH = Path(".runs/skills/varied/profile.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_episodes(paths):
    """Collect the three fresh observations and their following 50 actions per episode."""
    states, targets, images, seeds = [], [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as episode:
            if not episode["success"].item():
                raise ValueError(f"Failed demonstration: {path}")
            state = episode["states_rad"]
            action = episode["targets_rad"]
            wrist = episode["wrist"]
            if (
                state.shape != (WRIST_VIEWS * ACTIONS_PER_VIEW, ACTION_ROWS)
                or action.shape != (WRIST_VIEWS * ACTIONS_PER_VIEW, ACTION_ROWS)
                or not np.isfinite(state).all()
                or not np.isfinite(action).all()
                or wrist.shape != (WRIST_VIEWS, 256, 256, 3)
                or wrist.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected 150 six-joint steps and three RGB wrist views: {path}"
                )
            states.append(state[::ACTIONS_PER_VIEW])
            targets.append(action.reshape(WRIST_VIEWS, ACTIONS_PER_VIEW, ACTION_ROWS))
            images.append(wrist)
            seeds.append(int(episode["seed"].item()))
    if not paths or len(seeds) != len(set(seeds)):
        raise ValueError("Need successful demonstrations with unique seeds")
    return (
        torch.from_numpy(np.concatenate(states)).float(),
        torch.from_numpy(np.concatenate(targets)).double(),
        torch.from_numpy(np.concatenate(images)),
        seeds,
    )


@torch.inference_mode()
def observe(runner, command, states, images, noise):
    """Encode each camera frame once and reuse its attention keys across draws."""
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    batch = runner.pre(
        {
            "observation.images.wrist": images.permute(0, 3, 1, 2).float() / 255,
            "observation.state": states,
            "task": [command] * len(states),
        }
    )
    policy = runner.policy
    model = policy.model
    prefix, valid, mask = model.embed_prefix(
        *policy.prepare_images(batch),
        batch["observation.language.tokens"],
        batch["observation.language.attention_mask"],
        state=policy.prepare_state(batch),
    )
    _, cache = model.vlm_with_expert(
        attention_mask=make_att_2d_masks(valid, mask),
        position_ids=valid.cumsum(1) - 1,
        inputs_embeds=[prefix, None],
        past_key_values=None,
        use_cache=True,
        fill_kv_cache=True,
    )
    # Noise is [observation, draw, 50, 32]. Repeat each observation in the same order.
    draws = noise.size(1)
    z = noise.flatten(0, 1).to(prefix.device)
    keys = {
        i: {
            name: value.repeat_interleave(draws, dim=0) for name, value in layer.items()
        }
        for i, layer in cache.items()
    }
    hidden = []

    def capture(module, inputs):
        hidden.append(inputs[0])

    with model.action_out_proj.register_forward_pre_hook(capture):
        velocity = model.denoise_step(
            prefix_pad_masks=valid.repeat_interleave(draws, dim=0),
            past_key_values=keys,
            x_t=z,
            timestep=torch.ones(len(z), device=z.device),
        )
    prediction = runner.post((z - velocity)[:, :, :ACTION_ROWS])
    return hidden[0].cpu(), prediction.view(len(states), draws, ACTIONS_PER_VIEW, ACTION_ROWS).cpu()


def accumulate(stats, hidden, prediction, target, std):
    """Save enough to evaluate the unregularized angle loss for any output projection."""
    x = hidden.reshape(-1, 720).double()
    y = ((prediction.double() - target[:, None]) / std).reshape(-1, ACTION_ROWS)
    stats["gram"].addmm_(x.T, x)
    stats["cross"].addmm_(x.T, y)
    stats["yty"] += y.square().sum(0)
    stats["count"] += len(x)


def empty_stats():
    return {
        "gram": torch.zeros(720, 720, dtype=torch.double),
        "cross": torch.zeros(720, ACTION_ROWS, dtype=torch.double),
        "yty": torch.zeros(ACTION_ROWS, dtype=torch.double),
        "count": torch.zeros((), dtype=torch.long),
    }


def angle_mse(stats, update, teacher, std):
    """Mean radian² for individual draws, holding all earlier layers fixed."""
    d = (update[:ACTION_ROWS].double() - teacher[:ACTION_ROWS].double()).T
    sse = stats["yty"] + (d * (stats["gram"] @ d - 2 * stats["cross"])).sum(0)
    return (sse * std.square()).mean() / stats["count"]


def head(path):
    a, b = load_adapter(path, smolvla_schema(ADAPTER_RANK, full=True))[HEAD]
    return b @ a


def run(tasks, episodes, output, source, profile, draws, batch_size, device):
    records = [
        json.loads(line) for line in tasks.read_text().splitlines() if line.strip()
    ]
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Need unique task IDs")
    fit_tasks(records, episodes, output, source, profile, draws, batch_size, device)


def write_manifest(path, records):
    """Commit complete manifest rows in one atomic replacement."""
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as log:
        for row in records:
            print(json.dumps(row, allow_nan=False), file=log)
    os.replace(temporary, path)


def fit_tasks(records, episodes, output, source, profile, draws, batch_size, device, *, publish=None):
    """Fit an iterable of ready tasks with one lazy-loaded policy."""
    settings = Profile.load(profile)
    if (
        list(settings.cameras) != ["wrist"]
        or settings.units != "radians"
        or settings.fps != 30
        or settings.chunk_size != ACTIONS_PER_VIEW
    ):
        raise ValueError("Expected one wrist camera and 50 frames at 30 Hz in radians")
    if draws < 1 or batch_size < 1:
        raise ValueError("Need positive batch size and draws")
    manifest = output / "manifest.jsonl"
    for folder in ("stats", "adapters"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    source_hash = digest(source)
    profile_hash = digest(profile)
    completed = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            completed[row["id"]] = row
    std = torch.tensor(settings.action_std, dtype=torch.float32).double()
    teacher = head(source)
    runner = None
    for task in records:
        name = task["id"]
        files = sorted((episodes / name).glob("*.npz"))
        adapter = output / "adapters" / f"{name}.safetensors"
        cache = output / "stats" / f"{name}.safetensors"
        row = dict(
            task,
            source=SOURCE,
            source_sha256=source_hash,
            profile_sha256=profile_hash,
            adapter=str(adapter.relative_to(output)),
            stats=str(cache.relative_to(output)),
            draws=draws,
            seed=NOISE_SEED,
            batch_size=batch_size,
            device=device,
            episodes=len(files),
            episode_sha256={p.name: digest(p) for p in files},
        )
        if name in completed:
            saved = completed[name]
            if (
                any(saved.get(k) != v for k, v in row.items())
                or digest(adapter) != saved["adapter_sha256"]
                or digest(cache) != saved["stats_sha256"]
            ):
                raise ValueError(f"Inputs or results changed for completed task {name}")
            print(f"Verified {name}, skipping", flush=True)
            if publish is not None:
                publish(saved)
            continue
        start = time.monotonic()
        states, targets, images, seeds = read_episodes(files)
        if runner is None:
            runner = SO101Policy(settings, source, num_steps=POLICY_STEPS, device=device)
        # Draw the same noise across tasks for a fair comparison, distinct at every observation.
        noise = torch.randn(
            len(states), draws, ACTIONS_PER_VIEW, 32,
            generator=torch.Generator().manual_seed(NOISE_SEED),
        )
        stats = empty_stats()
        for i in range(0, len(states), batch_size):
            batch = slice(i, i + batch_size)
            hidden, predictions = observe(
                runner, task["command"], states[batch], images[batch], noise[batch]
            )
            accumulate(stats, hidden, predictions, targets[batch], std)
        if not all(torch.isfinite(t).all() for t in stats.values()):
            raise ValueError(f"Nonfinite SmolVLA output for {name}")
        save_file(
            stats,
            cache,
            metadata={
                "command": task["command"],
                "draws_per_start": str(draws),
                "seeds": json.dumps(seeds),
                "source_sha256": source_hash,
                "profile_sha256": profile_hash,
            },
        )
        fit(source, cache, adapter, ridge=RIDGE)
        row.update(
            adapter_sha256=digest(adapter),
            stats_sha256=digest(cache),
            source_mse_rad2=angle_mse(stats, teacher, teacher, std).item(),
            fit_mse_rad2=angle_mse(stats, head(adapter), teacher, std).item(),
            seconds=round(time.monotonic() - start, 3),
        )
        completed[name] = row
        write_manifest(manifest, completed.values())
        if publish is not None:
            publish(row)
        print(
            f"{name} {len(files)} episodes, {row['seconds']} s, "
            f"rad² {row['source_mse_rad2']:.6g} -> {row['fit_mse_rad2']:.6g}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tasks", "episodes", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=3,
        help="Number of distinct observations per batch",
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
