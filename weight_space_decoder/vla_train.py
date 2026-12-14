"""Fit one recurrent camera-and-language policy per behavior, offline.

Each sequence starts with fresh memory and uses one observation per action.
Validation here measures joint prediction on demonstrations. Evaluate the
saved weights separately in MuJoCo before accepting them as generator targets.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from . import vla_encoder, vla_language, vla_policy
from .vla_cache import ALL
from .vla_device import training_device
from .vla_encoder import SCHEMA

ROOT = Path(".runs/vla")
MIN_GAIN = 0.003
REDUCTIONS = 2


@dataclass
class Episode:
    images: torch.Tensor
    actions: torch.Tensor
    commands: tuple[str, ...]
    initial_commands: tuple[str, ...] = ()
    shared_turns: int = 0


def _pair_commands(rows, sources):
    """A changed goal is valid only while both demonstrations are identical."""
    names = [r["file"] for r in sources if r["success"]]
    by_name = dict(zip(names, rows, strict=True))
    for name, hold in by_name.items():
        if not name.endswith("-hold.pt"):
            continue
        place = by_name[name.removesuffix("-hold.pt") + ".pt"]
        changed = torch.nonzero((place.actions != hold.actions).any(1)).flatten()
        if not len(changed):
            raise ValueError("Expected different final goals for the same pickup")
        n = int(changed[0])
        if n < 2 or not torch.equal(place.images[:n], hold.images[:n]):
            raise ValueError("Both instructions must start with an identical pickup")
        for final, initial in ((hold, place), (place, hold)):
            final.initial_commands = initial.commands
            final.shared_turns = n


def _instructions(rows, tasks, text, rng):
    final = torch.stack([text[t] for t in tasks])
    if not rng or not any(r.initial_commands for r in rows):
        return final
    commands = final[:, None, :].expand(-1, len(rows[0].actions), -1).clone()
    for i, row in enumerate(rows):
        if row.initial_commands and rng.random() < 0.5:
            until = rng.randrange(1, row.shared_turns)
            commands[i, :until] = text[rng.choice(row.initial_commands)]
    return commands


def _pad_instructions(group, file, actions, order):
    """Annotate training clips without changing any action or runtime command."""
    from . import general_layouts
    from .synthetic_scene import FRAMES

    if not order:
        # Original recordings follow the demonstrator's color order. Reversed
        # recordings already carry their own colors in the cache.
        index = int(file.stem.split("-")[2])
        order = tuple(general_layouts.task_for(group, "train", index)["colors"])
    commands = vla_language.commands(group, order)
    # When either order is valid, avoid teaching opposite first movements
    # under identical wording. Look only at the recorded shoulder targets
    # at grasp time. No such choice is made when running the policy.
    pans = actions[32::FRAMES, 0]
    if len(pans) == len(order) and torch.all(pans.diff() > 0):
        commands += vla_language.commands(group)
    return order, commands


def _read(root, group, split, channels_sha256, label_pad_order=False, vary_live=False):
    """Read one split, keeping unsuccessful demonstrations in the audit only."""
    rows, sources = [], []
    for file in sorted((root / "features").glob(f"{group}-{split}-*.pt")):
        data = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        images, actions = data["images"], data["actions"]
        if not torch.equal(data["steps"], torch.arange(len(actions))):
            raise ValueError(
                f"{file} needs contiguous observations before every action"
            )
        if images.shape != (len(actions), 2, 64, 32) or actions.shape != (
            len(images),
            6,
        ):
            raise ValueError(f"Misaligned observations and actions in {file}")
        if data["encoder"] != SCHEMA or data["channels_sha256"] != channels_sha256:
            raise ValueError(f"Different frozen encoder or projection in {file}")
        # The raw description and original command can contain layout hints.
        # Use only task language, preserving an explicitly requested pickup order.
        order = data.get("order", ())
        instruction_group = "hold" if data.get("hold_instead") else group
        commands = vla_language.commands(instruction_group, order)
        if label_pad_order and split == "train":
            if group not in ("sort", "sort_three") or "archive_id" in data:
                raise ValueError("Label only broad pad demonstrations")
            order, commands = _pad_instructions(group, file, actions, order)
        if vary_live:
            variants = vla_language.live_variants(instruction_group, split)
            if split == "train":
                commands = variants
            else:
                # Test both goals under the same wording split on each table.
                index = int(file.stem.split("-")[2])
                choices = (commands[0], *variants)
                commands = (choices[index % len(choices)],)
        if split == "guard":
            commands = commands[:1]
        success = bool(data["success"])
        source = {
            "file": file.name,
            "steps": len(actions),
            "success": success,
            "order": order,
            "commands": commands,
        }
        if "seed" in data:
            source["seed"] = int(data["seed"])
        if "archive_id" in data:
            source["archive_id"] = data["archive_id"]
        sources.append(source)
        if success:
            rows.append(Episode(images, actions, commands))
    if not rows:
        raise ValueError(f"No successful {group} {split} demonstrations under {root}")
    return rows, sources


def _batches(rows, batch, rng):
    # Two- and three-item scenes have different lengths. Never pad, join or
    # shuffle frames within an episode, or carry memory between episodes.
    by_length = defaultdict(list)
    for row in rows:
        by_length[len(row.actions)].append(row)
    batches = []
    for group in by_length.values():
        if rng:
            rng.shuffle(group)
        batches.extend(group[i : i + batch] for i in range(0, len(group), batch))
    if rng:
        rng.shuffle(batches)
    return batches


def _updates(rows, batch, rng, frame_balanced):
    """Yield the equal-length groups that share one optimizer update."""
    if not frame_balanced:
        for examples in _batches(rows, batch, rng):
            yield [examples]
        return
    shuffled = list(rows)
    rng.shuffle(shuffled)
    for start in range(0, len(shuffled), batch):
        yield _batches(shuffled[start : start + batch], batch, None)


def _epoch(
    model,
    rows,
    text,
    batch,
    device,
    optimizer=None,
    rng=None,
    motion_weight=0.0,
    frame_balanced=False,
):
    train = optimizer is not None
    model.train(train)
    totals = torch.zeros(2, device=device)
    elements = 0
    systems = vla_language.systems()
    with torch.set_grad_enabled(train):
        for groups in _updates(rows, batch, rng, train and frame_balanced):
            if train:
                optimizer.zero_grad(set_to_none=True)
                frames = sum(len(r.actions) for group in groups for r in group)
                transitions = frames - sum(map(len, groups))
            for examples in groups:
                images = torch.stack([r.images for r in examples]).to(device)
                targets = torch.stack([r.actions for r in examples]).to(device)
                system = [
                    rng.choice(systems) if train else systems[0] for _ in examples
                ]
                tasks = [
                    rng.choice(r.commands) if train else r.commands[0] for r in examples
                ]
                prediction, _ = model(
                    images,
                    torch.stack([text[s] for s in system]),
                    _instructions(examples, tasks, text, rng if train else None),
                )
                error = prediction - targets
                if train:
                    count, steps = error.shape[:2]
                    loss = error.square().mean() * (count * steps / frames)
                    if motion_weight and steps > 1:
                        # Never take differences across an episode boundary.
                        share = count * (steps - 1) / transitions
                        change = error.diff(dim=1).square().mean()
                        loss = loss + motion_weight * change * share
                    loss.backward()
                error = error.detach()
                totals += torch.stack((error.square().sum(), error.abs().sum()))
                elements += error.numel()
            if train:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
    mse, mae = (totals / elements).tolist()
    if not math.isfinite(mse):
        raise ValueError("Non-finite joint prediction error")
    return mse, mae


def train(
    group,
    *,
    root=ROOT / "dense",
    channels=None,
    output=ROOT / "teachers",
    device=None,
    batch=16,
    patience=15,
    lr=0.003,
    epochs=None,
    seed=971,
    motion_weight=0.0,
    teacher_id=None,
    frame_balanced=False,
    hold_examples=None,
    switch_commands=False,
    resume_from=None,
    extra_groups=(),
    label_pad_order=False,
    vary_live=False,
    instruction_only=False,
):
    """Keep the lowest guard MSE. A teacher ID names the export, never the inputs."""
    if (
        min(batch, patience) < 1
        or lr <= 0
        or motion_weight < 0
        or (epochs is not None and epochs < 1)
    ):
        raise ValueError(
            "Expected positive batch size, patience, learning rate and epoch count"
        )
    device = training_device(device)
    projection = torch.load(
        channels or root / "channels.pt", weights_only=True, map_location="cpu"
    )
    if projection["encoder"] != SCHEMA:
        raise ValueError("Wrong encoder for the channel projection")
    matrix = projection["channels"]
    identity = vla_policy.channels_sha256(matrix)
    fit, training = _read(root, group, "train", identity, label_pad_order, vary_live)
    validation, guard = _read(root, group, "guard", identity, vary_live=vary_live)
    if switch_commands:
        _pair_commands(fit, training)
    if hold_examples is not None:
        lifts, lift_sources = _read(hold_examples, "hold", "train", identity, vary_live=vary_live)
        fit.extend(lifts)
        training.extend(lift_sources)
    # Reuse related movements as labelled examples, keeping their own words.
    # Each individual fit still converges on its own task's validation starts.
    extra_groups = tuple(dict.fromkeys(extra_groups))
    for related in extra_groups:
        if related == group or (related == "hold" and hold_examples is not None):
            raise ValueError(f"Already training on {related} demonstrations")
        examples, sources = _read(root, related, "train", identity)
        fit.extend(examples)
        training.extend(sources)
    phrases = list(
        dict.fromkeys(
            [
                *vla_language.systems(),
                *(s for row in fit + validation for s in row.commands),
            ]
        )
    )
    vectors = vla_encoder.embed_prompts(phrases).detach().to(device)
    text = dict(zip(phrases, vectors, strict=True))
    rng = Random(seed)
    model = vla_policy.VLA().to(device)
    if instruction_only:
        if resume_from is None:
            raise ValueError("Instruction tuning needs a previously trained policy")
        model.requires_grad_(False)
        model.instruction.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    output.mkdir(parents=True, exist_ok=True)
    if teacher_id is None:
        teacher_id = group
    path = output / f"{teacher_id}.safetensors"
    report = {
        "group": group,
        "teacher_id": teacher_id,
        "root": str(root),
        "hold_examples": str(hold_examples) if hold_examples is not None else None,
        "extra_groups": extra_groups,
        "label_pad_order": label_pad_order,
        "vary_live": vary_live,
        "instruction_only": instruction_only,
        "train": training,
        "guard": guard,
        "channels_sha256": identity,
        "encoder": SCHEMA,
        "systems": vla_language.systems(),
        "batch": batch,
        "seed": seed,
        "device": str(device),
        "initial_lr": lr,
        "motion_weight": motion_weight,
        "frame_balanced": frame_balanced,
        "switch_commands": switch_commands,
        "patience": patience,
        "min_relative_gain": MIN_GAIN,
        "epoch_limit": epochs,
    }
    best = reference = math.inf
    epoch = stale = reductions = 0
    if resume_from is not None:
        previous = resume_from / path.name
        if path.resolve() == previous.resolve():
            raise ValueError("Continue training in a separate directory")
        prior = json.loads(previous.with_suffix(".json").read_text())
        digest = hashlib.sha256(previous.read_bytes()).hexdigest()
        if not (
            prior["group"] == group
            and prior.get("teacher_id", group) == teacher_id
            and prior["converged"]
            and prior["sha256"] == digest
            and prior["channels_sha256"] == identity
        ):
            raise ValueError("Expected this same policy's original converged fit")
        weights = vla_policy.load(previous)
        state, old_channels = vla_policy.unpack(weights)
        if not torch.equal(matrix, old_channels):
            raise ValueError("Resume requires the same frozen projection")
        model.load_state_dict(state)
        best, initial_mae = _epoch(model, validation, text, batch, device)
        reference = best
        vla_policy.save(weights, path)
        report.update(
            previous_sha256=digest,
            previous_path=str(previous),
            initial_mse=best,
            initial_mae=initial_mae,
            best_epoch=0,
            best_mse=best,
            best_mae=initial_mae,
        )
    with path.with_suffix(".jsonl").open("w") as history:
        while True:
            epoch += 1
            train_mse, train_mae = _epoch(
                model,
                fit,
                text,
                batch,
                device,
                optimizer,
                rng,
                motion_weight,
                frame_balanced,
            )
            mse, mae = _epoch(model, validation, text, batch, device)
            if mse < best:
                best = mse
                weights = vla_policy.pack(model.state_dict(), matrix)
                vla_policy.save(weights, path)
                report.update(best_epoch=epoch, best_mse=mse, best_mae=mae)
            if mse < reference * (1 - MIN_GAIN):
                reference, stale = mse, 0
            else:
                stale += 1
            converged = stale >= patience and reductions == REDUCTIONS
            row = {
                "group": group,
                "epoch": epoch,
                "lr": lr,
                "train_mse": train_mse,
                "train_mae": train_mae,
                "guard_mse": mse,
                "guard_mae": mae,
                "best_epoch": report["best_epoch"],
                "stale": stale,
                "reductions": reductions,
                "converged": converged,
            }
            line = json.dumps(row, allow_nan=False)
            print(line, file=history, flush=True)
            print(line, flush=True)
            if converged or epoch == epochs:
                break
            if stale >= patience:
                lr *= 0.25
                reductions += 1
                stale = 0
                state, _ = vla_policy.unpack(vla_policy.load(path))
                model.load_state_dict(state)
                optimizer = torch.optim.AdamW(parameters, lr=lr)
    report.update(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        epochs=epoch,
        reductions=reductions,
        converged=converged,
    )
    path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=ALL, default=ALL)
    parser.add_argument("--root", type=Path, default=ROOT / "dense")
    parser.add_argument(
        "--instruction-only", action="store_true",
        help="Continue a VLA fit by updating only the layer that reads the current task",
    )
    parser.add_argument(
        "--vary-live", action="store_true",
        help="Train with more placement and hold commands and check different validation wording",
    )
    parser.add_argument(
        "--label-pad-order", action="store_true",
        help="Annotate each recorded pad pickup order during training only",
    )
    parser.add_argument(
        "--extra-groups", nargs="+", choices=ALL, default=(),
        help="Also practice these tasks' demonstrations with their own instructions",
    )
    parser.add_argument(
        "--channels", type=Path, help="Defaults to channels.pt under --root"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "teachers")
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Continue the same policy on additional examples",
    )
    parser.add_argument(
        "--device", help="Override WSD_VLA_DEVICE for this fit (default CPU)"
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument(
        "--motion-weight",
        type=float,
        default=0.0,
        help="Extra training loss for errors in per-turn joint changes",
    )
    parser.add_argument(
        "--frame-balanced",
        action="store_true",
        help="Mix clip lengths and weight each real frame equally within a batch",
    )
    parser.add_argument("--epochs", type=int, help="Optional cap for short runs")
    parser.add_argument("--seed", type=int, default=971)
    args = vars(parser.parse_args())
    torch.set_num_threads(2)
    for group in dict.fromkeys(args.pop("groups")):
        train(group, **args)


if __name__ == "__main__":
    main()
