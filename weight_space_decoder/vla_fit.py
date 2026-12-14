"""Stage two. Fit the shared writer to simulation-verified individual VLAs."""

import argparse
import json
from hashlib import file_digest, sha256
from pathlib import Path

import torch
from safetensors.torch import load as read_tensors

from . import (
    vla_archive,
    vla_archive_eval,
    vla_encoder,
    vla_language,
    vla_policy,
    vla_validate,
)
from . import vla_generator as gen
from .general_layouts import GROUPS
from .hybrid_inputs import _project
from .movement_train import Plateau

ROOT = Path(".runs/vla")
FAMILIES = (*GROUPS, "sort_boxes")


def _read_teacher(folder, name, digest, channels):
    data = (folder / f"{name}.safetensors").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Teacher changed after simulation validation: {name}")
    state, projection = vla_policy.unpack(read_tensors(data))
    if channels is not None and not torch.equal(projection, channels):
        raise ValueError("All teachers must use the same frozen camera projection")
    return gen.flatten(state), projection


def verified_teachers(folder):
    """A later refit of a teacher invalidates its previous simulation acceptance."""
    verified = json.loads((folder / "verified.json").read_text())
    if set(verified) != set(FAMILIES):
        raise ValueError("Expected all 16 simulation-verified teachers")
    rows, channels = [], None
    for group in FAMILIES:
        if (
            not verified[group]
            or vla_validate.accepted(folder, group) != verified[group]
        ):
            raise ValueError(
                f"Teacher lacks matching training and simulation evidence: {group}"
            )
        row, channels = _read_teacher(folder, group, verified[group], channels)
        rows.append(row)
    return torch.stack(rows), channels, verified


def archive_teachers(folder, channels):
    """Keep accepted settings in archive order, with one weight row per setting."""
    rows, records = [], []
    included, excluded, failures = {}, {}, {}
    for record in vla_archive.records():
        digest = vla_archive_eval.accepted(folder, record)
        if not digest:
            results = vla_archive_eval.failed_attempts(folder.parent, record)
            if not results:
                raise ValueError(
                    f"No simulation-verified archive result for {record.id}. "
                    "Complete specialist training and collect passing weights first."
                )
            excluded[record.id] = record.group
            failures[record.id] = results
            continue
        row, _ = _read_teacher(folder, record.id, digest, channels)
        rows.append(row)
        records.append(record)
        included[record.id] = {"group": record.group, "sha256": digest}
    if not rows:
        raise ValueError(f"No simulation-verified archive teachers in {folder}")
    report = {
        "folder": str(folder),
        "available": len(included) + len(excluded),
        "accepted": len(included),
        "included": included,
        "excluded": excluded,
        "failed_simulations": failures,
    }
    return torch.stack(rows), records, report


def descriptions(records=()):
    """Use every training paraphrase each epoch. Reserve independent wording for selection."""
    rows = {
        s: {g: vla_language.prompts(g, s) for g in FAMILIES} for s in ("train", "tune")
    }
    if records:
        from . import vla_archive_language

        for record in records:
            for split, group in rows.items():
                group[record.id] = vla_archive_language.prompts(record, split)
    texts = [
        p.casefold().strip()
        for split in rows.values()
        for group in split.values()
        for p in group
    ]
    if len(texts) != len(set(texts)) or any(
        len(group) < 2 for group in rows["train"].values()
    ):
        raise ValueError(
            "Expected distinct training variants and disjoint tuning descriptions"
        )
    return rows


def embeddings(rows):
    strings = [prompt for group in rows.values() for prompt in group]
    # A rectangular batch gives every teacher equal representation in each epoch.
    if len({len(group) for group in rows.values()}) != 1:
        raise ValueError("Expected equal description counts per behavior")
    vectors = vla_encoder.embed_prompts(strings)
    return vectors.reshape(len(rows), -1, vla_encoder.TEXT_WIDTH)


@torch.no_grad()
def prepare(writer, train, weights, channels):
    """Fit statistics and clean plan targets using only training pairs."""
    writer.channels.copy_(channels)
    vectors = train.flatten(0, 1)
    writer.text_mean.copy_(vectors.mean(0))
    writer.text_scale.copy_(vectors.std(0).square().mean().clamp_min(1e-12).rsqrt())
    writer.decoder.mean.copy_(weights.mean(0))
    writer.decoder.units.copy_(weights.std(0).clamp_min(1e-5))
    targets = (weights - writer.decoder.mean) / writer.decoder.units
    # As in hybrid_inputs, compress different parts of the teacher separately.
    # Fit the same 16 dimensions per half whether there are 16 or hundreds of teachers.
    camera_size = sum(gen.SIZES[:4])
    plan = torch.cat(
        (
            _project(targets[:, :camera_size], 16),
            _project(targets[:, camera_size:], 16),
        ),
        dim=1,
    )
    return targets, plan


def batch_loss(writer, text, targets, plans):
    denoise = writer.planner.objective(plans, writer.normalize(text))
    predicted = writer.encode(text)
    # Backpropagate reconstruction through the same eight denoising steps and
    # layer feedback as inference. No target tensor is fed to the decoder.
    reconstruction = (writer.decoder.normalized(predicted) - targets).square().mean()
    return reconstruction + denoise + (predicted - plans).square().mean()


@torch.no_grad()
def evaluate(writer, vectors, weights, archive_ids=()):
    """Numerical reconstruction only. The simulator measures actual task success."""
    normalized = []
    mse = mae = 0.0
    # Limit the temporary 65,838-wide outputs to 64 prompts at once.
    batch = max(1, 64 // vectors.size(1))
    for text, reference in zip(vectors.split(batch), weights.split(batch), strict=True):
        rows = writer(text.flatten(0, 1)).reshape(*text.shape[:2], -1)
        error = rows - reference[:, None]
        normalized.append((error / writer.decoder.units).square().mean((1, 2)))
        fraction = len(text) / len(vectors)
        mse += float(error.square().mean()) * fraction
        mae += float(error.abs().mean()) * fraction
    scores = torch.cat(normalized)
    broad, extra = scores[: len(FAMILIES)], scores[len(FAMILIES) :]
    result = {
        "normalized_mse": float(scores.mean()),
        "mse": mse,
        "mae": mae,
        "by_behavior": dict(zip(FAMILIES, broad.tolist(), strict=True)),
    }
    if archive_ids:
        result["by_archive"] = dict(zip(archive_ids, extra.tolist(), strict=True))
    return result


def score_exports(policies, records, *, weights, channels, units):
    """Score exactly the policy bytes used in rollouts, once per prompt."""
    requests = dict.fromkeys((r["group"], r["sha256"], r["prompt"]) for r in records)
    scores = []
    for group, digest, prompt in requests:
        data = (policies / f"{digest}.safetensors").read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Export differs from the simulated policy")
        state, projection = vla_policy.unpack(read_tensors(data))
        if not torch.equal(channels, projection):
            raise ValueError("Mismatched frozen camera projection")
        error = gen.flatten(state) - weights[FAMILIES.index(group)]
        scores.append(
            {
                "group": group,
                "prompt": prompt,
                "sha256": digest,
                "normalized_mse": float((error / units).square().mean()),
                "mae": float(error.abs().mean()),
                "mse": float(error.square().mean()),
            }
        )
    return scores


def score_rollouts(teachers, folder, source=ROOT / "supervised.pt"):
    """Optionally compare archived test files once the simulation report is frozen."""
    report = json.loads((folder / "report.json").read_text())
    training = json.loads(source.with_suffix(".json").read_text())
    weights, channels, verified = verified_teachers(teachers)
    if training["teachers"] != verified:
        raise ValueError("Broad teachers differ from the supervised fit")
    with source.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
        if not digest == training["sha256"] == report["source"]:
            raise ValueError(
                "Supervised checkpoint, fit report and rollout source must match"
            )
        checkpoint.seek(0)
        writer = gen.load(checkpoint)
    if not writer.converged or not torch.equal(writer.channels, channels):
        raise ValueError("Expected a converged writer with the same camera projection")
    # Hill climbing changes output projections only. Use the original scales,
    # fitted across every enrolled teacher, for both sides and every request.
    units = writer.decoder.units
    del writer
    result = {}
    for variant, trials in report["results"].items():
        result[variant] = {}
        for side in ("before", "after"):
            records = [
                {
                    "group": g,
                    "prompt": trials["prompts"][g],
                    "sha256": trials[f"{side}_sha256"][g],
                }
                for g in FAMILIES
            ]
            result[variant][side] = score_exports(
                folder.parent / "policies",
                records,
                weights=weights,
                channels=channels,
                units=units,
            )
    with (folder / "weight-errors.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


def optimize(
    writer,
    train,
    tune,
    weights,
    targets,
    plans,
    *,
    batch,
    patience,
    log,
    archive_ids=(),
):
    """Reduce the learning rate twice on stalls. Keep the best validation weights."""
    optimizer = torch.optim.AdamW(
        [
            {"params": writer.planner.text.parameters(), "lr": 0.000095},
            {"params": writer.planner.noisy.parameters(), "lr": 0.00045},
            {"params": writer.planner.out.parameters(), "lr": 0.00045},
            {"params": writer.decoder.parameters(), "lr": 0.0015},
        ],
        foreach=False,
    )
    stop = Plateau(patience, tolerance=5e-5)
    vectors = train.flatten(0, 1)
    reductions = epoch = 0
    loss = None
    while True:
        scores = evaluate(writer.eval(), tune, weights, archive_ids)
        if stop.observe(scores["normalized_mse"], epoch):
            best = {
                key: value.detach().to("cpu", copy=True)
                for key, value in writer.state_dict().items()
            }
        row = {
            "epoch": epoch,
            "train_loss": loss,
            "tune": scores,
            "stale": stop.stale,
            "best_epoch": stop.epoch,
            "reductions": reductions,
        }
        print(json.dumps(row, allow_nan=False), file=log, flush=True)
        print(epoch, "tune", scores["normalized_mse"], "best", stop.epoch, flush=True)
        if stop.stale >= patience:
            writer.load_state_dict(best)
            if reductions == 2:
                writer.converged = True
                return {
                    "epochs": epoch,
                    "best_epoch": stop.epoch,
                    "reductions": reductions,
                    "tolerance": stop.tolerance,
                    "validation": evaluate(writer, tune, weights, archive_ids),
                }
            reductions += 1
            stop.stale = 0
            optimizer.state.clear()
            for group in optimizer.param_groups:
                group["lr"] *= 0.4

        writer.train()
        total = 0.0
        # Shuffle over the full teacher × description product, without replacement.
        for indices in torch.randperm(len(vectors)).to(train.device).split(batch):
            teacher = indices // train.size(1)
            optimizer.zero_grad(set_to_none=True)
            objective = batch_loss(
                writer, vectors[indices], targets[teacher], plans[teacher]
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0, foreach=False)
            optimizer.step()
            total += float(objective.detach()) * len(indices)
        loss = total / len(vectors)
        epoch += 1


def fit(
    teachers=ROOT / "teachers",
    output=ROOT / "supervised.pt",
    *,
    archive=None,
    device="cpu",
    seed=971,
    batch=64,
    patience=8,
):
    if min(batch, patience) < 1:
        raise ValueError("Expected positive batch size and patience")
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(seed)
    weights, channels, verified = verified_teachers(teachers)
    records = ()
    if archive is not None:
        extra, records, coverage = archive_teachers(archive, channels)
        weights = torch.cat((weights, extra))
        del extra
    rows = descriptions(records)
    archive_ids = tuple(record.id for record in records)
    del records
    train, tune = (embeddings(rows[split]) for split in ("train", "tune"))
    writer = gen.warm_start()
    targets, plans = prepare(writer, train, weights, channels)
    report = {
        "seed": seed,
        "batch": batch,
        "patience": patience,
        "device": device,
        "parameters": writer.counts(),
        "source": gen.SOURCE_SHA256,
        "teachers": verified,
        "descriptions": rows,
        "encoder": vla_encoder.SCHEMA,
        "channels": vla_policy.channels_sha256(channels),
    }
    if archive is not None:
        report["archive"] = coverage
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".jsonl").open("x") as log:
        report["fit"] = optimize(
            writer.to(device),
            train.to(device),
            tune.to(device),
            weights.to(device),
            targets.to(device),
            plans.to(device),
            batch=batch,
            patience=patience,
            log=log,
            archive_ids=archive_ids,
        )
    gen.save(writer.cpu(), output)
    with output.open("rb") as checkpoint:
        report["sha256"] = file_digest(checkpoint, "sha256").hexdigest()
    output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, default=ROOT / "teachers")
    parser.add_argument(
        "--archive",
        type=Path,
        help="Include verified archived settings alongside all 16 broad VLAs",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "supervised.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=971)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--score-rollouts",
        type=Path,
        help="Compare the archived files from a frozen test folder",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "supervised.pt",
        help="Supervised checkpoint used for --score-rollouts",
    )
    torch.set_num_threads(3)
    args = vars(parser.parse_args())
    score = args.pop("score_rollouts")
    source = args.pop("source")
    if score is not None:
        score_rollouts(args["teachers"], score, source)
    else:
        fit(**args)
