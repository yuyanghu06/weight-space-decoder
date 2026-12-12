"""Continue the pinned v3 generator on the simulated training settings."""

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .adapters import load_adapter, save_adapter
from .calibration import calibrate_output
from .continue_training import comparison
from .demo import load
from .layer_generator import align, pairs, stack_weights
from .policy import Profile
from .sim_fit import HEAD
from .study import digest, fixed_noise, rows
from .synthetic_fit import PROFILE_PATH, SOURCE_PATH

PARENT = "392b110a56cecd09a6196cf7ee2dd31cade46478bbfdff5ee5c7cefbad7dcfc0"
HINT_STEPS = 100
MAX_STEPS = 3600
SOURCE = "32b136cd496e0bc1cbc6a7421f2a8198930e9d2ac89ddceca44a7775ee201665"
PROFILE = "69f4637253fd8ad714fc92ffe730d3c3fd9780de41dc684b488043f5743c7d14"


@dataclass(frozen=True)
class Dataset:
    scenes: str
    tasks: str
    vectors: str
    hints: str
    episodes: int


PILOT = Dataset(
    scenes="70c4bdd3cbee20c37cfa1ec111ab037faaead29a57409668e8f7664d5021e797",
    tasks="35972eb04dfc5312515eadb0a641a024a1e33ab4f95be84c8ce5097ab0bf51ee",
    vectors="adcc9259a1b873dc31baf3d0646398a2dc6a58819b4ad69f6740ba626e9c7053",
    hints="ce1b27bbcfec62101050dd6a3428126d367fe37efac29189a52d8a2f489f434c",
    episodes=16,
)
EXPANDED = Dataset(
    scenes="c8a719e201b14ff822de42aecc55f7253555b5fceba60a2b0635373668a7bf31",
    tasks="e9cf0c14c7f89a4de176888cd000ca891215084ad98e1126e66869b00c0b162e",
    vectors="81d4600be4d7c7ed6d73e921a7ddb2ba800267524e516686fc632dda3f28a0e7",
    hints="4314e564c4678ef20fd1eb5eec7a8a6361ed95d4ba298e328060c4e4981bb4c6",
    episodes=50,
)


def verify(manifest, tasks, cache, simulation_tasks, episodes=16):
    """Use new descriptions only for generation. Keep the original simulator commands."""
    if cache["keys"] != [(t["id"], t["capability_description"]) for t in tasks]:
        raise ValueError("Wrong description order in the text cache")
    by_id = {r["id"]: r for r in manifest}
    if len(manifest) != len(tasks) or set(by_id) != {t["id"] for t in tasks}:
        raise ValueError("Expected one fitted adapter per setting")
    ordered = []
    for task, original in zip(tasks, simulation_tasks, strict=True):
        if task != dict(
            original, capability_description=task["capability_description"]
        ):
            raise ValueError(
                f"Only capability descriptions can change for {original['id']}"
            )
        row = by_id[task["id"]]
        if (
            any(row.get(k) != v for k, v in original.items())
            or row["episodes"] != episodes
            or row["draws"] != 8
            or row["source_sha256"] != SOURCE
            or row["profile_sha256"] != PROFILE
        ):
            raise ValueError(f"Unexpected fit inputs for {task['id']}")
        ordered.append(dict(row, capability_description=task["capability_description"]))
    return ordered


def training_hints(bundle, simulation_tasks):
    """Only the training rows may supply more detailed starting layouts."""
    if bundle["keys"] != [
        (r["id"], r["capability_description"]) for r in simulation_tasks
    ]:
        raise ValueError("Hints do not match the original descriptions")
    indices = [i for i, row in enumerate(simulation_tasks) if row["split"] == "train"]
    return bundle["vectors"][indices]


def wrong_indices(records):
    """Pair opposite families without depending on contiguous rows in the manifest."""
    groups = {}
    for i, row in enumerate(records):
        groups.setdefault(row["group"], []).append(i)
    grouped = [i for group in groups.values() for i in group]
    wrong = [None] * len(records)
    for offset, i in enumerate(grouped):
        j = grouped[(offset + len(grouped) // 2) % len(grouped)]
        if records[i]["group"] == records[j]["group"]:
            raise ValueError("Wrong-description control must change the task family")
        wrong[i] = j
    return wrong


def read_split(fit, records, common, schema, device):
    """Only the action projection varies. Check that assumption before using the cache."""
    weights, stats = [], []
    for row in records:
        for key in ("stats", "adapter"):
            if digest(fit / row[key]) != row[key + "_sha256"]:
                raise ValueError(f"Changed {key} for {row['id']}")
        factors = load_adapter(fit / row["adapter"], schema)
        for name in common.keys() - {HEAD}:
            if any(
                not torch.equal(a, b)
                for a, b in zip(common[name], factors[name], strict=True)
            ):
                raise ValueError(f"{row['id']} changed {name}")
        a, b = factors[HEAD]
        weights.append(torch.cat((a, b.T), 1))
        stats.append(load_file(fit / row["stats"]))
    batch = {k: torch.stack([s[k] for s in stats]).to(device) for k in stats[0]}
    return torch.stack(weights).to(device), batch


def action_update(weights):
    a, bt = weights.split((720, 32), -1)
    return bt.mT @ a


def movement(stats, updates, source, std):
    """Exact cached single-draw MSE per setting with source features, in rad².

    For a changed action projection D, the standardized residual is Y - X Dᵀ.
    This is the batched equivalent of synthetic_fit.angle_mse, including YᵀY.
    """
    d = (updates[:, :6].double() - source[:6].double()).mT
    sse = stats["yty"] + (d * (stats["gram"] @ d - 2 * stats["cross"])).sum(1)
    return (sse * std.square()).mean(1) / stats["count"]


def inverse_write(value):
    """Invert the writer's x + 0.1 tanh(x) before solving for its parameters."""
    raw = value
    for _ in range(8):
        raw = value - 0.1 * raw.tanh()
    return raw


@torch.no_grad()
def fit_writers(net, text, noise, common, heads, gains):
    """Fit the existing decoder in place. No reference adapter is used at inference."""
    # Every specialist has exactly the same first 36 updates. Fit a common code
    # direction per layer, retaining the parent's variation along that direction.
    # write() normalizes it. A sign flip in both A and B leaves B @ A unchanged.
    codes = net.codes(text, noise)
    scales = net.scales.exp() * gains
    for j, target in enumerate(common):
        axis = F.normalize(codes[:, j, :-1].mean(0), dim=0)
        projection = net.code[j, :, :-1]
        projection.copy_((projection @ axis)[:, None] * axis)
        net.code[j, :, -1].zero_()
        writer = net.writers[j].weight
        desired = inverse_write(target.flatten() / scales[j])
        writer.add_((desired - writer @ axis)[:, None] * axis)

    # The 37th layer varies. Start joint tuning with a regularized fit of the
    # aligned training factors to v3's newly decoded text features.
    net.code[-1, :, -1].zero_()
    z = F.normalize(net.codes(text, noise)[:, -1, :-1], dim=1)
    raw = inverse_write((align(heads.cpu()).to(heads) @ heads).flatten(1) / scales[-1])
    writer = net.writers[-1].weight
    system = z.T @ z + 0.01 * torch.eye(z.size(1), device=z.device)
    writer.add_(torch.linalg.solve(system, z.T @ (raw - z @ writer.T)).T)


@dataclass
class EarlyStopping:
    """Count eligible checks since the last cumulative 0.1% validation gain."""

    patience: int = 8
    min_relative_improvement: float = 0.001
    reference: float = float("inf")
    waiting: int = 0

    def observe(self, score):
        threshold = self.reference * (1 - self.min_relative_improvement)
        if score < self.reference and score <= threshold:
            self.reference = score
            self.waiting = 0
        else:
            self.waiting += 1
        return self.waiting >= self.patience


def optimize(net, saved, train, val, hints, common, source, std, out, steps, interval):
    start = time.monotonic()
    text, heads, stats = train
    vtext, _, vstats = val
    noise = fixed_noise(net, len(text), saved["seed"]).to(text)
    vnoise = fixed_noise(net, len(vtext), saved["seed"]).to(text)
    gains = saved["calibration"]["gain"].sqrt().to(text)
    fit_writers(net, hints, noise, common, heads, gains)
    core = [p for k, p in net.named_parameters() if not k.startswith("writers.")]
    opt = torch.optim.Adam(
        [
            {"params": core, "lr": 0.00003},
            {"params": net.writers[-1].parameters(), "lr": 0.003},
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    truth = action_update(heads)
    energy = truth.square().sum((1, 2)).clamp_min(1e-20)
    best, best_step = float("inf"), None
    stopping = EarlyStopping()

    def predict(vectors, z):
        code = net.codes(vectors, z)
        return action_update(net.write(-1, code[:, -1]) * gains[-1])

    def save(name):
        torch.save(dict(saved, state=net.state_dict(), step=step), out / name)

    for step in range(steps + 1):
        hinted = step <= HINT_STEPS
        eligible = step >= HINT_STEPS + interval
        if step:
            net.train()
            opt.zero_grad(set_to_none=True)
            update = predict(hints if hinted else text, noise)
            angle = movement(stats, update, source, std).mean()
            distance = (update - truth).square().sum((1, 2)) / energy
            loss = 1000 * angle + distance.mean()
            loss.backward()
            # Only the action code varies across these specialists. Preserve the
            # fitted common directions while training the recurrent network.
            net.code.grad[:-1].zero_()
            torch.nn.utils.clip_grad_norm_(core, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
        if step % interval and step != steps:
            continue
        net.eval()
        with torch.no_grad():
            errors = movement(stats, predict(text, noise), source, std)
            score = movement(vstats, predict(vtext, vnoise), source, std).mean().item()
            hint_error = (
                movement(stats, predict(hints, noise), source, std).mean().item()
                if hinted
                else None
            )
        # Keep every absolute best, even when the gain is too small to reset patience.
        if eligible and score < best:
            best, best_step = score, step
            save("best.pt")
        stop_reason = "max_steps" if step == steps else None
        if eligible and stopping.observe(score) and step < steps:
            stop_reason = "patience"
        line = json.dumps(
            {
                "step": step,
                "phase": "hinted" if hinted else "description",
                "eligible": eligible,
                "waiting": stopping.waiting,
                "stop_reason": stop_reason,
                "hinted_train_mse_rad2": hint_error,
                "seconds": round(time.monotonic() - start, 2),
                "train_mse_rad2": errors.mean().item(),
                "val_mse_rad2": score,
                "best_step": best_step,
            },
            allow_nan=False,
        )
        print(line, flush=True)
        with (out / "curve.jsonl").open("a") as log:
            print(line, file=log)
        if stop_reason:
            break
    save("last.pt")
    return best_step, best


@torch.no_grad()
def direct(model, vector):
    """One description at a time, following demo.generate(..., direct=True)."""
    net, saved = model
    layers = net(vector[None], fixed_noise(net, 1, saved["seed"]))
    return calibrate_output(layers, vector, saved, net.schema)


@torch.no_grad()
def compare(parent, out, fit, data, common, std):
    """Report exported matrix errors separately from the fixed-feature angle measure."""
    original, continued = load(parent), load(out / "best.pt")
    schema = original[0].schema
    reference = stack_weights([common], schema)
    source = action_update(reference[-1])[0]
    scores = {}
    for split, (records, text) in data.items():
        heads, stats = read_split(fit, records, common, schema, "cpu")
        controls = wrong_indices(records)
        scores[split] = {}
        for method in ("original_v3", "continued", "wrong_description", "specialist"):
            errors, updates, examples = [], [], []
            for i, row in enumerate(records):
                # Rotate within the split to give a different task family. Only
                # generator input changes, never the command or rollout setting.
                wrong = method == "wrong_description"
                j = controls[i] if wrong else i
                if method == "specialist":
                    layers = [*reference[:-1], heads[i : i + 1]]
                else:
                    model = original if method == "original_v3" else continued
                    layers = direct(model, text[j])
                target = [*reference[:-1], heads[i : i + 1]]
                errors.append(
                    torch.stack(
                        [
                            comparison(x, y, layer)[0, 0]
                            for x, y, layer in zip(
                                layers, target, schema.layers, strict=True
                            )
                        ]
                    )
                )
                updates.append(action_update(layers[-1])[0])
                example = {"id": row["id"], "description_id": records[j]["id"]}
                if split != "train":
                    path = out / "comparison" / method / (row["id"] + ".safetensors")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if method == "specialist":
                        shutil.copyfile(fit / row["adapter"], path)
                    else:
                        save_adapter(
                            path, pairs([w[0] for w in layers], schema), schema=schema
                        )
                    example["adapter_sha256"] = digest(path)
                examples.append(example)
            errors = torch.stack(errors)
            angle = movement(stats, torch.stack(updates), source, std)
            if (
                method in ("continued", "wrong_description")
                and errors[:, :-1].max() > 1e-8
            ):
                raise ValueError(
                    "Generated common layers differ from the fitted policy"
                )
            for example, err, mse in zip(examples, errors, angle, strict=True):
                example.update(
                    common_relative_sq=err[:-1].mean().item(),
                    action_relative_sq=err[-1].item(),
                    cached_mse_rad2=mse.item(),
                )
            summary = {
                "common_relative_sq": errors[:, :-1].mean().item(),
                "action_relative_sq": errors[:, -1].mean().item(),
                "cached_mse_rad2": angle.mean().item(),
            }
            print(split, method, summary, flush=True)
            scores[split][method] = dict(summary, examples=examples)
    return scores


def train(
    parent,
    tasks,
    cache,
    fit,
    out,
    source,
    profile,
    device,
    steps,
    interval,
    simulation_tasks,
    hints,
):
    if steps > MAX_STEPS:
        raise ValueError(f"Maximum training length is {MAX_STEPS} epochs")
    if digest(parent) != PARENT:
        raise ValueError(f"Wrong SHA-256 for {parent}")
    dataset = {d.tasks: d for d in (PILOT, EXPANDED)}.get(digest(tasks))
    if dataset is None:
        raise ValueError(f"Wrong SHA-256 for {tasks}")
    for path, sha in (
        (simulation_tasks, dataset.scenes),
        (cache, dataset.vectors),
        (hints, dataset.hints),
        (source, SOURCE),
        (profile, PROFILE),
    ):
        if digest(path) != sha:
            raise ValueError(f"Wrong SHA-256 for {path}")
    if interval < 1 or steps < HINT_STEPS + interval:
        raise ValueError("Need a full validation interval after removing hints")
    torch.manual_seed(17)
    net, saved = load(parent)
    bundle = torch.load(cache, map_location="cpu", weights_only=True)
    manifest = fit / "manifest.jsonl"
    scenes = rows(simulation_tasks)
    records = verify(rows(manifest), rows(tasks), bundle, scenes, dataset.episodes)
    hint_text = training_hints(
        torch.load(hints, map_location="cpu", weights_only=True), scenes
    )
    vectors = bundle["vectors"]
    # v3 calibrated novel prompts, bypassing gains for its original training
    # descriptions only. All of these new vectors take the calibrated path.
    if (F.normalize(vectors) @ saved["calibration"]["train_text"].T).max() >= 0.99999:
        raise ValueError("A new description matches a v3 training description")
    data = {}
    for split in ("train", "val", "test"):
        indices = [i for i, t in enumerate(records) if t["split"] == split]
        data[split] = [records[i] for i in indices], vectors[indices]
    common = load_adapter(source, net.schema)
    reference = stack_weights([common], net.schema)
    teacher = action_update(reference[-1])[0]
    std = torch.tensor(Profile.load(profile).action_std, dtype=torch.float32).double()

    def batch(split):
        records, text = data[split]
        return text.to(device), *read_split(fit, records, common, net.schema, device)

    train_records, text = data["train"]
    del saved["state"]
    saved.update(
        parent_sha256=PARENT,
        tasks_sha256=dataset.tasks,
        simulation_tasks_sha256=dataset.scenes,
        text_sha256=dataset.vectors,
        hints_sha256=dataset.hints,
        episodes_per_setting=dataset.episodes,
        hint_steps=HINT_STEPS,
        fit_manifest_sha256=digest(manifest),
        source_sha256=SOURCE,
        profile_sha256=PROFILE,
        ids=saved["ids"] + [r["id"] for r in train_records],
        inputs={
            **saved["inputs"],
            **{r["id"]: r["adapter_sha256"] for r in train_records},
        },
        embeddings=torch.cat((saved["embeddings"], text)),
        selection_metric="val_mse_rad2",
        synthetic_validation=[r["id"] for r in data["val"][0]],
    )
    out.mkdir(parents=True, exist_ok=False)
    best_step, best = optimize(
        net.to(device),
        saved,
        batch("train"),
        batch("val"),
        hint_text.to(device),
        [w.to(device) for w in reference[:-1]],
        teacher.to(device),
        std.to(device),
        out,
        steps,
        interval,
    )
    final = rows(out / "curve.jsonl")[-1]
    scores = compare(parent, out, fit, data, common, std)
    result = {
        "parent_sha256": PARENT,
        "episodes_per_setting": dataset.episodes,
        "training_settings": len(train_records),
        "hint_steps": HINT_STEPS,
        "description_steps": final["step"] - HINT_STEPS,
        "max_steps": steps,
        "stop_reason": final["stop_reason"],
        "patience": EarlyStopping.patience,
        "min_relative_improvement": EarlyStopping.min_relative_improvement,
        "validation_interval": interval,
        "curve_definition": (
            "Step 0 is the initial writer fit. The hinted phase trains on detailed "
            "scene descriptions. train_mse_rad2 and val_mse_rad2 always use plain "
            "capability descriptions. Only hinted_train_mse_rad2 uses scene details. "
            "All three report mean squared joint errors on the cached source features. "
            "Checkpoint selection starts after a full interval without hints. "
            "Every new minimum is saved. Only a cumulative 0.1% validation gain "
            "resets the count of checks without meaningful improvement."
        ),
        "cached_mse_rad2_definition": (
            "Single-draw error on recorded observations using only the exported action "
            "projection and the fixed source features. For original_v3 this isolates "
            "the head and does not include its changes to the other 36 layers. "
            "Use the paired fresh rollouts for complete-policy errors and successes."
        ),
        "best_sha256": digest(out / "best.pt"),
        "last_sha256": digest(out / "last.pt"),
        "steps": final["step"],
        "best_step": best_step,
        "best_val_mse_rad2": best,
        "scores": scores,
    }
    (out / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "tasks", "cache", "fit", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--simulation-tasks", type=Path, required=True)
    parser.add_argument("--hints", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--profile", type=Path, default=PROFILE_PATH)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument(
        "--steps",
        type=int,
        default=MAX_STEPS,
        help="Maximum full-batch epochs (default 3600). Use 600 for the earlier schedule.",
    )
    parser.add_argument("--interval", type=int, default=25)
    torch.set_num_threads(4)
    train(**vars(parser.parse_args()))
