"""Train or sample the direct, behavior-supervised SmolVLA generator."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .adapters import AdapterSchema, save_adapter, delta_loss
from .behavior import ActionLoss
from .calibration import calibrate_output, fit_gain, statistics
from .direct import DirectGenerator, WeightEncoder, sketch
from .layer_generator import align, pairs
from .sim_fit import SOURCE
from .study import digest, embed, fixed_noise, read_weights, rows
from .text import TextConfig


def polish(net, weights, predicted, sim, ids, action, behavior):
    sizes = [w.square().mean((1, 2)).clamp_min(1e-10) for w in weights]
    last = len(weights) - 1
    # Tune each direct writer on both simulator trajectories. The upstream
    # representation stays fixed to retain the public task predictions.
    for j, writer in enumerate(net.writers):
        target = weights[j][sim]
        size = sizes[j][sim]
        opt = torch.optim.SGD(writer.parameters(), lr=0.32)
        for _ in range(180 if j == last else 6):
            opt.zero_grad(set_to_none=True)
            y = net.write(j, predicted[sim, j])
            loss = ((y - target).square().sum((1, 2)) / size).mean()
            if j == last:
                aa, bt = y.split((720, 32), dim=-1)
                rad = torch.stack(
                    [action(ids[idx], bt[k].T @ aa[k]) for k, idx in enumerate(sim)]
                ).mean()
                loss = loss + behavior * 0.00002 * rad * y[0].numel()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                writer.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()


def fit(data, stats, out, cache=None, warm=520, steps=110, behavior=40.0, seed=17):
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    def report(**kw):
        line = json.dumps(
            dict(seconds=round(time.monotonic() - start, 2), **kw), allow_nan=False
        )
        print(line, flush=True)
        with (out / "train.jsonl").open("a") as log:
            print(line, file=log)

    schema = AdapterSchema.from_dict(json.loads((data / "schema.json").read_text()))
    records = [r for r in rows(data / "manifest.jsonl") if r["split"] == "train"]
    ids = [r["id"] for r in records]
    sim = [ids.index("sim-hold"), ids.index("sim-place")]
    config = TextConfig(representation="pooled")
    if cache:
        bundle = torch.load(cache, map_location="cpu", weights_only=True)
        if bundle["ids"] != ids:
            raise ValueError("Embedding order mismatch")
        text = bundle["text"]
    else:
        text = embed(records, config)
    weights = read_weights(data, records, schema)
    action = ActionLoss(
        stats, data / "adapters" / f"{SOURCE}.safetensors", stats / "profile.json"
    )
    x, scales, similarity = sketch(weights, schema)
    encoder = WeightEncoder(len(weights))
    opt = torch.optim.AdamW(encoder.parameters(), lr=0.004)
    for step in range(240):
        loss = encoder.objective(x, similarity)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        plan, codes = encoder(x)
        a, b = sim
        report(
            stage="encoder",
            objective=loss.item(),
            shared_layer_diff=float((codes[a, :-1] - codes[b, :-1]).abs().max()),
            action_distance=float((codes[a, -1] - codes[b, -1]).norm()),
            sim_cosine=float(F.cosine_similarity(plan[a], plan[b], dim=0)),
            target_cosine=float(
                (0.75 * similarity.mean(0) + 0.25 * similarity[-1])[a, b]
            ),
        )
        torch.save(
            dict(
                state=encoder.state_dict(),
                scales=scales,
                plan=plan,
                codes=codes,
                ids=ids,
            ),
            out / "encoder.pt",
        )
    net = DirectGenerator(schema)
    net.center.copy_(text.mean(0, keepdim=True))
    net.scales.copy_(scales)
    noise = fixed_noise(net, len(ids), seed)
    cond = net.condition(text)
    core = [v for k, v in net.named_parameters() if not k.startswith("writers.")]
    opt = torch.optim.AdamW(core, lr=0.003)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, warm, eta_min=0.00015)
    for i in range(warm):
        denoise = net.planner.objective(plan, cond)
        z = net.planner.sample(cond, noise)
        code = net.decode(z)
        err = (code - codes).square()
        loss = (
            denoise
            + 0.5 * F.mse_loss(z, plan)
            + err.mean()
            + err[sim].mean()
            + err[sim, -1].mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core, 2.0)
        opt.step()
        decay.step()
        if (i + 1) % 130 == 0 or i + 1 == warm:
            report(
                stage="plan", step=i + 1, objective=loss.item(), codes=err.mean().item()
            )
    with torch.no_grad():
        predicted = net.codes(text, noise)
        weights = [align(w) @ w for w in weights]
    # Train the large writers with the actual generated prefixes. Share gradients
    # across all examples without a linear solve or any per-prompt residuals.
    sizes = [w.square().mean((1, 2)).clamp_min(1e-10) for w in weights]
    last = len(weights) - 1

    def motion(w):
        aa, bt = w.split((720, 32), dim=-1)
        return torch.stack([action(ids[j], bt[j].T @ aa[j]) for j in sim]).mean()

    def diagnostics(step):
        with torch.no_grad():
            y = [net.write(j, predicted[:, j]) for j in range(len(weights))]
            score = delta_loss(
                pairs(y, schema), pairs(weights, schema), reduction="none"
            )
            report(
                stage="write",
                step=step,
                movement_excess=motion(y[-1]).item(),
                weight_mse=score.mean().item(),
                sim=score[sim].mean().item(),
            )

    diagnostics(0)
    # Work in layer blocks to keep optimizer state small on the hosted CPU.
    for offset in range(0, len(weights), 5):
        group = list(range(offset, min(offset + 5, len(weights))))
        opt = torch.optim.Adam([net.writers[j].weight for j in group], lr=0.11)
        count = steps if last not in group else steps * 3
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, count, eta_min=0.001)
        for i in range(count):
            opt.zero_grad(set_to_none=True)
            total = 0
            for j in group:
                y = net.write(j, predicted[:, j])
                distance = (y - weights[j]).square().mean((1, 2)) / sizes[j]
                # The two sim rows are also the only rows with observed behavior.
                total = total + distance.mean() + 8 * distance[sim].mean()
                if j == last:
                    total = total + behavior * motion(y)
            total.backward()
            opt.step()
            decay.step()
        report(stage="block", layers=group, objective=total.item())
    diagnostics(steps)
    # Short differentiable rollout links movement supervision back to the
    # planner and recurrent decoder as well as the final projection.
    opt = torch.optim.Adam(
        [
            {"params": core, "lr": 0.00001},
            {"params": [net.writers[last].weight], "lr": 0.001},
        ]
    )
    for i in range(60):
        opt.zero_grad(set_to_none=True)
        code = net.codes(text, noise)
        y = net.write(last, code[:, last])
        movement = motion(y)
        recon = (y - weights[last]).square().mean((1, 2)) / sizes[last]
        loss = (
            (code - predicted).square().mean() * 5
            + 0.05 * recon.mean()
            + recon[sim].mean()
            + behavior * movement
        )
        if i == 0:
            g = torch.autograd.grad(
                movement,
                (net.planner.out[-1].weight, net.code, net.writers[last].weight),
                retain_graph=True,
            )
            report(stage="action_gradients", norms=[val.norm().item() for val in g])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core, 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        predicted = net.codes(text, noise)
    diagnostics(steps + 60)
    polish(net, weights, predicted, sim, ids, action, behavior)
    diagnostics(steps + 240)
    saved = dict(
        schema=schema.to_dict(),
        text=asdict(config),
        seed=seed,
        ids=ids,
        embeddings=text,
        state=net.state_dict(),
        manifest=digest(data / "manifest.jsonl"),
        inputs={r["id"]: digest(data / r["adapter"]) for r in records},
    )
    torch.save(saved, out / "generator.pt")
    report(stage="saved", sha256=digest(out / "generator.pt"))


@torch.no_grad()
def calibrate(path, data, output):
    net, saved = load(path)
    val = [r for r in rows(data / "manifest.jsonl") if r["split"] == "val"]
    if set(r["id"] for r in val).intersection(saved["ids"]):
        raise ValueError("Overlapping validation set")
    text = embed(val, TextConfig(**saved["text"]))
    raw = net(text, fixed_noise(net, len(val), saved["seed"]))
    targets = read_weights(data, val, net.schema)
    stats = statistics(raw, targets, net.schema)
    gain = fit_gain(stats, "layer")
    saved["calibration"] = dict(
        mode="layer", gain=gain, train_text=F.normalize(saved["embeddings"], dim=1)
    )
    saved["validation"] = [r["id"] for r in val]
    if output.exists():
        raise FileExistsError(output)
    torch.save(saved, output)


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = DirectGenerator(AdapterSchema.from_dict(saved["schema"]))
    model.load_state_dict(saved["state"])
    return model.eval(), saved


@torch.no_grad()
def generate(path, description, output, direct=False):
    net, saved = load(path)
    text = embed([{"capability_description": description}], TextConfig(**saved["text"]))
    generate_embedded(net, saved, text, output, direct)


@torch.no_grad()
def generate_embedded(net, saved, text, output, direct=False):
    """Use the same prompt vector for desktop scene selection and generation."""
    if not direct:
        scores = F.cosine_similarity(saved["embeddings"], text)
        index = int(scores.argmax())
        text = saved["embeddings"][index : index + 1]
        print(
            json.dumps(
                dict(matched_task=saved["ids"][index], similarity=scores[index].item())
            )
        )
    result = net(text, fixed_noise(net, 1, saved["seed"]))
    result = calibrate_output(result, text[0], saved, net.schema)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_adapter(output, pairs([x[0] for x in result], net.schema), schema=net.schema)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    for opt in ["data", "stats", "out"]:
        t.add_argument(opt, type=Path)
    t.add_argument("--cache", type=Path)
    t.add_argument("--steps", type=int, default=110)
    t.add_argument("--warm", type=int, default=520)
    t.add_argument("--behavior", type=float, default=40.0)
    c = sub.add_parser("calibrate")
    for opt in ["path", "data", "output"]:
        c.add_argument(opt, type=Path)
    g = sub.add_parser("generate")
    g.add_argument("path", type=Path)
    g.add_argument("--description", required=True)
    g.add_argument("--output", type=Path, required=True)
    g.add_argument("--direct", action="store_true")
    args = vars(p.parse_args())
    torch.set_num_threads(4)
    {"train": fit, "calibrate": calibrate, "generate": generate}[args.pop("mode")](
        **args
    )


if __name__ == "__main__":
    main()
