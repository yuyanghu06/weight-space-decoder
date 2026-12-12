"""Train and use the CPU layer generator. Test examples are read only by score."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .adapters import AdapterSchema, delta_loss, load_adapter, save_adapter
from .calibration import calibrate_output
from .data import read_manifest
from .layer_generator import EmpiricalPlanDiffusion, Generator, build_basis, expand, fit_space, pairs, stack_weights
from .text import PromptEncoder, TextConfig


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_weights(data, records, schema):
    return stack_weights([load_adapter(data / r["adapter"], schema) for r in records], schema)


def embed(records, config):
    encoder = PromptEncoder(config, torch.device("cpu"))
    text = [r["capability_description"] for r in records]
    return torch.cat([encoder(text[i:i+8])[0][:, 0] for i in range(0, len(text), 8)])


def fixed_noise(model, count, seed):
    return torch.randn(1, model.planner.width, generator=torch.Generator().manual_seed(seed)).expand(count, -1)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def train(data, output, *, rotate=True, width=None, warm=900, joint=300, seed=17, all_known=False):
    torch.manual_seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    schema = AdapterSchema.from_dict(json.loads((data / "schema.json").read_text()))
    read_manifest(data / "manifest.jsonl")
    records = rows(data / "manifest.jsonl")
    training, validation = ([r for r in records if r["split"] == split] for split in ("train", "val"))
    config = TextConfig(representation="pooled")
    if all_known:
        if validation:
            raise ValueError("Make a separate training-only manifest for the all-known model")
        all_text = embed(training, config)
    else:
        if not validation:
            raise ValueError("Include validation examples when comparing models")
        all_text = torch.cat((embed(training, config), embed(validation, config)))
    n = len(training)
    text, val_text = all_text[:n], all_text[n:]
    weights = read_weights(data, training, schema)
    val = read_weights(data, validation, schema) if validation else None
    plan, coords, transform = fit_space(weights, rotate, width)
    basis = build_basis(weights, transform)
    model = Generator(text.size(1), plan.size(1), len(basis))
    model.center.copy_(text.mean(0, keepdim=True))
    params = {"schema": schema.to_dict(), "text": asdict(config), "width": plan.size(1),
              "seed": seed, "rotate": rotate, "train": [r["id"] for r in training],
              "validation": [r["id"] for r in validation],
              "inputs": {r["adapter"]: digest(data / r["adapter"]) for r in training},
              "manifest_sha256": digest(data / "manifest.jsonl")}
    if all_known:
        params["known"] = {"descriptions": [r["capability_description"] for r in training],
                           "groups": [r["group"] for r in training], "embeddings": text}
    torch.save(transform, output / "transform.pt")
    params["transform_sha256"] = digest(output / "transform.pt")
    log = (output / "epochs.jsonl").open("x")

    def report(**record):
        line = json.dumps(record, allow_nan=False)
        print(line, file=log, flush=True)
        print(line, flush=True)

    def error(predicted, targets):
        return delta_loss(pairs(expand(predicted, basis, schema), schema), pairs(targets, schema))

    best = math.inf

    @torch.no_grad()
    def check(stage, step, loss):
        nonlocal best
        predicted = model(all_text, fixed_noise(model, len(all_text), seed))
        train_error = float(error(predicted[:n], weights))
        val_error = float(error(predicted[n:], val)) if val is not None else None
        # Require learning the observed tasks before considering a checkpoint.
        eligible = train_error < .05 or (stage == "joint" and step == joint and best == math.inf)
        record = dict(stage=stage, step=step, objective=float(loss.detach()), train=train_error, val=val_error)
        if stage == "joint" and step == joint:
            torch.save(dict(params, state=model.state_dict(), record=record), output / "last.pt")
        if val_error is not None and eligible and val_error < best:
            best = val_error
            torch.save(dict(params, state=model.state_dict(), record=record), output / "best.pt")
        report(**record, eligible=eligible)

    report(stage="space", examples=n, val_examples=len(validation), width=plan.size(1),
           reconstruction=float(error(coords, weights)), rotate=rotate)
    # Independent objectives. No gradient runs from reference plans into the planner.
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, warm, eta_min=.00015)
    for i in range(1, warm + 1):
        opt.zero_grad(set_to_none=True)
        decoding = F.mse_loss(model.decoder(plan), coords)
        denoising = model.planner.objective(plan, model.condition(text))
        loss = decoding + denoising
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        schedule.step()
        if i == warm or i % 100 == 0:
            check("warm", i, loss)

    opt = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, joint, eta_min=.000001)
    for i in range(1, joint + 1):
        opt.zero_grad(set_to_none=True)
        # Rotate through subsets of layers for update supervision. Every rollout
        # still runs the full causal sequence. B @ A is compared at its true scale.
        selected = torch.randperm(n)[:min(10, n)]
        noise = (fixed_noise(model, len(selected), seed) if i % 2 or i > .8 * joint
                 else torch.randn_like(plan[selected]))
        decoded = model(text[selected], noise)
        indices = list(range((i - 1) % 4, len(basis), 4)) or [0]
        subset = AdapterSchema(schema.base_model, schema.base_revision, tuple(schema.layers[j] for j in indices))
        preds = expand(decoded[:, indices], [basis[j] for j in indices], subset)
        updates = delta_loss(pairs(preds, subset), pairs([weights[j][selected] for j in indices], subset))
        if i == 1:
            g1, g2 = torch.autograd.grad(updates, (model.planner.out[-1].weight, model.decoder.head),
                                         retain_graph=True)
            report(stage="gradient", diffusion=g1.norm().item(), decoder=g2.norm().item())
        loss = updates + .25 * F.mse_loss(decoded, coords[selected])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == joint or i % 50 == 0:
            check("joint", i, loss)
    # Also fit a high-fidelity operating point for the known tasks. At each
    # layer, solve for the smallest output-head correction on the actual
    # generated prefix, then advance the recurrent cell using the corrected head.
    with torch.no_grad():
        z = model.planner.sample(model.condition(text), fixed_noise(model, n, seed))
        model.decoder.refine(z, coords)
        check("refined", 1, F.mse_loss(model.decoder(z), coords))
        torch.save(dict(params, state=model.state_dict(), record={"stage": "refined"}), output / "refined.pt")
    log.close()
    return params


def assemble(checkpoint: Path, data: Path, destination: Path):
    """Restore the large output matrices from the exact, hashed training rows."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    schema = AdapterSchema.from_dict(state["schema"])
    if digest(data / "manifest.jsonl") != state["manifest_sha256"]:
        raise ValueError("Training manifest changed")
    training = [r for r in rows(data / "manifest.jsonl") if r["split"] == "train"]
    if [r["id"] for r in training] != state["train"] or any(
            digest(data / name) != expected for name, expected in state["inputs"].items()):
        raise ValueError("Training adapters changed")
    if digest(checkpoint.parent / "transform.pt") != state["transform_sha256"]:
        raise ValueError("Weight transform changed")
    transform = torch.load(checkpoint.parent / "transform.pt", map_location="cpu", weights_only=True)
    state["basis"] = build_basis(read_weights(data, training, schema), transform)
    torch.save(state, destination)


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    schema = AdapterSchema.from_dict(saved["schema"])
    config = TextConfig(**saved["text"])
    model = Generator(config.embedding_dim, saved["width"], len(schema.layers))
    if saved.get("empirical_plans"):
        model.planner = EmpiricalPlanDiffusion(config.embedding_dim, saved["width"])
    model.load_state_dict(saved["state"])
    return model.eval(), saved["basis"], schema, config, saved


@torch.no_grad()
def generate(path, records, output, seed=17, steps=8, match_known=False, fp16=False):
    model, basis, schema, config, saved = load(path)
    text = embed(records, config)
    if match_known:
        if "known" not in saved:
            raise ValueError("Matching requires an all-known generator")
        known = saved["known"]
        scores = F.normalize(text) @ F.normalize(known["embeddings"]).T
        similarity, indices = scores.max(dim=1)
        text = known["embeddings"][indices]
        for row, index, score in zip(records, indices.tolist(), similarity.tolist()):
            print(json.dumps(dict(request=row["id"], matched_task=saved["train"][index],
                                  similarity=score, description=known["descriptions"][index])))
    # Use the same initial noise for each requested policy.
    for row, vector in zip(records, text):
        coords = model(vector[None], fixed_noise(model, 1, seed), steps)
        decoded = calibrate_output(expand(coords, basis, schema), vector, saved, schema)
        factors = pairs([x[0].half() if fp16 else x[0] for x in decoded], schema)
        save_adapter(output / (row["id"] + ".safetensors"), factors, schema=schema)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("data", type=Path)
    trainer.add_argument("output", type=Path)
    trainer.add_argument("--unaligned", action="store_true")
    trainer.add_argument("--all-known", action="store_true",
                         help="fit a separate catalog on all rows after evaluation, with no validation claim")
    trainer.add_argument("--width", type=int)
    trainer.add_argument("--warm", type=int, default=900)
    trainer.add_argument("--joint", type=int, default=300)
    pack = commands.add_parser("assemble")
    pack.add_argument("checkpoint", type=Path)
    pack.add_argument("data", type=Path)
    pack.add_argument("output", type=Path)
    gen = commands.add_parser("generate")
    gen.add_argument("generator", type=Path)
    gen.add_argument("--description", required=True)
    gen.add_argument("--match-known", action="store_true",
                     help="first match the text to a known policy description and show the selected task")
    gen.add_argument("--seed", type=int, default=17)
    gen.add_argument("--steps", type=int, default=8)
    gen.add_argument("--fp16", action="store_true", help="store each LoRA factor in half precision")
    gen.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.command == "train":
        train(args.data, args.output, rotate=not args.unaligned, width=args.width, warm=args.warm, joint=args.joint, all_known=args.all_known)
    elif args.command == "assemble":
        assemble(args.checkpoint, args.data, args.output)
    elif args.command == "generate":
        if args.output.suffix != ".safetensors" or args.output.exists():
            raise ValueError("Choose a fresh .safetensors file")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        generate(args.generator, [{"id": args.output.stem, "capability_description": args.description}],
                 args.output.parent, args.seed, args.steps, args.match_known, args.fp16)


if __name__ == "__main__":
    main()
