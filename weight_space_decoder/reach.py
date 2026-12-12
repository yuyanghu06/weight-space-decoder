"""One optional end-to-end update on the shared first view of two simulated skills."""

import argparse
import json
from pathlib import Path

import torch

from .behavior import SmolVLAActionLoss
from .demo import calibrate_output, fixed_noise, load, pairs


def tune(checkpoint: Path, output: Path, loss: SmolVLAActionLoss):
    """Follow the joint-error gradient through the policy and all direct writers."""
    output.mkdir(parents=True, exist_ok=True)
    if (output / "generator.pt").exists():
        raise FileExistsError(output / "generator.pt")
    net, saved = load(checkpoint)
    net.requires_grad_(False)
    net.writers.requires_grad_(True)
    names = ("sim-place", "sim-hold")
    vectors = {n: saved["embeddings"][saved["ids"].index(n)] for n in names}
    writers = [w.weight for w in net.writers]
    start = [w.detach().clone() for w in writers]

    def predict(name):
        text = vectors[name]
        layers = net(text[None], fixed_noise(net, 1, saved["seed"]))
        layers = calibrate_output(layers, text, saved, net.schema)
        return pairs([x[0] for x in layers], net.schema)

    before, factor_grads = {}, {}
    for name in names:
        factors = predict(name)
        tensors = [v for pair in factors.values() for v in pair]
        for t in tensors:
            t.retain_grad()
        score = loss(factors)
        before[name] = score.item()
        # Accumulate the gradient of the mean without holding two policy graphs.
        (score / len(names)).backward()
        factor_grads[name] = [t.grad.norm().item() for t in tensors]
        print(
            name, score.item(), "factor gradients", len(factor_grads[name]), flush=True
        )
        del factors, tensors, score
    norms = torch.stack([w.grad.norm() for w in writers])
    grads = torch.tensor(list(factor_grads.values()))
    if not (
        torch.isfinite(grads).all()
        and (grads > 0).all()
        and torch.isfinite(norms).all()
        and (norms > 0).all()
    ):
        raise RuntimeError("Missing, zero or nonfinite gradient")
    direction = [w.grad / norms.norm() for w in writers]

    @torch.no_grad()
    def move(step):
        for w, base, grad in zip(writers, start, direction, strict=True):
            w.copy_(base - step * grad)

    trials = []
    best = {"step": 0.0, "per_task": before, "mean_rad2": sum(before.values()) / 2}
    trials.append(best)
    with torch.no_grad():
        for step in (0.001, 0.003, 0.008, 0.015):
            move(step)
            values = {name: loss(predict(name)).item() for name in names}
            row = {
                "step": step,
                "per_task": values,
                "mean_rad2": sum(values.values()) / 2,
            }
            print(row, flush=True)
            trials.append(row)
            if row["mean_rad2"] < best["mean_rad2"]:
                best = row
    move(best["step"])
    changed = [
        (w.detach() - base).norm().item()
        for w, base in zip(writers, start, strict=True)
    ]
    report = dict(
        checkpoint=str(checkpoint),
        trials=trials,
        selected=best,
        factor_grad_norms=factor_grads,
        writer_grad_norms=norms.tolist(),
        writer_change_norms=changed,
    )
    (output / "reach.json").write_text(json.dumps(report, indent=2) + "\n")
    if min(changed) <= 0:
        raise RuntimeError("No improving update changed every writer")
    saved["state"] = net.state_dict()
    torch.save(saved, output / "generator.pt")
    print("selected", best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    loss = SmolVLAActionLoss(
        Path("examples/simulation-profile.json"),
        Path(".runs/so101/demo.json"),
        Path(".runs/so101/red-wrist.png"),
    )
    tune(args.checkpoint, args.output, loss)


if __name__ == "__main__":
    main()
