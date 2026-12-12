"""Train a denoiser for the finite set of plans fitted by the all-known model."""

import argparse
import json
from pathlib import Path
import torch

from .layer_generator import EmpiricalPlanDiffusion, Generator
from .study import fixed_noise


def fit(checkpoint, output, steps=1500):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    width = saved["width"]
    vectors = saved["known"]["embeddings"]
    if len(vectors) != width:
        raise ValueError("Use the full-width all-known checkpoint")
    torch.manual_seed(saved["seed"])
    model = Generator(vectors.size(1), width, len(saved["schema"]["layers"]))
    model.load_state_dict(saved["state"])
    model.requires_grad_(False)
    text = model.condition(vectors)
    plans = model.planner.sample(text, fixed_noise(model, len(text), saved["seed"]))
    model.planner = EmpiricalPlanDiffusion(vectors.size(1), width)
    model.planner.plans.copy_(plans)
    opt = torch.optim.AdamW(model.planner.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00004)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model.planner.objective(plans, text)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.planner.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (i + 1) % 100 == 0 or i+1 == steps:
            with torch.no_grad():
                sampled = model.planner.sample(text, fixed_noise(model, len(text), saved["seed"]))
                print(json.dumps(dict(step=i+1, objective=loss.item(),
                                      known_plan_mse=(sampled-plans).square().mean().item())), flush=True)
    saved.update(state=model.state_dict(), empirical_plans=True, prior_steps=steps)
    torch.save(saved, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.checkpoint, args.output)
