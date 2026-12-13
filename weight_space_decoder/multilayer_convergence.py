"""Select supervised and reinforced generators on validation simulations alone."""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from .adapters import AdapterSchema
from .multilayer_evaluate import OBSERVATION_INTERVALS, add_plan_arguments, observation_options, write_json
from .multilayer_generator import train
from .multilayer_reinforce import run as reinforce, save_checkpoint
from .multilayer_validation import Validation

BASIS_WIDTHS = (32, 64, 96)


class Monitor:
    """Keep the most successful checkpoint and use signed reward to break ties."""

    def __init__(self, stage, output, validator, patience=3, min_gain=0.01, deadline=None):
        if stage not in ("supervised", "reinforced") or patience < 1 or not 0 < min_gain <= 2:
            raise ValueError("Choose a training stage, positive patience and meaningful reward gain")
        self.output = Path(output)
        self.validator = validator
        self.deadline = deadline
        self.summary = {
            "stage": stage, "patience": patience, "min_gain": min_gain, "checks": [],
            "best_step": None, "stop_reason": None,
        }
        self.best = None
        self.stale = 0
        self.schema = None

    def setup(self, output, schema, device, metadata):
        config = metadata.get("network_config", {})
        if "decoder_width" in config:
            self.summary["decoder_width"] = config["decoder_width"]
        if "output_width" in config:
            self.summary["basis_width"] = config["output_width"]
        self.schema = schema
        self.space = [Path(output) / "space" / f"{i:04d}.safetensors" for i in range(len(schema.layers))]

    def check(self, step, model, payload, runner=None, swap=None):
        if self.schema is None:
            self.setup(self.output.parent, AdapterSchema.from_dict(payload["schema"]), None, payload)
        trial = self.validator.evaluate(model, self.schema, self.space, runner=runner, swap=swap)
        successes, score = trial["successes"], trial["mean_reward"]
        if not math.isfinite(score) or not 0 <= successes <= trial["trials"]:
            raise ValueError("Invalid validation success count or reward")
        summary = self.summary
        # The unmodified parent at step zero is a reference for the comparison.
        # Save only actual post-training candidates as reinforced checkpoints.
        improved = step > 0 and (
            self.best is None or successes > self.best[0]
            or (successes == self.best[0] and score >= self.best[1] + summary["min_gain"])
        )
        if improved:
            save_checkpoint(self.output, payload)
            self.best = successes, score
            summary["best_step"] = step
            self.stale = 0
        elif step > 0:
            self.stale += 1
        check = dict(trial, step=step, improved=improved, stale=self.stale)
        if summary["stage"] == "supervised":
            check["weight_error"] = payload["train_reconstruction_loss"]
        summary["checks"].append(check)
        if self.stale >= summary["patience"]:
            summary["stop_reason"] = "plateau"
        elif self.best is not None and self.deadline is not None and time.time() >= self.deadline:
            summary["stop_reason"] = "budget"
        write_json(self.output.with_suffix(".json"), summary)
        print(json.dumps({
            "stage": summary["stage"], "step": step, "successes": successes, "trials": trial["trials"],
            "mean_reward": score, "best_step": summary["best_step"], "stale": self.stale,
            "stop_reason": summary["stop_reason"],
        }, allow_nan=False), flush=True)
        return summary["stop_reason"] is not None


def run(stage, accepted, source, output, profile, device, scratch, deadline=None, decoder_width=None,
        grasp_focus=False, actions_per_observation=50, basis_width=32, plan_retention=0.0, retain_gripper=False,
        aligned_refresh=False, exploration_scale=None, reinforcement_lr=None):
    tuning = {
        name: value for name, value in (
            ("exploration_scale", exploration_scale), ("reinforcement_lr", reinforcement_lr),
        ) if value is not None
    }
    if tuning and stage != "reinforced":
        raise ValueError("Set exploration scale and reinforcement learning rate only for reinforcement")
    if any(not math.isfinite(value) or value <= 0 for value in tuning.values()):
        raise ValueError("Exploration scale and reinforcement learning rate must be finite and positive")
    rollout = observation_options(actions_per_observation, plan_retention, retain_gripper, aligned_refresh)
    if basis_width not in BASIS_WIDTHS:
        raise ValueError("Choose a basis width of 32, 64 or 96")
    if stage == "supervised":
        if grasp_focus:
            raise ValueError("Grasp focus applies to reinforcement")
        if basis_width > 32:
            if decoder_width is None:
                decoder_width = basis_width
            elif decoder_width < basis_width:
                raise ValueError("Decoder width must be at least as wide as the requested basis")
    elif decoder_width is not None or basis_width != 32:
        raise ValueError("Set basis and decoder widths during supervised training; reinforcement uses that checkpoint")
    tasks = source / "tasks.jsonl"
    capabilities = source / "capabilities.jsonl"
    vectors = source / "capabilities.pt"
    validator = Validation(tasks, capabilities, vectors, profile, device, scratch, **rollout)
    supervised = output / "supervised.pt"
    checkpoint = supervised if stage == "supervised" else output / "rl.pt"
    monitor = Monitor(stage, checkpoint, validator, deadline=deadline)
    monitor.summary.update(rollout)
    if stage == "supervised":
        monitor.summary["basis_width_requested"] = basis_width
        train(accepted, capabilities, vectors, output, epochs=None, width=basis_width, device=device, seed=17,
              size="billion", hints=source / "text.pt", warm=None, encoder_steps=None,
              monitor=monitor, decoder_width=decoder_width)
    else:
        monitor.summary.update(tuning)
        overrides = {
            argument: tuning[name] for argument, name in (
                ("sigma", "exploration_scale"), ("lr", "reinforcement_lr"),
            ) if name in tuning
        }
        if grasp_focus:
            monitor.summary.update(grasp_focus=True, actions_per_observation=actions_per_observation)
        reinforce(supervised, accepted, capabilities, vectors, checkpoint, steps=None, starts=2,
                  device=device, profile=profile, tasks=tasks, monitor=monitor,
                  grasp_focus=grasp_focus, **rollout, **overrides)
    return monitor.summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("supervised", "reinforced"))
    for name in ("accepted", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--scratch", type=Path, required=True, help="Temporary directory for validation adapters")
    parser.add_argument("--deadline", type=float, help="Unix time to stop at a validation check for budget reasons")
    parser.add_argument("--basis-width", type=int, choices=BASIS_WIDTHS, default=32,
                        help="Maximum coefficients per layer in supervised training")
    parser.add_argument("--decoder-width", type=int, help="Opt-in wider layer codes for supervised training")
    parser.add_argument("--grasp-focus", action="store_true", help="Use the grasp-focused reinforcement reward")
    parser.add_argument("--exploration-scale", type=float, help="Gaussian perturbation scale for paired reinforcement trials")
    parser.add_argument("--reinforcement-lr", type=float, help="Learning rate for reinforcement updates")
    parser.add_argument("--actions-per-observation", type=int, choices=OBSERVATION_INTERVALS, default=50,
                        help="Actions before each new wrist image in validation and reinforcement")
    add_plan_arguments(parser)
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
