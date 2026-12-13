"""Measure generator progress on fixed, paired SO-101 validation starts."""

from contextlib import ExitStack
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .adapters import save_adapter
from .full_adapter import FullAdapterSwap
from .multilayer_evaluate import SEED_BASE, SEED_STRIDE, STARTS, load_settings, observation_options, record_matches
from .multilayer_generator import decode, digest, read_inputs
from .multilayer_reward import reward
from .policy import Profile, SO101Policy
from .synthetic_rollout import play
from .synthetic_scene import FPS, FRAMES, SyntheticScene


class Validation:
    """Evaluate fixed paired starts across six validation settings."""

    def __init__(self, tasks, capabilities, vectors, profile, device, scratch, *, actions_per_observation=50,
                 plan_retention=0.0, retain_gripper=False, aligned_refresh=False,
                 first_seed_base=SEED_BASE["val"], starts=STARTS["val"], starts_per_batch=None):
        if type(first_seed_base) is not int or first_seed_base < 0 or type(starts) is not int or not 1 <= starts <= SEED_STRIDE:
            raise ValueError("Expected a nonnegative seed base and 1–100 paired validation starts")
        if starts_per_batch is not None and (type(starts_per_batch) is not int or starts_per_batch < 1):
            raise ValueError("Expected a positive number of validation starts per batch")
        self.first_seed_base = first_seed_base
        self.starts = starts
        self.starts_per_batch = starts if starts_per_batch is None else starts_per_batch
        self.observation_options = observation_options(
            actions_per_observation, plan_retention, retain_gripper, aligned_refresh,
        )
        self.settings = load_settings(tasks)["val"]
        descriptions, text = read_inputs(capabilities, vectors)
        for index, task in self.settings:
            if index >= len(descriptions):
                raise ValueError(f"Missing plain validation description for {task['id']}")
            description = descriptions[index]
            if dict(task, capability_description=description["capability_description"]) != description:
                raise ValueError(f"Plain validation description belongs to a different setting: {task['id']}")
        indices = [index for index, _ in self.settings]
        self.text = text[indices].to(device) * math.sqrt(text.size(1))
        self.profile = Profile.load(profile)
        if (
            self.profile.units != "radians"
            or self.profile.fps != FPS
            or self.profile.chunk_size != 50
            or list(self.profile.cameras) != ["wrist"]
        ):
            raise ValueError("Expected a 30 Hz radian profile with a wrist camera and 50-action chunks")
        self.device = device
        self.scratch = Path(scratch)
        self._runner = self._swap = None

    @torch.no_grad()
    def evaluate(self, model, schema, space, runner=None, swap=None):
        """Generate adapters from plain text and score fresh closed-loop rollouts."""
        if (runner is None) != (swap is None):
            raise ValueError("Provide both a resident policy and its adapter swap, or neither")
        if runner is None:
            if self._runner is None:
                runner = SO101Policy(self.profile, device=self.device, num_steps=1)
                self._swap = FullAdapterSwap(runner.policy)
                self._runner = runner
            runner, swap = self._runner, self._swap

        training = model.training
        model.eval()
        try:
            scores = model.decode_plan(model(self.text)).cpu()
            records = self._rollout(scores, schema, space, runner, swap)
        finally:
            model.train(training)
        return {
            **self.observation_options,
            "successes": sum(record["metrics"]["success"] for record in records),
            "trials": len(records),
            "mean_reward": math.fsum(record["reward"] for record in records) / len(records),
            "records": records,
        }

    def _rollout(self, scores, schema, space, runner, swap):
        records = []
        self.scratch.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="validation-", dir=self.scratch) as temporary:
            path = Path(temporary) / "adapter.safetensors"
            for (index, task), score in zip(self.settings, scores, strict=True):
                save_adapter(path, decode(score, schema, space), schema=schema)
                adapter_hash = digest(path)
                first_seed = self.first_seed_base + index * SEED_STRIDE
                seeds = list(range(first_seed, first_seed + self.starts))
                trials = []
                try:
                    swap.load(path)
                    for start in range(0, len(seeds), self.starts_per_batch):
                        batch = seeds[start:start + self.starts_per_batch]
                        with ExitStack() as stack:
                            scenes = [stack.enter_context(SyntheticScene(task, seed)) for seed in batch]
                            trials.extend(play(runner, task, scenes, frames=FRAMES, **self.observation_options))
                finally:
                    swap.restore()
                if not record_matches(trials, seeds):
                    raise ValueError(f"Unexpected validation rollout for {task['id']}")
                for trial in trials:
                    metrics = trial["metrics"]
                    records.append({
                        "id": task["id"],
                        "seed": trial["seed"],
                        "metrics": metrics,
                        "reward": reward(task, metrics),
                        "adapter_sha256": adapter_hash,
                    })
        return records
