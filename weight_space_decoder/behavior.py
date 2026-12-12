"""Differentiable supervision from the existing scripted SO-101 demonstrations."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .adapters import load_adapter
from .sim_fit import HEAD
from .sim_skills import SKILLS
from .smolvla import smolvla_schema


class ActionLoss:
    """Excess mean squared joint error in rad², holding the teacher features fixed.

    With one denoising step the policy subtracts the output projection from
    the noise. If X contains the teacher's hidden states, changing its first
    six output rows by D changes the standardized residual from Y to Y-XDᵀ.
    The cache stores XᵀX and XᵀY, but not YᵀY. Completing the square removes
    the constant irreducible error without changing the derivative.
    """

    def __init__(self, stats: Path, source: Path, profile: Path):
        spec = json.loads(profile.read_text())
        if spec["units"] != "radians" or spec["chunk_size"] != 50:
            raise ValueError("Expected the simulation profile with 50 steps in radians")
        self.std = torch.tensor(spec["action_std"], dtype=torch.float32).double()
        if (
            self.std.shape != (6,)
            or not torch.isfinite(self.std).all()
            or (self.std <= 0).any()
        ):
            raise ValueError("Need six positive joint standard deviations")
        a, b = load_adapter(source, smolvla_schema(16, full=True))[HEAD]
        teacher = (b.float() @ a.float())[:6].double()
        self.terms = {}
        for name in SKILLS:
            with safe_open(str(stats / f"{name}.safetensors"), framework="pt") as cache:
                meta = cache.metadata()
                gram = cache.get_tensor("gram").double()
                cross = cache.get_tensor("cross").double()
            # sim_skills.collect records three 50-target chunks per start and draw.
            count = len(json.loads(meta["starts"])) * int(meta["draws_per_start"]) * 150
            lower = torch.linalg.cholesky(gram)
            best = teacher + torch.cholesky_solve(cross, lower).T
            self.terms[name] = (best, lower / count**0.5)

    def __call__(self, name: str, update: torch.Tensor) -> torch.Tensor:
        """Score a generated 32 × 720 effective B @ A update, not a merged weight."""
        if update.shape != (32, 720):
            raise ValueError("Expected a 32 by 720 action output update")
        best, lower = self.terms[name]
        # Use the centered form to avoid subtracting nearly equal scalar losses.
        dtype = torch.float64 if update.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=update.device.type, enabled=False):
            rows = update[:6].to(dtype)
            scaled = (rows - best.to(rows)) * self.std.to(rows)[:, None]
            return (scaled @ lower.to(rows)).square().sum() / 6


class _OneStep(torch.nn.Module):
    """Expose LeRobot's sampler through forward so functional_call can replace weights."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, masks, tokens, token_masks, state, noise):
        return self.model.sample_actions(
            images, masks, tokens, token_masks, state, noise=noise
        )


class SmolVLAActionLoss:
    """Run the complete one-step policy on the saved first wrist view of the demo.

    The first 50 targets are shared by both skills. This direct rad² loss checks
    the initial reach. ActionLoss above supervises the full task-specific motion.
    Requires the LeRobot environment. The base is frozen and remains unmodified.
    """

    def __init__(self, profile: Path, demo: Path, wrist: Path, seed: int = 17):
        import numpy as np
        from PIL import Image
        from .policy import Profile, SO101Policy
        from .sim_skills import COMMAND

        settings = Profile.load(profile)
        if (
            settings.units != "radians"
            or settings.chunk_size != 50
            or list(settings.cameras) != ["wrist"]
        ):
            raise ValueError("Expected the one-camera simulation profile in radians")
        record = json.loads(demo.read_text())
        runner = SO101Policy(settings, seed=seed, num_steps=1)
        self.sampler = _OneStep(runner.policy.model).eval()
        self.weights = {
            layer.name: self.sampler.get_submodule(layer.name).weight
            for layer in smolvla_schema(16, full=True).layers
        }
        with Image.open(wrist) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB")))
        batch = runner.pre(
            {
                "observation.images.wrist": rgb.permute(2, 0, 1).float() / 255,
                "observation.state": torch.tensor(
                    record["initial_rad"], dtype=torch.float32
                ),
                "task": COMMAND,
            }
        )
        self.inputs = (
            *runner.policy.prepare_images(batch),
            batch["observation.language.tokens"],
            batch["observation.language.attention_mask"],
            runner.policy.prepare_state(batch),
            torch.randn(1, 50, 32, generator=runner.rng),
        )
        self.std = torch.tensor(settings.action_std, dtype=torch.float32)
        self.mean = torch.tensor(settings.action_mean, dtype=torch.float32)
        self.targets = torch.tensor(record["targets_rad"][:50], dtype=torch.float32)

    def predict(self, factors) -> torch.Tensor:
        """Predict 50 six-joint targets while retaining the graph through all BA products."""
        if factors.keys() != self.weights.keys():
            raise ValueError("Expected the complete 37-layer SmolVLA adapter")
        merged = {}
        for name, weight in self.weights.items():
            a, b = factors[name]
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError("Pass one unbatched adapter")
            merged[name + ".weight"] = (weight.float() + b.float() @ a.float()).to(
                weight
            )
        normalized = torch.func.functional_call(self.sampler, merged, self.inputs)
        return normalized[0, :, :6] * self.std + self.mean

    def __call__(self, factors) -> torch.Tensor:
        return (self.predict(factors) - self.targets).square().mean()
