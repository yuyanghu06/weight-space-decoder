"""Fit v3-style weight codes, then warm up the prompt planner and layer decoder."""

import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .direct import WeightEncoder
from .layer_generator import LayerDecoder, PlanDiffusion
from .study import fixed_noise

PLAN_WIDTH = 32
SKETCH_WIDTH = 32
CODE_WIDTH = 21
MIN_ABSOLUTE_GAIN = 1e-5
STALE_WINDOWS = 4


class RollingLoss:
    """Stop after four windows without a meaningful cumulative loss decrease."""

    def __init__(self, window, relative_gain):
        self.window = window
        self.relative_gain = relative_gain
        self.reference = None
        self.waiting = 0
        self.total = 0.0
        self.count = 0
        self.history = []

    def observe(self, step, loss):
        if not math.isfinite(loss):
            raise ValueError("Cannot measure convergence from a nonfinite loss")
        self.total += loss
        self.count += 1
        if self.count < self.window:
            return False
        mean = self.total / self.count
        self.total = 0.0
        self.count = 0
        if self.reference is None or (
            self.reference - mean >= max(self.reference * self.relative_gain, MIN_ABSOLUTE_GAIN)
        ):
            self.reference = mean
            self.waiting = 0
        else:
            self.waiting += 1
        self.history.append({
            "step": step, "mean_loss": mean, "significant_best": self.reference, "waiting": self.waiting,
        })
        return self.waiting >= STALE_WINDOWS

    def settings(self):
        return {
            "window": self.window, "relative_gain": self.relative_gain,
            "absolute_gain": MIN_ABSOLUTE_GAIN, "stale_windows": STALE_WINDOWS,
        }


class PretrainedGenerator(nn.Module):
    """Use a large conditioner with compact plan diffusion and causal decoding."""

    def __init__(self, conditioner, condition_width, width, count, seed, *, decoder_width=CODE_WIDTH):
        super().__init__()
        if (
            type(decoder_width) is not int
            or decoder_width != CODE_WIDTH and decoder_width < max(PLAN_WIDTH, width)
        ):
            raise ValueError("Wider decoder width must cover the plan and all output scores")
        self.seed = seed
        self.conditioner = conditioner
        self.planner = PlanDiffusion(condition_width, PLAN_WIDTH)
        self.plan_projection = nn.Linear(PLAN_WIDTH, decoder_width)
        self.decoder = LayerDecoder(decoder_width, count)
        self.score_weight = nn.Parameter(
            torch.randn(count, decoder_width, width) / math.sqrt(decoder_width)
        )
        self.score_bias = nn.Parameter(torch.zeros(count, width))
        input_layer = next(module for module in conditioner.modules() if isinstance(module, nn.Linear))
        self.register_buffer("center", torch.zeros(1, input_layer.in_features))

    def condition(self, text):
        """Center text on the plain training descriptions before conditioning."""
        centered = F.normalize(text - self.center, dim=-1) * math.sqrt(text.shape[-1])
        # The conditioner owns its mixed-precision policy. The original compact
        # diffusion and decoder use float32.
        return self.conditioner(centered).to(dtype=self.planner.noisy.weight.dtype)

    def sample_plan(self, text, noise=None):
        """Perform eight cosine denoising steps, starting from fixed noise by default."""
        single = text.ndim == 1
        text = text.unsqueeze(0) if single else text
        features = self.condition(text)
        if noise is None:
            noise = fixed_noise(self, len(text), self.seed)
        elif noise.ndim == 1:
            noise = noise.unsqueeze(0).expand(len(text), -1)
        plan = self.planner.sample(features, noise.to(features), steps=8)
        return plan[0] if single else plan

    def forward(self, text, noise=None):
        return self.sample_plan(text, noise)

    def decode_codes(self, plan):
        """Predict a v3-style layer code for each weight, in schema order."""
        if plan.ndim == 1:
            return self.decoder(self.plan_projection(plan.unsqueeze(0)))[0]
        return self.decoder(self.plan_projection(plan))

    def decode_plan(self, plan):
        """Convert per-layer codes to the coordinates used to reconstruct each BA."""
        return self._scores(self.decode_codes(plan))

    def _scores(self, codes):
        return torch.einsum("...lc,lcw->...lw", codes, self.score_weight) + self.score_bias

    def warm_objectives(self, text, plan, codes, coords, action_index, *, rng=None):
        """Fit the clean-plan denoiser, sampled plans, layer codes and layer coordinates."""
        features = self.condition(text)
        theta = torch.rand(
            len(plan), 1, device=plan.device, dtype=plan.dtype, generator=rng,
        ) * (math.pi / 2)
        gaussian = torch.randn(plan.shape, device=plan.device, dtype=plan.dtype, generator=rng)
        noisy = theta.cos() * plan + theta.sin() * gaussian
        denoising = F.mse_loss(self.planner(noisy, theta, self.planner.text(features)), plan)

        sampled = self.planner.sample(features, fixed_noise(self, len(text), self.seed).to(features), steps=8)
        predicted = self.decode_codes(sampled)
        # Preserve the original encoder's 21 supervised values. The wider
        # recurrent state learns its additional values through the score loss.
        code_error = (predicted[..., :CODE_WIDTH] - codes).square()
        # Both v3's separate simulation term and its action-head term apply:
        # all examples here are simulator teachers.
        code_loss = 2 * code_error.mean() + code_error[:, action_index].mean()
        return denoising, F.mse_loss(sampled, plan), code_loss, F.mse_loss(self._scores(predicted), coords)


@torch.no_grad()
def weight_features(teacher_grams):
    """Derive compact features, relative update scale and actual BA cosines."""
    grams = teacher_grams.double()
    norms = grams.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    denom = norms.clamp_min(1e-8)
    similarity = (grams / denom.unsqueeze(-1) / denom.unsqueeze(-2)).clamp(-1, 1)
    spectrum, directions = torch.linalg.eigh(grams)
    count = min(SKETCH_WIDTH, grams.shape[-1])
    features = directions[..., -count:] * spectrum[..., -count:].clamp_min(0).sqrt().unsqueeze(-2)
    features = F.pad(features, (0, SKETCH_WIDTH - count))
    features = F.normalize(features, dim=-1) * math.sqrt(SKETCH_WIDTH)
    log_size = denom.log()
    scale = log_size - log_size.mean(dim=-1, keepdim=True)
    features = torch.cat((features, scale.unsqueeze(-1)), dim=-1)
    return features.transpose(0, 1).float(), similarity.float()


def encode_teacher_weights(teacher_grams, action_index, *, steps=240, return_stats=False):
    """Run the original v3 WeightEncoder on only the admitted training teachers."""
    count = len(teacher_grams)
    if not 0 <= action_index < count or (steps is not None and steps < 1):
        raise ValueError("Expected a valid action-layer index and positive encoder steps")
    features, similarity = weight_features(teacher_grams)
    # The original encoder reserves the last layer's code for the action part
    # of its 32-D plan. Return scores in the unchanged external schema order.
    order = [i for i in range(count) if i != action_index] + [action_index]
    inverse = torch.tensor(order, device=teacher_grams.device).argsort()
    features = features[:, order]
    similarity = similarity[order]
    encoder = WeightEncoder(count, features=SKETCH_WIDTH + 1, width=PLAN_WIDTH).to(features)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=.004)
    monitor = RollingLoss(20, .005) if steps is None else None
    step = 0
    while True:
        step += 1
        optimizer.zero_grad(set_to_none=True)
        loss = encoder.objective(features, similarity)
        loss.backward()
        optimizer.step()
        if monitor is None:
            if step == steps:
                break
        else:
            stop = monitor.observe(step, loss.item())
            if step % monitor.window == 0:
                print(json.dumps({"stage": "encoder_check", **monitor.history[-1]}, allow_nan=False), flush=True)
            if stop:
                break
    with torch.no_grad():
        plans, codes = encoder(features)
    value = loss.item()
    stats = {
        "encoder_steps": step, "encoder_loss": value,
        "encoder_stop_reason": "plateau" if monitor is not None else "fixed_steps",
        "encoder_convergence": monitor.settings() if monitor is not None else None,
        "encoder_history": monitor.history if monitor is not None else [{"step": step, "loss": value}],
    }
    result = plans, codes[:, inverse], value
    return (*result, stats) if return_stats else result


def warmup(model, plan, coords, text, hints, *, teacher_grams, action_index,
           warm=520, seed=17, encoder_steps=240):
    """Warm from fresh teacher-weight codes, using hints before plain descriptions."""
    if warm is not None and warm < 2:
        raise ValueError("Need nonempty hinted and plain warm phases")
    model.train()
    coords = coords.detach().to(model.planner.noisy.weight)
    text = text.detach().to(model.center)
    hints = hints.detach().to(text)
    count, width = model.score_bias.shape
    if (
        text.shape != hints.shape
        or text.shape != (len(coords), model.center.shape[1])
        or coords.shape != (len(text), count, width)
        or teacher_grams.shape != (count, len(text), len(text))
    ):
        raise ValueError("Expected aligned descriptions, teacher BA Grams and per-layer scores")
    # The generator may have a separate global PCA plan for diagnostics.
    # Warm targets here always come from the original learned weight encoder.
    plan, codes, encoder_loss, encoder_stats = encode_teacher_weights(
        teacher_grams.detach().to(text.device), action_index, steps=encoder_steps, return_stats=True,
    )
    print(json.dumps({
        "stage": "encoder", "steps": encoder_stats["encoder_steps"], "loss": encoder_loss,
        "stop_reason": encoder_stats["encoder_stop_reason"],
    }, allow_nan=False), flush=True)
    with torch.no_grad():
        model.center.copy_(text.mean(0, keepdim=True))

    conditioner = torch.optim.Adafactor(
        model.conditioner.parameters(), lr=.001, eps=(1e-16, 1e-3),
        weight_decay=.0001, foreach=False,
    )
    compact_parameters = [
        parameter for name, parameter in model.named_parameters() if not name.startswith("conditioner.")
    ]
    compact = torch.optim.AdamW(compact_parameters, lr=.003, weight_decay=.0001)
    optimizers = (conditioner, compact)
    # Keep the old cosine schedule for explicit fixed-step runs. In adaptive
    # mode use fixed learning rates so there is no implicit epoch horizon.
    schedules = (
        [torch.optim.lr_scheduler.CosineAnnealingLR(opt, warm, eta_min=.00015)
         for opt in optimizers]
        if warm is not None else ()
    )
    rng = torch.Generator(device=plan.device).manual_seed(seed)
    hint_steps = 100 if warm is None else min(100, warm // 2)
    monitor = RollingLoss(25, .01) if warm is None else None
    curve = []
    step = 0
    while True:
        step += 1
        hinted = step <= hint_steps
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        denoise, plan_fit, code_fit, score_fit = model.warm_objectives(
            hints if hinted else text, plan, codes, coords, action_index, rng=rng,
        )
        (denoise + .5 * plan_fit + code_fit + score_fit).backward()
        torch.nn.utils.clip_grad_norm_(compact_parameters, 2., error_if_nonfinite=True)
        for opt in optimizers:
            opt.step()
        for schedule in schedules:
            schedule.step()
        record = {
            "step": step,
            "phase": "hinted" if hinted else "plain",
            "denoising_loss": denoise.item(),
            "plan_loss": plan_fit.item(),
            "layer_code_loss": code_fit.item(),
            "layer_score_loss": score_fit.item(),
        }
        curve.append(record)
        if step in (1, hint_steps, hint_steps + 1, warm) or step % 50 == 0:
            print(json.dumps({"stage": "plan", **record}, allow_nan=False), flush=True)
        if monitor is None:
            if step == warm:
                break
        elif not hinted:
            # The plan sample uses fixed seeded noise. Exclude the randomly
            # noised denoising objective from the convergence signal.
            stable_loss = .5 * record["plan_loss"] + record["layer_code_loss"] + record["layer_score_loss"]
            stop = monitor.observe(step, stable_loss)
            if (step - hint_steps) % monitor.window == 0:
                print(json.dumps({"stage": "plan_check", **monitor.history[-1]}, allow_nan=False), flush=True)
            if stop:
                break
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)
    reason = "plateau" if monitor is not None else "fixed_steps"
    print(json.dumps({"stage": "plan_stop", "steps": step, "stop_reason": reason}), flush=True)
    return {
        **encoder_stats,
        "warm_steps": step, "warm_stop_reason": reason,
        "warm_convergence": monitor.settings() if monitor is not None else None,
        "hint_steps": hint_steps, "plain_steps": step - hint_steps, "curve": curve,
        "warm_history": monitor.history if monitor is not None else [curve[-1]],
    }
