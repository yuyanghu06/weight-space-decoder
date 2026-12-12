"""A compact diffusion plan and one autoregressive step per SmolVLA projection."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import AdapterSchema


def stack_weights(examples, schema):
    """Represent each layer as [examples, rank, input + output]."""
    return [torch.stack([torch.cat((a, b.T), dim=1) for a, b in (f[layer.name] for f in examples)])
            for layer in schema.layers]


def pairs(layers, schema):
    result = {}
    for layer, weights in zip(schema.layers, layers, strict=True):
        a, bt = weights.split((layer.in_features, layer.out_features), dim=-1)
        result[layer.name] = (a, bt.transpose(-2, -1))
    return result


def align(x, iterations=4):
    """Rotate both factors together. (B R^T)(R A) = BA for orthogonal R."""
    count, rank, _ = x.shape
    rotations = torch.eye(rank).expand(count, -1, -1).clone()
    reference = x[0]
    for _ in range(iterations):
        u, _, vh = torch.linalg.svd(reference @ x.transpose(1, 2), full_matrices=False)
        rotations = u @ vh
        reference = (rotations @ x).mean(0)
    return rotations


def fit_space(train, rotate=True, width=None):
    """Whiten joint and per-layer principal coordinates using training rows only."""
    n = len(train[0])
    width = n if width is None else min(n, width)
    rotations, local, grams = [], [], []
    for x in train:
        r = align(x, 4 if rotate else 0)
        flat = (r @ x).flatten(1).double()
        gram = flat @ flat.T
        gram = gram / gram.trace().clamp_min(1e-12)
        grams.append(gram)
        # U sqrt(n) are whitened scores. U.T / sqrt(n) projects the original
        # rows onto their basis so decoding recovers the factors at full width.
        local.append(torch.linalg.eigh(gram).eigenvectors[:, -width:].flip(1))
        rotations.append(r)
    global_axes = torch.linalg.eigh(sum(grams)).eigenvectors[:, -width:].flip(1)
    plan = global_axes.float() * math.sqrt(n)
    coords = torch.stack(local, dim=1).float() * math.sqrt(n)
    transform = {"rotations": torch.stack(rotations), "axes": coords.permute(1, 2, 0) / n}
    return plan, coords, transform


def build_basis(weights, transform):
    return [axis @ (rotation @ x).flatten(1)
            for x, axis, rotation in zip(weights, transform["axes"], transform["rotations"], strict=True)]


def expand(coords, basis, schema: AdapterSchema):
    """Project per-layer coefficients to full LoRA weights, without a dense base model."""
    outputs = []
    for i, (matrix, layer) in enumerate(zip(basis, schema.layers, strict=True)):
        flat = coords[:, i] @ matrix
        outputs.append(flat.reshape(len(coords), layer.rank, -1))
    return outputs


class PlanDiffusion(nn.Module):
    """Predict the clean continuous weight plan at a random cosine noise level."""

    def __init__(self, text_width, width, hidden=192):
        super().__init__()
        self.width = width
        self.text = nn.Sequential(nn.Linear(text_width, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.noisy = nn.Linear(width + 2, hidden)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, x, theta, condition):
        time = torch.cat((theta.sin(), theta.cos()), -1).expand(len(x), 2)
        h = self.noisy(torch.cat((x, time), -1))
        return self.out(condition + h)

    def objective(self, clean, text):
        theta = torch.rand(len(text), 1) * (math.pi / 2)
        noisy = theta.cos() * clean + theta.sin() * torch.randn_like(clean)
        return F.mse_loss(self(noisy, theta, self.text(text)), clean)

    def sample(self, text, noise, steps=8):
        if steps < 1:
            raise ValueError("Denoising requires at least one step")
        condition = self.text(text)
        x = noise
        grid = torch.linspace(math.pi / 2, 0, steps + 1, device=noise.device)
        for theta, following in zip(grid, grid[1:]):
            clean = self(x, theta[None, None], condition)
            epsilon = (x - theta.cos() * clean) / theta.sin()
            x = following.cos() * clean + following.sin() * epsilon
        return x


class LayerDecoder(nn.Module):
    """Emit continuous LoRA coordinates, feeding the previous output back each step."""

    def __init__(self, width, count, hidden=128):
        super().__init__()
        self.context = nn.Linear(width, hidden)
        self.layer = nn.Parameter(torch.randn(count, hidden) * .15)
        self.cell = nn.GRUCell(hidden + width, hidden)
        self.head = nn.Parameter(torch.randn(count, hidden, width) / math.sqrt(hidden))

    def forward(self, plan):
        return self._rollout(plan)

    @torch.no_grad()
    def refine(self, plan, targets):
        self._rollout(plan, targets)

    def _rollout(self, plan, targets=None):
        context = self.context(plan)
        state = torch.zeros_like(context)
        previous = torch.zeros_like(plan)
        layers = []
        for position, head in zip(self.layer.unbind(), self.head.unbind()):
            state = self.cell(torch.cat((context + position, previous), dim=1), state)
            if targets is not None:
                residual = targets[:, len(layers)].double() - state.double() @ head.double()
                correction = torch.linalg.lstsq(state.double(), residual, driver="gelsd").solution
                head.add_(correction.float())
            previous = state @ head
            layers.append(previous)
        return torch.stack(layers, dim=1)


class Generator(nn.Module):
    def __init__(self, text_width, width, count):
        super().__init__()
        self.planner = PlanDiffusion(text_width, width)
        self.decoder = LayerDecoder(width, count)
        self.register_buffer("center", torch.zeros(1, text_width))

    def condition(self, text):
        return F.normalize(text - self.center, dim=1) * math.sqrt(text.size(1))

    def forward(self, text, noise, steps=8):
        return self.decoder(self.planner.sample(self.condition(text), noise, steps))


class EmpiricalPlanDiffusion(PlanDiffusion):
    """A discrete prior on valid clean plans, with a continuous noisy state."""

    def __init__(self, text_width, width):
        super().__init__(text_width, width)
        self.register_buffer("plans", torch.zeros(width, width))

    def forward(self, x, theta, condition):
        scores = super().forward(x, theta, condition)
        return scores.softmax(-1) @ self.plans

    def objective(self, clean, text):
        theta = torch.rand(len(text), 1) * (math.pi / 2)
        noisy = theta.cos() * clean + theta.sin() * torch.randn_like(clean)
        # Half the examples per step have no plan signal. This forces the
        # denoiser to learn from the description at the start of sampling.
        pure_noise = torch.rand(len(text), 1) < .5
        theta = torch.where(pure_noise, math.pi / 2, theta)
        noisy = torch.where(pure_noise, torch.randn_like(clean), noisy)
        condition = self.text(text + torch.randn_like(text) * .55)
        logits = super().forward(noisy, theta, condition)
        prediction = logits.softmax(-1) @ self.plans
        return F.mse_loss(prediction, clean) + .2 * F.cross_entropy(logits, torch.arange(len(clean)))
