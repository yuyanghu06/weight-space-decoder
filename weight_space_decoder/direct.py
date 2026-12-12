"""Learn similar codes for similar updates and emit the actual LoRA entries."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layer_generator import PlanDiffusion


def sketch(weights, schema, width=12):
    """Project B @ A on both sides. Never form the large update or encode a task ID."""
    rng = torch.Generator().manual_seed(410)
    summary, scales, similarities = [], [], []
    for x, layer in zip(weights, schema.layers, strict=True):
        a, bt = x.split([layer.in_features, layer.out_features], -1)
        left = torch.randn(layer.out_features, width, generator=rng)
        right = torch.randn(layer.in_features, width, generator=rng)
        small = (bt @ left).mT @ (a @ right)
        summary.append(F.normalize(small.flatten(1), dim=-1) * width)
        scale = x.square().mean((1, 2)).sqrt().clamp_min(1e-8)
        scales.append(scale.log())

        # Exact product cosine via the much smaller rank-by-rank inner products.
        def gram(t):
            n, r, _ = t.shape
            z = t.flatten(0, 1)
            return (z @ z.T).view(n, r, n, r)

        dot = (gram(a) * gram(bt)).sum((1, 3))
        norms = dot.diag().clamp_min(1e-12).sqrt()
        similarities.append(dot / norms[:, None] / norms[None])
    scales = torch.stack(scales, 1)
    center = scales.mean(0)
    inputs = torch.cat((torch.stack(summary, 1), (scales - center).unsqueeze(-1)), -1)
    return inputs, center, torch.stack(similarities)


class WeightEncoder(nn.Module):
    """Share the same local network across projections. Preserve the action head in the plan."""

    def __init__(self, count, features=145, code=20, width=32):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(features, 80), nn.SiLU(), nn.Linear(80, code)
        )
        self.restore = nn.Linear(code, features - 1)
        self.combine = nn.Sequential(
            nn.Linear(count * (code + 1), 96), nn.SiLU(), nn.Linear(96, width - 8)
        )
        self.action = nn.Linear(code + 1, 8)
        self.unpack = nn.Linear(width, count * (code + 1))

    def forward(self, x):
        vectors = self.local(x)
        z = F.normalize(vectors, dim=-1) * math.sqrt(vectors.size(-1))
        codes = torch.cat((z, x[..., -1:]), dim=-1)
        global_code = F.normalize(self.combine(codes.flatten(1)), dim=1) * math.sqrt(24)
        action_code = F.normalize(self.action(codes[:, -1]), dim=1) * math.sqrt(8)
        return torch.cat((global_code, action_code), dim=-1), codes

    def objective(self, x, similarity):
        plan, codes = self(x)
        unit = F.normalize(codes[..., :-1], dim=-1).transpose(0, 1)
        local = F.mse_loss(unit @ unit.mT, similarity)
        global_sim = 0.75 * similarity.mean(0) + 0.25 * similarity[-1]
        match = F.mse_loss((plan @ plan.T) / plan.size(1), global_sim)
        reconstruct = F.mse_loss(self.restore(codes[..., :-1]), x[..., :-1])
        inverse = F.mse_loss(self.unpack(plan), codes.detach().flatten(1))
        return reconstruct + 0.3 * inverse + 12 * (match + local)


class DirectGenerator(nn.Module):
    """Denoise a plan, autoregress layer codes, then write each A and B directly."""

    def __init__(self, schema, text_size=768, code=20, width=32):
        super().__init__()
        self.schema = schema
        self.planner = PlanDiffusion(text_size, width)
        self.register_buffer("center", torch.zeros(1, text_size))
        self.register_buffer("scales", torch.zeros(len(schema.layers)))
        self.context = nn.Linear(width, 96)
        self.position = nn.Parameter(torch.randn(len(schema.layers), 96) * 0.4)
        self.cell = nn.GRUCell(96 + code + 1, 128)
        self.code = nn.Parameter(torch.randn(len(schema.layers), 128, code + 1) * 0.06)
        # Free parameters for every factor entry. No factor bank, task index or
        # matrix of example directions appears in the generator state.
        self.writers = nn.ModuleList(
            nn.Linear(code, l.rank * (l.in_features + l.out_features), bias=False)
            for l in schema.layers
        )

    def condition(self, text):
        return F.normalize(text - self.center, dim=-1) * math.sqrt(text.size(-1))

    def decode(self, plan):
        ctx = self.context(plan)
        state = ctx.new_zeros(len(ctx), self.cell.hidden_size)
        z = ctx.new_zeros(len(ctx), self.code.size(-1))
        layers = []
        for pos, projection in zip(
            self.position.unbind(), self.code.unbind(), strict=True
        ):
            state = self.cell(torch.cat((ctx + pos, z), -1), state)
            z = state @ projection
            layers.append(z)
        return torch.stack(layers, 1)

    def codes(self, text, noise):
        return self.decode(self.planner.sample(self.condition(text), noise))

    def write(self, i, code):
        x = self.writers[i](F.normalize(code[:, :-1], dim=1))
        # Smooth elementwise nonlinearity allows new weight directions even
        # with a short hidden vector. Predict factor magnitudes separately.
        x = x + 0.1 * torch.tanh(x)
        scale = (code[:, -1].clamp(-4, 4) + self.scales[i]).exp()
        return (x * scale[:, None]).reshape(len(code), self.schema.layers[i].rank, -1)

    def forward(self, text, noise):
        codes = self.codes(text, noise)
        return [self.write(i, codes[:, i]) for i in range(len(self.writers))]
