"""Write all trainable VLA tensors from a capability description, before any scene exists."""

import argparse
from hashlib import file_digest
from itertools import groupby
from math import prod
from pathlib import Path

import torch
from torch import nn

from . import vla_encoder, vla_policy
from .hybrid_decoder import CODE, LayerWeightDecoder
from .hybrid_plan import DiffusionPlanner
from .vla_encoder import SCHEMA, TEXT_WIDTH, VISION_WIDTH

FORMAT = "so101-vla-diffusion-ar-v1"
SOURCE = Path(".runs/expanded592/reward/best.pt")
SOURCE_SHA256 = "57ff3da4f4a08b0926dcffb77384bf51aba8a9cc37d56af26ca2aa14adde8192"
CONFIG = {"plan": 32, "hidden": 3456, "width": 560, "decoder": 844, "rank": 288}
STEPS = 8
SHAPES = vla_policy.SHAPES
LAYERS = tuple(tuple(names) for _, names in groupby(SHAPES, lambda key: key.rpartition(".")[0]))
SIZES = tuple(sum(prod(SHAPES[k]) for k in layer) for layer in LAYERS)


def _reuse(key):
    return ((key.startswith("planner.") and not key.startswith("planner.text.0."))
            or key.startswith("decoder.cell.") or key in ("decoder.layer", "initial_noise"))


def flatten(state):
    return torch.cat([state[key].flatten() for key in SHAPES])


def split_weights(row):
    parts = row.split([prod(shape) for shape in SHAPES.values()])
    return {k: v.reshape(SHAPES[k]) for k, v in zip(SHAPES, parts, strict=True)}


class VLADecoder(LayerWeightDecoder):
    """Use the original recurrence and feedback with projections sized for VLA layers."""

    def __init__(self, plan, hidden, rank):
        # The base constructor allocates heads for the incompatible movement schema.
        nn.Module.__init__(self)
        self.layer = nn.Parameter(torch.randn(len(LAYERS), plan) * .5)
        self.cell = nn.GRUCell(2 * plan + CODE, hidden)
        # Factor each linear projection to fit all VLA outputs in the 100M budget.
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, rank, bias=False), nn.Linear(rank, size))
            for size in SIZES
        )
        self.codes = nn.ModuleList(nn.Linear(size, CODE, bias=False) for size in SIZES[:-1])
        self.register_buffer("mean", torch.zeros(sum(SIZES)))
        self.register_buffer("units", torch.ones(sum(SIZES)))


class Generator(nn.Module):
    def __init__(self, *, plan, hidden, width, decoder, rank):
        super().__init__()
        self.config = {"plan": plan, "hidden": hidden, "width": width, "decoder": decoder, "rank": rank}
        self.converged = False
        self.planner = DiffusionPlanner(text=TEXT_WIDTH, plan=plan, hidden=hidden, width=width)
        self.decoder = VLADecoder(plan, decoder, rank)
        self.register_buffer("initial_noise", torch.randn(1, plan))
        self.register_buffer("text_mean", torch.zeros(TEXT_WIDTH))
        self.register_buffer("text_scale", torch.ones(()))
        self.register_buffer("channels", torch.zeros(VISION_WIDTH, 32))

    def normalize(self, text):
        return (text - self.text_mean) * self.text_scale

    def encode(self, text):
        return self.planner.sample(self.normalize(text), self.initial_noise.expand(len(text), -1), STEPS)

    def forward(self, text):
        return self.decoder(self.encode(text))

    def counts(self):
        reused = sum(p.numel() for key, p in self.named_parameters() if _reuse(key))
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "reused": reused, "new": total - reused, "trainable": trainable,
                    "frozen": total - trainable, "generated": sum(SIZES)}


def warm_start(source=SOURCE):
    """Retain the planner and recurrent cell. TinyCLIP needs a fresh text input."""
    with source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Unexpected expanded generator checkpoint")
    weights = torch.load(source, map_location="cpu", weights_only=True, mmap=True)["state"]
    model = Generator(**CONFIG)
    keep = {k: weights[k] for k in model.state_dict() if _reuse(k)}
    model.load_state_dict(keep, strict=False)
    return model


def save(writer, path):
    payload = {"format": FORMAT, "config": writer.config, "steps": STEPS, "schema": tuple(SHAPES.items()),
                   "encoder": SCHEMA, "converged": writer.converged, "state": writer.state_dict()}
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("format"), payload.get("encoder"), payload.get("steps"),
            payload.get("schema")) != (FORMAT, SCHEMA, STEPS, tuple(SHAPES.items())):
        raise ValueError("Incompatible VLA generator")
    with torch.device("meta"):
        writer = Generator(**payload["config"])
    writer.load_state_dict(payload["state"], strict=True, assign=True)
    writer.converged = payload["converged"]
    return writer.eval()


@torch.no_grad()
def generate(writer, prompts):
    """Keep exported file bytes independent of other requests and their batch sizes."""
    result = []
    for prompt in prompts:
        text = vla_encoder.embed_prompts([prompt])
        row = writer(text)[0]
        result.append(vla_policy.pack(split_weights(row), writer.channels))
    return result


@torch.no_grad()
def propose(writer, prompts, seed, scale):
    """Perturb a shared output projection along the current prompts' recurrent states."""
    layer = seed % len(LAYERS)
    hidden = []
    with writer.decoder.heads[layer].register_forward_pre_hook(
        lambda module, inputs: hidden.append(inputs[0])
    ):
        writer(vla_encoder.embed_prompts(prompts))
    direction = hidden[0].mean(0)
    direction = direction / direction.square().sum().clamp_min(1e-8)
    state = writer.state_dict()
    key = f"decoder.heads.{layer}.0.weight"
    noise = torch.randn(len(state[key]), generator=torch.Generator().manual_seed(seed))
    state[key] = state[key] + scale * torch.outer(noise, direction)
    # Unchanged parameters share read-only storage. A later proposal also replaces
    # just one tensor, so rejecting a candidate cannot mutate any earlier writer.
    with torch.device("meta"):
        candidate = Generator(**writer.config)
    candidate.load_state_dict(state, strict=True, assign=True)
    candidate.converged = writer.converged
    return candidate.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists():
        raise FileExistsError(args.output)
    vla_policy.save(generate(load(args.checkpoint), [args.prompt])[0], args.output)
