"""A diffusion plan followed by autoregressive generation of all movement layers."""

import argparse
from pathlib import Path

import torch
from torch import nn

from .generated_movement import save_policy, shapes
from .hybrid_decoder import GROUPS, LayerWeightDecoder
from .hybrid_plan import DiffusionPlanner
from .hybrid_text import ENCODER, REVISION, WIDTH, embed_prompts

FORMAT = "so101-diffusion-autoregressive-v1"
CONFIG = dict(plan=32, hidden=3456, width=560, decoder=844, steps=8)
PARAMETERS = 100_000_000


class HybridGenerator(nn.Module):
    """Only the final denoised plan reaches the recurrent weight writer."""

    def __init__(self, *, plan=32, hidden=3456, width=560, decoder=844, steps=8):
        super().__init__()
        self.config = dict(plan=plan, hidden=hidden, width=width, decoder=decoder, steps=steps)
        self.planner = DiffusionPlanner(text=WIDTH, plan=plan, hidden=hidden, width=width)
        self.decoder = LayerWeightDecoder(plan=plan, hidden=decoder)
        self.register_buffer("text_mean", torch.zeros(WIDTH))
        self.register_buffer("text_scale", torch.ones(()))
        # One fixed draw makes inference repeatable and independent of batch order.
        self.register_buffer("initial_noise", torch.randn(1, plan, generator=torch.Generator().manual_seed(971)))

    def normalize(self, text):
        return (text - self.text_mean) * self.text_scale

    def encode(self, text):
        return self.planner.sample(self.normalize(text), self.initial_noise.expand(len(text), -1),
                                   steps=self.config["steps"])

    def decode(self, plan):
        return self.decoder(plan)

    def forward(self, text):
        return self.decode(self.encode(text))


def save_generator(model, path):
    torch.save(dict(format=FORMAT, config=model.config, encoder=ENCODER, revision=REVISION,
                    schema=shapes(True), groups=GROUPS, state=model.state_dict()), path)


def load_generator(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("format") != FORMAT or payload["schema"] != shapes(True)
            or payload["groups"] != GROUPS or payload["encoder"] != ENCODER
            or payload["revision"] != REVISION):
        raise ValueError("Incompatible diffusion movement generator")
    with torch.device("meta"):
        model = HybridGenerator(**payload["config"])
    model.load_state_dict(payload["state"], strict=True, assign=True)
    return model.eval()


@torch.inference_mode()
def generate(checkpoint, prompt, output):
    model = load_generator(checkpoint)
    save_policy(model(embed_prompts([prompt]))[0], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("output", type=Path)
    torch.set_num_threads(2)
    generate(**vars(parser.parse_args()))
