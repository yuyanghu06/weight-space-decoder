"""Generate one complete movement network from text, with no policy library."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .generated_movement import flat_size, save_policy, shapes
from .movement_text import TEXT, embed_prompts

FORMAT = "full-movement-generator-v1"
CHECKPOINT = Path(".runs/weightgen/generator.pt")
LATENT = 32


class MovementGenerator(nn.Module):
    """The output layer writes every scalar, including pickup and normalization."""

    def __init__(self, feedback=False):
        super().__init__()
        self.register_buffer("text_mean", torch.zeros(768))
        self.register_buffer("text_scale", torch.ones(()))
        self.encoder = nn.Sequential(
            nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, LATENT),
        )
        self.output = nn.Linear(LATENT, flat_size())
        self.feedback = nn.Linear(LATENT, flat_size(True) - flat_size()) if feedback else None
        # Fixed units keep milliradian changes and raw image moments comparable.
        self.register_buffer("units", torch.ones(flat_size()))

    def encode(self, embeddings):
        if embeddings.ndim != 2 or embeddings.shape[-1] != 768:
            raise ValueError("Expected one 768-dimensional text embedding per request")
        return self.encoder((embeddings - self.text_mean) * self.text_scale)

    def decode(self, latent):
        movement = self.output(latent) * self.units
        if self.feedback is None:
            return movement
        return torch.cat((movement, self.feedback(latent)), dim=-1)

    def forward(self, embeddings):
        return self.decode(self.encode(embeddings))


def save_generator(model, path):
    torch.save(dict(format=FORMAT, schema=shapes(model.feedback is not None), text=asdict(TEXT),
                    state=model.state_dict()), path)


def load_generator(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    feedback = "feedback.weight" in saved["schema"]
    if (saved["format"] != FORMAT or saved["schema"] != shapes(feedback)
            or saved["text"] != asdict(TEXT)):
        raise ValueError("Incompatible movement generator or prompt encoder")
    model = MovementGenerator(feedback)
    model.load_state_dict(saved["state"], strict=True)
    return model.eval()


@torch.inference_mode()
def generate(checkpoint, description, output):
    """At inference the only inputs are a generator checkpoint and normal text."""
    model = load_generator(checkpoint)
    weights = model(embed_prompts([description]))[0]
    save_policy(weights, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("description")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    generate(args.checkpoint, args.description, args.output)
