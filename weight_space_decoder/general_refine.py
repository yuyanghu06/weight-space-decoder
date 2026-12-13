"""Learn to reconstruct complete motor codes when unfamiliar wording introduces noise."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .general_generator import BEST, WIDTH, decode, load
from .general_layouts import GROUPS
from .general_prompts import prompts
from .hybrid_text import embed_prompts


def _sensor():
    """Fit the observation format to all catalog requests, with additional weight for rare box descriptions."""
    from .desktop_research_scenes import INDEX

    index = torch.load(INDEX, weights_only=True, map_location="cpu")
    x = F.pad(index["vectors"].double(), (0, 1), value=1.0)
    is_box = torch.tensor(
        [
            index["catalog"][name]["task"].get("behavior") == "sort_boxes"
            for name, _, _ in index["entries"]
        ]
    )
    labels = is_box.double() * 2 - 1
    # Refit on the remaining low-margin examples, retaining the background data.
    weights = torch.where(is_box, 8.0, 1.0).double()
    for _ in range(6):
        gram = x.T * weights
        sensor = torch.linalg.solve(
            gram @ x + 0.5 * torch.eye(x.size(1)), gram @ labels
        )
        weights = weights + 5 * (labels * (x @ sensor) < 0.35)
    print("Sensor format matches", int(((x @ sensor > 0) == is_box).sum()), len(x))
    return sensor.float()


def refine(movement, writer):
    # Use only training prompts. Each hidden dimension is shared across behaviors.
    requests = [prompts(g, "train")[0] for g in GROUPS]
    _, inputs = decode(movement, embed_prompts(requests), writer)
    target = inputs["pickup"].sign().clone()
    torch.manual_seed(1357)
    net = nn.Sequential(nn.Linear(WIDTH, 128), nn.GELU(), nn.Linear(128, WIDTH))
    optim = torch.optim.AdamW(net.parameters(), lr=0.004)
    for step in range(500):
        correct = target.repeat(16, 1)
        noisy = correct + torch.randn_like(correct) * 0.72
        pred = net(noisy)
        loss = F.relu(2.0 - pred * correct).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return dict(
        writer,
        sensor=writer["sensor"].lerp(_sensor(), 0.5),
        refine_in=net[0].weight.detach(),
        refine_bias=net[0].bias.detach(),
        refine_out=net[2].weight.detach(),
        refine_offset=net[2].bias.detach(),
    )


if __name__ == "__main__":
    import argparse

    from .expanded_generator import load_generator
    from .paraphrase_generator import BASE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, default=BEST, nargs="?")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    improved = refine(load_generator(BASE), load(args.source))
    with args.output.open("xb") as stream:
        torch.save(improved, stream)
