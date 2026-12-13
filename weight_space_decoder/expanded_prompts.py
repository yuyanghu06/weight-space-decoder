"""Cache offline MiniLM vectors for four wordings of each additional SO-101 skill."""

from pathlib import Path

import torch

from .hybrid_text import embed_prompts
from .skill_collect import task_list
from .skill_scene import BEHAVIORS


CACHE = Path(".runs/expanded592/prompts.pt")


def variations(description: str) -> list[str]:
    """Keep all task details intact, including any sentences describing the layout."""
    prefix = "A model that can "
    if not description.startswith(prefix) or not description[len(prefix):].strip():
        raise ValueError("Expected a capability description beginning with 'A model that can '")
    skill = description[len(prefix):]
    return [
        description,
        skill.removesuffix("."),
        f"Build a robot that can {skill}",
        f"I need a model to {skill}",
    ]


def prepare(output: Path = CACHE) -> int:
    prompts = [
        phrase
        for behavior in BEHAVIORS
        for task in task_list(behavior)
        for phrase in variations(task["capability_description"])
    ]
    if len(set(prompts)) != len(prompts):
        raise ValueError("Expected distinct descriptions and variations for every skill")
    vectors = embed_prompts(prompts)
    cache = dict(zip(prompts, vectors, strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output)
    return len(cache)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"Cached {prepare()} prompts in {CACHE}")
