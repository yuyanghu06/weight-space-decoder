"""Create extra training prompts from the fit descriptions, never from robot commands."""

from pathlib import Path
import re

import torch

from .movement_text import embed_prompts
from .study import rows


# This is the format in the synthetic training manifest. Parse the description
# alone so a hidden joint angle, starting pose or task ID can't affect a prompt.
_DESCRIPTION = re.compile(
    r"A model that can pick up (?P<items>pieces of brown bread|[a-z]+ "
    r"(?:cubes|blocks|screwdrivers|toys|sticks|bananas)) on a "
    r"(?P<table>plain|checkered) table and (?:hold them above their starting spot|"
    r"put them (?:in a (?P<container>[a-z]+ (?:box|bowl))|"
    r"on a (?P<surface>flat [a-z]+ target|[a-z]+ square mat|[a-z]+ plate)) "
    r"on the (?P<side>left|right))\."
)


def variations(description: str) -> list[str]:
    match = _DESCRIPTION.fullmatch(description)
    if not match:
        raise ValueError(f"Unknown capability wording: {description}")
    items = match["items"]
    if items.startswith("pieces of "):
        item = items.replace("pieces of ", "a piece of ")
    else:
        article = "an" if items.startswith("orange ") else "a"
        item = f"{article} {items.removesuffix('s')}"
    table = f"{match['table']} table"
    if not match["side"]:
        return [
            f"lift and hold {items}, {table}",
            f"hold {item} above the {table}",
            f"that can pick up {items} from a {table} and keep them raised",
            f"Lift {item} off the {table} and hold it there.",
            f"On a {table}, pick up {items} and keep them in the air.",
            f"I need a model that can grasp {item} on a {table} and hold it up.",
            f"Can you make the arm lift {items} off a {table} without letting go?",
            f"A robot that picks up {item} from a {table} and holds it steady.",
        ]
    destination = match["container"] or match["surface"]
    where = f"the {destination} on the {match['side']}"
    prep = "in" if match["container"] else "on"
    return [
        f"{items} {prep}to {where}, {table}",
        f"put {item} {prep} {where} ({table})",
        f"that can pick up {items} from a {table} and place them {prep} {where}",
        f"Move {item} from the {table} {prep}to {where}.",
        f"On a {table}, pick up {items} and set them {prep} {where}.",
        f"I need a model that can lift {item} off a {table} and put it {prep} {where}.",
        f"Can you make the arm transfer {items} from a {table} {prep}to {where}?",
        f"The {destination} on the {match['side']} is where {items} from the {table} should go.",
    ]


def prepare(data: Path, expanded: Path, output: Path):
    fit = torch.load(data / "fit.pt", map_location="cpu", weights_only=True)
    originals = {row["capability_description"] for row in rows(expanded)}
    for split in ("tune", "diagnostic"):
        held_out = torch.load(data / f"{split}.pt", map_location="cpu", weights_only=True)
        if set(fit["ids"]).intersection(held_out["ids"]):
            raise ValueError(f"Fit and {split} IDs overlap")
        originals.update(held_out["texts"])
    originals.update(fit["texts"])
    texts = [variations(description) for description in fit["texts"]]
    prompts = [prompt for group in texts for prompt in group]
    if len(set(prompts)) != len(prompts) or originals.intersection(prompts):
        raise ValueError("Augmented prompts must be distinct from each other and the original prompts")
    vectors = embed_prompts(prompts).reshape(len(fit["ids"]), len(texts[0]), 768)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": fit["ids"], "texts": texts, "embeddings": vectors}, output)


if __name__ == "__main__":
    torch.set_num_threads(2)
    prepare(
        Path(".runs/weightgen/data"),
        Path(".runs/synthetic/expanded/capabilities.jsonl"),
        Path(".runs/weightgen/text/augmented.pt"),
    )
