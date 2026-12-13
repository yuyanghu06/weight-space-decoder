"""Fetch the beta generators, sentence encoder and simulation files for the Mac app."""

from hashlib import file_digest
from pathlib import Path
from re import fullmatch
from shutil import copyfile

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from . import hybrid_text, paraphrase_generator, sorting_generator
from .desktop_catalog import V3_MANIFEST_SHA
from .desktop_environments import build
from .desktop_research_scenes import INDEX

REPO = "yuyanghu06/weight-space-decoder"
# Pin the public v0.4.0-beta.1 model branch by commit, independently of the scene lists.
BETA_REVISION = "953a4467464d7493f19a57ccefc0d3e381b1b2b0"
GENERAL_SHA = "a656771fcb1fc30a192807ffd1563336a37a40ec805e73b53e882d9198a32479"
WORDS = paraphrase_generator.ROOT / "words.pt"
GENERAL = Path(".runs/general/climb/best.pt")
MODELS = (
    (
        "generator.pt",
        paraphrase_generator.BASE,
        "1352a5d39d9cd5d5bed678c8d93eca04c53e54e155155f6808e6159bcb251372",
    ),
    ("words.pt", WORDS, "7ad34cbd5e77d1ce770b34a23ff672d3931fd41eda5ebffe8fbc356c8c887abe"),
    (
        "sorting.pt",
        sorting_generator.BEST,
        "ba860da55f874d5faab8c348c1cc56b5401afcb36aa3d5ad956e81fd8e688a97",
    ),
    ("scenes.pt", INDEX, "b38d8f4288279aee2fe23b10b7fa29ea36995cf66d5f7661a49ae73c4c96f095"),
    ("general.pt", GENERAL, GENERAL_SHA),
)
ENCODER_FILES = hybrid_text.ENCODER_FILES
DATA_REVISION = "b6fa749a8b257461cedeeca1cfef0d72910799dd"
SCENES = (
    (
        "v3/manifest.jsonl",
        Path(".runs/quad-so101/varied-data/manifest.jsonl"),
        V3_MANIFEST_SHA,
    ),
    (
        "synthetic/tasks.jsonl",
        Path(".runs/synthetic/expanded/tasks.jsonl"),
        "c8a719e201b14ff822de42aecc55f7253555b5fceba60a2b0635373668a7bf31",
    ),
    (
        "synthetic/capabilities.jsonl",
        Path(".runs/synthetic/expanded/capabilities.jsonl"),
        "e9cf0c14c7f89a4de176888cd000ca891215084ad98e1126e66869b00c0b162e",
    ),
)


def verify(path, sha256):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"Unexpected file at {path}. Check it before retrying.")


def fetch(kind, revision, name, destination, sha256):
    if destination.exists():
        verify(destination, sha256)
        return
    source = Path(hf_hub_download(REPO, name, repo_type=kind, revision=revision, token=False))
    verify(source, sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)


def validate_generator():
    from . import general_generator
    from .desktop_research_scenes import select_scene

    # Use the same checkpoint compatibility checks and local-only encoder as generation.
    paraphrase_generator.load_generator(WORDS)
    sorting_generator.load()
    general_generator.load(GENERAL)
    select_scene(sorting_generator.PROMPT, overhead=True)


def install():
    if not fullmatch("[0-9a-f]{40}", BETA_REVISION) or any(
        not fullmatch("[0-9a-f]{64}", digest) for _, _, digest in MODELS
    ):
        raise ValueError("The beta release needs a pinned model commit and SHA-256 for each file.")
    for entry in MODELS:
        fetch("model", BETA_REVISION, *entry)
    snapshot_download(
        hybrid_text.ENCODER, revision=hybrid_text.REVISION, allow_patterns=ENCODER_FILES, token=False
    )
    validate_generator()
    for entry in SCENES:
        fetch("dataset", DATA_REVISION, *entry)
    # The downloaded index contains descriptions and geometry. Original layouts
    # also need XML with the mesh paths for this particular checkout.
    build()
    print("Verified the beta generators and MiniLM and prepared the local SO-101 scenes.")


if __name__ == "__main__":
    torch.set_num_threads(4)
    install()
