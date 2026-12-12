"""Fetch only the generator and scene lists needed by the Mac app."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

import torch
from huggingface_hub import hf_hub_download

from .desktop import CHECKPOINT
from .desktop_catalog import V3_SHA
from .desktop_environments import build, index_scenes
from .demo import load

REPO = "yuyanghu06/weight-space-decoder"
# Pin the v3 branch and the three files defining the desktop layouts.
MODEL_REVISION = "251e2f74a44196b2a8fbcadb0a770399a130883b"
DATA_REVISION = "b6fa749a8b257461cedeeca1cfef0d72910799dd"
SCENES = (
    (
        "v3/manifest.jsonl",
        Path(".runs/quad-so101/varied-data/manifest.jsonl"),
        "090f87abd5cdce8ffd52da2d48136001aac821776f26427b310b18b2769c9c01",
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
    source = Path(
        hf_hub_download(REPO, name, repo_type=kind, revision=revision, token=False)
    )
    verify(source, sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)


def install():
    fetch("model", MODEL_REVISION, "generator.pt", CHECKPOINT, V3_SHA)
    load(CHECKPOINT)
    for entry in SCENES:
        fetch("dataset", DATA_REVISION, *entry)
    # The scene XML embeds mesh paths specific to this checkout. Indexing also
    # loads the pinned text encoder into the local Hugging Face cache.
    catalog = build()
    index_scenes(catalog)
    print(f"Loaded v3 and prepared {len(catalog)} local SO-101 layouts.")


if __name__ == "__main__":
    torch.set_num_threads(4)
    install()
