"""Fetch the movement weights and scene lists needed by the Mac app."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

import torch
from huggingface_hub import hf_hub_download

from .desktop_catalog import V3_MANIFEST_SHA
from .desktop_environments import build, index_scenes
from .movement import CHECKPOINT, validate_bundle

REPO = "yuyanghu06/weight-space-decoder"
# Pin the released movement bundle separately from the original scene lists.
MODEL_REVISION = "fbf5f34e0e86f9fbb5d7a85a7556cb8b1559c792"
MODEL_SHA = "f69c70e098deaf5cc18c8f40623396d03f3c288b5137c77427272e99cf53e102"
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
    source = Path(
        hf_hub_download(REPO, name, repo_type=kind, revision=revision, token=False)
    )
    verify(source, sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)


def install():
    fetch("model", MODEL_REVISION, "movement.safetensors", CHECKPOINT, MODEL_SHA)
    validate_bundle(CHECKPOINT)
    for entry in SCENES:
        fetch("dataset", DATA_REVISION, *entry)
    # The scene XML embeds mesh paths specific to this checkout. Indexing also
    # loads the pinned text encoder into the local Hugging Face cache.
    catalog = build()
    index_scenes(catalog)
    print(f"Loaded the movement model and prepared {len(catalog)} local SO-101 layouts.")


if __name__ == "__main__":
    torch.set_num_threads(4)
    install()
