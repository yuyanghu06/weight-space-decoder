"""Restore verified inputs for the December 14 training handoff into this checkout."""

import argparse
import json
import shutil
from hashlib import file_digest
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

REPO = "yuyanghu06/weight-space-decoder-training-archive"
REVISION = "d178bfda6defd8c349810b6d83f3cbc609c2c023"
PREFIX = "vla/windows-20261214"
MANIFEST_SHA256 = "2fc233bd2fbc0b415a125104ca641369cd4f720f8ac137478bc0f657ed21b63f"
BASE = ("core", "progress", "generator", "selection", "takeover")
INSTRUCTIONS = "global-instructions"


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _fetch(name, folder, digest):
    file = Path(
        hf_hub_download(
            repo_id=REPO,
            repo_type="dataset",
            revision=REVISION,
            filename=f"{PREFIX}/{name}",
            token=True,
            local_dir=folder,
        )
    )
    if _hash(file) != digest:
        raise ValueError(
            f"Checksum mismatch for {name}. Remove only the bad download and retry."
        )
    return file


def _check(path, size, digest):
    if path.stat().st_size != size or _hash(path) != digest:
        raise ValueError(
            f"File differs from the snapshot: {path}. Existing work is preserved."
        )


def _restore(file, files, root):
    """The manifest is pinned in source. Never replace a local file with different bytes."""
    root = root.resolve()
    with ZipFile(file) as bundle:
        if set(bundle.namelist()) != files.keys() or len(bundle.infolist()) != len(
            files
        ):
            raise ValueError(f"Unexpected contents in {file}")
        todo = []
        for name, (size, digest) in files.items():
            target = root / name
            if (
                PureWindowsPath(name).anchor
                or "\\" in name
                or ".." in Path(name).parts
                or not target.resolve().is_relative_to(root)
                or bundle.getinfo(name).file_size != size
            ):
                raise ValueError(f"Invalid snapshot member: {name}")
            if target.exists():
                _check(target, size, digest)
            else:
                todo.append((name, target, size, digest))

        with TemporaryDirectory(dir=root) as tmp:
            scratch = Path(tmp) / "part"
            for name, target, size, digest in todo:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(name) as source, scratch.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                _check(scratch, size, digest)
                target.hardlink_to(scratch)
                scratch.unlink()
        return len(todo)


def restore(*, full=False, instructions_only=False, root=Path(".runs")):
    if not (Path("pyproject.toml").is_file() and Path("weight_space_decoder").is_dir()):
        raise SystemExit("Run from the root of the Weight Space Decoder checkout.")
    folder = root / "vla" / "downloads"
    folder.mkdir(parents=True, exist_ok=True)
    index = _fetch("coordinator.json", folder, MANIFEST_SHA256)
    groups = json.loads(index.read_text(encoding="utf-8"))
    if instructions_only:
        names = [INSTRUCTIONS]
    else:
        names = list(BASE)
        if full:
            names.extend(sorted(n for n in groups if n.startswith("broad-")))
    for name in names:
        spec = groups[name]
        file = _fetch(spec["name"], folder, spec["sha256"])
        count = _restore(file, spec["files"], root)
        print(f"{name}: verified {len(spec['files'])} files, added {count}", flush=True)
    if instructions_only:
        print("Review .runs/vla/handoff/global/. No global settings were changed.")
        return
    if full:
        # Only the separate desktop scene lookup needs MiniLM. The VLA uses TinyCLIP.
        from huggingface_hub import snapshot_download

        from .hybrid_text import ENCODER, ENCODER_FILES
        from .hybrid_text import REVISION as TEXT_REVISION

        snapshot_download(
            ENCODER, revision=TEXT_REVISION, allow_patterns=ENCODER_FILES, token=False
        )
    else:
        print(
            "Run vla_handoff --full on Windows to add broad policies and scene lookup."
        )
        return
    print(
        "Full Windows takeover restored. Use .runs/vla/handoff/takeover.txt "
        "once any earlier specialist queue has exited. Check vla_later --status."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--full",
        action="store_true",
        help="Also restore broad training and scene lookup.",
    )
    group.add_argument(
        "--instructions-only",
        action="store_true",
        help="Download the two private instruction files for a manual, backed-up sync.",
    )
    restore(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
