"""Copy verified specialist evidence between an archive and a local transfer directory.

The ID file is a separately reviewed list, one setting per line. Only those IDs
known to this checkout supply filenames. Never interpret incoming paths as instructions.
"""

import argparse
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock

from . import vla_archive, vla_archive_eval, vla_policy
from .vla_archive_train import ROOT

SELECTED = Path("selected")
ATTEMPTS = (Path("."), *(Path(key) for key, _ in vla_archive_eval.RETRIES))
MANIFEST = Path("manifest.json")


def _records(ids_file):
    lines = ids_file.read_text(encoding="utf-8-sig").splitlines()
    ids = [line.strip() for line in lines if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected a nonempty list of distinct specialist IDs")
    known = {r.id: r for r in vla_archive.records()}
    unknown = set(ids) - known.keys()
    if unknown:
        raise ValueError(f"Unknown specialist IDs: {sorted(unknown)}")
    return [known[key] for key in ids]


def _files(folder, name):
    return (
        folder / f"{name}.safetensors",
        folder / f"{name}.jsonl",
        folder / f"{name}.json",
        folder / "simulation" / f"{name}.json",
    )


def _path(root, relative):
    path = root / relative
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing redirected evidence path {path}")
    return path


def _history(folder, record, expected_channels, retry_weight):
    weights, log, report, _ = _files(folder, record.id)
    fit = json.loads(report.read_text(encoding="utf-8"))
    if retry_weight is not None and fit["motion_weight"] != retry_weight:
        raise ValueError(f"Wrong training attempt for {report}")
    completed = 0
    with log.open(encoding="utf-8") as stream:
        for completed, line in enumerate(stream, 1):
            row = json.loads(line)
            if not (
                row["epoch"] == completed
                and row["group"] == record.group
                and row["converged"] is (completed == fit["epochs"])
            ):
                raise ValueError(f"Inconsistent epoch history in {log}")
    if not (
        completed > 0
        and completed == fit["epochs"]
        and row["best_epoch"] == fit["best_epoch"]
    ):
        raise ValueError(f"Incomplete epoch history in {log}")
    channels = vla_policy.channels_sha256(vla_policy.load(weights)["channels"])
    if channels != fit["channels_sha256"] or (
        expected_channels and channels != expected_channels
    ):
        raise ValueError(f"Camera projection mismatch for {record.id}")
    return channels


def _stage(source, stage, records, archive):
    """Validate the exact copied bytes before publishing any result."""
    projection = archive.parent / "dense/channels.pt"
    channels = None
    if projection.is_file():
        saved = torch.load(projection, map_location="cpu", weights_only=True)
        channels = vla_policy.channels_sha256(saved["channels"])

    files, results = {}, {}
    for record in records:
        name = record.id
        selected = any(_path(source, p).exists() for p in _files(SELECTED, name))
        for folder in (SELECTED,) if selected else ATTEMPTS:
            for relative in _files(folder, name):
                path = _path(source, relative)
                if not path.is_file():
                    raise ValueError(f"Missing specialist evidence: {path}")
                data = path.read_bytes()
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                files[relative.as_posix()] = sha256(data).hexdigest()
            retry_weight = dict(vla_archive_eval.RETRIES).get(folder.name)
            channels = _history(stage / folder, record, channels, retry_weight)

        if selected:
            digest = vla_archive_eval.accepted(stage / SELECTED, record)
            if not digest:
                raise ValueError(f"Invalid selected specialist evidence for {name}")
            results[name] = {"accepted": digest}
        else:
            attempts = vla_archive_eval.failed_attempts(stage, record)
            if not attempts:
                raise ValueError(f"Expected all failed simulation checks for {name}")
            results[name] = {"failed": attempts}
    return {"results": results, "files": files}


def _check_empty(archive, records):
    for record in records:
        for folder in (SELECTED, *ATTEMPTS):
            paths = _files(folder, record.id)
            for relative in (*paths, paths[-1].with_suffix(".tmp")):
                path = _path(archive, relative)
                if path.exists():
                    raise FileExistsError(f"Local work exists for {record.id}: {path}")


def _publish(stage, destination, names):
    """Create each finished file exclusively. Roll back only links created here."""
    added = []
    try:
        for name in names:
            path = _path(destination, name)
            path.parent.mkdir(exist_ok=True, parents=True)
            path.hardlink_to(stage / name)
            added.append(name)
    except BaseException:
        for name in reversed(added):
            path = destination / name
            if path.exists() and path.samefile(stage / name):
                path.unlink()
        raise


def transfer(mode, ids_file, directory, archive=ROOT):
    """Export to a fresh folder or import into vacant archive slots under trainer locks."""
    records = _records(ids_file)
    if directory.is_symlink() or archive.is_symlink():
        raise ValueError("Expected local directories instead of symbolic links")
    archive, directory = archive.resolve(), directory.resolve()
    if mode == "export":
        if directory.exists():
            raise FileExistsError(f"Choose a fresh export directory: {directory}")
        source, destination = archive, directory
    elif mode == "import":
        source, destination = directory, archive
        _check_empty(archive, records)
    else:
        raise ValueError("Expected export or import")
    if not source.is_dir():
        raise NotADirectoryError(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch).resolve()
        report = _stage(source, stage, records, archive)
        # The paths below were built from known archive records, never from the
        # transferred manifest. Compare the reviewed manifest as data only.
        if mode == "export":
            (stage / MANIFEST).write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            destination.mkdir()
            _publish(stage, destination, [*report["files"], MANIFEST])
        else:
            manifest = _path(source, MANIFEST)
            if json.loads(manifest.read_text(encoding="utf-8")) != report:
                raise ValueError(
                    "Transfer manifest differs from the approved IDs or copied evidence"
                )
            with ExitStack() as locks:
                for record in records:
                    lock = _path(archive, Path("locks") / f"{record.id}.lock")
                    lock.parent.mkdir(parents=True, exist_ok=True)
                    locks.enter_context(FileLock(lock, timeout=0))
                _check_empty(archive, records)
                _publish(stage, archive, report["files"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, option in (("export", "--output"), ("import", "--input")):
        command = modes.add_parser(name)
        command.add_argument("--ids-file", type=Path, required=True)
        command.add_argument("--archive", type=Path, default=ROOT)
        command.add_argument(option, dest="directory", type=Path, required=True)
    report = transfer(**vars(parser.parse_args()))
    accepted = sum("accepted" in r for r in report["results"].values())
    print(
        f"{accepted} accepted, {len(report['results']) - accepted} failed all attempts"
    )


if __name__ == "__main__":
    main()
