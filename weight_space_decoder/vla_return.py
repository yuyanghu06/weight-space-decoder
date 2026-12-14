"""Send completed Windows specialist checks to the private branch and receive them on Mac."""

import argparse
import json
import re
import shutil
import stat
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from huggingface_hub import HfApi

from . import vla_transfer as transfer

REPO = "yuyanghu06/weight-space-decoder-training-archive"
BRANCH = "vla-windows-20261214"
REMOTE = "vla/windows-20261214/returns/complete.zip"
DATASET = {"repo_id": REPO, "repo_type": "dataset", "token": True}
IDS = Path(".runs/vla/handoff/windows.txt")
RESERVED = transfer.ROOT / "reserved-windows.txt"
IDS_SHA256 = "9b2235fcb68eb8bdf02b6ec7fa4b644dd5b732db5803bf7bf45cf4b18cc5e553"
META = "return.json"
MANIFEST = transfer.MANIFEST.as_posix()
# Only 220 settings, each with at most three small policies and their text reports.
# Cap both the expanded evidence and the two JSON files read straight into memory.
MAX_EVIDENCE = 2 * 1024**3
MAX_METADATA = 8 * 1024**2


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _reservation(work, *, receiving):
    data = IDS.read_bytes()
    if sha256(data).hexdigest() != IDS_SHA256 or (
        receiving and RESERVED.read_bytes() != data
    ):
        raise ValueError("The Windows reservation differs from the reviewed assignment")
    local = work / "ids.txt"
    local.write_bytes(data)
    return local


def _metadata(manifest):
    return {
        "assignment_sha256": IDS_SHA256,
        "manifest_sha256": sha256(manifest).hexdigest(),
        "branch": BRANCH,
    }


def _pack(work, ids_file):
    bundle = work / "evidence"
    report = transfer.transfer("export", ids_file, bundle)
    manifest = (bundle / MANIFEST).read_bytes()
    size = sum((bundle / name).stat().st_size for name in report["files"])
    if size > MAX_EVIDENCE or len(manifest) > MAX_METADATA:
        raise ValueError("Return exceeds the expected specialist evidence size")
    path = work / "complete.zip"
    with ZipFile(path, "x", compression=ZIP_DEFLATED, compresslevel=1) as package:
        package.writestr(META, json.dumps(_metadata(manifest)))
        package.writestr(MANIFEST, manifest)
        for name in report["files"]:
            package.write(bundle / name, arcname=name)
    return path


def _unpack(path, bundle, ids_file):
    """Build every destination path locally, without extracting arbitrary ZIP entries."""
    records = transfer._records(ids_file)
    with ZipFile(path) as package:
        entries = package.infolist()
        names = {entry.filename for entry in entries}
        metadata = {MANIFEST, META}
        if (
            len(names) != len(entries)
            or not metadata <= names
            or any(
                entry.orig_filename != entry.filename
                or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                for entry in entries
            )
        ):
            raise ValueError("Expected distinct regular files in the return")
        size = sum(
            entry.file_size for entry in entries if entry.filename not in metadata
        )
        if size > MAX_EVIDENCE or any(
            package.getinfo(p).file_size > MAX_METADATA for p in metadata
        ):
            raise ValueError("Return exceeds the expected specialist evidence size")
        manifest = package.read(MANIFEST)
        if json.loads(package.read(META)) != _metadata(manifest):
            raise ValueError("Unexpected assignment or manifest hash in return")
        report = json.loads(manifest)
        if set(report["results"]) != {r.id for r in records}:
            raise ValueError("Expected results for every reserved Windows specialist")

        # Only the selected fit, or the three completed failures, can return.
        allowed = {}
        for record in records:
            result = report["results"][record.id]
            folders = (
                (transfer.SELECTED,) if "accepted" in result else transfer.ATTEMPTS
            )
            for folder in folders:
                for relative in transfer._files(folder, record.id):
                    allowed[relative.as_posix()] = relative
        if names != set(allowed) | {MANIFEST, META} or set(report["files"]) != set(
            allowed
        ):
            raise ValueError("Unexpected or missing paths in Windows return")
        bundle.mkdir()
        (bundle / MANIFEST).write_bytes(manifest)
        for name, relative in allowed.items():
            destination = bundle / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with package.open(name) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)
    # transfer() checks the copied bytes against this manifest and re-scores
    # the saved simulation measurements before publishing anything locally.


def _api():
    return HfApi(endpoint="https://huggingface.co", token=True)


def _head(api):
    info = api.repo_info(**DATASET, revision=BRANCH)
    if info.id != REPO or info.private is not True:
        raise ValueError("Expected the private training dataset")
    if not re.fullmatch("[0-9a-f]{40}", info.sha):
        raise ValueError("Expected a full branch commit SHA")
    return info.sha


def _return_info(api, head):
    # Access the branch as one immutable snapshot, even if other work follows.
    matches = api.get_paths_info(**DATASET, paths=[REMOTE], revision=head, expand=True)
    if not matches:
        return {"complete": False, "revision": None}
    (item,) = matches
    if not (
        item.path == REMOTE
        and getattr(item, "lfs", None)
        and item.last_commit
        and re.fullmatch("[0-9a-f]{40}", item.last_commit.oid)
        and re.fullmatch("[0-9a-f]{64}", item.lfs.sha256)
        and item.size == item.lfs.size
        and item.size > 0
    ):
        raise ValueError(
            "Expected a complete ZIP with its Hub hash, size and upload commit"
        )
    return {
        "complete": True,
        "revision": item.last_commit.oid,
        "sha256": item.lfs.sha256,
        "size": item.size,
    }


def status():
    """Report the ZIP's upload commit from Hub metadata without downloading the file."""
    api = _api()
    return _return_info(api, _head(api))


def upload():
    """Publish once. A concurrent change to the branch invalidates this write."""
    api = _api()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        ids = _reservation(work, receiving=False)
        path = _pack(work, ids)
        digest, size = _digest(path), path.stat().st_size
        head = _head(api)
        if _return_info(api, head)["complete"]:
            raise FileExistsError(f"Windows results already exist at {REMOTE}")
        commit = api.upload_file(
            **DATASET,
            path_or_fileobj=path,
            path_in_repo=REMOTE,
            revision=BRANCH,
            commit_message="Return completed Windows VLA specialist checks",
            parent_commit=head,
            create_pr=False,
        )
        result = _return_info(api, commit.oid)
        if result != {
            "complete": True,
            "revision": commit.oid,
            "sha256": digest,
            "size": size,
        }:
            raise ValueError("Uploaded return does not match the local ZIP")
        return result


def receive(revision=None):
    """Import only the complete reserved set from the observed return commit."""
    api = _api()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        ids = _reservation(work, receiving=True)
        result = _return_info(api, _head(api))
        if not result["complete"]:
            raise FileNotFoundError("Windows results have not arrived")
        if revision is not None and revision != result["revision"]:
            raise ValueError("Expected the exact return commit shown by status")
        path = Path(
            api.hf_hub_download(
                **DATASET,
                filename=REMOTE,
                revision=result["revision"],
                cache_dir=work / "cache",
            )
        )
        if path.stat().st_size != result["size"] or _digest(path) != result["sha256"]:
            raise ValueError("Downloaded ZIP differs from the Hub hash or size")
        bundle = work / "review"
        _unpack(path, bundle, ids)
        report = transfer.transfer("import", ids, bundle)
        accepted = sum("accepted" in row for row in report["results"].values())
        return dict(result, accepted=accepted, failed=len(report["results"]) - accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "status", help="Look for the finished return and its commit SHA"
    )
    commands.add_parser(
        "upload", help="Export and send the complete assignment from Windows"
    )
    commands.add_parser(
        "receive", help="Check and import all assigned results on Mac"
    ).add_argument(
        "--revision", help="Require the full return commit SHA printed by status"
    )
    args = parser.parse_args()
    action = {
        "upload": upload,
        "status": status,
        "receive": lambda: receive(args.revision),
    }
    print(json.dumps(action[args.command]()))


if __name__ == "__main__":
    main()
