"""Command line entry points for preparation, training, inference and export."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch

from .adapters import AdapterSchema
from .data import read_manifest
from .joint import train_joint
from .smolvla import export_smolvla, import_peft, smolvla_schema
from .text import TextConfig
from .training import TrainingConfig, evaluate, generate, refit_text_encoder, train


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def _read_schema(path: Path) -> AdapterSchema:
    return AdapterSchema.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _schema_from_adapter(path: Path) -> AdapterSchema:
    with safe_open(path, framework="pt", device="cpu") as file:
        schema = (file.metadata() or {}).get("schema")
    if schema is None:
        raise ValueError("The adapter has no embedded schema. Supply --schema.")
    return AdapterSchema.from_dict(json.loads(schema))


def prepare_public(sources: Path, output: Path, rank: int) -> None:
    schema = smolvla_schema(rank)
    if output.exists():
        raise FileExistsError(f"Choose a new prepared dataset directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temporary:
        pending = Path(temporary) / "prepared"
        adapters = pending / "adapters"
        adapters.mkdir(parents=True)
        manifest = pending / "manifest.jsonl"
        with sources.open(encoding="utf-8") as source_file, manifest.open("w", encoding="utf-8") as output_file:
            for index, line in enumerate(source_file):
                if not line.strip():
                    continue
                record = json.loads(line)
                repo, revision = record["repo"], record["revision"]
                if not re.fullmatch(r"[a-f0-9]{40}", revision):
                    raise ValueError(f"Model {repo} needs its immutable 40-character revision")
                remote = Path(record.get("adapter_path", "adapter_model.safetensors"))
                if remote.name != "adapter_model.safetensors" or remote.is_absolute() or ".." in remote.parts:
                    raise ValueError(f"Expected a relative Hub path to adapter_model.safetensors: {remote}")
                path = hf_hub_download(repo, remote.as_posix(), revision=revision, token=False)
                config = hf_hub_download(repo, (remote.parent / "adapter_config.json").as_posix(),
                                         revision=revision, token=False)
                if Path(path).parent != Path(config).parent:
                    raise ValueError(f"PEFT tensors and configuration must share a directory: {repo}")
                adapter = adapters / f"{index:04d}.safetensors"
                import_peft(Path(path).parent, adapter, schema)
                record["adapter"] = adapter.relative_to(pending).as_posix()
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"Prepared {record['task_id']} from {repo}@{revision}", flush=True)
        read_manifest(manifest)
        _write_json(pending / "schema.json", schema.to_dict())
        pending.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    schema = commands.add_parser("schema", help="write the pinned SmolVLA q/v schema")
    schema.add_argument("output", type=Path)
    schema.add_argument("--rank", type=int, default=16)
    schema.add_argument("--full", action="store_true", help="also include the five state/action layers")

    importer = commands.add_parser("import-peft", help="canonicalize the selected layers of one PEFT adapter")
    importer.add_argument("source", type=Path)
    importer.add_argument("output", type=Path)
    importer.add_argument("--schema", type=Path, required=True)

    public = commands.add_parser("prepare-public", help="download pinned PEFT pairs and prepare the training dataset")
    public.add_argument("sources", type=Path)
    public.add_argument("output", type=Path)
    public.add_argument("--rank", type=int, default=16)

    training = commands.add_parser("train", help="warm up the codec and planner, then train both heads together")
    pretraining = commands.add_parser(
        "pretrain", help="train the adapter autoencoder and then the pooled-text diffusion planner"
    )
    for command in (training, pretraining):
        command.add_argument("--schema", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--config", type=Path)
        command.add_argument("--output", type=Path, required=True)
    pretraining.add_argument("--embedding-dim", type=int, choices=(768, 512, 256),
                             help="pooled EmbeddingGemma vector width (default: config value or 768)")

    sanity = commands.add_parser("sanity-check", help="exercise pretraining, generation and merging on dummy data")
    sanity.add_argument("--output", type=Path, required=True, help="new directory for the offline CPU check")

    continuous = commands.add_parser(
        "train-continuous", help="continue joint training until held-out loss first rises"
    )
    continuous.add_argument("checkpoint", type=Path)
    continuous.add_argument("--manifest", type=Path, required=True)
    continuous.add_argument("--output", type=Path, required=True)

    refit = commands.add_parser("refit-text-encoder", help="refit saved planner and decoder weights using a new text encoder")
    refit.add_argument("checkpoint", type=Path)
    refit.add_argument("--encoder", required=True)
    refit.add_argument("--revision", required=True)
    refit.add_argument("--manifest", type=Path, required=True)
    refit.add_argument("--output", type=Path, required=True)
    refit.add_argument("--epochs", type=int, default=5)
    refit.add_argument("--lr-scale", type=float, default=0.2)

    text_training = commands.add_parser(
        "train-text-only", help="train on full prompt-generated adapters with optional command hints"
    )
    text_training.add_argument("checkpoint", type=Path)
    text_training.add_argument("--manifest", type=Path, required=True)
    text_training.add_argument("--output", type=Path, required=True)
    duration = text_training.add_mutually_exclusive_group()
    duration.add_argument("--hint-fade-epochs", type=int,
                          help="run this many full epochs while fading supplementary demonstration commands")
    duration.add_argument("--epochs", type=int, help="run this many full epochs using each description alone")
    text_training.add_argument("--lr-scale", type=float, default=1.0,
                               help="multiply the checkpoint's planner and decoder learning rates by this value")

    validation = commands.add_parser("evaluate", help="measure held-out adapter error")
    validation.add_argument("checkpoint", type=Path)
    validation.add_argument("--manifest", type=Path, required=True)
    validation.add_argument("--output", type=Path)

    generation = commands.add_parser("generate", help="generate an adapter from a description of the desired policy")
    generation.add_argument("checkpoint", type=Path)
    generation.add_argument("--description", "--prompt", dest="prompt", required=True,
                            help="describe what the policy should handle and in what setting")
    generation.add_argument("--output", type=Path, required=True)

    for command in (training, pretraining, continuous, refit, text_training, validation, generation):
        command.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    for command in (validation, generation):
        command.add_argument("--steps", type=int, help="denoising steps (default: up to 20)")
        command.add_argument("--seed", type=int, default=17)

    merger = commands.add_parser("merge", help="write a fresh LeRobot model directory with the generated update")
    merger.add_argument("adapter", type=Path)
    merger.add_argument("output", type=Path)
    merger.add_argument("--schema", type=Path)
    args = parser.parse_args()

    if args.command == "schema":
        _write_json(args.output, smolvla_schema(args.rank, full=args.full).to_dict())
    elif args.command == "import-peft":
        if args.output.exists():
            raise FileExistsError(f"Choose a new adapter output path: {args.output}")
        import_peft(args.source, args.output, _read_schema(args.schema))
    elif args.command == "prepare-public":
        prepare_public(args.sources, args.output, args.rank)
    elif args.command in ("train", "pretrain"):
        values = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
        if args.command == "pretrain":
            values["text"] = {**values.get("text", {}), "representation": "pooled"}
            if args.embedding_dim is not None:
                values["text"]["embedding_dim"] = args.embedding_dim
        config = TrainingConfig.from_dict(values)
        schema = _read_schema(args.schema)
        device = _device(args.device)
        if args.command == "train":
            train(args.manifest, schema, config, args.output, device)
        else:
            from .pretraining import pretrain

            print(pretrain(args.manifest, schema, config, args.output, device))
    elif args.command == "sanity-check":
        from .sanity import run_sanity_check

        print(json.dumps(run_sanity_check(args.output), indent=2, allow_nan=False))
    elif args.command == "train-continuous":
        train_joint(args.checkpoint, args.manifest, args.output, _device(args.device))
    elif args.command == "refit-text-encoder":
        refit_text_encoder(args.checkpoint, args.manifest, args.output, _device(args.device),
                           TextConfig(encoder=args.encoder, revision=args.revision),
                           epochs=args.epochs, lr_scale=args.lr_scale)
    elif args.command == "train-text-only":
        from .text_training import train_text_only

        train_text_only(args.checkpoint, args.manifest, args.output, _device(args.device),
                        hint_fade_epochs=args.hint_fade_epochs, epochs=args.epochs, lr_scale=args.lr_scale)
    elif args.command == "evaluate":
        result = evaluate(args.checkpoint, args.manifest, _device(args.device), steps=args.steps, seed=args.seed)
        if args.output:
            _write_json(args.output, result)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    elif args.command == "generate":
        generate(args.checkpoint, args.prompt, args.output, _device(args.device), steps=args.steps, seed=args.seed)
        print(args.output)
    elif args.command == "merge":
        adapter_schema = _read_schema(args.schema) if args.schema else _schema_from_adapter(args.adapter)
        export_smolvla(args.adapter, args.output, adapter_schema)
        print(args.output)


if __name__ == "__main__":
    main()
