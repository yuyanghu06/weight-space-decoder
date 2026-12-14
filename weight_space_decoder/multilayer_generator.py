"""Learn full-policy LoRA updates from adapters that passed simulator trials."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest
from itertools import count
import json
import math
from pathlib import Path
from shutil import copyfile
import sys

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .adapters import AdapterSchema, canonicalize, save_adapter, validate_adapter_header
from .layer_generator import align
from .multilayer_network import ResidualGenerator
from .multilayer_pretrain import CODE_WIDTH, PLAN_WIDTH, PretrainedGenerator, warmup
from .smolvla import BASE_MODEL, BASE_REVISION
from .study import rows

HEAD = "model.action_out_proj"
BLOCK_VALUES = 4_000_000
BILLION = dict(hidden=4096, expansion=8192, depth=15, condition_width=256)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_inputs(capabilities, vectors):
    tasks = rows(capabilities)
    bundle = torch.load(vectors, map_location="cpu", weights_only=True)
    keys = [(task["id"], task["capability_description"]) for task in tasks]
    if bundle["keys"] != keys or len({key[0] for key in keys}) != len(keys):
        raise ValueError("Capability IDs or descriptions do not match the embedding cache")
    text = bundle["vectors"].float()
    if (text.ndim != 2 or len(text) != len(tasks) or not text.isfinite().all()
            or (text.norm(dim=1) == 0).any()):
        raise ValueError("Expected one finite, nonzero pooled embedding per capability")
    return tasks, F.normalize(text, dim=1)


def read_accepted(path, tasks):
    by_id = {task["id"]: (i, task) for i, task in enumerate(tasks)}
    accepted = sorted(rows(path), key=lambda row: row["id"])
    if len(accepted) < 2 or len({row["id"] for row in accepted}) != len(accepted):
        raise ValueError("Need at least two distinct, verified training adapters")

    schema, indices, paths = None, [], []
    for row in accepted:
        if row["id"] not in by_id:
            raise ValueError(f"Unknown accepted task {row['id']}")
        index, task = by_id[row["id"]]
        if (task["split"] != "train" or row["split"] != "train"
                or row["capability_description"] != task["capability_description"]):
            raise ValueError(f"Accepted adapter is not a matching training task: {row['id']}")
        if (type(row["successes"]) is not int or type(row["trials"]) is not int
                or not 4 <= row["successes"] <= row["trials"]
                or row["trials"] < 5 or row["successes"] * 5 < row["trials"] * 4):
            raise ValueError(f"Adapter did not pass the 80% rollout gate: {row['id']}")
        adapter = path.parent / row["adapter"]
        if digest(adapter) != row["adapter_sha256"]:
            raise ValueError(f"Accepted adapter checksum disagrees: {adapter}")
        with safe_open(adapter, framework="pt") as handle:
            metadata = (handle.metadata() or {}).get("schema")
            if metadata is None:
                raise ValueError(f"Accepted adapter has no saved schema: {adapter}")
            recorded = AdapterSchema.from_dict(json.loads(metadata))
        if schema is None:
            schema = recorded
            if (schema.base_model != BASE_MODEL or schema.base_revision != BASE_REVISION
                    or len(schema.layers) <= 37 or any(layer.rank != 32 for layer in schema.layers)
                    or HEAD not in {layer.name for layer in schema.layers}):
                raise ValueError("Expected a full rank-32 adapter for the pinned SmolVLA policy")
        if recorded != schema:
            raise ValueError(f"Accepted adapter uses a different schema: {adapter}")
        validate_adapter_header(adapter, schema)
        paths.append(adapter)
        indices.append(index)
    return accepted, indices, paths, schema


def tensor_name(layer, side):
    return f"{layer.name}.lora_{side}.weight"


def shared_basis(handles, layer):
    name = tensor_name(layer, "A")
    first = handles[0].get_tensor(name)
    if not first.isfinite().all():
        raise ValueError(f"{layer.name}: the frozen input basis is nonfinite")
    for handle in handles[1:]:
        other = handle.get_tensor(name)
        if first.dtype != other.dtype or not torch.equal(first, other):
            raise ValueError(f"{layer.name}: accepted adapters do not share exactly the same frozen A")
    return first


def aligned_head(handles, layer):
    factors, targets = [], []
    for handle in handles:
        a = handle.get_tensor(tensor_name(layer, "A"))
        b = handle.get_tensor(tensor_name(layer, "B"))
        targets.append(b.double() @ a.double())
        a, b = canonicalize(a, b)
        factors.append(torch.cat((a, b.T), dim=1))
    stack = torch.stack(factors)
    return (align(stack) @ stack).flatten(1), torch.stack(targets)


def center(block):
    # Subtract a reference first. This keeps features with identical values
    # exactly constant even when the number of teachers is not a power of two.
    offset = block.double() - block[0].double()
    mean = offset.mean(dim=0)
    return block[0] + mean, offset - mean


def blocks(handles, layer, head):
    if layer.name == HEAD:
        yield slice(0, head.shape[1]), head
        return
    block_rows = max(1, BLOCK_VALUES // (len(handles) * layer.rank))
    slices = [handle.get_slice(tensor_name(layer, "B")) for handle in handles]
    for start in range(0, layer.out_features, block_rows):
        section = slice(start, min(start + block_rows, layer.out_features))
        block = torch.stack([tensor[section, :] for tensor in slices]).flatten(1)
        yield slice(section.start * layer.rank, section.stop * layer.rank), block


def gram_matrix(handles, schema, head_targets):
    """Give every layer with measurable weight differences an equal contribution."""
    count = len(handles)
    grams = torch.zeros((len(schema.layers), count, count), dtype=torch.float64)
    teacher_grams = torch.zeros_like(grams)
    variances = []
    for local, teacher, layer in zip(grams, teacher_grams, schema.layers, strict=True):
        covariance = None
        if layer.name != HEAD:
            a = shared_basis(handles, layer).double()
            # The distance in BA uses the Gram of A, even for nonorthogonal A.
            eig, basis = torch.linalg.eigh(a @ a.T)
            covariance = (basis * eig.clamp_min(0).sqrt()) @ basis.T
        for _, values in blocks(handles, layer, head_targets.flatten(1)):
            if not values.isfinite().all():
                raise ValueError(f"{layer.name}: nonfinite accepted factors")
            mean, centered = center(values)
            if covariance is not None:
                centered = (centered.reshape(count, -1, layer.rank) @ covariance).flatten(1)
                mean = (mean.reshape(-1, layer.rank) @ covariance).flatten()
            local.addmm_(centered, centered.T)
            # The weight encoder needs uncentered BA dot products. Restore
            # the missing mean terms without another teacher-by-teacher GEMM.
            offset = centered @ mean + 0.5 * mean.dot(mean)
            teacher += offset[:, None] + offset[None, :]
        teacher += local
        variance = local.trace().item()
        variances.append(variance)
        if variance > 0:
            local.div_(variance)
    return grams, variances, teacher_grams


class ReconstructionLoss(nn.Module):
    """Relative squared BA error averaged over the varying layers of all teachers."""

    def __init__(self, grams, axes, head_index, head_layer, head_data, head_targets, variances, teacher_grams):
        super().__init__()
        # For each fixed A, D contains the centered teacher BA updates, and
        # projection.T @ D is its basis. Expand ||scores @ projection.T @ D - D||²
        # using only the normalized Gram D @ D.T. Its trace keeps the residual
        # in omitted directions. The head is handled separately below.
        scale = math.sqrt(grams.size(1))
        self.register_buffer("teacher_grams", teacher_grams)
        self.register_buffer("coordinates", (axes.transpose(0, 1) * scale).float())
        projection = axes / scale
        grams[head_index].zero_()
        cross = grams @ projection
        self.register_buffer("energy", grams.diagonal(dim1=1, dim2=2).sum())
        self.register_buffer("cross", cross)
        self.register_buffer("quadratic", projection.transpose(1, 2) @ cross)
        self.varying = sum(v > 0 for v in variances)
        self.head_index = head_index
        self.head_layer = head_layer
        self.head_variance = variances[head_index]
        if self.head_variance > 0:
            self.register_buffer("head_mean", head_data["mean"].double())
            self.register_buffer("head_basis", head_data["basis"].double())
            self.register_buffer("head_targets", head_targets)

    def forward(self, scores):
        if scores.ndim == 2:
            scores = scores[:, None, :].expand(-1, len(self.cross), -1)
        if scores.shape != self.coordinates.shape:
            raise ValueError("Expected one row per teacher and one set of scores per layer")
        layers = scores.double().transpose(0, 1)
        error = self.energy + ((layers @ self.quadratic - 2 * self.cross) * layers).sum()
        if self.head_variance > 0:
            # Both factors vary here, so the decoded BA is nonlinear in scores.
            layer = self.head_layer
            flat = self.head_mean + layers[self.head_index] @ self.head_basis
            a, bt = flat.reshape(len(scores), layer.rank, -1).split(
                (layer.in_features, layer.out_features), dim=2
            )
            error = error + (bt.transpose(1, 2) @ a - self.head_targets).square().sum() / self.head_variance
        return error / self.varying


def make_space(paths, schema, output, width, *, return_loss=False, per_layer=False):
    """Build the shared coordinate basis with two bounded-memory CPU passes."""
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(path, framework="pt")) for path in paths]
        head_index = next(i for i, layer in enumerate(schema.layers) if layer.name == HEAD)
        head_layer = schema.layers[head_index]
        head, head_targets = aligned_head(handles, head_layer)
        grams, variances, teacher_grams = gram_matrix(handles, schema, head_targets)
        eigenvalues, vectors = torch.linalg.eigh(grams.sum(0))
        tolerance = eigenvalues[-1].clamp_min(1e-30) * 1e-10
        count = min(width, len(paths) - 1, int((eigenvalues > tolerance).sum()))
        if count == 0:
            raise ValueError("No adapter weight differences found among successful training settings")

        axes = vectors[:, -count:].flip((1,))
        layer_axes = axes.expand(len(schema.layers), -1, -1)
        if per_layer:
            # As in study.fit_space, give each decoder head its own local
            # coordinates while the diffusion planner learns a single plan.
            values, local = torch.linalg.eigh(grams)
            valid = values[:, -count:] > values[:, -1:] * 1e-10
            layer_axes = (local[:, :, -count:] * valid[:, None]).flip((2,))
        scale = math.sqrt(len(paths))
        space = output / "space"
        space.mkdir(parents=True)
        checksums = []
        for i, (layer, variance) in enumerate(zip(schema.layers, variances, strict=True)):
            size = head.shape[1] if layer.name == HEAD else layer.rank * layer.out_features
            mean = torch.empty(size)
            data = {}
            if layer.name != HEAD:
                data["a"] = handles[0].get_tensor(tensor_name(layer, "A")).contiguous()
            if variance > 0:
                data["basis"] = torch.empty((count, size))
            for section, values in blocks(handles, layer, head):
                block_mean, centered = center(values)
                mean[section] = block_mean
                if variance > 0:
                    data["basis"][:, section] = (layer_axes[i].T @ centered / scale).float()
            data["mean"] = mean
            if layer.name == HEAD:
                head_data = data
            path = space / f"{i:04d}.safetensors"
            save_file(data, path)
            checksums.append(digest(path))
        print(json.dumps({"layers": len(schema.layers), "varying_layers": sum(v > 0 for v in variances),
                          "global_components": count, "examples": len(paths)}), flush=True)
        result = (axes * scale).float(), checksums, variances
        if return_loss:
            objective = ReconstructionLoss(
                grams, layer_axes, head_index, head_layer, head_data, head_targets, variances, teacher_grams,
            )
            return *result, objective
        return result


def network(text_width, hidden, output_width):
    return nn.Sequential(nn.Linear(text_width, hidden), nn.SiLU(), nn.Linear(hidden, output_width))


def build_network(config):
    if config["size"] == "tiny":
        return network(config["text_width"], config["hidden"], config["output_width"])
    if config["size"] != "billion":
        raise ValueError("Expected a tiny or billion generator")
    conditioner = ResidualGenerator(
        config["text_width"], config["hidden"], config["condition_width"],
        config["depth"], config["expansion"],
    )
    return PretrainedGenerator(
        conditioner, config["condition_width"], config["output_width"], config["layers"], config["seed"],
        decoder_width=config.get("decoder_width", CODE_WIDTH),
    )


def network_from_checkpoint(saved, device):
    """Reuse the loaded tensors without allocating an extra initialized copy."""
    config = saved.get("network_config")
    if config is None:
        config = dict(size="tiny", text_width=saved["text_width"], hidden=saved["hidden"],
                      output_width=saved["output_width"])
    with torch.device("meta"):
        model = build_network(config)
    model.load_state_dict(saved["state"], assign=True)
    return model.to(device)


def peak_memory(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device)
    # Windows has no resource module. VLA imports and CUDA never need it.
    import resource

    # Linux reports peak resident memory in KiB. macOS reports bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def train(accepted, capabilities, vectors, output, epochs, width, device, seed,
          size="tiny", hints=None, warm=520, encoder_steps=240, monitor=None, decoder_width=None):
    """Run fixed checkpoints or let the validation monitor select and stop training."""
    if (epochs is None) != (monitor is not None):
        raise ValueError("Supply either fixed epochs or a convergence monitor")
    if width < 1 or (epochs is not None and (not epochs or min(epochs) < 1)):
        raise ValueError("Epochs and basis width must be positive")
    if size not in ("tiny", "billion"):
        raise ValueError("Expected a tiny or billion generator")
    billion = size == "billion"
    if decoder_width is not None and (not billion or type(decoder_width) is not int or decoder_width < PLAN_WIDTH):
        raise ValueError("A wider decoder needs --size billion and a width of at least 32")
    tasks, text = read_inputs(capabilities, vectors)
    admitted, indices, paths, schema = read_accepted(accepted, tasks)
    text = text[indices].to(device) * math.sqrt(text.shape[1])
    if len(torch.unique(text, dim=0)) < 2:
        raise ValueError("Need at least two distinct accepted descriptions")
    if decoder_width is not None and decoder_width < min(width, len(admitted) - 1):
        raise ValueError("Decoder width must cover all requested output scores")
    hashes = {"accepted": digest(accepted), "capabilities": digest(capabilities), "vectors": digest(vectors)}
    if billion:
        if (hints is None or (warm is not None and warm < 2)
                or (encoder_steps is not None and encoder_steps < 1)):
            raise ValueError("Billion pretraining needs --hints, at least two warm steps and an encoder pass")
        original = capabilities.with_name("tasks.jsonl")
        scenes, hinted = read_inputs(original, hints)
        if len(tasks) != len(scenes) or any(
            dict(scene, capability_description=task["capability_description"]) != task
            for scene, task in zip(scenes, tasks, strict=True)
        ) or hinted.shape[1] != text.shape[1]:
            raise ValueError("Hints must match the plain tasks except for the capability description")
        hinted = hinted[indices].to(device) * math.sqrt(text.shape[1])
        hashes.update(hints=digest(hints), tasks=digest(original))
    if text.is_cuda:
        torch.cuda.reset_peak_memory_stats(text.device)
    output.mkdir(parents=True, exist_ok=False)
    labels, checksums, variances, objective = make_space(
        paths, schema, output, width, return_loss=True, per_layer=billion,
    )
    objective = objective.to(device)
    labels = labels.to(device)
    config = dict(size=size, text_width=text.shape[1], output_width=labels.shape[1],
                  layers=len(schema.layers), seed=seed)
    if billion:
        config.update(BILLION)
        if decoder_width is not None:
            config["decoder_width"] = decoder_width
    else:
        config.update(hidden=max(16, min(64, 8 * len(text))), depth=0, expansion=0)
    torch.manual_seed(seed)
    # Construct directly on the training device to avoid staging a second
    # four-gigabyte copy on the host. No checkpoint is used to initialize it.
    with torch.device(device):
        model = build_network(config)
    metadata = {
        "size": size, "network_config": config, "hidden": config["hidden"],
        "text_width": config["text_width"], "output_width": config["output_width"],
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "warm": warm if billion else 0, "encoder_steps": encoder_steps if billion else 0,
        "optimizer": "Adafactor" if billion else "AdamW",
        "learning_rate": .00015 if billion else .002,
    }
    print(json.dumps({**metadata, "peak_memory_bytes": peak_memory(text.device)}), flush=True)
    lr = metadata["learning_rate"]
    schedules = []
    if billion:
        metadata["warm_stats"] = warmup(
            model, labels, objective.coordinates, text, hinted, warm=warm, seed=seed,
            teacher_grams=objective.teacher_grams, action_index=objective.head_index,
            encoder_steps=encoder_steps,
        )
        if warm is None:
            metadata["warm"] = metadata["warm_stats"]["warm_steps"]
        if encoder_steps is None:
            metadata["encoder_steps"] = metadata["warm_stats"]["encoder_steps"]
        # Adafactor already bounds its own update norm. Only the compact
        # planner and layer decoder use AdamW and external gradient clipping.
        clipped = [p for name, p in model.named_parameters() if not name.startswith("conditioner.")]
        optimizers = [
            torch.optim.Adafactor(model.conditioner.parameters(), lr=lr, foreach=False, eps=(1e-16, 1e-3)),
            torch.optim.AdamW(clipped, lr=lr, weight_decay=0),
        ]
        metadata["compact_optimizer"] = "AdamW"
        if epochs is not None:
            schedules = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs), eta_min=.000001)
                         for opt in optimizers]
    else:
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
        clipped = list(model.parameters())
        optimizers = [torch.optim.AdamW(clipped, lr=lr, weight_decay=.01)]

    def predict():
        plan = model(text)
        return model.decode_plan(plan) if billion else plan

    metadata.update({
        "seed": seed, "schema": schema.to_dict(), "space_sha256": checksums,
        "layer_training_variance": {
            layer.name: variance for layer, variance in zip(schema.layers, variances, strict=True)
        },
        "hashes": hashes, "train_ids": [row["id"] for row in admitted],
        "teacher_sha256": {row["id"]: row["adapter_sha256"] for row in admitted},
    })
    if monitor is not None:
        metadata.update(check_interval=25, learning_rate_schedule="constant")
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        monitor.setup(output, schema, device, metadata)

    updates = count(1) if epochs is None else range(1, max(epochs) + 1)
    for epoch in updates:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss = objective(predict())
        loss.backward()
        nn.utils.clip_grad_norm_(clipped, 1.0, error_if_nonfinite=True)
        for optimizer in optimizers:
            optimizer.step()
        for schedule in schedules:
            schedule.step()
        check = epoch % metadata["check_interval"] == 0 if monitor is not None else epoch in epochs
        if not check:
            continue
        # The frozen policy uses the same device for validation. Release the
        # training graph and gradients before computing any evaluation scores.
        del loss
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            prediction = predict()
            scores = {
                "train_reconstruction_loss": objective(prediction).item(),
                "train_coefficient_loss": F.mse_loss(
                    prediction, objective.coordinates if billion else labels,
                ).item(),
                "peak_memory_bytes": peak_memory(text.device),
            }
            del prediction
            print(json.dumps({"epoch": epoch, **scores}, allow_nan=False), flush=True)
            payload = {**metadata, "epoch": epoch, "state": model.state_dict(), **scores}
            if monitor is None:
                torch.save(payload, output / f"epoch-{epoch:04d}.pt")
            elif monitor.check(epoch, model, payload):
                return
        model.train()


def wrong_order(tasks):
    # Pair distinct task families without using any adapter weights or scores.
    groups = {}
    for i, task in enumerate(tasks):
        groups.setdefault(task["group"], []).append(i)
    grouped = [i for members in groups.values() for i in members]
    wrong = [None] * len(tasks)
    for offset, i in enumerate(grouped):
        j = grouped[(offset + len(tasks) // 2) % len(tasks)]
        if tasks[i]["group"] == tasks[j]["group"]:
            raise ValueError("Need unrelated evaluation descriptions for the wrong-description control")
        wrong[i] = j
    return wrong


def decode(scores, schema, space):
    factors = {}
    for i, (layer, path) in enumerate(zip(schema.layers, space, strict=True)):
        data = load_file(path)
        flat = data["mean"]
        if "basis" in data:
            coords = scores[i] if scores.ndim == 2 else scores
            flat = flat + coords @ data["basis"]
        if layer.name == HEAD:
            a, b = flat.reshape(layer.rank, -1).split((layer.in_features, layer.out_features), dim=1)
            factors[layer.name] = a.contiguous(), b.T.contiguous()
        else:
            factors[layer.name] = data["a"], flat.reshape(layer.b_shape)
    return factors


def reuse_export(source, destination):
    try:
        destination.hardlink_to(source)
    except OSError:
        # Shared mounts may allow ordinary files but lack hard-link support.
        copyfile(source, destination)


@torch.no_grad()
def export(checkpoint, capabilities, vectors, output, split, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    schema = AdapterSchema.from_dict(saved["schema"])
    if any(saved["hashes"][key] != digest(path) for key, path in
           (("capabilities", capabilities), ("vectors", vectors))):
        raise ValueError("Evaluation capability inputs differ from the saved checkpoint")
    space = [checkpoint.parent / "space" / f"{i:04d}.safetensors" for i in range(len(schema.layers))]
    for path, checksum in zip(space, saved["space_sha256"], strict=True):
        if digest(path) != checksum:
            raise ValueError(f"Generator basis checksum disagrees: {path}")
    tasks, text = read_inputs(capabilities, vectors)
    indices = [i for i, task in enumerate(tasks) if task["split"] == split]
    selected = [tasks[i] for i in indices]
    if not selected or set(saved["train_ids"]) & {task["id"] for task in selected}:
        raise ValueError("Missing evaluation split or overlap with the training adapters")

    wrong = wrong_order(selected)
    methods = ("correct", "wrong_description", "mean")
    manifest = output / f"export-{split}.jsonl"
    paths = [output / method / f"{task['id']}.safetensors" for method in methods for task in selected]
    if manifest.exists() or any(path.exists() for path in paths):
        raise FileExistsError(f"Evaluation export already exists for {split} at {output}")
    model = network_from_checkpoint(saved, device).eval()
    plan = model(text[indices].to(device) * math.sqrt(saved["text_width"]))
    prediction = (model.decode_plan(plan) if saved.get("size") == "billion" else plan).cpu()
    del model, saved
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = digest(checkpoint)
    with manifest.open("x") as log:
        for method in methods:
            folder = output / method
            folder.mkdir(exist_ok=True)
            # Wrong-text adapters are identical to those generated for another
            # task; write them once per task name after all correct exports.
            for i, task in enumerate(selected):
                path = folder / f"{task['id']}.safetensors"
                index = wrong[i] if method == "wrong_description" else i
                if method == "wrong_description":
                    reuse_export(output / "correct" / f"{selected[index]['id']}.safetensors", path)
                elif method == "mean" and i:
                    reuse_export(folder / f"{selected[0]['id']}.safetensors", path)
                else:
                    scores = torch.zeros_like(prediction[i]) if method == "mean" else prediction[i]
                    save_adapter(path, decode(scores, schema, space), schema=schema)
                row = {"id": task["id"], "split": split, "method": method,
                       "description_id": None if method == "mean" else selected[index]["id"],
                       "checkpoint_sha256": checkpoint_hash, "adapter_sha256": digest(path),
                       "adapter": str(path.relative_to(output))}
                print(json.dumps(row), file=log, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("accepted", type=Path)
    report = commands.add_parser("export")
    report.add_argument("checkpoint", type=Path)
    for command in (fit, report):
        for name in ("capabilities", "vectors", "output"):
            command.add_argument(name, type=Path)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    fit.add_argument("--epochs", type=int, nargs="+", default=[10, 30, 80])
    fit.add_argument("--width", type=int, default=12, help="maximum shared principal components")
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--size", choices=("tiny", "billion"), default="tiny")
    fit.add_argument("--decoder-width", type=int, help="Widen the billion model's recurrent layer codes (minimum 32)")
    fit.add_argument("--hints", type=Path, help="Original scene-description vectors for initial pretraining")
    fit.add_argument("--warm", type=int, default=520)
    fit.add_argument("--encoder-steps", type=int, default=240)
    report.add_argument("--split", choices=("val", "test"), required=True)
    torch.set_num_threads(4)
    args = vars(parser.parse_args())
    {"train": train, "export": export}[args.pop("command")](**args)


if __name__ == "__main__":
    main()
