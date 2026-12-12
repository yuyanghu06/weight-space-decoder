"""Read policy capabilities and prepared LoRA factors from a split manifest."""

import json
from dataclasses import dataclass
from pathlib import Path

from torch import Tensor
from torch.utils.data import Dataset

from .adapters import AdapterLayout, AdapterSchema, canonicalize, load_adapter, validate_adapter_header


@dataclass(frozen=True)
class AdapterRecord:
    task_id: str
    prompt: str | None
    path: Path
    split: str
    capability_description: str | None = None
    task_description: str | None = None
    uses_lora_state_dict: bool = False

    @property
    def conditioning_field(self) -> str:
        if self.task_description is not None:
            return "task_description"
        return "capability_description" if self.capability_description is not None else "prompt"

    @property
    def conditioning_text(self) -> str:
        if self.task_description is not None:
            return self.task_description
        if self.capability_description is not None:
            return self.capability_description
        if self.prompt is None:
            raise ValueError("An adapter needs a task description")
        return self.prompt


def _string_field(record: dict, name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def read_manifest(manifest: str | Path) -> tuple[AdapterRecord, ...]:
    """Validate the train and validation split before choosing either subset."""
    path = Path(manifest)
    records = []
    task_splits: dict[str, str] = {}
    text_splits: dict[tuple[str, str], str] = {}
    adapter_splits: dict[Path, str] = {}
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("expected a JSON object")
                task_id = _string_field(value, "task_id")
                uses_state_dict = "lora_state_dict" in value
                if uses_state_dict and "adapter" in value:
                    raise ValueError("Specify one adapter file per row")
                adapter_field = "lora_state_dict" if uses_state_dict else "adapter"
                adapter = _string_field(value, adapter_field)
                split = _string_field(value, "split")
                task_description = _string_field(value, "task_description") if "task_description" in value else None
                description = _string_field(value, "capability_description") if "capability_description" in value else None
                prompt = _string_field(value, "prompt") if "prompt" in value else None
                if not (task_description or description or prompt):
                    raise ValueError("A row needs task_description, capability_description or prompt")
                if split not in ("train", "val"):
                    raise ValueError("split must be 'train' or 'val'")
                adapter_path = Path(adapter)
                if adapter_path.is_absolute():
                    raise ValueError(f"{adapter_field} must be a path relative to the manifest")
                if task_splits.setdefault(task_id, split) != split:
                    raise ValueError(f"task_id {task_id!r} appears in both splits")
                for field, text in (("task_description", task_description), ("capability_description", description),
                                    ("prompt", prompt)):
                    if text is not None:
                        key = (field, " ".join(text.casefold().split()))
                        if text_splits.setdefault(key, split) != split:
                            raise ValueError(f"{field} {text!r} appears in both splits")
                source = path.parent / adapter_path
                if not source.is_file():
                    raise ValueError(f"adapter file does not exist: {source}")
                resolved_source = source.resolve()
                if adapter_splits.setdefault(resolved_source, split) != split:
                    raise ValueError(f"adapter {adapter!r} appears in both splits")
                record = AdapterRecord(task_id, prompt, source, split, description, task_description, uses_state_dict)
                if records and record.conditioning_field != records[0].conditioning_field:
                    raise ValueError("All rows must use the same field for the task description")
                records.append(record)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not records:
        raise ValueError(f"{path}: manifest contains no task records")
    return tuple(records)


class AdapterDataset(Dataset[tuple[str, Tensor]]):
    """Return the policy capability (or legacy prompt) and adapter weight tokens."""

    def __init__(
        self,
        manifest: str | Path,
        schema: AdapterSchema,
        layout: AdapterLayout,
        split: str,
        *,
        canonicalize_targets: bool = False,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        if layout.schema != schema:
            raise ValueError("The token layout must be built from the dataset's adapter schema")
        self.schema = schema
        self.layout = layout
        self.canonicalize_targets = canonicalize_targets
        self.records = tuple(record for record in read_manifest(manifest) if record.split == split)
        if not self.records:
            raise ValueError(f"{manifest}: no records in the {split!r} split")
        self.conditioning_field = self.records[0].conditioning_field
        for path in {record.path for record in self.records}:
            validate_adapter_header(path, schema)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[str, Tensor]:
        record = self.records[index]
        factors = load_adapter(record.path, self.schema)
        if self.canonicalize_targets or record.uses_lora_state_dict:
            factors = {name: canonicalize(a, b) for name, (a, b) in factors.items()}
        return record.conditioning_text, self.layout.pack(factors).float()
