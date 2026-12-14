"""One pinned, frozen TinyCLIP for capability requests, live language and both cameras."""

from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL = "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M"
REVISION = "a2a8c6eaa2549ad66eb7c31b85022bf58273a26c"
DIRECTORY = Path(".runs/vla/tinyclip")
VISION_WIDTH = 256
TEXT_WIDTH = 512
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
FILES = {
    "config.json": "c586d856dbd5589b67525db9e791ee0917402405672c7773aead373efb7d7bca",
    "model.safetensors": "9339ee3d736344d0ddcaa6c03edc9f89688f08caaea5401220885233da726fcc",
    "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
    "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
}
SCHEMA = (
    f"{MODEL}@{REVISION}:front,wrist:RGB128x128:mean={MEAN}:std={STD}:"
    "patch16:interpolate_pos_encoding:last_hidden_state[64,256]:text_projection:l2[512]"
)


@cache
def _shared():
    from tokenizers import Tokenizer
    from transformers import CLIPModel

    for name, expected in FILES.items():
        if sha256((DIRECTORY / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected TinyCLIP file {name} for {REVISION}")
    model = CLIPModel.from_pretrained(
        DIRECTORY, local_files_only=True, use_safetensors=True
    ).eval().requires_grad_(False)
    tokenizer = Tokenizer.from_file(str(DIRECTORY / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return model, tokenizer


@torch.no_grad()
def embed_prompts(strings: list[str]) -> torch.Tensor:
    """Share the exact same frozen text path for generation and control."""
    if not isinstance(strings, (list, tuple)) or any(
        not isinstance(s, str) or not s.strip() for s in strings
    ):
        raise ValueError("Expected nonempty system, instruction or capability sentences")
    if not strings:
        return torch.empty(0, TEXT_WIDTH)
    model, tokenizer = _shared()
    batches = []
    for start in range(0, len(strings), 64):
        ids = [torch.tensor(t.ids) for t in tokenizer.encode_batch(list(strings[start:start+64]))]
        if max(map(len, ids)) > model.config.text_config.max_position_embeddings:
            raise ValueError("TinyCLIP supports up to 77 tokens including both boundary tokens")
        # Causal attention only sees tokens up through the original end of text.
        tokens = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=0)
        hidden = model.text_model(input_ids=tokens).last_hidden_state
        pooled = hidden[torch.arange(len(ids)), [len(row) - 1 for row in ids]]
        batches.append(F.normalize(model.text_projection(pooled).float(), dim=-1))
    return torch.cat(batches)


class FrozenEncoder(nn.Module):
    """Only the vision tower moves to the selected device. Text always runs on CPU."""

    def __init__(self):
        super().__init__()
        self.vision = _shared()[0].vision_model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def images(self, front: np.ndarray, wrist: np.ndarray) -> torch.Tensor:
        """Return CPU features for the shared projection and live policy on every device."""
        for view in (front, wrist):
            if not (
                isinstance(view, np.ndarray) and view.dtype == np.uint8
                and view.ndim == 4 and view.shape[1:] == (128, 128, 3)
            ):
                raise ValueError("Expected uint8 RGB batches of shape [B, 128, 128, 3]")
        if not len(front) or len(front) != len(wrist):
            raise ValueError("Expected equal nonempty front and wrist batches")
        pixels = torch.from_numpy(np.stack((front, wrist), axis=1)).flatten(0, 1)
        pixels = pixels.permute(0, 3, 1, 2).to(self.mean).div_(255).sub_(self.mean).div_(self.std)
        result = self.vision(pixel_values=pixels, interpolate_pos_encoding=True)
        # Preserve the spatial grid, dropping only the pooled image's class token.
        return result.last_hidden_state[:, 1:].reshape(len(front), 2, 64, VISION_WIDTH).float().cpu()

    def text(self, strings: list[str]) -> torch.Tensor:
        return embed_prompts(strings)


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION, local_dir=DIRECTORY,
                      allow_patterns=list(FILES), token=False)
    _shared()
