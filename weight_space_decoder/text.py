"""Prompt encoders with a fixed model revision for reproducible inference."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class TextConfig:
    encoder: str = "google/embeddinggemma-2"
    revision: str = "f9972ac22e696a105c482202646979e33e4b5a1e"
    # Older generators used token-wise memory. New pretraining selects "pooled".
    representation: str = "tokens"
    embedding_dim: int = 768

    def __post_init__(self):
        if self.representation not in ("tokens", "pooled"):
            raise ValueError("Text representation must be 'tokens' or 'pooled'")
        if type(self.embedding_dim) is not int or self.embedding_dim not in (768, 512, 256):
            raise ValueError("Sentence embedding_dim must be 768, 512 or 256")
        if self.representation == "tokens" and self.embedding_dim != 768:
            raise ValueError("Embedding truncation requires pooled sentence vectors")


class PromptEncoder:
    def __init__(self, config: TextConfig, device: torch.device):
        self.config = config
        self.device = device
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(config.encoder, revision=config.revision, token=False)
        model_config = AutoConfig.from_pretrained(config.encoder, revision=config.revision, token=False)
        self.prompt_prefix = ""
        self.token_limit = self.tokenizer.model_max_length
        load_options = {}
        self.is_embedding_gemma = model_config.model_type == "embedding_gemma2"
        if config.representation == "pooled":
            if not self.is_embedding_gemma:
                raise ValueError("Pooled task descriptions require an EmbeddingGemma 2 text encoder")
            if config.embedding_dim > model_config.text_config.embedding_dim:
                raise ValueError("Requested sentence width exceeds the encoder's projection width")
        if self.is_embedding_gemma:
            model_config.vision_config = None
            model_config.audio_config = None
            load_options["dtype"] = torch.float32
            self.prompt_prefix = "task: sentence similarity | query: "
            # Google specifies an 8K input context even though rotary positions extend further.
            self.token_limit = min(self.token_limit, 8192, model_config.text_config.max_position_embeddings)
        else:
            self.token_limit = min(self.token_limit, getattr(model_config, "max_position_embeddings", self.token_limit))
        self.model = AutoModel.from_pretrained(
            config.encoder, revision=config.revision, config=model_config, use_safetensors=True, token=False,
            **load_options,
        ).to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, prompts: list[str] | tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        if any(not prompt.strip() for prompt in prompts):
            raise ValueError("Task descriptions must contain text")
        formatted = [self.prompt_prefix + prompt for prompt in prompts]
        tokens = self.tokenizer(formatted, padding="longest", truncation=False, return_tensors="pt")
        length = tokens.input_ids.size(1)
        if length > self.token_limit:
            raise ValueError(
                f"The longest formatted description has {length} tokens including special tokens. "
                f"The text encoder supports at most {self.token_limit}."
            )
        tokens = tokens.to(self.device)
        features = self.model(**tokens).last_hidden_state.float()
        mask = tokens.attention_mask.bool()
        if self.config.representation == "pooled":
            # Google's pooling includes the task prefix and excludes all padding.
            sentence = features.masked_fill(~mask[..., None], 0).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            sentence = F.normalize(sentence[:, :self.config.embedding_dim], dim=-1)
            return sentence.unsqueeze(1), mask.any(dim=1, keepdim=True)
        if self.is_embedding_gemma:
            # Preserve each token direction while keeping the planner's attention inputs on a common scale.
            features = F.normalize(features, dim=-1) * math.sqrt(features.size(-1))
        return features, mask
