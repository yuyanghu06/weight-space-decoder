from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from torch.nn import functional as F
from transformers import (
    EmbeddingGemma2Config, EmbeddingGemma2Model, EmbeddingGemma2TextConfig, PreTrainedTokenizerFast,
)

from weight_space_decoder.text import PromptEncoder, TextConfig


class PooledConditioningTests(unittest.TestCase):
    def test_sentence_vectors_match_masked_mean_and_matryoshka_truncation(self):
        torch.manual_seed(7)
        words = ["<pad>", "<unk>", "task", ":", "sentence", "similarity", "|", "query", "red", "blue", "block"]
        vocab = {word: index for index, word in enumerate(words)}
        backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
                                            model_input_names=["input_ids", "attention_mask"])
        tiny_text = EmbeddingGemma2TextConfig(
            vocab_size=len(vocab), hidden_size=16, intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
            hidden_size_per_layer_input=8, layer_types=["full_attention"], embedding_dim=768,
        )
        model = EmbeddingGemma2Model(EmbeddingGemma2Config(text_config=tiny_text, vision_config=None,
                                                          audio_config=None)).eval()
        descriptions = ["red", "blue block " * 35]
        formatted = [f"task: sentence similarity | query: {text}" for text in descriptions]
        inputs = tokenizer(formatted, padding=True, return_tensors="pt")
        with torch.no_grad():
            projected = model(**inputs).last_hidden_state
        raw_means = torch.stack([row[valid.bool()].mean(0)
                                 for row, valid in zip(projected, inputs.attention_mask, strict=True)])

        with TemporaryDirectory() as tmp:
            tokenizer.save_pretrained(Path(tmp))
            model.save_pretrained(Path(tmp))
            for width in (768, 512, 256):
                with self.subTest(width=width):
                    config = TextConfig(encoder=tmp, revision="local", representation="pooled", embedding_dim=width)
                    encoder = PromptEncoder(config, torch.device("cpu"))
                    memory, mask = encoder(descriptions)
                    self.assertEqual(tuple(memory.shape), (2, 1, width))
                    torch.testing.assert_close(mask, torch.ones((2, 1), dtype=torch.bool))
                    torch.testing.assert_close(memory[:, 0], F.normalize(raw_means[:, :width], dim=-1))
                    torch.testing.assert_close(encoder(descriptions[:1])[0], memory[:1], atol=1e-5, rtol=1e-4)
                    self.assertFalse(memory.requires_grad)


if __name__ == "__main__":
    unittest.main()
