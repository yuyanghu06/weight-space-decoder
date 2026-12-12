from tempfile import TemporaryDirectory
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import (
    EmbeddingGemma2Config,
    EmbeddingGemma2Model,
    EmbeddingGemma2TextConfig,
    PreTrainedTokenizerFast,
)

from weight_space_decoder.text import PromptEncoder, TextConfig


class EmbeddingGemmaTests(unittest.TestCase):
    def test_projected_tokens_mask_and_official_prefix(self):
        words = ["<pad>", "<unk>", "task", ":", "sentence", "similarity", "|", "query", "red", "blue"]
        backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>",
            model_input_names=["input_ids", "attention_mask"],
        )
        text = EmbeddingGemma2TextConfig(
            vocab_size=len(words), hidden_size=16, intermediate_size=24,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, layer_types=["full_attention"], global_head_dim=8,
            hidden_size_per_layer_input=8, embedding_dim=12,
        )
        config = EmbeddingGemma2Config(text_config=text, audio_config=None, vision_config=None)
        with TemporaryDirectory() as folder:
            tokenizer.save_pretrained(folder)
            EmbeddingGemma2Model(config).save_pretrained(folder)
            encoder = PromptEncoder(TextConfig(encoder=folder, revision="test"), torch.device("cpu"))

        short = "blue"
        long = "red " * 70 + "blue"
        features, mask = encoder([short, long])
        formatted = [f"task: sentence similarity | query: {description}" for description in (short, long)]
        expected_tokens = tokenizer(formatted, padding=True, return_tensors="pt")
        with torch.no_grad():
            raw_tokens = encoder.model(**expected_tokens).last_hidden_state.float()
        expected = raw_tokens / raw_tokens.square().mean(dim=-1, keepdim=True).sqrt()
        torch.testing.assert_close(features[mask], expected[mask])
        torch.testing.assert_close(features[mask].square().mean(-1), torch.ones(mask.sum()))
        torch.testing.assert_close(mask, expected_tokens.attention_mask.bool())
        self.assertEqual(features.size(2), 12)
        self.assertGreater(features.size(1), 64)
        self.assertLess(mask[0].sum().item(), mask[1].sum().item())
        torch.testing.assert_close(encoder([short])[0][0], features[0, mask[0]], rtol=1e-4, atol=1e-5)
        self.assertFalse(any(param.requires_grad for param in encoder.model.parameters()))
        self.assertEqual(encoder.token_limit, 8192)
        with self.assertRaisesRegex(ValueError, "8192"):
            encoder(["red " * 8193])
