"""Offline camera, scaling, noise and simulation tests without downloading SmolVLA."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from weight_space_decoder.policy import HIGH, LOW, Profile, SO101Policy, rollout, source_schema
from weight_space_decoder.policy_eval import errors, profile_from_source
from weight_space_decoder.so101 import JOINTS


def profile(units="normalized"):
    zeros, ones = (0.0,) * 6, (1.0,) * 6
    return Profile(("top", "wrist"), units, zeros, ones, zeros, ones)


class TestPolicy(unittest.TestCase):
    def test_units_and_joint_ranges(self):
        p = profile()
        limits = [[-100] * 5 + [0], [100] * 6]
        np.testing.assert_allclose(p.to_radians(limits), [LOW, HIGH])
        np.testing.assert_allclose(p.from_radians((LOW + HIGH) / 2), [0] * 5 + [50], atol=1e-12)
        degree = profile("degrees")
        np.testing.assert_allclose(degree.to_radians([90] * 5 + [100]), [np.pi / 2] * 5 + [HIGH[5]])
        for units in ("degrees", "normalized", "radians"):
            p = profile(units)
            np.testing.assert_allclose(p.to_radians(p.from_radians([LOW, HIGH])), [LOW, HIGH])

    def test_camera_order_state_units_and_repeatable_noise(self):
        runner = SO101Policy.__new__(SO101Policy)
        runner.profile = profile()
        runner.rng = torch.Generator().manual_seed(17)
        runner.rngs = [runner.rng]
        runner.fixed_noise = True
        seen = []

        def predict(batch, noise):
            seen.append((batch, noise))
            return torch.zeros(1, 50, 6)

        runner.policy = SimpleNamespace(
            predict_action_chunk=predict, config=SimpleNamespace(chunk_size=50, max_action_dim=32, device="cpu")
        )
        runner.pre = lambda obs: obs
        runner.post = lambda tensor: tensor + 100
        views = {"wrist": np.zeros((3, 5, 3), np.uint8), "top": np.full((3, 5, 3), 255, np.uint8)}
        for _ in range(2):
            actions = runner.predict(views, LOW, "move")
            np.testing.assert_allclose(actions, np.tile(HIGH, (50, 1)))
        obs = seen[0][0]
        self.assertEqual(list(obs)[-2:], ["observation.images.top", "observation.images.wrist"])
        self.assertEqual(obs["observation.images.top"].shape, (3, 3, 5))
        self.assertEqual(obs["observation.images.top"].min(), 1)
        torch.testing.assert_close(obs["observation.state"], torch.tensor([-100.] * 5 + [0.]))
        torch.testing.assert_close(seen[0][1], seen[1][1])

    def test_feedback_and_replay_targets(self):
        runner = SimpleNamespace(profile=profile(), policy=SimpleNamespace(config=SimpleNamespace(chunk_size=50)))
        inputs = []

        def predict(images, state, command):
            inputs.append((images, state, command))
            return np.ones((50, 6)) * 10

        runner.predict = predict
        with patch("weight_space_decoder.policy.SO101Sim") as ctor:
            sim = ctor.return_value.__enter__.return_value
            sim.state = np.zeros(6)
            sim.images.side_effect = ["first", "second", "third"]
            record = rollout(runner, "move", frames=5, replan=2)
            self.assertEqual(sim.step.call_count, 5)
        self.assertEqual([item[0] for item in inputs], ["first", "second", "third"])
        self.assertEqual(record["joint_names"], list(JOINTS))
        self.assertEqual(record["clipped_joint_values"], 30)
        np.testing.assert_allclose(record["targets_rad"], np.tile(HIGH, (5, 1)))

    def test_average_reuses_observation_and_includes_last_partial_block(self):
        runner = SO101Policy.__new__(SO101Policy)
        padding = torch.ones(1, 2, dtype=torch.bool)
        cache_calls = []
        blocks = []

        def encode(**kwargs):
            cache_calls.append(kwargs)
            return None, {0: {"key": torch.ones(1, 2, 1, 3)}}

        def denoise(**kwargs):
            size = len(kwargs["x_t"])
            self.assertEqual(kwargs["past_key_values"][0]["key"].shape[0], size)
            self.assertEqual(kwargs["prefix_pad_masks"].shape[0], size)
            blocks.append(size)
            return torch.ones_like(kwargs["x_t"])

        model = SimpleNamespace(
            embed_prefix=lambda *a, **kw: (None, padding, padding),
            vlm_with_expert=encode, denoise_step=denoise,
        )
        runner.policy = SimpleNamespace(
            prepare_images=lambda batch: ([], []), prepare_state=lambda batch: None, model=model,
        )
        runner.post = lambda x: x * 2
        inputs = {"observation.language.tokens": None, "observation.language.attention_mask": None}
        noise = torch.arange(5.).view(5, 1, 1).expand(5, 50, 32)
        stub = SimpleNamespace(make_att_2d_masks=lambda pad, att: None)
        with patch.dict(sys.modules, {"lerobot.policies.smolvla.modeling_smolvla": stub}):
            actions = runner._one_step_average(inputs, noise)
        torch.testing.assert_close(actions, torch.full((50, 6), 2.))
        self.assertEqual(blocks, [4, 1])
        self.assertEqual(len(cache_calls), 1)

    def test_reference_rank_and_scoring(self):
        schema = source_schema(64)
        self.assertEqual(len(schema.layers), 37)
        self.assertEqual(schema.layers[-1].rank, 32)
        self.assertEqual(schema.layers[0].rank, 64)
        target = np.zeros((2, 50, 6))
        target[:, 10:, :] = 1
        metrics = errors(np.zeros((2, 1, 6)), target)
        self.assertEqual(metrics["first_10_mae_rad"], 0)
        self.assertEqual(metrics["mae_rad"], 0.8)
        self.assertEqual(metrics["per_joint_mae_rad"], [0.8] * 6)

    def test_source_profile_uses_training_order_and_shorter_horizon(self):
        cfg = {
            "chunk_size": 10, "empty_cameras": 0,
            "input_features": {"observation.images.camera1": {}, "observation.images.camera2": {}},
        }
        train = {"rename_map": {"observation.images.wrist": "observation.images.camera2",
                                 "observation.images.front": "observation.images.camera1"}}
        joints = {"names": [f"{j}.pos" for j in JOINTS]}
        info = {"fps": 30, "features": {
            "action": joints, "observation.state": joints, **dict.fromkeys(train["rename_map"]),
        }}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps(cfg))
            (path / "train_config.json").write_text(json.dumps(train))
            save_file({"observation.state.mean": torch.ones(6), "observation.state.std": torch.ones(6)},
                      path / "policy_preprocessor_step_5_normalizer_processor.safetensors")
            save_file({"action.mean": torch.full((6,), 3.), "action.std": torch.full((6,), 4.)},
                      path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
            p = profile_from_source(path, info, "normalized")
        self.assertEqual(p.cameras, ("front", "wrist"))
        self.assertEqual(p.chunk_size, 10)
        self.assertEqual(p.action_mean, (3.,) * 6)
        self.assertEqual(p.state_mean, (1.,) * 6)
