"""Small offline training sets with both single and sequential movements."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from weight_space_decoder import expanded_skills as skills
from weight_space_decoder.generated_movement import flat_size
from weight_space_decoder.skill_collect import DEMOS, digest, task_list, task_seed
from weight_space_decoder.skill_scene import family
from weight_space_decoder.skill_train import save_movements


class ExpandedSkillTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def fixture(self, behavior, index=0, value=1):
        task = task_list(behavior)[index]
        folder = self.root / behavior / task["id"]
        folder.mkdir(parents=True)
        count = 2 if behavior == "sort" else 1
        policy = folder / "policy.safetensors"
        weights = torch.stack([torch.full((flat_size(),), float(value + k)) for k in range(count)])
        save_movements(policy, weights)

        # The first attempt failed. Only the next 50 should become training seeds.
        first = task_seed(behavior, index)
        attempts = [dict(seed=first + i, success=i > 0) for i in range(DEMOS + 1)]
        seeds = np.arange(first + 1, first + DEMOS + 1)
        wrist = np.zeros((DEMOS, count, 256, 256, 3), dtype=np.uint8)
        states = np.zeros((DEMOS, count * 150 + 1, 7), dtype=np.float32)
        targets = np.zeros((DEMOS, count * 150, 6), dtype=np.float32)
        for part in range(count):
            states[:, part * 150, 0] = value + part
            wrist[:, part, 1, value + part, 0] = 255
            targets[:, part * 150:(part + 1) * 150, 0] = -(value + part)
        targets[:, :, 1] = np.arange(DEMOS)[:, None] / 100
        data = folder / "demos.npz"
        np.savez_compressed(data, seeds=seeds, qpos=states, targets_rad=targets, wrist=wrist)
        collection = dict(task=task, source_sha256=digest(Path(family(behavior).__file__)),
                          attempts=attempts, accepted=DEMOS, demos_sha256=digest(data))
        training = dict(id=task["id"], behavior=behavior, demos=DEMOS, segments=[{}] * count,
                        demos_sha256=collection["demos_sha256"], policy_sha256=digest(policy))
        (folder / "collection.json").write_text(json.dumps(collection))
        (folder / "training.json").write_text(json.dumps(training))
        return folder, task, weights

    def test_saved_cache_keeps_skill_and_segment_order_and_exact_weights(self):
        # No evaluation files are present. Sorting has one seed row for both movements.
        fixtures = [self.fixture("stack"), self.fixture("sort", value=2),
                    self.fixture("sort", index=1, value=4)]
        tasks = [task for _, task, _ in fixtures]
        output = self.root / "new" / "skills.pt"
        with (patch.object(skills, "BEHAVIORS", ("stack", "sort")),
              patch.object(skills, "task_list", side_effect=[tasks[:1], tasks[1:]])):
            skills.prepare(self.root, output)
        saved = torch.load(output, map_location="cpu", weights_only=True)
        self.assertEqual(set(saved), {"ids", "tasks", "seeds", "weights", "x", "y"})
        self.assertEqual(saved["ids"], [task["id"] for task in tasks])
        self.assertEqual(saved["tasks"], tasks)
        self.assertEqual(saved["weights"].shape, (5, 24800))
        self.assertTrue(torch.equal(saved["weights"], torch.cat([w for _, _, w in fixtures])))
        self.assertEqual(saved["x"].shape, (5, 50, 18))
        self.assertEqual(saved["y"].shape, (5, 50, 150, 6))
        values = torch.arange(1, 6, dtype=torch.float32)
        torch.testing.assert_close(saved["x"][:, 0, 0], values)
        torch.testing.assert_close(saved["x"][:, 0, 6], values)
        torch.testing.assert_close(saved["y"][:, 49, 149, 0], -values)
        starts = torch.tensor([task_seed("stack", 0), task_seed("sort", 0), task_seed("sort", 1)])
        torch.testing.assert_close(saved["seeds"], starts[:, None] + torch.arange(1, 51))
        with self.assertRaises(FileExistsError):
            skills.prepare(self.root, output)

    def test_training_must_match_task_demonstrations_and_policy(self):
        folder, task, _ = self.fixture("push")
        path = folder / "training.json"
        original = json.loads(path.read_text())
        for field, value in (("id", "other"), ("behavior", "pull"), ("demos", 49),
                             ("segments", [{}, {}]), ("policy_sha256", "bad"), ("demos_sha256", "bad")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(original, **{field: value})))
                skills._read_skill(folder, task, 0)
        path.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            skills._read_skill(folder, dict(task, command="changed"), 0)
        with self.assertRaises(ValueError):
            skills._read_skill(folder, task, 1)
        (folder / "demos.npz").write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "training data changed"):
            skills._read_skill(folder, task, 0)

    def test_feedback_weights_and_nonfinite_observations_are_rejected(self):
        folder, task, _ = self.fixture("stack")
        with (patch.object(skills, "load_movements", return_value=torch.ones(1, flat_size(True))),
              self.assertRaisesRegex(ValueError, "V1 weights")):
            skills._read_skill(folder, task, 0)
        pairs = [(torch.full((DEMOS, 18), torch.nan), torch.ones(DEMOS, 150, 6))]
        with (patch.object(skills, "examples", return_value=pairs),
              self.assertRaisesRegex(ValueError, "observations")):
            skills._read_skill(folder, task, 0)
