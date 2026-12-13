"""Check the train-only expansion and exercise its opt-in physical variants."""

from collections import Counter
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

import numpy as np

from weight_space_decoder.grasp_diversity import expand, identity, write_expansion
from weight_space_decoder.grasp_recovery import RecoveryScene, run_recovery_episode
from weight_space_decoder.so101 import ASSETS
from weight_space_decoder.synthetic_expansion import PLURALS, clean_description, expand as extend_original
from weight_space_decoder.synthetic_scene import OBJECTS, TABLE_TONES, SyntheticScene, _model_xml, _run_episode
from weight_space_decoder.synthetic_tasks import tasks as original_tasks


def source_rows():
    original = original_tasks()
    clean = [dict(row, capability_description=clean_description(row)) for row in original]
    return original + extend_original(original, clean)


class DiversityTests(unittest.TestCase):
    def test_unique_train_variants_keep_holdout_layouts_separate(self):
        original = source_rows()
        held_out = {identity(row) for row in original if row["split"] != "train"}
        training, capabilities = expand(original)
        self.assertEqual((training, capabilities), expand(original))
        self.assertEqual(len(training), 2400)
        self.assertEqual([row["diversity_index"] for row in training], list(range(2400)))
        self.assertEqual(set(Counter(row["group"] for row in training).values()), {400})
        self.assertEqual(set(Counter(row["group"] for row in training[:12]).values()), {2})
        self.assertTrue(all(row["split"] == "train" and identity(row) not in held_out for row in training))
        self.assertEqual(len({row["capability_description"] for row in capabilities}), 2400)
        for row in capabilities:
            description = row["capability_description"]
            self.assertTrue(description.startswith("A model that can pick up "))
            self.assertIn("pieces of " if row["object"] == "bread" else PLURALS[row["object"]], description)
            self.assertIn(" hold them " if row["destination"] == "hold" else " put them ", description)
            self.assertNotRegex(description, r"\d|\b(?:joint|joints|degrees|radians)\b")
        self.assertEqual([row["id"] for row in training], [row["id"] for row in capabilities])
        geometry = ("start_pan", "start_radius", "pan", "goal_radius", "object_scale", "object_yaw", "table_tone")
        self.assertEqual(len({identity(row) + tuple(row[key] for key in geometry) for row in training}), 2400)
        commands = {row["id"]: row["command"] for row in original}
        self.assertTrue(all(row["command"] == commands[row["anchor_id"]] for row in training))

    def test_cli_slice_preserves_global_indices(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in source_rows()))
            out = root / "new"
            self.assertEqual(write_expansion(source, out, offset=6, limit=12), 12)
            rows = [json.loads(line) for line in (out / "tasks.jsonl").read_text().splitlines()]
            self.assertEqual([row["diversity_index"] for row in rows], list(range(6, 18)))
            self.assertEqual(set(Counter(row["group"] for row in rows).values()), {2})

    @unittest.skipUnless((ASSETS / "so101.xml").exists(), "Needs the pinned arm XML")
    def test_opt_in_changes_xml_and_preserves_legacy_colors(self):
        row = next(task for task in source_rows() if task["table"] == "checker")
        variant = dict(row, object_scale=1.06, table_tone="sage")
        start = (0, 0, OBJECTS[row["object"]][1])
        original = ET.fromstring(_model_xml(row, start, (0, 0), 0)[0])
        updated = ET.fromstring(_model_xml(variant, start, (0, 0), 0)[0])
        plain = "asset/texture[@name='mat']"
        self.assertEqual(original.find(plain).get("rgb1"), ".15 .16 .18")
        self.assertEqual(tuple(map(float, updated.find(plain).get("rgb2").split())), TABLE_TONES["sage"][0])
        geom = "worldbody/body[@name='block']/geom[@name='object_0']"
        normal = np.array(list(map(float, original.find(geom).get("size").split())))
        changed = np.array(list(map(float, updated.find(geom).get("size").split())))
        np.testing.assert_allclose(changed, 1.06 * normal)

    @unittest.skipUnless(
        importlib.util.find_spec("mujoco") and (ASSETS / "so101.xml").exists(),
        "Needs pinned MuJoCo assets",
    )
    def test_real_new_normal_and_recovery_demonstrations(self):
        layouts, _ = expand(source_rows())
        for task in layouts[:6]:
            index = task["diversity_index"]
            seed = 4_000_001 + 1000 * index
            with self.subTest(family=task["group"]):
                with SyntheticScene(task, seed) as scene:
                    _, metrics = _run_episode(scene, render=False)
                    self.assertTrue(metrics["success"])
                    self.assertEqual(metrics["frames"], 150)
                with RecoveryScene(task, seed + 500) as scene:
                    data, metrics = run_recovery_episode(scene, render=False)
                    self.assertTrue(metrics["success"])
                    self.assertEqual(metrics["frames"], 150)
                    self.assertLess(np.linalg.norm(data["preclose_error_xy_m"]), .004)


if __name__ == "__main__":
    unittest.main()
