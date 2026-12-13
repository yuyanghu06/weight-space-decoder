"""Check split reconstruction without loading models or running any simulator."""

from collections import Counter
from contextlib import chdir
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import expanded_eval, probe_original as probe


def task(name, i):
    # Diagnostic tasks also had "train" in the original catalog.
    return dict(id=f"{name}-{i}", group=f"group-{i % 6}", capability_description=f"Can {name} {i}.",
                split="test" if name == "test" else "train")


class ProbeOriginalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.rows = {}
        self.enterContext(patch.object(expanded_eval, "_settings",
                                       side_effect=lambda split, *_: (self.rows[split], None)))
        expanded_eval.HYBRID.mkdir(parents=True)
        cache = expanded_eval.HYBRID / "text.pt"
        cache.write_bytes(b"fixture")
        for split, (count, starts) in expanded_eval.ORIGINAL.items():
            rows = self.rows[split] = [task(split, i) for i in range(count)]
            report = dict(split=split, frames=expanded_eval.FRAMES, starts=starts,
                          embeddings_sha256=probe.digest(cache), checkpoints=dict(hybrid=dict(sha256="original")),
                          per_task={r["id"]: dict(group=r["group"], description=r["capability_description"])
                                    for r in reversed(rows)},
                          trials=[dict(id=r["id"], seed=100 * j + i,
                                       methods=dict(hybrid=dict(frames=expanded_eval.FRAMES, success=False)))
                                  for j in reversed(range(starts)) for i, r in enumerate(rows)])
            (expanded_eval.HYBRID / f"{split}.json").write_text(json.dumps(report))
        self.extra = [task("new", i) for i in range(448)]
        self.tune = [task("tune", i) for i in range(24)]
        self.wording = self.rows["fit"][:8] + self.extra[:255]
        self.save("expanded592/skills.pt", self.extra)
        self.save("weightgen/data/tune.pt", self.tune)
        self.save("retry592/original.pt", self.wording[:8])
        self.save("retry592/demos.pt", self.wording[8:])
        self.save("language263/train.pt", self.wording, language=True)

    @staticmethod
    def save(filename, tasks, *, language=False):
        path = probe.RUNS / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        texts = [r["capability_description"] for r in tasks]
        if language:
            texts = [[s] for s in texts]
        torch.save(dict(ids=[r["id"] for r in tasks], tasks=tasks, texts=texts), path)

    def test_original_keeps_recorded_task_and_trial_order(self):
        rows = probe.original()
        self.assertEqual({name: sum(len(seeds) for _, seeds in cases) for name, cases in rows.items()},
                         {"fit": 144, "diagnostic": 120, "test": 30})
        self.assertEqual(rows["diagnostic"][0], (self.rows["diagnostic"][-1], (423, 323, 223, 123, 23)))
        self.assertEqual(rows["test"][-1], (self.rows["test"][0], (400, 300, 200, 100, 0)))
        self.assertEqual(rows["fit"][0], (self.rows["fit"][-1], (143,)))

    def test_matching_is_independent_of_outcomes_and_fit_order(self):
        pairs = probe.matched()
        self.assertEqual([b for a, b in pairs], self.rows["diagnostic"][::-1] + self.rows["test"][::-1])
        self.assertEqual(len({a["id"] for a, _ in pairs}), 30)
        self.assertTrue(all(a["group"] == b["group"] for a, b in pairs))
        self.assertEqual(Counter(a["group"] for a, _ in pairs), {f"group-{i}": 5 for i in range(6)})
        for split in expanded_eval.ORIGINAL:
            path = expanded_eval.HYBRID / f"{split}.json"
            report = json.loads(path.read_text())
            for trial in report["trials"]:
                trial["methods"]["hybrid"]["success"] = True
            if split == "fit":
                report["per_task"] = dict(reversed(report["per_task"].items()))
            path.write_text(json.dumps(report))
        self.assertEqual(probe.matched(), pairs)

    def test_rejects_overlap_with_extra_skills_and_tuning(self):
        held = self.rows["diagnostic"][0]
        self.save("expanded592/skills.pt", self.extra[:-1] + [held])
        with self.assertRaisesRegex(ValueError, "movement training"):
            probe.original()
        self.save("expanded592/skills.pt", self.extra)
        self.save("weightgen/data/tune.pt", self.tune[:-1] + [self.rows["test"][0]])
        with self.assertRaisesRegex(ValueError, "tuning"):
            probe.original()

    def test_rejects_held_out_description_in_wording_training(self):
        changed = dict(self.wording[-1], capability_description=self.rows["test"][0]["capability_description"])
        self.save("language263/train.pt", self.wording[:-1] + [changed], language=True)
        with self.assertRaisesRegex(ValueError, "wording"):
            probe.original()
