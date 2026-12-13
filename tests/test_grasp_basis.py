"""Check one-basis reconstruction and the exact 24-task comparison schedule on CPU."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from weight_space_decoder import grasp_basis as basis
from weight_space_decoder.adapters import AdapterSchema, LayerSpec, load_adapter, save_adapter
from weight_space_decoder.multilayer_generator import HEAD, decode
from weight_space_decoder.policy import Profile
from weight_space_decoder.smolvla import BASE_MODEL, BASE_REVISION


class WiderBasisTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(17)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.reference = self.root / "compare"
        self.admitted = [dict(id=f"row-{i:03}", group=str(i % 6), split="train", command=f"Lift {i}",
                              capability_description=f"Lift item {i}") for i in range(66)]
        self.indices = list(range(1, 67))
        self.tasks = [dict(id="held", split="test", capability_description="Other")] + self.admitted
        self.chosen = basis.select(self.admitted, 4)
        self.plan = dict(split="train", per_family=4, starts=3, seed_base=70_000_000, seed_stride=100,
                         frames=150, fps=30, actions_per_observation=[50, 10], alignment_before_action=33,
                         selected_ids=[self.admitted[i]["id"] for i in self.chosen],
                         noise_seeds=list(basis.DRAW_SEEDS), trials=[])
        for i in self.chosen:
            task = self.admitted[i]
            path = self.reference / "traces" / "50" / "reconstructed" / f"{task['id']}.json"
            start = 70_000_000 + self.indices[i] * 100
            seeds = [start, start + 1, start + 2]
            records = [dict(seed=s, initial_rad=[float(s)], states_rad=[0] * 150, targets_rad=[0] * 150,
                            object_xyz=[[0.]] * 150, clipped_joint_values=0,
                            metrics=dict(goal_xy_m=[0., 0.], success=s == start, frames=150)) for s in seeds]
            basis.write_json(path, dict(task=task, seeds=seeds, records=records,
                                        adapter_sha256="a" * 64, actions_per_observation=50))
            self.plan["trials"].extend(
                dict(id=task["id"], seed=s, method="reconstructed", adapter_sha256="a" * 64,
                     trace_sha256=basis.digest(path), success=s == start, actions_per_observation=50)
                for s in seeds
            )

    def test_changed_seed_or_reference_trace_rejected(self):
        args = self.reference, self.plan, self.admitted, self.indices, self.tasks, self.tasks
        self.plan["trials"][0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            basis.paired_settings(*args)
        self.plan["trials"][0]["seed"] -= 1
        self.plan["trials"][0]["trace_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed reference"):
            basis.paired_settings(*args)

    def test_width_64_uses_true_local_scores_and_replays_only_reconstructions(self):
        profile = self.root / "profile.json"
        Profile(("wrist",), "radians", [0.] * 6, [1.] * 6, [0.] * 6, [1.] * 6).save(profile)
        files = dict(accepted=self.root / "accepted.jsonl", tasks=self.root / "tasks.jsonl",
                     capabilities=self.root / "capabilities.jsonl", vectors=self.root / "capabilities.pt",
                     profile=profile)
        for key in ("tasks", "capabilities"):
            files[key].write_text("".join(json.dumps(task) + "\n" for task in self.tasks))
        keys = [(t["id"], t["capability_description"]) for t in self.tasks]
        torch.save(dict(keys=keys, vectors=torch.randn(len(keys), 5)), files["vectors"])
        names = [f"linear.{i}" for i in range(37)] + [HEAD]
        schema = AdapterSchema(BASE_MODEL, BASE_REVISION, tuple(LayerSpec(n, 32, 32, 32) for n in names))
        with files["accepted"].open("w") as stream:
            for task in self.admitted:
                target = self.root / f"{task['id']}.safetensors"
                factors = {name: (torch.eye(32), torch.randn(32, 32) if j < 2 or name == HEAD
                                  else torch.zeros(32, 32)) for j, name in enumerate(names)}
                save_adapter(target, factors, schema=schema)
                print(json.dumps(dict(task, adapter=target.name, adapter_sha256=basis.digest(target),
                                      successes=4, trials=5)), file=stream)
        self.plan["hashes"] = {k: basis.digest(p) for k, p in files.items()}
        basis.write_json(self.reference / "summary.json", self.plan)
        make_space = basis.make_space
        expected = {}

        def build(paths, specs, work, width, **kwargs):
            self.assertEqual((len(paths), width), (66, 64))
            result = make_space(paths, specs, work, width, **kwargs)
            objective = result[-1]
            space = sorted((work / "space").glob("*.safetensors"))
            for i in self.chosen:
                expected[self.admitted[i]["id"]] = decode(objective.coordinates[i], specs, space)
            return result

        def compare(runner, swap, task, seeds, adapters, intervals, output):
            self.assertEqual(intervals, [50])
            self.assertEqual(list(adapters), ["reconstructed_64"])
            actual = load_adapter(adapters["reconstructed_64"], schema)
            torch.testing.assert_close(actual, expected.pop(task["id"]))
            path = Path("traces/50/reconstructed") / f"{task['id']}.json"
            reference = basis.read_json(self.reference / path)
            self.assertEqual(seeds, reference["seeds"])
            basis.write_json(output / path, reference)
            return [dict(seed=s, trace=str(path), success=i > 0, both_jaws_contact=True, grasped_lift_3cm=True,
                         horizontal_error_mm=1., vertical_error_mm=2., peak_lift_mm=45.) for i, s in enumerate(seeds)]

        scratch = self.root / "work"
        output = self.root / "output"
        with redirect_stdout(StringIO()), patch.object(basis, "make_space", side_effect=build) as fit, \
                patch.object(basis, "SO101Policy"), patch.object(basis, "FullAdapterSwap"), \
                patch.object(basis, "compare_task", side_effect=compare) as replay:
            result = basis.run(files["accepted"], self.root, self.reference, output,
                               profile=profile, scratch=scratch)
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(replay.call_count, 24)
        self.assertEqual(expected, {})
        self.assertEqual(list(scratch.iterdir()), [])
        self.assertEqual(result, basis.read_json(output / "summary.json"))
        self.assertEqual(result["totals"]["50"]["reconstructed_64"]["successes"], 48)
        self.assertEqual(result["paired"], dict(reference_successes=24, gained=48, lost=24))
        profile.write_text("changed")
        with self.assertRaisesRegex(ValueError, "profile changed"):
            basis.run(files["accepted"], self.root, self.reference, output, profile=profile)


if __name__ == "__main__":
    unittest.main()
