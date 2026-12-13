# Seven simulated SO-101 behaviors

Each policy controls one tabletop setup. The 64 settings in each family vary the movement itself. Each setting has a short command for the demonstration and a separate capability description to pair with the learned weights. All 448 policies were trained independently. The [expanded research generator](expanded-generator.md) uses these weights. The desktop text generator has not been trained on them.

| Behavior | What the robot must do |
| --- | --- |
| Stack | Lift a loose cube or rectangular block at least 3 cm, release it onto a second loose block and leave both stable for half a second. |
| Sort | Lift two different colored cubes in the requested order and leave each resting on its matching pad. |
| Push | Slide a free piece at least 4.5 cm into the target without picking it up. The entire piece must finish inside. |
| Pull | Grip a piece and draw it toward the robot along the table, then release it within 1.2 cm of the target. |
| Rotate | Grip a dial, turn it 30°, 60°, 90° or 120° in either direction and leave it within 4° of its mark. |
| Open a drawer | Pull the handle until the sliding drawer has opened at least 80% of the requested travel. It must remain open after the motion. |
| Use a tool | Pick up a free plunger and use its tip to depress a recessed spring button at least 5 mm for 0.3 seconds. Touching the button directly fails. |

## Results

Each row covers 64 policies and 3,200 successful demonstrations. The final run retained 22,400 different demonstrations from 22,461 attempts. Each policy ran five times in MuJoCo from fresh starts. For comparison, the last column replays the first successful demonstration for the same setting on the same starts, ignoring the camera and arm readings.

| Behavior | Learned policy | Fixed replay |
| --- | ---: | ---: |
| Stack | 320/320 | 320/320 |
| Sort | 320/320 | 320/320 |
| Push | 319/320 | 316/320 |
| Pull | 320/320 | 292/320 |
| Turn a dial | 315/320 | 271/320 |
| Open a drawer | 320/320 | 320/320 |
| Press a button with a tool | 320/320 | 241/320 |
| **Total** | **2,234/2,240 (99.7%)** | **2,080/2,240 (92.9%)** |

Of the 448 policies, 442 passed all five trials and six passed four. The trained policies succeeded on 160 starts that fixed playback missed. Fixed playback succeeded on six starts that the trained policies missed. In two drawer trials the simulator limited 23 wrist commands to the allowed range. The largest correction was 0.0011 radians.

The test measures repeatability with small changes around each trained setup. For example, sorting varies cube positions by up to 1.5 mm per axis. Fixed replay also passes every stacking, sorting and drawer trial. These scores cannot establish robustness to much larger changes, new prompts, unfamiliar objects or a physical arm.

## How a policy learns

The scripted demonstrator can see object positions. It plans commands for the six joints. MuJoCo simulates the contacts at 600 Hz while the controller runs at 30 Hz. Only successful demonstrations enter training. The collector records failed starts too, including poses the expert cannot reach.

The learned policy gets six measured arm angles and a 256 × 256 wrist image. It has no access to the object's position, the expert plan or the task description during playback. The first 62 commands use the existing pickup network to predict the beginning of each movement. The remaining 88 depend on two poses predicted in that first part. The 150 commands cover five seconds. Sorting uses one file with two sets of weights and takes a fresh observation at command 150 before moving the second cube.

For each segment, the trainer learns 16 movement components and initializes their prediction from wrist and arm measurements by fitting a linear map. It then uses 24 full-batch Adam updates to refine the movement network. Temporary fits use 40 demonstrations. The other ten measure how accurately each of 25 combinations of settings predicts the joint commands. These settings control how strongly the first and second parts of the movement respond to changes in the inputs. The final fit starts over and uses all 50 demonstrations.

The first run missed 41 of 320 dial turns. In the final run, the demonstrator relaxes its grip as it lifts so the fixed finger is less likely to drag the pointer off its mark. All 64 dial policies use fresh recordings with this release. All seven behaviors use the revised training procedure. The final evaluation starts at seed 280,000,000, separate from training and the first evaluation. Test results never select the fit for an individual policy.

These are standalone movement policies. No SmolVLA weights or text generators are updated. The single-movement files use the existing SO-101 movement v1 format. The sorting file stores two rows in the same parameter order. Use `skill_train.load_movements` for either format.

## Reproduce the run

Use the project Python environment with MuJoCo, the pinned SO-101 meshes and working offscreen rendering. The recorded run used MuJoCo 3.17.0. Run from the repository root. The example uses a separate directory to preserve the original results.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=.runs/skills-replay
.venv/bin/python -m weight_space_decoder.skill_collect --output "$out" --workers 6
.venv/bin/python -m weight_space_decoder.skill_train --output "$out" --workers 1
.venv/bin/python -m weight_space_decoder.skill_eval --output "$out" --workers 1
.venv/bin/python -m weight_space_decoder.skill_audit --output "$out"
.venv/bin/python -m weight_space_decoder.skill_control --output "$out" --workers 4
.venv/bin/python -m unittest discover -s tests -p 'test_skill*.py'
```

For a small run, add `--behaviors stack --start 0 --stop 1` to collection, training and evaluation. Omit the full audit and fixed replay. The collector reuses a verified completed task if the scene and data match. Use a fresh directory when changing a scene. No command connects to hardware.

## Inspect or replay one file

The original local run lives at `.runs/skills`. Its `policies.jsonl` pairs the task text with relative paths and checksums. Each task folder holds the demonstrations, an attempt log, a training record, one weight file and the per-trial outcomes. The `demos.npz` arrays contain seeds, positions before each command and after the final command, targets in radians and one wrist image per segment. Only the first six position columns are arm observations. Other columns record scene motion for inspection.

```python
from pathlib import Path
from weight_space_decoder.skill_scene import family
from weight_space_decoder.skill_train import load_movements
from weight_space_decoder.skill_eval import rollout

module = family("sort")
task = module.tasks()[0]
weights = load_movements(Path(".runs/skills/sort") / task["id"] / "policy.safetensors")
with module.Scene(task, 290000000) as scene:
    print(rollout(scene, weights))
```

## Restore the private archive

The `skills` folder in the private training archive has eight ZIP files. Check the downloads against `SHA256SUMS` and extract them into the same empty directory. The file `policies.zip` contains all weights, training and evaluation records, the paired index, results and fixed replay scores. Each of the seven `*-demos.zip` files holds the demonstrations and attempt logs for one behavior. Use the restored directory as `--output` for the audit.
