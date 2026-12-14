# Resume training the generated VLA

**December 14, 2026.** Follow the [full Windows handoff](windows-vla-handoff.md) for the active run. The restart instructions below are historical.

**Resumed December 13.** Use the [current training instructions](vla-training.md) and [milestone](../milestones/milestone.md) for the shared frozen TinyCLIP and continuous camera observations. The rest of this file preserves the earlier handoff. In the shifted benchmark, the screwdriver misses were on wider angles, as recorded in [the detailed results](beta-extrapolation.md).

**Paused December 13, 2026, in the original checkout, HEAD `3de8bd2` plus local changes.** Yuyang stopped the run for a handoff. No training or collection job is running. No new vision-language-action model (VLA), supervised generator or reinforcement checkpoint exists. The released beta is unchanged. Resume from this working directory. A fresh clone will lack the new untracked Python files, local notes and `.runs/` data.

**First action when resuming** — Inspect `git status --short`, read the [project rules](../AGENTS.md), finish the 12 missing camera replays below and implement the per-turn policy. Prove that one generated file reacts to both cameras and text before scaling. The earlier [project handoff](../HANDOFF.md) covers the old releases.

## What the user wants

Someone asks for a model that can put items into boxes by color. The generator writes the complete trainable weights of a neural policy using only that capability request. Save the file **before** picking a scene. Keep the same file on different tables.

Each turn, capture synchronized front and wrist images. Frozen encoders turn them, the system prompt and the current user instruction into numbers. Feed those inputs to the **generated VLA itself**. It chooses the next six absolute joint targets in radians, in this order — shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. Apply the limits in [so101.py](../weight_space_decoder/so101.py), advance MuJoCo one control step (1/30 simulated second) and observe again. Unchanged text embeddings can be reused. Keep the system prompt separately configurable and save it with the run. A new instruction should be usable with the same weights.

- No object coordinates, simulator IDs, task labels, success signals, or expert paths as policy inputs. No movement lookup, pretrained controller selection or hardcoded routing. The current design uses images and language alone. Joint targets are training labels. Any added robot state input is a design change to discuss.
- The scene builder can use geometry. The demonstration teacher and scorer can inspect the simulator. None of them should choose a joint action during a model trial. Keep everything offline and simulation-only.
- The old beta passes exact geometry and joints to 15 policies. The 16th uses a fixed overhead color detector. Both produce entire 150-step movements. [The two-camera ball pilot](camera-ball.md) only sees the starting images. None satisfies the new requirement. Do not silently fallback to any of these if generation fails.

## What exists on this Mac

All paths below are relative to the checkout. Treat the old runs as read-only. The new work belongs in `.runs/vla/`.

| Location | Contents and intended use |
| --- | --- |
| `.runs/general/data/<group>.npz` | **Primary movement labels.** 8,128 training layouts from 15 behaviors, 8,768 five-second motions. Recover a layout with `a["y"].reshape(int(a["count"]), -1, 6)[index]`. Skip `x` (privileged geometry) and `motor` (old controller). See [general_data.py](../weight_space_decoder/general_data.py). |
| `.runs/sorting10k/{train,validation,test}.jsonl` | 10,000 / 1,000 / 1,000 box layouts. These are scene recipes. [vla_boxes.py](../weight_space_decoder/vla_boxes.py) supplies offline demonstration actions and restores the full arm and both cameras for this behavior. |
| `.runs/vla/data/<group>-train-00000.npz` | 500 completed demonstrations, 9,798 sampled pairs of images, 93,600 six-joint commands. All 500 saved success flags were true. The 468 non-box command arrays matched the original archive exactly. The other 32 are new box demonstrations. These are **teacher replays**. |
| `.runs/vla/channels.pt`, `.runs/vla/features/*.pt` | Training-only projection and 461 cached episodes. Each cache holds compressed visual tokens, frame indices and the full action array. Cache status is recorded in `.runs/vla/cache.log`. |
| `.runs/weightgen/teachers/*.safetensors`, `.runs/weightgen/data/fit.pt`, `.runs/synthetic/expanded/episodes/<task>/*.npz` | Earlier 144 movement teachers at the top level. Avoid double-counting the exploratory subfolder. The broader 12,600-episode archive includes validation and test data. Preserve the [original splits](synthetic-training.md). |
| `.runs/skills/policies.jsonl`, `.runs/skills/<behavior>/<id>/{demos.npz,policy.safetensors}` | 448 older policies, 64 settings × 7 behaviors × 50 demonstrations. The files have seeds, targets, arm readings and wrist images. Re-render missing views from the correct original seeds before use. See [skills and backup](skill-training.md#restore-the-private-archive). |
| `.runs/expanded592/skills.pt`, `.runs/expanded592/reward/best.pt` | Earlier [592-policy experiment](expanded-generator.md), 29,600 demonstrations. The latter is the 100M diffusion and recurrent generator checkpoint proposed for reuse. SHA-256 `57ff3da4f4a08b0926dcffb77384bf51aba8a9cc37d56af26ca2aa14adde8192`. |
| `.runs/retry592/camera/after.pt`, `.runs/general/climb/best.pt`, `.runs/sorting10k/climb/best.pt` | Released beta backbone and two generation outputs. The installed shared writer hash starts `a656771fcb1f`. Preserve these files. [Public beta weights](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v0.4.0-beta.1) and earlier private [skills](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder-training-archive/tree/22551a6aa2b9def8a768546e3436ee55d6e33590/skills) and [expanded592](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder-training-archive/tree/c0564c4c79b7c007dcab241258b22426bbe0e02e/expanded592) backups. The new RGB work is local. |

### Resume data preparation

All groups have indices 0–31 except `sort_three`, which has 0–19. Missing caches for already recorded episodes are `sort` 8–31, `sort_three` 8–19 and `screwdriver` 29–31. The following commands are for the next run. Both scripts skip existing outputs.

```sh
# Run from the root of the checkout.
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=.venv/bin/python
"$P" -m weight_space_decoder.vla_data --groups sort_three --start 20 --count 12
"$P" -m weight_space_decoder.vla_cache
```

Expect 512 recordings and 512 cache files if the 12 succeed and no extra collections ran. Check flags, alignment and hashes. [vla_data.py](../weight_space_decoder/vla_data.py) captures **before** applying `actions[t]` at frame 0 and then when `t % 10 == index % 10`. Always pair images with `actions[steps]`. The loader also stores `state`, `initial`, `command` and `description` for inspection. Some descriptions leak precise angles. Keep commands separate from clean model descriptions.

**Important training gap** — the current collector samples frames sparsely. For a recurrent model that updates at every turn, render contiguous sequences or explicitly handle time gaps. A previous suggestion to add thousands of initial-only views was never run. Initial-only views cannot teach feedback. Use a fresh output directory for denser captures and their cache. [vla_cache.py](../weight_space_decoder/vla_cache.py) skips files by name and will reuse stale entries if you change the source data in place.

## Three training stages, in order

### 1. Train individual VLAs on movement demonstrations

- [vla_encoder.py](../weight_space_decoder/vla_encoder.py) loads the shared, frozen SigLIP vision tower from `lerobot/smolvla_base` revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`. Two RGB views at 128 × 128 yield `[batch, 2, 64, 768]`. Frozen MiniLM `all-MiniLM-L6-v2` yields 384 values each for system and instruction. This uses the vision tower only. The action policy still has to be trained.
- The cache projects the last dimension from 768 to 32 using the first eight training starts from each of the original 15 groups. Apply **the same saved projection once** to live tokens. Store its identity and the encoder schema with the policy. The encoder test covered shapes and freezing. It did not establish control performance.
- **Missing** — `weight_space_decoder/vla_policy.py`, the individual training loop, model schema and exports. [vla_runtime.py](../weight_space_decoder/vla_runtime.py) expects `Policy(weights, system, instructions).step(vision)` returning a CPU tensor `[B,6]`, plus `DEFAULT_SYSTEM`. Use a common layer order, shapes and initialization across teachers so corresponding weights are comparable. A proposed starting point is one neural teacher per behavior, with distinct projections for both views, language fusion and recurrent memory. The precise architecture remains open.
- Train by backpropagating error against the next joint targets. Use fresh layouts for simulation validation. Track both joint error and task completion. Continue weak teachers if validation improves. Diagnose failing teachers before using them as generator targets. Save verified teachers and their prompts, source indices and scores under `.runs/vla/teachers/`.
- Give language a real job. The same scene should sometimes require different actions, such as moving a red piece first versus moving a blue one first. Collect corresponding demonstrations and system-prompt variations. The present single-goal data cannot establish that the policy follows arbitrary text. Check changes in task success with each view masked or swapped and instructions changed, including after motion starts.

### 2. Train the generator on those VLA weights

**Missing** — `vla_generator.py`, its trainer and `.runs/vla/supervised.pt`. Reuse the [eight-step diffusion planner](../weight_space_decoder/hybrid_plan.py) and [recurrent weight decoder](../weight_space_decoder/hybrid_decoder.py) as a starting point. The old output shapes describe precomputed movements. Replace the output layers and train them against the individual VLA tensors. Pass a summary of each generated layer to the next. Predict every trainable layer, including perception-to-action fusion, pickup and gripper control. The frozen encoders stay shared.

The old 100M figure describes the source checkpoint. Count reused, frozen and trainable parameters separately after changing the decoder. Use the 24 training descriptions per group in [general_prompts.py](../weight_space_decoder/general_prompts.py). Keep `tune` for selection and `test` for reporting. Save complete weights and schema before any scene is selected. Test exports with the teacher directory unavailable. Measure generated versus individual policies on identical starts and with withheld phrasings.

### 3. Hill climb the shared generator, three behaviors at a time

[vla_climb.py](../weight_space_decoder/vla_climb.py) is an unfinished draft. It expects `load`, `generate`, `propose` and `save` from the missing generator. [vla_runtime.py](../weight_space_decoder/vla_runtime.py) imports the missing policy. Neither path has been validated end to end. The Rust launcher has partial opt-in changes. Python desktop generation still falls through to an older model for `WSD_GENERATOR=vla`. **Do not use the app as evidence of VLA generation yet.**

1. Freeze the supervised baseline. Propose changes to the **shared generator**. Generate one file per prompt per candidate and record its hash. Compare it with the incumbent on identical layout seeds. Keep the generated file unchanged across those layouts. Never tune each exported policy to a scene.
2. Score only after physics runs. [general_policy.reward](../weight_space_decoder/general_policy.py) gives a positive or negative completion term plus bounded progress based on distance, lift, contact or stability. [sorting_policy.reward](../weight_space_decoder/sorting_policy.py) scores matched items, distance and errors. Every failure must remain negative. For generic sorting allow any correct order. Validate explicit sequences separately.
3. Reject any lost success on a paired layout. Require better mean reward on the active group. Recheck **all 16** after each candidate stage on separate fixed validation layouts, including future groups. Roll back lost successes and declines in active or overall mean reward. Preserve stage checkpoints and recheck the retained model against the original on a larger comparison. Fix regressions on training or validation data only.
4. Freeze before the final comparison. Test fresh layouts, unseen descriptions and out-of-range configurations. Report per-behavior gains, losses and distances separately from app scene selection. Use fresh final seeds if results inform another fix. Equal success on small batches does not prove convergence.

Draft streams start at train 200000, guard 210000 and test 220000. Box `guard` maps to `validation`. Draft defaults of one round, one paired layout per behavior, one guard layout and two test layouts are smoke tests only. Use a separate folder for smoke tests. Time full per-turn runs before committing to the earlier search size. Check the difference between replay settling time and the draft runtime horizon before comparing scores.

## Exact previous environments and hill-climbing settings

[general_layouts.py](../weight_space_decoder/general_layouts.py) defines the first 15 groups, in the order below. Numbers are nominal ranges before reset jitter. Distances are millimeters in this table and meters in code. Angles are radians unless marked °. Radii are measured from the shoulder. Tables vary between plain and checkered. [synthetic_expansion.py](../weight_space_decoder/synthetic_expansion.py) defines object and destination palettes.

| Stage | Group | Demonstration layouts | What varies and what counts |
| --- | --- | ---: | --- |
| 1 | `ball` | 1,024 | Roll a 15 mm radius ball into a square. Start x 211–226, y ±32. Push 65–82 at 29–114° either side. Require rolling, no lifting and a settled finish. |
| 1 | `sort` | 256 | Two colored cubes onto matching pads. Symmetric starts at ±0.18–0.31, radius 193–211. Goals ±0.95–1.28, radius 192–211. Independent color sides. |
| 1 | `sort_three` | 192 | Three cubes near −0.4, 0, +0.4, radii 193–216. Two pads on one side at 0.97–1.00 and 1.56–1.62, one opposite at 0.97–1.47. Goal radii 191–215. Shuffle assignments. |
| 2 | `push` | 1,024 | Slide a tile, block or puck into the square. Same start and travel ranges as ball. Require at least 45 mm displacement and the full footprint inside. |
| 2 | `pull` | 512 | Grip and draw a piece toward the arm. Pan ±0.26, start radius 211–238, goal 150–170. Release close to the mark. |
| 2 | `stack` | 512 | Stack on a support of varying height. Start pan ±0.135, radius 193–222. Destination ±0.61–0.98, radius 192–219. Require a stable release. |
| 3 | `rotate` | 512 | Turn the dial 30–120° either way to its mark. Dial pan ±0.31, radius 181–215. |
| 3 | `drawer` | 512 | Pull the handle and leave the drawer open. Pan ±0.79, radius 176–205, travel 50–68. |
| 3 | `tool` | 512 | Pick up a plunger and press a recessed button with its tip. Start pan ±0.14, radius 180–207. Button ±0.62–0.86, radius 180–208. |
| 4 | `hold` | 512 | Lift and hold a toy, stick, cube or block. Common pickup ranges below. No destination. |
| 4 | `bowl` | 512 | Colored cube into a white, red, blue or green bowl. |
| 4 | `target` | 512 | Colored block onto a white, red, blue or green target. |
| 5 | `box` | 512 | One colored cube into a brown or gray box. Distinct from multi-item color sorting. |
| 5 | `food` | 512 | Brown bread or yellow banana onto a colored plate. |
| 5 | `screwdriver` | 512 | Colored screwdriver into a box or onto a black mat. Larger angular gap of 0.85. |
| Separate | `sort_boxes` | 10,000 scene recipes | Two or three cubes, blocks or cylinders into matching open boxes. Piece radii 191–221, bin radii 190–220. Vary yaw, friction, mass, light, rim dimensions and table. Held-out pairings include red puck, cyan block and blue cube. |

Stages 4–5 use start pan ±0.17 and start/goal radii 195–218. Where there is a target, its absolute pan is 0.56–1.06, with at least 0.56 separation from the start, or 0.85 for screwdriver. The first 15 use [these scene classes](../weight_space_decoder/skill_scene.py), [ball](../weight_space_decoder/skill_ball.py), [three cubes](../weight_space_decoder/probe_three.py) or [original placements](../weight_space_decoder/synthetic_scene.py). The [box layouts](../weight_space_decoder/sorting_layouts.py) have their own sampler. In the VLA draft the sixteenth behavior gets its own final stage.

### Reproduce a prior layout exactly

Use the sampler **and** the reset seed. The task description alone omits random variation.

```python
from weight_space_decoder.general_layouts import task_for, seed_for, scene
group, split, i = "pull", "train", 100000
task, seed = task_for(group, split, i), seed_for(group, split, i)
with scene(task, seed) as sim:
    pass  # Same physical start as the first paired pull trial.
```

- **General search.** [general_climb.py](../weight_space_decoder/general_climb.py), `.runs/general/climb/config.json` and `history.json`. Random seed 801745. Five trios, 12 proposals each, 8 train layouts per behavior per round, indices 100000–100095 per group. Each proposal changed shared calibration, pickup or transfer weights. Same wording `prompts(group,"train")[0]` for every layout. Guard indices 0–15 for all 16 groups after each stage, 256 trials. For the separate box guard use `layout("demo", 80000000 + i)`.
- **Selection and independent checks.** `.runs/general/confirmed/{prompts,trials}.jsonl` includes the selected model's prompt hashes, actual tasks, seeds and trial results. Selection used test indices 1000–1099 and the first eight of these for each rewording. Independent check 3000–3063 after freezing. For box evaluation use `layout("demo", 81000000 + i)`. See `.runs/beta/independent/` and `.runs/beta/reports/`.
- **Separate box search.** [sorting_climb.py](../weight_space_decoder/sorting_climb.py), `.runs/sorting10k/climb/paired-*.json`. One hundred comparisons on batches of 100 train layouts, 38 changes accepted. Validation and test indices 0–999 in their own streams. This was the only 10,000-layout search.
- **Outside training ranges.** `.runs/beta-extrapolation/manifest.jsonl` stores all 3,072 exact configurations, including altered values that a seed alone cannot reproduce. Use the stored `task` and `seed`, plus `layouts.py`, `trials.csv` and `by_behavior.csv` in that folder. Indices 52000–52063 cover control, mild and strong shifts. Keep this benchmark out of training.

## What the results actually showed

- [The prior search](general-beta.md) kept four changes from **push / pull / stack**. One dial success raised the guard score from 255/256 to 256/256. Stages 1 and 3 failed guard checks. Stages 4 and 5 initially passed but a larger comparison revealed a lost stick hold and a lost banana placement. The release used stage 2 plus language refinement. See `.runs/beta/reports/before-rollback.json`. Do not assume the last stage is best.
- Familiar prompts were already at 1,600/1,600. Reworded requests rose from 455/640 to 584/640 after the whole process. Most improvement came from language refinement. The app picked the right scene family for 70/80 new requests and achieved 552/640 combined. Independent familiar-wording trials were 1,024/1,024 for both models. These scores used the old sensors.
- [Box validation](general-sorting.md) stayed at 1,000/1,000 before and after hill climbing. Mean center error fell from 2.176 to 1.347 mm. Track accuracy even when completion saturates.
- [Outside the training ranges](beta-extrapolation.md), the beta passed 1,943/2,048 shifted trials. Closer pickups for holding and screwdriver placement, and closer pull destinations, accounted for 93 misses. Include those failure types in future development layouts with new seeds. Compare against a teacher on the same starts to distinguish impossible setups from policy failures.

**Handoff checkpoint** — Collection was stopped deliberately. The first missing piece is a trained, per-turn VLA. There is no new model score to report, no release to publish and no active training job to monitor.
