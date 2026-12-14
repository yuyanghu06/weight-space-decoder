# SO-101 movement and weight generation handoff

December 13, 2026

**On Windows, start with the [Windows VLA handoff](docs/windows-vla-handoff.md).**

**Resuming model training?** Start with the [current VLA training guide](docs/vla-training.md) and [live milestone](milestones/milestone.md). The [prior handoff](docs/vla-training-handoff.md) preserves the original data and all 16 simulation settings. The demo below runs the earlier controller.

## Current demo

[Install the beta](README.md#install-the-beta). Follow the [walkthrough](DEMO.md#run-the-current-demo) and check the [measured results](docs/general-beta.md). Only box sorting uses the overhead camera. Other policies read tracked positions and dimensions directly in MuJoCo.

## Archived v0.3.0 demo

[Install v0.3.0 Alpha](https://github.com/yuyanghu06/weight-space-decoder/tree/v0.3.0) and follow the [live walkthrough](DEMO.md#run-the-current-demo). The installer verifies the [generator checkpoint](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/generated-movement-v2) at `.runs/weightgen/generator.pt`.

The prompt supplies all the information the generator uses to write 25,576 values in 21 tensors. The app saves those weights before choosing the simulator layout. The generated model uses wrist images at steps 0 and 88 and six joint angles to control the arm. The 150 planned commands are followed by 300 steps at the last target. The [Mac guide](app/info.md) explains how to reopen a saved model and replay the original run.

### Simulation results

Using the generated weights, the arm completed **139/144** trials on familiar training tasks with new starting positions and **106/120** trials across 24 separate diagnostic tasks. It completed **23/30** trials on six tasks held out from training. The same count held after extending the trials to 450 steps. The sample covers only five starts per test task. The arm missed the white target in all five green-block placements.

Each trial used the correct simulator layout. The scores do not measure how often a free-form prompt selects the intended scene. [Training, comparisons and reproduction instructions](docs/movement-generation.md)

## Earlier v0.2.0 demo

The [archived v0.2.0 video](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.2.0/Weight-Space-Decoder.mp4) shows the earlier [movement model](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/movement-v0.2.0). It selected a scene and exported the pickup and a left, right or hold movement. The video predates the v0.3.0 generator.

### What the earlier experiments established

The [pickup and placement study](docs/grasp-training.md#learning-the-entire-pickup-and-placement) separated learning the motion from choosing the direction. On 30 fresh starts across six previously tested settings, the policy with generated SmolVLA weights alone completed 1. Adding the learned movements and using that policy to choose a direction completed 23. Taking the direction from the original arm command completed 30. All seven missed turns happened when the generated policy chose to hold instead.

The v0.2.0 release used the request and matched scene to choose the direction. It added a color filter for the wrist image and a later correction when placing objects. The earlier 30-start comparison did not evaluate these changes or the desktop text matcher. The experiments cover simulated tabletop tasks. Movement toward arbitrary targets and physical robot operation remain unverified.

[Paired measurements](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder/tree/grasp-study/grasp/results) · [Generator training](docs/full-policy-training.md) · [Synthetic training and the 50-demo baseline](docs/synthetic-training.md)

## Earlier v3 research demo

The remaining examples refer to earlier SmolVLA experiments. Local paths under `.runs/` refer to files from the original research checkout. A fresh installation of the Mac app omits these experiments.

The [synthetic continuation](docs/synthetic-training.md#results-on-new-layouts) used 240 training settings. It completed none of 30 test trials on new layouts. Directly fitted policies completed 18 of 30 after seeing demonstrations for those exact settings. The expanded generator was saved separately.

The [v3 generator](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v3) held the cube in 18 of 20 shifted starts and placed it in the tray in 16 of 20. Both skills were trained in simulation. A diffusion model created a plan and a decoder wrote the SmolVLA weights layer by layer. This work did not establish reliable control on a new task from text alone.

The [v3 instructions](DEMO.md#earlier-v3-demonstration) refer to the local comparison video `.runs/demo-show/hold-vs-place.mp4` and demo package `.runs/hackathon-demo.zip`.

Run from this checkout with the cached models and a new output folder for each command.

```sh
export HF_HUB_OFFLINE=1
bash examples/hackathon.sh hold .runs/handoff-hold
bash examples/hackathon.sh 'In simulation, carry the red block to the tray on the right and let go.' .runs/handoff-place
```

Each run saves the generated adapter, a video and `targets.json`. The simulator reads 150 rows of six absolute joint angles in radians at 30 Hz. No physical arm is involved.

## Earlier training on Quadrillion

The [adapter search](docs/more-loras.md) found 73 additional files. We [cleaned 64 descriptions](examples/lora-cleaned.jsonl) and kept 19 files related to evaluation tasks out of training. The [expanded runs](docs/expanded-training.md) added 17 or 45 examples. Both had 40 distinct descriptions including the two simulator skills.

We continued the 33-, 50- and 78-example models twice for **2,875 additional updates across six runs**. Each run stopped after three learning-rate reductions and a final stall. The 50-example model won both validation comparisons. The first round used full descriptions and selected after rescaling the weights. Its validation error improved from 0.9814 to 0.9702 at step 50. The second hid parts of the public training text vectors and selected before rescaling. Both simulation descriptions stayed intact. Its raw error improved from 1.0431 to 1.0106 at step 25. The two scores measure different things.

| Model | Hold | Place |
|---|---:|---:|
| v3 demo (`.runs/hackathon/grid.json`) | 18/20 | 16/20 |
| Full descriptions, 50 examples (`.runs/converge/fit-plus17/best.pt`) | 16/20 | 9/20 |
| Masked descriptions, 50 examples (`.runs/converge/mask-plus17/best.pt`) | 18/20 | 14/20 |

All six saved models passed both centered checks. Only the two validation winners repeated the 20 shifted starts per skill. The 92 new replays (`.runs/converge/audit.json`) matched the original outcomes, including the failures.

On six public tasks, the first round reduced ten-step movement error by **10.25%** for the 50-example model and **5.91%** for the 78-example model. On the five tasks with 50 recorded steps, the 50-example model got slightly worse. Holding still scored better than every generator on both comparisons. The public recordings omit explicit joint units, so the [conversion to radians](docs/policy.md) is an estimate. The public tests have been evaluated before.

[Full results and rerun instructions](docs/convergence.md) · Training curves (`.runs/converge/learning-curves.svg`) · Per-task movement errors (`.runs/converge/behavior/paired.csv`) · Six checkpoints and evidence (`.runs/converge/continuations.zip`) · Archive checksum (`.runs/converge/continuations.sha256`)

**Follow-up proposed at the time.** Train on recorded movements from more training tasks. Reserve unseen tasks and starting positions to check whether the arm finishes the requested action.

---

## Earlier SO-101 study

The following record uses an earlier generator, launcher and package. Its 17 holds and 15 placements belong to that version. See the [current demo](#current-demo) for v0.3.0.

Give the generator a policy description and it writes a small set of weights for SmolVLA. With the two trained simulation descriptions, the same arm can hold a red cube above the table or move it into a tray. The robot gets the same instruction in both runs. Changing the generated weights changes what the arm does.

**This works for two trained skills in one simulator.** On 20 new starts the arm held the cube 17 times and placed it 15 times. The public adapters alone did not produce reliable new skills in this scene. Both working skills required additional simulation demonstrations.

Watch the five-second comparison (`.runs/so101/final-test/hold-left-place-right.mp4`) · Runnable package (`.runs/so101-handoff.zip`) · Package checksum (`.runs/so101-handoff.zip.sha256`) · [Training and reproduction](docs/so101-training.md)

The last frame in `.runs/so101/final-test/frame-149.png` shows the left arm holding the cube above the table and the right arm releasing it into the tray.

### Run the earlier model

From this project directory, choose a new output folder per run. These commands require the original Python environments, checkpoints and meshes. The ZIP includes a separate setup guide for another machine.

```sh
bash examples/run-so101.sh hold .runs/my-hold
bash examples/run-so101.sh place .runs/my-place
bash examples/run-so101.sh 'In simulation, carry the red block to the tray on the right and let go.' .runs/my-request
```

The first two commands expand the keyword to a full written description and send it straight to the 33-example model. The third first finds the closest of 48 known descriptions, prints its choice, and passes the selected description vector to the combined generator. This can select the wrong task. The runner only executes the two tasks fitted for its camera and joint settings. For direct generation from arbitrary text without matching, see the [public evaluation commands](docs/so101-training.md#rebuild-the-public-evaluation).

Each run writes the description, generation log, a SafeTensors adapter, `targets.json` and an independent physics replay. Read `targets_rad` at 30 Hz. Each row contains six **absolute angles in radians**, in order from shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll to the gripper. The runner reads a fresh wrist image and joint positions before each of three 50-frame predictions. Its five seconds of motion use 150 targets. The saved `success` flag checks tray placement. For holding, use the runner's separate hold result. [File format](docs/so101.md#target-file)

| Original local files | Hold | Place |
|---|---|---|
| Generated weights for the runner | `.runs/quad-so101/checked-hold/adapter.safetensors` | `.runs/quad-so101/checked-place/adapter.safetensors` |
| Hugging Face PEFT folders | `.runs/peft-release/hold/` | `.runs/peft-release/place/` |
| Movement targets | `.runs/quad-so101/checked-hold/targets.json` | `.runs/quad-so101/checked-place/targets.json` |
| Smaller merged controller | `.runs/policy-size/hold/` | `.runs/policy-size/place/` |

### What was trained

I used the [Quadrillion workspace](https://app.quadrillion.ai/) for nine generator runs and two additional diffusion planner fits, totaling 15,000 optimizer steps. I prepared the public data, collected simulated observations, assembled the checkpoints and ran the comparisons locally. Hosted training finished. Launch scripts (`.runs/quad-so101-submit/`) · Training log (`.runs/quad-so101/varied-run/epochs.jsonl`) · Combined model log (`.runs/quad-so101/deploy/epochs.jsonl`)

- **Public training material.** I paired 46 Apache-2.0 SmolVLA adapters from 27 Hugging Face accounts with descriptions based on the recorded tasks and settings. Six groups cover objects in containers, objects on targets, colored blocks, food and drink, grasping, and tools. The 103 original commands remain separate. Eight datasets name the SO-101 explicitly. The other 38 name the broader SO family with the same joint order. Original base revisions were unspecified, so the project pins [one SmolVLA revision](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6). [Sources and conversion checks](docs/corpus.md)
- **Two stages.** The text part of [Google's multimodal EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) reads up to 8,192 tokens including formatting. Diffusion produces a numeric plan. A recurrent decoder uses the last layer's prediction to write the next one. The file contains two rank-16 matrices for each of 37 layers. The runner merges those changes into SmolVLA once. The generator and text encoder stay out of the action loop.
- **Simulation training.** Neither the public-only generator nor the tested original public policies completed a placement in the reconstructed scenes. I used a public purple-cube policy as a starting point, kept 36 of its 37 updates, and fitted its final action layer separately for hold and place. The two examples came from scripted trajectories at 13 different starting poses. I then trained the weight generator on those two adapters and the public ones. The live runner gets the wrist image, arm angles and “Pick up the red cube.” It never reads the scripted path. [Recorded tests and scene mismatch](docs/policy.md#local-evaluation-records)

| Checkpoint | Appropriate use |
|---|---|
| 33 training examples (`.runs/quad-so101/varied-run/generator.pt`) | Used in this earlier comparison. It saw 31 public examples and the two simulated ones. |
| Public-only (`.runs/quad-so101/public/generator.pt`) | Test new descriptions with all ten test adapters excluded from fitting. Five other tasks set the output scales. |
| All 48 examples (`.runs/quad-so101/deploy/generator.pt`) | Reproduce a familiar policy or use `--match-known`. Includes all public test rows. 48 generated files (`.runs/quad-so101/deploy/adapters/`) |
| Alternate planner (`.runs/quad-so101/deploy/empirical.pt`) | Generate directly with mixtures of the 48 learned plans. This is still a known-task model. |

### How reliable is it?

For the final check, the cube moved randomly by up to 10 mm along each table axis. Initial shoulder angles varied by up to 0.02 radians. The 20 starts were frozen after choosing the model. The two hand-written demonstration scripts succeeded on all 20 starts each.

| Exact launcher output | Lifted at least 3 cm | Completed the goal |
|---|---:|---:|
| Hold with both jaws for at least one second above the starting area | 18/20 | **17/20** |
| Lift, release into the tray and settle for at least 0.3 seconds | 16/20 | **15/20** |

No angle needed clipping. Two holds missed the grasp and one dropped the cube. Four placements missed the lift and one failed to settle. I verified all 152 trajectories in the final comparison by replay, including controls and earlier tests. The video shows the nominal start, with a 3.10-second hold and 0.97 seconds settled in the tray. Independent report (`.runs/so101/final-test/report.md`) · Replay counts and failures (`.runs/so101/final-test/verification.json`)

The earlier 12 starts were used during development. Training on more starting poses improved batched generation from 8 to 12 holds and 4 to 10 placements. Generating a single description at a time produced 12 holds and 9 placements on those same starts. Tiny numerical changes can alter a grasp. Fixed keywords reproduced both adapter files byte for byte on rerun. The earlier camera and state controls also showed that the arm could disregard a contradictory instruction. Use only in simulation.

**Rewording is a separate problem.** The combined model reproduced all 48 training targets closely after fitting its output layers to those descriptions. Nearest-description matching selected 42/48 and 47/48 correct tasks on two sets of rewordings. Without this matching step, the ordinary planner failed all four reworded simulation requests at center. The alternate planner passed three. These prompts describe trained tasks. Language scores (`.runs/quad-so101/deploy/generator/language.json`) · Alternate planner (`.runs/quad-so101/deploy/empirical/language.json`) · Physics outcomes (`.runs/quad-so101/free-text/summary.json`)

### Does the description help on unfamiliar tasks?

For six held-out public tasks I measured the absolute difference between predicted joint angles and the next ten recorded actions, starting at 12 observations per task. Lower is better. Public arm units are estimated from the saved profiles, so these are comparisons in a shared conversion convention.

| Method | Mean joint error in radians |
|---|---:|
| Unchanged SmolVLA | 0.1560 |
| Same weighted-average adapter on every task | 0.1282 |
| Generated from one of the five wrong descriptions, averaged | 0.1259 |
| Generated from the intended description | **0.1183** |
| Repeat the current position | 0.0506 |
| Original public adapter | 0.0468 |

The intended file reduced error by 24% against unchanged SmolVLA and 6% against the wrong descriptions. It ranked first for only two of the six tasks. Moving a green block into a beige box accounted for 78% of the advantage over wrong descriptions. Among all 720 assignments, the intended pairing ranked 15th. The short segments contain many small movements, so simply staying still scores well. These errors cannot establish task success. All 36 pairings (`.runs/policy-text-control/README.md`) · Scores (`.runs/policy-eval-results/summary.json`) · Weighted average (`.runs/policy-eval-results/mean-comparison.json`)

The weight results are weaker. A score of 1 means the error equals making no update. On the first six tasks the raw generator scored 2.726. Scaling predictions per layer using validation examples improved it to 0.987, slightly worse than the 0.981 weighted-average control. On four additional tasks it scored 1.921. A separate blend fitted using the first six tests as development data scored 2.028 on those four. It did improve 50-step joint error from 0.337 for the base to 0.256, still behind holding position at 0.158. First evaluation (`.runs/quad-so101/public/evaluation.json`) · Four additional tasks (`.runs/quad-so101/transfer/blind.json`) · Recorded movement errors (`.runs/policy-eval-extra/summary.json`)

### Size, speed and limits

- Each recommended adapter is about 3 MB. Half precision reduces it to 1.50 MB. On the 48-example refit, half precision lost one hold and one placement on the 12 development starts. Reducing rank also hurt placement. Precision tests (`.runs/policy-compression/final/README.md`)
- The merged one-command controllers remove the unused word predictor and keep eight vocabulary rows. The weight file falls from 907 MB to 717 MB. Loaded parameter storage falls from 1,198 MB to 914 MB. Both restored controllers reproduced all 1,800 target angles across the two demos. The loader still constructs the original architecture. Peak memory and speed gains are unproven. [Export and reload](docs/so101-training.md#export-and-reload-smaller-controllers)
- I kept eight action samples per observation. Two samples reduced success on the same 20 cases to 13 holds (`.runs/policy-size/two-samples/hold/summary.json`) and 12 placements (`.runs/policy-size/two-samples/place/summary.json`). The earlier warm 48-example model took a median 36 ms on CPU to encode one description and generate its weights, excluding loading and saving. This timing excludes SmolVLA and physics. Timing record (`.runs/quad-so101/all-known/long.json`)
- The 48-example generator itself is 145 MB excluding the Google encoder. It stores a large set of directions derived from the training weights. Its size grows with the number of examples. The 33-example version is 100 MB. The checkpoints generate factors without opening the source adapters.
- 50 automated tests (`.runs/overnight/confirmed-tests.log`) passed. The [PEFT check](examples/check-peft.py) reproduces the exact targets by merging in full precision before rounding. The default PEFT merge also completed both center trials, with slightly different movements.

**Original research recommendation.** Train a family of adapters on the same simulated arm, camera and units, with different objects and target positions. Set aside whole object and destination combinations before training. Compare generated policies against the closest known policy, a shared average and shuffled descriptions. Count actual completions. This would isolate whether the generator can write a new useful skill from the description while the setting stays fixed.
