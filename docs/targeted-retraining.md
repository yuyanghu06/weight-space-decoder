# Retraining the tasks the generator missed

The retrained generator finished 1,260 of 1,315 simulated trials with the original wording, up from 190. It still depends on how the request is written. On the same 263 starting positions, changing the first few words cut the revised generator's score from 250 to 18. Keep this checkpoint separate from the desktop app.

## What went into training

We selected only tasks the [expanded 100M generator](expanded-generator.md) missed at least once on its training layouts. That gave 216 tasks it always missed and 47 with mixed results. We left all 30 previously held-out layouts out of this experiment.

Each of the 263 tasks got fresh demonstrations because the original generator had already used the previous set. For each task, eight successful demonstrations taught the update. Two other demonstrations determined how much of it to keep. Five new simulation starts measured completion after the model was frozen. Tests included every assigned start, even if the arm failed. A sorting example includes both pickups in order and counts as one trial.

Only the 263 missed tasks supplied training movements. The other 329 descriptions constrained the updates to preserve the generator's outputs for those exact sentences. Their demonstrations and policy weights were excluded from the fit. Each received one new comparison start. Previously successful means it passed the earlier benchmark. A different starting position can still cause a failure.

## Fresh simulation results

All comparisons on December 13, 2026 used the same starting conditions for both models. The numbers measure success on familiar layouts with new starting positions.

| Tasks that missed previously | Layouts | Original | Revised |
| --- | ---: | ---: | ---: |
| Stacking | 56 | 12/280 | 280/280 |
| Sorting | 64 | 0/320 | 302/320 |
| Pushing | 11 | 31/55 | 54/55 |
| Pulling | 25 | 25/125 | 120/125 |
| Rotating | 49 | 84/245 | 224/245 |
| Tool use | 50 | 17/250 | 248/250 |
| Original food, grasp and container tasks | 8 | 21/40 | 32/40 |
| **Total** | **263** | **190/1,315** | **1,260/1,315** |

- Of the 216 tasks that had failed every previous attempt, the original generator passed 65/1,080 fresh trials and the revised one passed 1,038/1,080. The mixed group went from 125/235 to 222/235.
- Across five attempts each, 248 tasks improved, 15 tied and none scored lower. Five individual trials changed from success to failure and 1,075 changed from failure to success. The revised generator passed all five starts on 232 tasks, up from eight. Only one layout failed all five, sorting orange and blue cubes on the far arc. Neither cube reached the required lift height.
- On the 329 other tasks, completion went from 307 to 306. The green push on the right missed its target after the update. Both outcomes repeated when tested individually. The object stopped 10.52 mm from the center before the change and 11.26 mm afterward. A separate follow-up on that one push gave 20/30 before and 22/30 afterward. These extra attempts are excluded from the primary scores.

### Wording remains the main limitation

| First test start of each missed task | Original | Revised |
| --- | ---: | ---: |
| “A model that can …” | 44/263 | 250/263 |
| “I'd like a robot that can …” | 18/263 | 18/263 |

Nothing else about these requests or starting positions changed. This tests one alternate opening. The results show that the revised generator learned corrections for specific descriptions. They give no evidence of better performance on entirely new tasks. The next experiment should train on several phrasings per task and reserve whole phrasings for testing.

## How the update works

The existing generator still creates a diffusion plan and writes the weights in order. All 100,000,000 original parameters stay fixed. A new shared layer learns 1,850,880 parameters from the text and the resulting plan. The total is 101,850,880, excluding the frozen text encoder. The output still contains 25,576 generated values per movement. The generator decides whether to write a second movement.

For each task in turn, the trainer computes the average difference between generated commands and eight demonstrations. It tries zero, half or all of the change for pickup and placement separately on the two tuning demonstrations. It shifts the placement input center with the pickup so the shift does not get applied twice. The camera version also fits how the pickup should change with the initial wrist view. It keeps that part when the two tuning examples show at least a 5% drop in squared command error. It kept 224 of 327 movement changes. Two prompts needed a correction to the predicted number of movements.

The fit uses least squares, with no gradient updates to the original model and no new reinforcement learning phase. It creates 1,536 cosine features from the text and plan. Training computes update directions together from the input features, so each task's change leaves the other original prompts nearly unchanged. It then applies each task's own edit to one shared matrix. The saved model contains no task IDs, per-task policies or search index. This method can memorize the original sentences closely. Tiny numerical differences can still affect contact in the simulator.

The first version produced large unwanted changes on unfamiliar sentences. It passed 482/526 original tuning starts but reduced alternate-opening completion from 13/263 to 4/263. Smoothly weakening the change farther from the training inputs restored 13/263 and preserved 482/526. The camera version reached 509/526 and 13/263. We selected it before running the final tests. Its average command error on the two tuning demonstrations fell from 0.04258 to 0.00382 radians. Tuning scores include the examples used to select corrections.

## Reproduce

Use the original expanded run, its benchmark, the local MiniLM snapshot, MuJoCo and the SO-101 assets. Run in a checkout with a fresh `.runs/retry592` directory. The commands use local CPU simulation and never connect to a robot.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=.venv/bin/python
D=.runs/retry592
B=.runs/expanded592/reward/best.pt
"$P" -m weight_space_decoder.retry_original
"$P" -m weight_space_decoder.retry_demos
"$P" -m weight_space_decoder.retry_prompts
"$P" -m weight_space_decoder.retry_validation --checkpoint "$B" --output "$D/before.json"
"$P" -m weight_space_decoder.retry_generator
"$P" -m weight_space_decoder.retry_validation --checkpoint "$D/fixed/after.pt" --output "$D/fixed/after.json"
"$P" -m weight_space_decoder.retry_generator --camera
C="$D/camera/after.pt"
"$P" -m weight_space_decoder.retry_validation --checkpoint "$C" --output "$D/camera/after.json"
"$P" -m weight_space_decoder.retry_eval --checkpoint "$C" --output "$D/benchmark"
"$P" -m weight_space_decoder.retry_eval --checkpoint "$C" --reword --output "$D/wording"
"$P" -m weight_space_decoder.expanded_generator "$C" 'A model that can pick up yellow bananas on a checkered table and put them on a purple plate on the left.' "$D/banana.safetensors"
```

The selected file is `.runs/retry592/camera/after.pt`. Its SHA-256 is `1352a5d39d9cd5d5bed678c8d93eca04c53e54e155155f6808e6159bcb251372`. The private archive names it `retry592/generator.pt`. The three data files contain accepted demonstrations, observation features and prompt vectors. The archive also includes results and per-trial reports. Only the selected generator is archived. All 592 generated policies passed save and reload checks.
