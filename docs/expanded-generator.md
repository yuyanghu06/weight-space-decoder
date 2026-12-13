# Expanded 100M movement generator

On December 13, 2026 we trained a new generator from scratch on 592 policies and 29,600 simulated demonstrations. It improved from 123 to 126 successes on the original 150 held-out starts. It still struggles with new skills and reworded requests. The app and the previous research generator are unchanged. Use this checkpoint only for offline experiments.

## What it generates

The frozen MiniLM text encoder has 22,713,216 parameters. The separate generator has 100,000,000 trainable parameters. It uses eight diffusion steps to refine a 32-number plan. A recurrent network then writes eight successive groups of weights, passing a summary of each prediction into the next. Each movement has 25,576 values. The last two plan coordinates predict the strength of wrist feedback and whether to generate a second movement. For the second movement the same network receives the prompt and a position signal. Its policy gets another observation after the first 150 commands.

The model interpolates the normalization statistics for the two training file formats using its predicted feedback strength. It receives no task name, scene, requested length or saved specialist file at inference. An independent check blocked access to other runs and the network. Five prompt exports produced seven segments that all loaded and ran with offline inputs. Changing the first predicted group's feedback changed the other seven groups. These are standalone arm movement weights, separate from SmolVLA.

## Measured performance

The old and new 100M generators used the same original prompts, initial states and 150-command limit. The correct scene was supplied independently for each test. The app's scene selection was outside this test.

| Original tasks | Previous 100M | Expanded 100M |
| --- | ---: | ---: |
| 144 familiar tasks with one fresh start | 137/144 | 136/144 |
| 24 held-out diagnostic tasks with five starts | 105/120 | 108/120 |
| Six held-out test tasks with five starts | 18/30 | 18/30 |
| Combined held-out starts | 123/150 (82%) | 126/150 (84%) |

The expanded model gained six diagnostic trials and lost three. This is a small difference. Each of the seven new behaviors had 64 training layouts tested on two new starts. These scores measure repeatability on familiar layouts. The movement files fitted individually to 50 demonstrations provide a comparison on exactly the same starts.

| New behavior | Fitted directly | Generated from text |
| --- | ---: | ---: |
| Stack blocks | 128/128 | 20/128 |
| Sort two cubes | 128/128 | 0/128 |
| Push | 128/128 | 113/128 |
| Pull | 128/128 | 87/128 |
| Turn a dial | 127/128 | 54/128 |
| Open a drawer | 128/128 | 128/128 |
| Press a button using a tool | 128/128 | 31/128 |
| Total | 895/896 (99.9%) | 433/896 (48.3%) |

Sorting always produced two segments. On 128 starts, the arm lifted the first cube 91 times and the second eight times. Neither cube ever completed its placement. Six sorting trials needed the simulator's joint limits. For stacking, the arm lifted and released the block on all starts, but only 20 stacks met the stability check. On two pushing prompts the model predicted an extra movement. All four corresponding trials count as failures.

On the first of each pair of starts we changed only “A model that can” to “I want my robot to”. Success fell from 214/448 to 54/448. That prefix was absent from the new training prompts. Further experiments should address sensitivity to wording and accurate horizontal positioning, especially when one prompt specifies both source and destination.

## Training and selection

The 144 original policies contain one movement each. The new 448 have 512 movements because sorting uses two. We aligned the internal motion axes of the new policies and removed inactive camera columns. The largest command change across all new training observations was 0.000011 radians. The training input uses capability descriptions, kept separate from demonstration commands. Each pass covers all 656 movement segments with the primary phrasing and one cycling variation.

We used 24 separate original layouts and two fresh successful demonstrations per new layout to monitor joint error and predicted length. This differs from measuring simulation success. For each supervised phase, we restored the lowest validation score after 18 passes without sufficient improvement.

| Phase | Best pass | Last pass | Best validation score |
| --- | ---: | ---: | ---: |
| Match movement weights and learn diffusion plans | 94 | 112 | 0.18605 |
| Backpropagate command errors through generated weights | 109 | 127 | 0.06731 |

The reward phase compared opposite changes to the plans on 192 matched training starts. All 186 failures received a penalty and all 198 successes received a positive reward. Contact, proximity and progress toward each physical goal affected the score. Only the last 17,952 planner parameters changed. The best step was seven with 35/52 tuning successes, up from 32/52. Training stopped after five more steps without improvement. An extra fit emphasizing large joint errors peaked at 34/52 and was excluded. No benchmark scores were used to select the saved model.

## Reproduce and export

Use the existing [original generator data](hybrid-training.md) and [seven behavior recordings](skill-training.md) with the pinned MiniLM encoder, SO-101 meshes and MuJoCo available. Start from a fresh run directory to avoid overwriting data. Training used the Mac GPU. Numerical results can vary across machines.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=.venv/bin/python
D=.runs/expanded592
"$P" -m weight_space_decoder.expanded_prompts
"$P" -m weight_space_decoder.expanded_skills
"$P" -m weight_space_decoder.expanded_tune
"$P" -m weight_space_decoder.expanded_train --device mps --output "$D/fit"
"$P" -m weight_space_decoder.expanded_reward --checkpoint "$D/fit/action.pt" --output "$D/reward" --lr .000005
"$P" -m weight_space_decoder.expanded_eval --checkpoint "$D/reward/best.pt" --workers 5 --output "$D/benchmark"
"$P" -m weight_space_decoder.expanded_generator "$D/reward/best.pt" 'A model that can open the low green drawer with a slim handle on the far left near the front of the table.' "$D/drawer.safetensors"
```

The selected file is `.runs/expanded592/reward/best.pt`. Its SHA-256 is `57ff3da4f4a08b0926dcffb77384bf51aba8a9cc37d56af26ca2aa14adde8192`. The private training archive names the same file `expanded592/generator.pt`. The combined report is `results.json`. The original and expanded task reports, the paired reward log, the specialist comparison and the wording check are retained alongside it.
