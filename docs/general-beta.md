# One prompt, many tables

In [v0.4.0 Beta 1](https://github.com/yuyanghu06/weight-space-decoder/releases/tag/v0.4.0-beta.1), “push the ball to the target” produces one file. The same file can push the ball to the left on one table and to the right on another. The file reads where the ball and the mark are when it runs. The generator never sees the test table.

## What the beta can do

We compared the shared generator immediately after fitting it to simulated demonstrations with the version selected for the beta. The [starting model](fixed-prompt-validation.md) from before this work used a different wrist camera input. Its ball and three-cube scores do not isolate the effect of hill climbing because the observation format changed.

| Check | Initial shared model | Beta |
| --- | ---: | ---: |
| One familiar request per group, 100 configurations each | 1,600/1,600 | 1,600/1,600 |
| Five separately written requests per group, eight configurations per request | 455/640 | 584/640 |
| Correct scene family and successful motion on those reworded trials | 423/640 | 552/640 |
| Independent check on 64 fresh layouts per group, standard wording | 1,024/1,024 | 1,024/1,024 |

The [matched outcomes](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.4.0-beta.1/matched-trials.json) show 129 additional successes and no lost successes. These first two sets informed checkpoint selection. The [independent check](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.4.0-beta.1/independent-check.json) was run after the model was frozen. It used a separate seed range and familiar wording. Every group passed all 64 of its fresh layouts with both generators.

Each of the 80 separately written requests was absent from the training descriptions. The five phrasings for a behavior shared the same eight tables. The physical test supplies the requested family even if the app would pick the wrong one. The app chose the right family for 70 of 80 new requests. A family match can still miss a detail such as a color or side. The combined score counts movement successes with a matching family. We separately ran the [actual desktop generation and replay commands](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.4.0-beta.1/desktop-results.json) on all 16 standard requests. All 16 selected the correct family, completed the task and reproduced the saved poses.

### New wording by behavior

| Behavior | Initial / 40 | Beta / 40 | Correct scene family / 5 |
| --- | ---: | ---: | ---: |
| Roll a ball into a square | 32 | 40 | 5 |
| Sort two cubes onto pads | 32 | 40 | 5 |
| Sort three cubes onto pads | 32 | 40 | 5 |
| Push a flat piece | 26 | 32 | 3 |
| Pull a piece | 32 | 40 | 3 |
| Stack blocks | 32 | 40 | 5 |
| Turn a dial | 24 | 32 | 5 |
| Open a drawer | 32 | 40 | 5 |
| Press a button with a tool | 40 | 40 | 5 |
| Pick up and hold | 16 | 24 | 3 |
| Place in a bowl | 32 | 40 | 5 |
| Place on a target | 8 | 24 | 2 |
| Place in a box | 24 | 40 | 5 |
| Place food | 29 | 40 | 5 |
| Place a screwdriver | 32 | 40 | 5 |
| Sort into colored boxes | 32 | 32 | 4 |

## How the generator works

The [model files](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v0.4.0-beta.1) use a frozen MiniLM text encoder and the earlier 100M movement backbone. Eight diffusion steps refine a plan. A recurrent decoder carries a summary of each layer into the next. For the 15 tracked tasks the shared new output layers predict a selector, four position corrections and two blocks of movement weights. The result has 60,312 values. The movement uses 67 measured or derived inputs to predict 150 commands for six joints. There is no runtime library of one trained movement per task. A learned decision selects the sensor format. The existing [visual color sorter](general-sorting.md) retains a separate output head and uses overhead RGB images.

The other 15 behaviors read the simulator's current geometry, including the positions, dimensions, orientations and colors of tracked objects and landmarks, and six joint readings. The simulation adapter identifies the relevant physical parts. This is a strong assumption. A physical robot would need its own perception system. The generated policy receives no layout ID, expert path, scene recipe or score. Pad sorting observes the table again after each pickup and can plan up to three moves. The benchmark checks complete placement in any order. It does not establish that the policy follows requested pickup sequences. The app scores explicit sequences against the selected scene's order.

## Training and rollback

1. Generate offline solver targets for 8,128 layouts, yielding 8,768 five-second movements. Fit movement coefficients with regularized least squares. These are supervised targets. Correctness is checked separately by running generated files in MuJoCo.
2. Train the shared weight writer on 24 general phrases per behavior plus training descriptions from the scene catalog. The writer learns a compressed representation of the fitted coefficients. The scene index uses cosine similarity to search 9,062 descriptions covering 663 settings.
3. Try 12 changes per group of three. Compare each change with the current writer on eight new layouts per behavior, giving 60 paired comparisons over 1,440 layouts. Each failure earns a negative reward. Successful rollouts reward placement accuracy and task-specific progress. Reject a proposal if an earlier success on a paired table becomes a failure. After each group, rerun all 16 behaviors on 256 separate checks.
4. Train a small network to restore noisy internal weight predictions. This made the biggest difference for reworded requests. Before the final rollback, the 48 tuning requests went from 149/192 trials after fitting to 147/192 after hill climbing and 184/192 with this correction. A second fit on the full scene catalog improved sensor selection. The final model averages both sensor predictions.
5. Compare the entire sequence against the original shared model and roll back harmful updates. Replay all trials and check the retained model on additional layouts.

| Search group | Decision |
| --- | --- |
| Ball, two pads, three pads | Rejected after the separate checks |
| Push, pull, stack | Kept four changes. The checks rose from 255 to 256 passes, gaining one dial trial |
| Dial, drawer, tool | Rejected after the separate checks |
| Hold, bowl, target | Rolled back after losing a stick hold |
| Box, food, screwdriver | Rolled back after losing a banana placement |

The [search history](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.4.0-beta.1/hill-climbing.json) records the initial acceptance decisions. The [comparison before rollback](https://github.com/yuyanghu06/weight-space-decoder/releases/download/v0.4.0-beta.1/before-rollback.json) exposed the two failures. The release retains the second checkpoint plus the language correction. The rounds had a fixed budget. They establish neither convergence nor performance outside the sampled ranges. Even a successful rollout can end farther from a target than an earlier model did.

## Run the evaluation

From a [beta installation](../README.md#install-the-beta), use an empty output directory. Each record includes a prompt hash, policy hash, simulator seed and measured outcome. The first command below uses the release comparison range. For new starts, change the offset.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m weight_space_decoder.general_evaluate \
  --checkpoint .runs/general/climb/best.pt --output .runs/beta-eval --count 100 --offset 1000
```

The independent comparison used indices 3000–3063 with only the first request per group. The box simulator used demo indices 81000000 plus the same index. The stored model SHA-256 is `a656771fcb1fc30a192807ffd1563336a37a40ec805e73b53e882d9198a32479`.

## Reproduce training

Use a separate research checkout. Keep the installed beta checkpoint safe before starting. The training commands require a fresh `.runs/general` folder. The original scene index before adding the new short descriptions had SHA-256 `3a2f2eaa3ee01ff67fd45ef116d2f2bcde667928d06c6e44dcebb14a2f1769f7`. The beta index retains those 8,693 entries first. The fit filters out repeated general training descriptions. The refinement uses the expanded index. The trainer keeps the last search result in best.pt for inspection. The release uses the earlier second checkpoint selected by the complete comparison.

```sh
.venv/bin/python -m weight_space_decoder.general_data
.venv/bin/python -m weight_space_decoder.general_generator
.venv/bin/python -m weight_space_decoder.general_climb
.venv/bin/python -m weight_space_decoder.general_refine .runs/general/climb/stage2.pt \
  --output .runs/general/retained.pt
```

The reported checks concern simulated SO-101 movement models. The old SmolVLA experiments remain separate. No test connected to hardware.
