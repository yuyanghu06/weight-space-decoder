# Sorting a different table with the same weights

In the development app, enter **sort multiple items into boxes by color**. Each run creates a new arrangement of two or three colored pieces and open boxes. The weights are written before the table exists. On the same generator checkpoint, the same prompt produces the same file. After each pickup the controller looks again and decides which piece to move next.

The separate prompts **push a ball** and **push a puck** load a rolling sphere and a flat cylinder respectively. A ball must roll at least 3 cm toward the target and settle inside the square without a grasp. A white mark on the ball shows its rotation. The six three-cube pad scenes test the older ordered placement model, which only plans up to two moves. The new sorter uses boxes.

## What is learned

1. A text classifier learns which requests need repeated overhead views. It sees training descriptions of matching colors, single placements, pad sorting and the other tasks. It chooses the camera and output format. It has no table positions, scene IDs or movement library.
2. The existing diffusion planner reads the original prompt. The new output layers use the same recurrent network to write the color scorer, four position corrections and the pickup and placement weights. Each layer receives information from the previous prediction. The base planner and recurrent network stay frozen.
3. The starting movement targets come from four fits of 1,024 synthetic motions each. An arm solver supplies joint targets during preparation. A separate scorer learns which objects belong in which boxes from 64,645 positive and negative pair examples in the training split. The simulator's answers are available during this preparation and for scoring.
4. During playback, a fixed image processing routine finds colored regions and rims in a 384 × 384 overhead image and converts their centers to table coordinates. The generated policy scores visible item and box pairs. It reads six joint angles and the selected positions to predict 150 joint targets. It repeats until there is no positive pair or it has tried six times, then holds for one second. No arm solver, target list or success flag is used to pick an action.

The saved file contains 15,312 float32 values, including all 17 × 900 movement coefficients. Replay requires the local controller code and camera setup. This is a standalone simulator policy. It does not load SmolVLA.

## How the search works

Every comparison uses the same prompt and 100 fresh training layouts. We make a small change to one output layer of the generator, write one candidate file and compare it with the current best file on exactly those same layouts. A candidate wins on more completed scenes, then on higher average reward in a tie. Each failure is penalized. Correct lifts, placements and smaller final distances reduce that penalty. Completed sorts get a bonus for centering and finishing sooner.

A piece must touch both jaws, lift over 3 cm and settle fully inside the correct box for at least 0.3 seconds. All pieces must pass together. A scene where only two of three pieces are correct fails.

Training covers 10,000 layouts. The final export is then fixed and replayed on those layouts, 1,000 separate validation layouts and 1,000 test layouts. Each test layout contains a red puck, cyan block or blue cube, combinations omitted from training and validation. The same colors and shapes occur individually in training. The first supervised export also runs on validation for a direct comparison.

## Running locally

Use the development environment and local checkpoints from the [desktop guide](../app/info.md#try-the-103m-development-model), the pinned SO-101 assets and MuJoCo 3.17.0. From the project root run

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m weight_space_decoder.desktop_research_scenes
.venv/bin/python -m weight_space_decoder.sorting_climb --workers 8
```

The run resumes the last complete comparison in `.runs/sorting10k/climb/progress.json`. It checks the stored layout hashes, reloads the selected generator output and verifies the resulting policy hash before continuing. The development app uses `best.pt`. The final policy is `frozen.safetensors`. Check `frozen.json` for completed scene and item totals. The paired trial files record each proposal separately. Combining the results from changing candidates would overstate what one saved file can do.

## Limits

This experiment covers a calibrated overhead view of a neutral table, two or three separated brightly colored pieces and one rim of each color. The arm is omitted from the overhead view. Shapes are small cubes, rectangular blocks and upright cylinders. Position, yaw, object size, friction, mass, rim height, box opening, table finish and lighting vary within the sampled ranges. These trials do not establish performance on clutter, arbitrary objects, a real camera or a physical robot. Wording and scene selection can fail independently of the movements.

## Verified run on December 13, 2026

The fixed prompt was “sort multiple items into boxes by color”. The search generated 101 policies and accepted 38 changes over 100 paired comparisons. Both sides completed all 10,000 training attempts. We then replayed the one final file on all three splits.

| Layouts | Complete scenes | Items placed | Mean distance to box center |
| --- | ---: | ---: | ---: |
| Training | 10,000 / 10,000 | 24,929 / 24,929 | 1.349 mm |
| Validation | 1,000 / 1,000 | 2,518 / 2,518 | 1.347 mm |
| New color and shape combinations | 1,000 / 1,000 | 2,509 / 2,509 | 1.328 mm |

The starting policy also completed 1,000 of 1,000 validation layouts. The mean offset on those exact layouts fell from 2.176 to 1.347 mm. The final model placed objects closer to the center on 798 layouts. This is a 38.1% reduction in mean offset. There was no room to measure a higher completion rate on these tasks. Distance is averaged across the pieces in each layout, then across layouts.

The [fixed file](../.runs/sorting10k/climb/frozen.safetensors) has SHA-256 `b5f0578cee8b5f38c844b59f5264174fce98f0a5b12c0e9a3a064f8486def4c6`. Two separate desktop jobs generated identical bytes for two and three objects. The [summary](../.runs/sorting10k/climb/frozen.json), [comparison audit](../.runs/sorting10k/audit-final.log) and [rendered views](../.runs/sorting10k/sorting.png) are local run artifacts.

### Desktop checks

The app uses a learned classifier to choose which kind of weights to write, then matches the original prompt to compatible scenes by cosine similarity. During development we adjusted the training descriptions and tested the wording again. The final classifier selected the expected camera for all 8,693 indexed phrases. Among 66 additional wordings, 20 of 25 box requests and all 41 other requests selected the intended camera. These are development checks, separate from the tests of unseen object combinations.

All 20 [desktop sorting replays](../.runs/sorting10k/audit/confirmed/report.json) placed all 45 items. We changed just the rim colors in four scenes. Replaying the same commands put all nine objects in the wrong bins. Letting the same saved weights read the new images put all nine in the correct bins.

All eight [ball requests](../.runs/sorting10k/audit/confirmed-ball/report.json) loaded rolling spheres. The wrist model completed zero of those pushes. It also failed the three-cube pad test. The 64 rolling layouts passed checks with scripted actions. The only new movement training in this run was for sorting into boxes.
