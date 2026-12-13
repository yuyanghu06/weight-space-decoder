# Testing generated weights on familiar and unseen tasks

On December 13, 2026 the latest research generator completed **692 of 750 familiar attempts (92.3%)** and **32 of 750 unseen attempts (4.3%)**. It succeeded at least once on 147 of the 150 familiar tasks and 12 of the 150 unseen tasks. It passed all five starts on 120 familiar tasks and three unseen tasks.

Each request went through the language model and the movement generator. We saved the generated weights, reloaded them, verified the file hash and tried them from five different starts in MuJoCo. The generator received only the request. We supplied the correct simulated scene separately. No stored specialist, scripted action or task ID supplied a movement. These scores measure the research model in simulation. The desktop app, its scene selection and physical hardware were outside this test.

## The 150 pairs

Each row covers 30 familiar tasks paired with 30 tasks excluded from training and tuning. The two sides used matching random seeds for the five starts. All 150 familiar prompts used the wording from training. The results here measure changes to the task or setting. A separate [language test](description-training.md) measured new wording for the same task.

| Task | Familiar attempts passed | Unseen attempts passed | Unseen tasks passed at least once | What changed |
| --- | ---: | ---: | ---: | --- |
| Original pickup and placement tasks | 141/150 | 23/150 | 7/30 | Earlier held-out object, destination and appearance combinations |
| Two-cube sorting | 141/150 | 0/150 | 0/30 | New pairs of colors and new cube and pad positions together |
| Stacking | 149/150 | 0/150 | 0/30 | Near and far supports swapped, moving the target 29 mm |
| Pulling | 129/150 | 8/150 | 4/30 | New pulls of 5.5, 6, 6.5 and 8 cm |
| Turning a dial | 132/150 | 1/150 | 1/30 | New angles of 45°, 75° and 105° in both directions |

The first 30 unseen tasks have been evaluated in earlier experiments. Two repeat training positions with different appearances. The other 120 tasks use new geometry or targets. Those 120 accounted for **9 successes in 600 attempts (1.5%)**. All are variants of known skills. This deliberately challenging mix does not estimate performance on arbitrary requests.

An independent scripted controller with the correct goals passed 747/750 familiar and 748/750 unseen starts, including all 600 starts for the new targets. We kept every assigned start in the scores. The arm lifted the block in all 150 unseen stack attempts but missed the center of the support by a median of 30.1 mm. It turned all 150 unseen dials in the requested direction with a median error of 15.5°. Pulls missed by a median of 18.6 mm.

## Longer sequences

Each generated movement runs for 150 commands. The next movement reads the arm and wrist camera in the same scene. Sorting requires lifting the cubes at least 3 cm in order with both jaws in contact, then leaving each fully on its own pad and stable for at least 0.3 seconds.

The familiar two-cube tasks passed 141/150 times. In the 150 new two-cube attempts the arm lifted at least one cube 94 times and lifted both in order 31 times. Neither cube was correctly settled at either movement boundary. Changing colors and geometry together prevents assigning the loss to either change alone.

For the three-cube test, six new scenes cover all six orders of left, middle and right pickups. The arm lifted at least one cube on 12 of 30 starts, two cubes on four starts and placed none correctly. The scripted controller completed all 30 in 450 commands. The generator produced two movements for every request and stopped after 300 commands. We ran everything it produced without adding a third move.

The original requests exceeded the language model's 50-word output limit. Shortening each to 32 words and repeating the same 30 starts still gave two moves and zero successes. The movement generator has only one decision about whether to continue after the first movement. Increasing the simulator time limit alone cannot produce a third movement.

## What changed the score

The language model rewrites each request before movement generation. It reproduced 150/150 familiar sentences and 36/150 unseen sentences exactly. Its output vocabulary lacks the new target angles and distances. For example, the pink dial request changed from 45° to 90° and the arm turned about 92° on the first start. Passing the original words directly to the movement generator raised the unseen score from 32 to 55. This only explains part of the problem.

The targeted retraining on 263 missed tasks added a learned adjustment to the movement weights. We reran the same trials with that adjustment set to zero in memory. The requests, rewritten text, original model weights, scenes and starts stayed fixed.

| Setting | Familiar starts | All unseen starts | Original 30 unseen tasks | New 120 tasks |
| --- | ---: | ---: | ---: | ---: |
| Latest generator | 692/750 | 32/750 | 23/150 | 9/600 |
| Original words, movement adjustment on | 692/750 | 55/750 | 22/150 | 33/600 |
| Rewritten words, movement adjustment off | 321/750 | 142/750 | 128/150 | 14/600 |
| Original words, movement adjustment off | 321/750 | 160/750 | 127/150 | 33/600 |

The adjustment added 371 familiar successes and cost 110 unseen successes with the wording step enabled. Of those 110 lost successes, 105 came from the 30 earlier held-out tasks. Even with both changes disabled, the model failed every new sorting and stacking attempt. The results point to two separate issues. Corrections learned from the missed tasks interfere with previously working movements. The underlying generator also struggles to aim for positions and angles outside its training examples.

For the next training run, keep separate validation groups for familiar and new layouts. Require progress on both before keeping an update. Include nearby target positions and angles during training and preserve the numbers in requests. Reserve fresh layouts for the next final test.

## Original benchmark

The previous 150 held-out trials were five starts each for 30 tasks. The latest model passed 22/120 on the 24 diagnostic tasks and 0/30 on the six test tasks, or 22/150 combined. Turning off only the adjustment raised this to 126/150, matching the earlier expanded model. Bypassing the language rewrite alone gave 20/150. On the original 144 familiar tasks, with one start each, the latest model passed 139 and the earlier model passed 136. These old starts are separate from the paired results above and the two sets reuse some tasks.

## Reproduction and records

Use the [language weights](https://huggingface.co/datasets/yuyanghu06/weight-space-decoder-training-archive/tree/a12b2bb4c2640ed9e37ee203148c3aed94d1ab06/language263) in `.runs/language263/words.pt` and the corresponding archived `retry592/generator.pt` in `.runs/retry592/camera/after.pt`. The original run records, language selection file, MiniLM cache and SO-101 simulation assets must also be available. The latest model has 102,925,000 parameters excluding the frozen text encoder. It writes 25,576 values per movement.

```sh
export PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=.venv/bin/python
D=.runs/replay150
for suite in legacy pairs three
do
  "$P" -m weight_space_decoder.probe_eval "$suite" --output "$D/$suite" --workers 5
done
for suite in legacy pairs
do
  "$P" -m weight_space_decoder.probe_eval "$suite" --without-corrections --output "$D/${suite}_base" --workers 5
done
"$P" -m unittest discover -s tests -p 'test_probe*.py'
```

The private archive under `probe150` contains `tasks.csv` with the 300 paired requests and the six longer ones. Start columns give individual outcomes, with 1 for success. `results.json` holds totals. `reports.zip` contains the exact prompts, settings, seeds, generated descriptions, file hashes and per-attempt measurements. `policies.zip` contains the exported weights. The compact three-cube follow-up and original held-out comparison are stored separately as `compact` and `no_correction`. The original comparison only repeated the 30 held-out tasks. The command above also reruns the 144 familiar tasks.

Both methods shared the same simulation result whenever they generated identical weights. Each distinct export was verified before execution. All model changes for comparisons existed only in memory.
