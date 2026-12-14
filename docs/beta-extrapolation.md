# Can the released model handle layouts beyond training?

On December 13, 2026 the [released beta](https://github.com/yuyanghu06/weight-space-decoder/releases/tag/v0.4.0-beta.1) completed **1,943/2,048 (94.9%)** out-of-range simulations. It completed 1,020/1,024 with smaller changes and 923/1,024 with larger changes. The same generated weights were used for every layout of each behavior.

## What stayed fixed

Each of the 16 familiar requests from the [independent release check](general-beta.md) already had a saved weights file. Generating the files again from the public beta produced 16 identical files, down to the last byte. Every trial checked the original file's SHA-256 before loading it. The test used the correct scene family for each request. It isolates how the arm moves after generation. The app's choice of scene and its interpretation of new instructions were outside this test.

We used 64 fresh starting layouts per behavior. Each one ran three times with the same random seed, once inside the training range, once a little outside and once farther outside. The two shifted scores share the same 1,024 underlying scenarios. All attempts count, including failures by the reference solver. The shift sizes are specific to each behavior, so these percentages describe this mix of challenges.

## Completed simulations

| Behavior | Control | Smaller change | Larger change | Outside combined |
| --- | ---: | ---: | ---: | ---: |
| Roll a ball to a square | 64/64 | 64/64 | 64/64 | 128/128 |
| Sort two cubes onto pads | 64/64 | 64/64 | 64/64 | 128/128 |
| Sort three cubes onto pads | 64/64 | 64/64 | 64/64 | 128/128 |
| Push a flat piece | 64/64 | 64/64 | 64/64 | 128/128 |
| Pull a piece toward the arm | 64/64 | 63/64 | 36/64 | 99/128 |
| Stack a block | 64/64 | 64/64 | 64/64 | 128/128 |
| Turn a dial | 64/64 | 64/64 | 64/64 | 128/128 |
| Open a drawer | 64/64 | 64/64 | 64/64 | 128/128 |
| Press a button with a tool | 64/64 | 64/64 | 64/64 | 128/128 |
| Pick up and hold | 64/64 | 64/64 | 32/64 | 96/128 |
| Place in a bowl | 64/64 | 64/64 | 61/64 | 125/128 |
| Place on a target | 64/64 | 64/64 | 59/64 | 123/128 |
| Place in a box | 64/64 | 64/64 | 64/64 | 128/128 |
| Place food | 64/64 | 61/64 | 63/64 | 124/128 |
| Place a screwdriver | 64/64 | 64/64 | 32/64 | 96/128 |
| Sort by color into boxes | 64/64 | 64/64 | 64/64 | 128/128 |
| **All behaviors** | 1,024/1,024 | 1,020/1,024 | 923/1,024 | 1,943/2,048 |


## Which changes caused misses?

Each row counts the same layouts at both levels. The first 15 behaviors each have two groups of 32 layouts. The color-box test changes all 64 together. A reference success on a beta miss shows the task could be completed in simulation.

| Behavior | Change | Smaller | Larger | Misses where reference succeeded |
| --- | --- | ---: | ---: | ---: |
| Roll a ball to a square | Lateral start | 32/32 | 32/32 | 0 |
| Roll a ball to a square | Longer push | 32/32 | 32/32 | 0 |
| Sort two cubes onto pads | Closer pickup | 32/32 | 32/32 | 0 |
| Sort two cubes onto pads | Wider angles | 32/32 | 32/32 | 0 |
| Sort three cubes onto pads | Closer pickup | 32/32 | 32/32 | 0 |
| Sort three cubes onto pads | Wider angles | 32/32 | 32/32 | 0 |
| Push a flat piece | Lateral start | 32/32 | 32/32 | 0 |
| Push a flat piece | Longer push | 32/32 | 32/32 | 0 |
| Pull a piece toward the arm | Closer pull target | 31/32 | 4/32 | 29 |
| Pull a piece toward the arm | Side angle | 32/32 | 32/32 | 0 |
| Stack a block | Closer pickup | 32/32 | 32/32 | 0 |
| Stack a block | Wider angles | 32/32 | 32/32 | 0 |
| Turn a dial | Larger turn | 32/32 | 32/32 | 0 |
| Turn a dial | Side angle | 32/32 | 32/32 | 0 |
| Open a drawer | Longer drawer stroke | 32/32 | 32/32 | 0 |
| Open a drawer | Side angle | 32/32 | 32/32 | 0 |
| Press a button with a tool | Closer pickup | 32/32 | 32/32 | 0 |
| Press a button with a tool | Wider angles | 32/32 | 32/32 | 0 |
| Pick up and hold | Closer pickup | 32/32 | 0/32 | 32 |
| Pick up and hold | Wider angles | 32/32 | 32/32 | 0 |
| Place in a bowl | Closer pickup | 32/32 | 29/32 | 3 |
| Place in a bowl | Wider angles | 32/32 | 32/32 | 0 |
| Place on a target | Closer pickup | 32/32 | 27/32 | 5 |
| Place on a target | Wider angles | 32/32 | 32/32 | 0 |
| Place in a box | Closer pickup | 32/32 | 32/32 | 0 |
| Place in a box | Wider angles | 32/32 | 32/32 | 0 |
| Place food | Closer pickup | 32/32 | 32/32 | 0 |
| Place food | Wider angles | 29/32 | 31/32 | 4 |
| Place a screwdriver | Closer pickup | 32/32 | 32/32 | 0 |
| Place a screwdriver | Wider angles | 32/32 | 0/32 | 32 |
| Sort by color into boxes | Closer objects and boxes | 64/64 | 64/64 | 0 |

## What failed

Three changes accounted for 93 of the 105 misses.

- **Pickup and hold.** At the shortest distances the arm missed all 32 attempts. The piece started 152–166 mm from the shoulder, compared with a training minimum of 188 mm after reset. The gripper never made two-sided contact in 23 attempts. It made contact in the other nine but did not lift the object 3 cm while gripping it.
- **Screwdriver placement.** When the starting and destination angles were both widened the most, the gripper contacted the screwdriver but failed to lift it 3 cm in all 32 attempts. The same model completed all 32 close pickups at that difficulty.
- **Pulling toward the arm.** All 29 missed pulls ended within 3.2 mm of the target center. The task also requires the gripper to hold the piece during at least 60% of its travel. Every miss failed that requirement, including 28 of the 32 trials with the target closest to the arm.

The remaining twelve misses included three bowl placements, five target placements and four food placements. Six missed the required grasp and lift. In the other six, the object was lifted but failed the placement check.

The reference controller used the simulator's object positions and the demonstration solver on a separate copy of every shifted layout. It completed 2,033 of 2,048 layouts, including all 105 that the beta missed. The beta succeeded on the 15 that the reference missed. On 12 of those the reference could not produce an allowed command sequence.

## Verification

An independent check measured all 3,072 initial scenes after reset. All 2,048 shifted scenes exceeded at least one limit of the corresponding behavior's training sampler and examples. We found no starting overlaps or duplicate initial layouts. A separate replay checked 64 shifted cases with the demonstration solver blocked during model execution. Every command sequence and measured result matched. A smaller replay under NumPy 2.2.6 emitted matrix multiplication warnings. The full benchmark and 64-case replay used NumPy 2.5.5, with all commands finite and the replay configured to stop on numerical warnings.

The simulator limited some predicted joint commands to the supported range in 168 shifted trials. These trials remain in the totals. The test used the unmodified beta controller throughout.

## How to interpret the results

The limits below are per behavior in this beta's movement training. A distance outside one behavior's range can be familiar to a different behavior. The test changes placement and movement requirements using the same robot, table types, objects, cameras and physics. Fifteen behaviors still use simulator geometry and joint readings. Sorting into colored boxes uses overhead images and joint readings. There were no physical robot trials.

The beta scored the full 450-frame replay for the 15 tracked behaviors. For the box sorter it allowed up to six attempts and then one second to settle. A pad sort required all objects on their matching pads in any order. Each task kept its original scoring rules, including grip, lift, release and stability requirements where applicable.

## Range definitions

Distances are in millimeters. Angles around the shoulder are in radians, with dial turns given in degrees. The table lists the layout settings before the normal reset variation. For example, a pickup in the last six placement and hold groups normally starts 195–218 mm from the shoulder. Reset adds up to 7 mm either way, for 188–225 mm. Even after reset the smaller test is at most 187 mm and the larger one is at most 167 mm.

| Behavior | Setting | Training | Smaller change | Larger change |
| --- | --- | --- | --- | --- |
| Ball and flat push | Absolute sideways start | 0–32 | 42 | 52 |
| Ball and flat push | Push distance | 65–82 | 92–96 | 108–112 |
| Two pads | Pickup and pad angle amplitudes | 0.18–0.31 and 0.95–1.28 | 0.36–0.40 and 1.35–1.42 | 0.48–0.53 and 1.50–1.60 |
| Two pads | First pickup radius | 193–211 | 172–178 | 152–158 |
| Three pads | Outer pickup angles | 0.352–0.458 | 0.50–0.525 | 0.575–0.605 |
| Three pads | Pickup radii | 193–216 | 178–184 | 158–164 |
| Pull | Absolute angle | 0–0.26 | 0.34 | 0.56 |
| Pull | Target radius | 150–170 | 137–141 | 119–123 |
| Stack | Pickup and destination angles | 0–0.135 and 0.61–0.98 | 0.19–0.22 and 1.05–1.15 | 0.28–0.32 and 1.25–1.38 |
| Stack | Pickup radius | 193–222 | 178–184 | 158–164 |
| Dial | Absolute location angle | 0–0.31 | 0.40 | 0.65 |
| Dial | Required turn | 30–120° | 128° | 140° |
| Drawer | Absolute location angle | 0–0.79 | 0.90 | 1.10 |
| Drawer | Rail travel | 50–68 | 75 | 85 |
| Button tool | Pickup and destination angles | 0–0.14 and 0.62–0.86 | 0.19–0.22 and 0.92–1.00 | 0.28–0.32 and 1.12–1.24 |
| Button tool | Pickup radius | 180–207 | 165–171 | 145–151 |
| Hold, bowl, target, box, food, screwdriver | Pickup and destination angles | 0–0.17 and 0.56–1.06 | 0.23–0.25 and 1.14–1.19 | 0.35–0.40 and 1.33–1.43 |
| Same six | Pickup radius | 195–218 | 177–180 | 157–160 |
| Color boxes | Item and bin radii | 191–221 and 190–220 | 178–184 | 158–164 |

Three-pad angle trials also move the middle cube and pads. The color-box tests spread the boxes farther apart around the arm at both levels to keep the rims clear. The hold task has no destination. Angle and radius changes in the first 15 groups are tested on different sets of layouts, so the counts for those two changes each have 32 attempts per level.

## Local evidence

The run is stored in `.runs/beta-extrapolation/`. The trial list is `trials.csv`. The full inputs, raw measured outcomes and grouped results are in `manifest.jsonl`, `trials.jsonl` and `summary.json`. The model and prompt checksums are in `identity/results.json`. The simulator uses test indices 52000–52063 and color-box demo indices 81052000–81052063.

- Released general model SHA-256 `a656771fcb1fc30a192807ffd1563336a37a40ec805e73b53e882d9198a32479`
- Frozen layout list SHA-256 `a952925d6e74b57df095f7aa71e75abf7218f7e05ce6a89d69ab0e613308509a`
- Recorded trials SHA-256 `85cfeccb9c7ba0c52246b969926c83cd84fe50591f4221dd476298a5385bcfae`
