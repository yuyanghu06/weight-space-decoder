# Individual VLA results

2026-12-14 at 13:33 EST. This is the final Mac snapshot for the [full Windows handoff](../../docs/windows-vla-handoff.md). The weight generator and hill climbing have no results yet. No release was made.

Each policy sees the two camera views and the system and task text before each action. The original demonstrations provide the six target joint angles for training. The simulator alone measures success during the physical checks.

All 16 initial broad fits completed their first training run, with zero successes in 80 physical trials. After further training, 12 broad behaviors passed. Among 592 specialists, 135 passed, 89 missed the threshold on all three attempts and 368 are unfinished. There are 225 first attempts with simulation results. One of those settings still needs further checks, leaving 224 final decisions.

The tables with weight hashes cover the passing files only. At least four of five successes on separate validation starts were required for this run. The ten additional starts per file differ from those five. Repeated experiments used the first screen for development. Both sets are validation data. Final held-out comparisons still need a frozen generator.

The error columns measure prediction on recorded demonstrations at the best epoch. MSE means average squared error in radians squared. The next column gives average absolute error in radians. Epochs include continued training until validation stopped improving after two reductions in the learning rate.

## Broad policies

| Policy | File hash prefix | Epochs | Best epoch | Joint MSE | Mean absolute error | Screen | Additional |
|---|---|---:|---:|---:|---:|---:|---:|
| ball | `71dc8e2aff` | 170 | 140 | 0.0006235 | 0.01733 | 5/5 | 5/10 |
| bowl | `e921c204aa` | 170 | 140 | 0.0002970 | 0.01198 | 4/5 | 8/10 |
| box | `7d06d66154` | 56 | 11 | 0.0004053 | 0.01376 | 4/5 | 9/10 |
| drawer | `6c89163b92` | 154 | 124 | 0.0002438 | 0.01096 | 5/5 | 8/10 |
| food | `80edff350a` | 155 | 140 | 0.0001410 | 0.00800 | 5/5 | 9/10 |
| hold | `1d46d78d87` | 128 | 98 | 0.0007442 | 0.01834 | 4/5 | 7/10 |
| pull | `0ee1b7b7e9` | 86 | 56 | 0.0000814 | 0.00657 | 5/5 | 8/10 |
| push | `6a306bd01a` | 114 | 99 | 0.0002972 | 0.01227 | 4/5 | 7/10 |
| rotate | `6711c46fb3` | 122 | 107 | 0.0004120 | 0.01297 | 4/5 | 4/10 |
| screwdriver | `f9d4f2859c` | 126 | 81 | 0.0006403 | 0.01655 | 5/5 | 9/10 |
| stack | `47e86cb996` | 148 | 133 | 0.0000805 | 0.00600 | 5/5 | 9/10 |
| target | `e36c2d5066` | 115 | 100 | 0.0008005 | 0.01854 | 4/5 | 8/10 |

Additional checks completed so far gave **91/120**.

Using more drawer recordings improved its additional score from 7/10 to 8/10. The larger study kept the same validation starts. On that set it gained two successes and lost one. Both models are preserved.

The screwdriver policy trained to place or hold the object improved from 5/10 to 9/10 on the same additional layouts. It gained five successes and lost one. On five other layouts it completed all 20 trials across placement, holding and both command changes after 25 actions. The file was identical throughout. The earlier version remains available. This comparison informed the choice of training target.

The overnight expansion brought three more behaviors above the threshold. Pulling scored 8/10, stacking 9/10 and food placement 9/10 on additional starts. Six other fits reached a plateau on recorded movements but missed the four of five requirement in simulation.

| Overnight fit | Completed trials |
|---|---:|
| Push | 3/5 |
| Rotate a dial | 2/5 |
| Press a button with a tool | 1/5 |
| Sort two cubes onto pads | 1/5 |
| Sort three cubes onto pads | 0/5 |
| Sort items into boxes | 0/5 |

The two-cube sorter placed only the first cube on two tables. On two of the five tool trials the arm lifted the tool by less than 4 mm. These observations come from the simulation records in `.runs/vla/extended/simulation/`. The scores above are from the overnight run.

At 10:03 ET on December 14, five further training comparisons had finished. None increased the number of successful trials. When continuing the four earlier dial, tool and pad sorting files, the starting weights remained the best on recorded movements. Starting those four from scratch produced zero completions each. For pushing, mean absolute joint error fell from 0.01950 to 0.01414 radians after continuation and 0.01349 in the separate fit. Each version still completed 3/5 physical trials and missed different layouts. Box sorting was still running.

The correction runs reused only part of the earlier recordings. The follow-up run combined the earlier recordings with correction examples. The first group was pushing. All 1,224 expected recordings were present across training and validation. Continuing the earlier weights gave 2/5. Training a fresh network on the combined recordings reached 4/5, then 7/10 on ten additional starts. Both practice attempts at sorting into boxes scored 0/5.

The fresh dial rotation fit reached 4/5 after the continued version scored 2/5. The same fresh weights completed only 4/10 additional layouts. The six misses ended between 4.9 and 50.5 degrees from the requested angle. The first screen qualified this file, but it remains unreliable on new tables.

The tool continuation completed 1/5 trials after using the combined data. The next fit stopped before convergence at the Windows transfer and needs to restart.

Still below the screen or undergoing retries — `sort`, `sort_three`, `tool`, `sort_boxes`.

## Specialists

Each specialist gets a new starting variation within its own task setting. These results do not measure transfer to other types of tasks.

| Policy | File hash prefix | Epochs | Best epoch | Joint MSE | Mean absolute error | Screen | Additional |
|---|---|---:|---:|---:|---:|---:|---:|
| drawer-center-left-front-green-low-slim | `f2067825ba` | 318 | 303 | 0.0000192 | 0.00307 | 4/5 | 10/10 |
| drawer-far-left-back-blue-low-slim | `fff670b3a7` | 335 | 305 | 0.0000184 | 0.00309 | 5/5 | 9/10 |
| drawer-far-left-back-blue-low-thick | `90f558f10e` | 349 | 334 | 0.0000182 | 0.00304 | 5/5 | 10/10 |
| drawer-far-left-back-blue-tall-slim | `9ff56842f1` | 398 | 383 | 0.0000253 | 0.00353 | 5/5 | 10/10 |
| drawer-far-left-back-blue-tall-thick | `f0e5eb77d5` | 395 | 380 | 0.0000255 | 0.00360 | 5/5 | 8/10 |
| drawer-far-left-back-green-low-slim | `8b99922c45` | 319 | 304 | 0.0000232 | 0.00331 | 5/5 | 9/10 |
| drawer-far-left-back-green-low-thick | `611503a5de` | 332 | 317 | 0.0000236 | 0.00349 | 4/5 | 6/10 |
| drawer-far-left-back-green-tall-thick | `161182e5ca` | 274 | 259 | 0.0000270 | 0.00370 | 5/5 | 10/10 |
| drawer-far-left-front-blue-low-slim | `54b3552af5` | 182 | 167 | 0.0000294 | 0.00404 | 5/5 | 10/10 |
| drawer-far-left-front-blue-low-thick | `f883a982d1` | 482 | 467 | 0.0000205 | 0.00313 | 5/5 | 10/10 |
| drawer-far-left-front-blue-tall-slim | `71e83503f8` | 330 | 319 | 0.0000263 | 0.00357 | 4/5 | 6/10 |
| drawer-far-left-front-blue-tall-thick | `08d442f19a` | 351 | 336 | 0.0000229 | 0.00338 | 4/5 | 7/10 |
| drawer-far-left-front-green-low-slim | `6745fcf9f8` | 345 | 330 | 0.0000225 | 0.00340 | 5/5 | 6/10 |
| drawer-far-left-front-green-low-thick | `c95333841b` | 330 | 315 | 0.0000215 | 0.00325 | 5/5 | 10/10 |
| drawer-far-left-front-green-tall-slim | `36ff981b17` | 270 | 255 | 0.0000191 | 0.00308 | 4/5 | 10/10 |
| drawer-far-left-front-green-tall-thick | `f368a29f33` | 363 | 348 | 0.0000220 | 0.00334 | 4/5 | 9/10 |
| pull-cube-far-right-4cm | `438601995b` | 329 | 323 | 0.0000193 | 0.00295 | 4/5 | 7/10 |
| pull-cube-far-right-5cm | `0c1bf93d85` | 209 | 179 | 0.0000541 | 0.00476 | 4/5 | 3/10 |
| pull-cube-inner-right-4cm | `42007e8c86` | 455 | 449 | 0.0000239 | 0.00332 | 5/5 | 8/10 |
| push-blue-left-29-orange | `1d2fe4a5cf` | 210 | 195 | 0.0000325 | 0.00406 | 5/5 | 10/10 |
| push-blue-left-29-yellow | `f378c43410` | 132 | 117 | 0.0000794 | 0.00629 | 4/5 | 10/10 |
| push-red-left-114-orange | `c6caafb483` | 344 | 314 | 0.0000232 | 0.00344 | 4/5 | 10/10 |
| push-red-left-114-yellow | `32106324aa` | 240 | 225 | 0.0000482 | 0.00515 | 4/5 | 8/10 |
| push-red-left-29-orange | `0e6cbf8148` | 336 | 321 | 0.0000290 | 0.00380 | 5/5 | 10/10 |
| push-red-left-29-yellow | `299e843301` | 174 | 144 | 0.0000481 | 0.00509 | 5/5 | 10/10 |
| push-red-left-58-orange | `6e6aa39071` | 317 | 302 | 0.0000247 | 0.00356 | 4/5 | 6/10 |
| push-red-left-58-yellow | `ac94117e18` | 241 | 226 | 0.0000423 | 0.00478 | 5/5 | 10/10 |
| push-red-left-90-orange | `a3cf3403aa` | 208 | 163 | 0.0000270 | 0.00390 | 5/5 | 10/10 |
| push-red-left-90-yellow | `b48753ea64` | 539 | 524 | 0.0000185 | 0.00309 | 4/5 | 5/10 |
| push-red-right-114-orange | `fbcee54923` | 388 | 381 | 0.0000326 | 0.00417 | 5/5 | 10/10 |
| push-red-right-114-yellow | `75eb39b866` | 167 | 137 | 0.0000775 | 0.00678 | 5/5 | 10/10 |
| push-red-right-29-orange | `2b6c57de36` | 213 | 183 | 0.0000442 | 0.00466 | 5/5 | 10/10 |
| push-red-right-29-yellow | `f4a4570238` | 233 | 218 | 0.0000284 | 0.00381 | 5/5 | 10/10 |
| push-red-right-58-orange | `ef23b662c5` | 270 | 240 | 0.0000152 | 0.00268 | 5/5 | 10/10 |
| push-red-right-58-yellow | `45e5738486` | 346 | 342 | 0.0000224 | 0.00341 | 4/5 | 10/10 |
| push-red-right-90-orange | `b0bb212940` | 346 | 331 | 0.0000274 | 0.00381 | 5/5 | 8/10 |
| rotate-blue-120-counterclockwise | `1eb3526f23` | 134 | 119 | 0.0001300 | 0.00874 | 4/5 | 3/10 |
| rotate-orange-30-clockwise | `af85e9bc23` | 321 | 316 | 0.0000329 | 0.00418 | 4/5 | 6/10 |
| rotate-red-120-clockwise | `5046598298` | 430 | 415 | 0.0000398 | 0.00445 | 4/5 | 5/10 |
| rotate-red-120-counterclockwise | `1d94039b51` | 356 | 326 | 0.0000401 | 0.00438 | 4/5 | 7/10 |
| rotate-red-30-clockwise | `7aece06901` | 541 | 526 | 0.0000312 | 0.00394 | 5/5 | 6/10 |
| sort-blue-orange-left-left-near-far | `b4f963fff8` | 208 | 178 | 0.0000283 | 0.00376 | 5/5 | 9/10 |
| stack-blue-cube-short-far-left | `5013561b51` | 294 | 279 | 0.0000415 | 0.00473 | 4/5 | 8/10 |
| stack-blue-cube-short-far-right | `eb6236a7c6` | 480 | 477 | 0.0000288 | 0.00385 | 4/5 | 2/10 |
| stack-blue-cube-short-left | `535785c56b` | 356 | 341 | 0.0000318 | 0.00392 | 5/5 | 10/10 |
| stack-blue-cube-short-right | `b9500913ef` | 302 | 287 | 0.0000268 | 0.00375 | 5/5 | 9/10 |
| stack-blue-cube-tall-left | `e84600cd26` | 157 | 153 | 0.0000665 | 0.00581 | 5/5 | 10/10 |
| stack-blue-cube-tall-right | `aa700df78a` | 322 | 307 | 0.0000322 | 0.00395 | 5/5 | 7/10 |
| stack-green-cube-short-far-left | `5326ec1c2d` | 313 | 298 | 0.0000395 | 0.00445 | 4/5 | 8/10 |
| stack-green-cube-tall-far-left | `cd44d2e73e` | 258 | 248 | 0.0000807 | 0.00627 | 5/5 | 9/10 |
| stack-red-cube-short-far-left | `efa5b0ac4d` | 223 | 208 | 0.0000474 | 0.00500 | 4/5 | 8/10 |
| stack-red-cube-short-far-right | `db36b796d1` | 293 | 278 | 0.0000318 | 0.00401 | 4/5 | 8/10 |
| stack-red-cube-short-left | `02eacedb88` | 564 | 560 | 0.0000194 | 0.00313 | 5/5 | 10/10 |
| stack-red-cube-short-right | `c6aba967aa` | 154 | 124 | 0.0000589 | 0.00567 | 4/5 | 10/10 |
| stack-red-cube-tall-far-left | `54d74b1d9e` | 403 | 388 | 0.0000270 | 0.00372 | 5/5 | 10/10 |
| stack-red-cube-tall-left | `203518c863` | 312 | 297 | 0.0000335 | 0.00414 | 4/5 | 10/10 |
| stack-red-cube-tall-right | `296a567e36` | 324 | 309 | 0.0000359 | 0.00420 | 4/5 | 8/10 |
| synth-blue-block-blue-target-left-plain | `b9b167768f` | 263 | 233 | 0.0000836 | 0.00634 | 4/5 | 10/10 |
| synth-blue-block-green-target-left-plain | `eba34442aa` | 345 | 330 | 0.0001073 | 0.00733 | 4/5 | 7/10 |
| synth-blue-block-green-target-right-checker | `544b4ffd6e` | 383 | 383 | 0.0000938 | 0.00662 | 5/5 | 10/10 |
| synth-blue-block-hold-left-checker | `a6cb6086fe` | 190 | 175 | 0.0000898 | 0.00656 | 4/5 | 10/10 |
| synth-blue-block-red-target-left-plain | `52fba10c9d` | 319 | 308 | 0.0000909 | 0.00673 | 5/5 | 9/10 |
| synth-blue-block-red-target-right-checker | `32f115ad28` | 190 | 145 | 0.0001607 | 0.00843 | 5/5 | 10/10 |
| synth-blue-cube-brown-box-right-plain | `c0e6d4ddba` | 211 | 196 | 0.0001283 | 0.00799 | 4/5 | 6/10 |
| synth-blue-cube-gray-box-left-checker | `8eafa748b9` | 246 | 201 | 0.0000925 | 0.00694 | 5/5 | 10/10 |
| synth-blue-cube-gray-box-left-plain | `c9fe0fc67f` | 279 | 264 | 0.0000971 | 0.00715 | 4/5 | 9/10 |
| synth-blue-cube-green-bowl-left-plain | `aa197c3842` | 242 | 197 | 0.0000899 | 0.00683 | 4/5 | 10/10 |
| synth-blue-cube-red-bowl-left-plain | `9edfae19c9` | 309 | 294 | 0.0000900 | 0.00682 | 5/5 | 8/10 |
| synth-blue-cube-white-bowl-right-checker | `72fc5f5279` | 307 | 292 | 0.0001077 | 0.00750 | 4/5 | 8/10 |
| synth-blue-screwdriver-black-mat-left-checker | `e7b1ead6e2` | 183 | 168 | 0.0001813 | 0.00960 | 4/5 | 9/10 |
| synth-blue-screwdriver-black-mat-right-plain | `9aa87f5eb1` | 270 | 255 | 0.0001028 | 0.00724 | 4/5 | 9/10 |
| synth-blue-screwdriver-brown-box-left-checker | `2ff61b0005` | 454 | 439 | 0.0000939 | 0.00695 | 5/5 | 9/10 |
| synth-blue-toy-hold-left-checker | `eaf8649a35` | 212 | 167 | 0.0000911 | 0.00709 | 4/5 | 5/10 |
| synth-brown-bread-gray-plate-right-plain | `11e250965f` | 295 | 280 | 0.0000914 | 0.00656 | 5/5 | 9/10 |
| synth-brown-bread-green-plate-left-checker | `3f6b3a9373` | 250 | 235 | 0.0000973 | 0.00705 | 5/5 | 8/10 |
| synth-brown-bread-purple-plate-left-checker | `4216f5115c` | 393 | 378 | 0.0000875 | 0.00669 | 4/5 | 6/10 |
| synth-brown-bread-purple-plate-left-plain | `617eb1a7b9` | 633 | 633 | 0.0000714 | 0.00602 | 5/5 | 9/10 |
| synth-brown-bread-purple-plate-right-plain | `ac47c65c93` | 633 | 618 | 0.0000860 | 0.00650 | 4/5 | 4/10 |
| synth-brown-bread-red-plate-left-checker | `9bbc18c842` | 300 | 298 | 0.0001095 | 0.00732 | 5/5 | 7/10 |
| synth-brown-bread-red-plate-left-plain | `ff3d2a4699` | 302 | 287 | 0.0000993 | 0.00684 | 4/5 | 7/10 |
| synth-brown-bread-red-plate-right-checker | `5654f2da35` | 310 | 295 | 0.0001146 | 0.00737 | 4/5 | 8/10 |
| synth-brown-bread-red-plate-right-plain | `4cef62f834` | 224 | 215 | 0.0000991 | 0.00715 | 4/5 | 5/10 |
| synth-green-block-blue-target-left-checker | `f7eaad9757` | 413 | 398 | 0.0000738 | 0.00624 | 5/5 | 7/10 |
| synth-green-block-red-target-left-plain | `1a9e8d9133` | 200 | 196 | 0.0001331 | 0.00812 | 4/5 | 7/10 |
| synth-green-block-red-target-right-checker | `13e9d0bcc9` | 341 | 326 | 0.0000645 | 0.00572 | 5/5 | 9/10 |
| synth-green-cube-blue-bowl-left-checker | `ff21332cf1` | 375 | 363 | 0.0000793 | 0.00631 | 4/5 | 3/10 |
| synth-green-cube-brown-box-left-plain | `570e87a43f` | 316 | 301 | 0.0000701 | 0.00620 | 4/5 | 10/10 |
| synth-green-cube-hold-right-checker | `1d70a5035f` | 159 | 114 | 0.0000907 | 0.00670 | 4/5 | 10/10 |
| synth-green-cube-hold-right-plain | `f5ca7e4340` | 247 | 232 | 0.0000715 | 0.00634 | 5/5 | 10/10 |
| synth-green-screwdriver-black-mat-left-plain | `0d04e7e0b2` | 255 | 253 | 0.0001803 | 0.00942 | 4/5 | 9/10 |
| synth-green-screwdriver-brown-box-left-plain | `fd5975030c` | 278 | 278 | 0.0000909 | 0.00698 | 4/5 | 8/10 |
| synth-green-screwdriver-brown-box-right-checker | `cba95863d3` | 410 | 395 | 0.0000766 | 0.00635 | 4/5 | 7/10 |
| synth-orange-block-blue-target-left-checker | `bdc7609d16` | 367 | 366 | 0.0000738 | 0.00615 | 4/5 | 4/10 |
| synth-orange-block-hold-right-checker | `e713842efd` | 246 | 231 | 0.0000863 | 0.00623 | 4/5 | 9/10 |
| synth-orange-block-red-target-left-plain | `ccb55044c6` | 431 | 417 | 0.0000848 | 0.00643 | 5/5 | 9/10 |
| synth-orange-cube-blue-bowl-left-checker | `4a4e577eab` | 355 | 352 | 0.0000550 | 0.00523 | 4/5 | 10/10 |
| synth-orange-cube-blue-bowl-right-plain | `5c6f8359c6` | 298 | 283 | 0.0000964 | 0.00697 | 5/5 | 10/10 |
| synth-orange-cube-brown-box-left-plain | `0d6f7cd578` | 353 | 338 | 0.0000790 | 0.00625 | 5/5 | 10/10 |
| synth-orange-cube-gray-box-right-plain | `e709adde4b` | 517 | 512 | 0.0000843 | 0.00657 | 4/5 | 10/10 |
| synth-orange-cube-green-bowl-left-checker | `db708277c2` | 310 | 280 | 0.0000909 | 0.00668 | 5/5 | 10/10 |
| synth-orange-cube-green-bowl-left-plain | `747d43b6fd` | 354 | 339 | 0.0000904 | 0.00665 | 5/5 | 9/10 |
| synth-orange-cube-green-bowl-right-checker | `dfb7149b1b` | 367 | 352 | 0.0001156 | 0.00761 | 4/5 | 8/10 |
| synth-orange-cube-red-bowl-right-checker | `66b6ef0168` | 330 | 315 | 0.0000560 | 0.00538 | 5/5 | 8/10 |
| synth-orange-cube-white-bowl-left-checker | `72af721aad` | 416 | 406 | 0.0000798 | 0.00603 | 5/5 | 7/10 |
| synth-orange-screwdriver-black-mat-left-plain | `3cd99b07ce` | 266 | 263 | 0.0001270 | 0.00803 | 4/5 | 10/10 |
| synth-orange-screwdriver-black-mat-right-plain | `0e085a30cf` | 440 | 425 | 0.0000657 | 0.00581 | 4/5 | 6/10 |
| synth-orange-screwdriver-brown-box-left-checker | `ed30611a9c` | 284 | 276 | 0.0001110 | 0.00786 | 5/5 | 10/10 |
| synth-orange-screwdriver-brown-box-right-checker | `b7837af5dd` | 346 | 331 | 0.0001001 | 0.00704 | 5/5 | 8/10 |
| synth-orange-toy-hold-right-checker | `b0b0f1b270` | 156 | 141 | 0.0001085 | 0.00690 | 4/5 | 10/10 |
| synth-purple-block-hold-right-plain | `70035e2346` | 318 | 305 | 0.0001271 | 0.00773 | 5/5 | 10/10 |
| synth-purple-cube-brown-box-left-checker | `9bc65e2b1e` | 324 | 320 | 0.0001108 | 0.00729 | 4/5 | 6/10 |
| synth-purple-cube-brown-box-right-plain | `80edc1fc82` | 529 | 527 | 0.0000854 | 0.00650 | 5/5 | 8/10 |
| synth-purple-cube-green-bowl-left-checker | `b68901dad4` | 523 | 508 | 0.0000527 | 0.00522 | 4/5 | 8/10 |
| synth-purple-cube-red-bowl-left-checker | `17134aa3dc` | 331 | 329 | 0.0000559 | 0.00535 | 4/5 | 8/10 |
| synth-purple-screwdriver-black-mat-left-plain | `1d65f5e1b7` | 348 | 333 | 0.0000980 | 0.00703 | 5/5 | 6/10 |
| synth-purple-screwdriver-brown-box-left-plain | `af96a92b88` | 271 | 256 | 0.0001201 | 0.00778 | 4/5 | 10/10 |
| synth-red-block-blue-target-right-plain | `de252c3321` | 339 | 324 | 0.0000504 | 0.00517 | 4/5 | 8/10 |
| synth-red-block-green-target-left-checker | `ae41af8e23` | 425 | 410 | 0.0000627 | 0.00569 | 5/5 | 8/10 |
| synth-red-block-green-target-right-plain | `b9cd5a05e4` | 427 | 424 | 0.0000734 | 0.00627 | 4/5 | 9/10 |
| synth-red-cube-brown-box-left-checker | `1ad94b8fd9` | 301 | 294 | 0.0000961 | 0.00674 | 5/5 | 8/10 |
| synth-red-cube-brown-box-right-plain | `c8e9875c5a` | 368 | 360 | 0.0000622 | 0.00567 | 5/5 | 10/10 |
| synth-red-cube-hold-left-plain | `8294089221` | 263 | 248 | 0.0000598 | 0.00549 | 4/5 | 10/10 |
| synth-red-cube-white-bowl-right-checker | `9287fea76e` | 421 | 417 | 0.0000754 | 0.00615 | 5/5 | 10/10 |
| synth-red-screwdriver-black-mat-left-checker | `faf5355d0f` | 349 | 338 | 0.0001294 | 0.00777 | 5/5 | 8/10 |
| synth-red-screwdriver-black-mat-right-checker | `a19dbcfb2a` | 392 | 377 | 0.0000861 | 0.00649 | 5/5 | 10/10 |
| synth-red-stick-hold-right-checker | `bc6f917ac9` | 428 | 428 | 0.0000587 | 0.00522 | 4/5 | 9/10 |
| synth-red-toy-hold-left-plain | `7291981fb7` | 156 | 111 | 0.0001332 | 0.00824 | 5/5 | 10/10 |
| synth-red-toy-hold-right-checker | `db2e9fae54` | 153 | 138 | 0.0001050 | 0.00704 | 5/5 | 9/10 |
| synth-yellow-block-blue-target-left-plain | `6bfa6b6c52` | 347 | 332 | 0.0000765 | 0.00621 | 4/5 | 9/10 |
| synth-yellow-cube-brown-box-left-plain | `3513ebaa41` | 359 | 344 | 0.0001183 | 0.00737 | 4/5 | 10/10 |
| synth-yellow-cube-gray-box-left-checker | `4f4b06aec2` | 346 | 343 | 0.0001047 | 0.00729 | 5/5 | 7/10 |
| synth-yellow-screwdriver-black-mat-left-checker | `9061e86244` | 210 | 208 | 0.0001926 | 0.00896 | 5/5 | 7/10 |
| synth-yellow-toy-hold-right-checker | `f1b87d8d9b` | 289 | 279 | 0.0001097 | 0.00690 | 5/5 | 10/10 |
| synth-yellow-toy-hold-right-plain | `5cc7ae3f56` | 402 | 400 | 0.0000953 | 0.00683 | 5/5 | 10/10 |
| tool-short-near-left-raised-near-left | `a74548ad07` | 333 | 318 | 0.0000218 | 0.00334 | 4/5 | 6/10 |

Additional checks completed so far gave **1132/1350**.

## What changed when the instruction changed

The planned box training target is `7d06d6615449f1febb222a151ab2c3bdc920ea8ecb7cac0a7cd3461388db7d86`. The original single-goal file remains in the first passing set. Its score was 7/10 on the extra placements. The first two-goal file achieved 9/10, with three new successes and one loss. Updating only the layer that reads instructions gave better results on changed wording. It kept exactly the same 9/10, plus 7/10 on a second set of ten starts. Its original screen fell from 5/5 to 4/5.

For this policy, the epoch and joint error columns above describe the final language fit. The preceding two-goal fit ran 141 epochs. Its validation commands differed from those in the final fit.

On ten tables, the same new file completed 9/10 placements, 10/10 holds, 10/10 changes from placing to holding and 10/10 changes from holding to placing. Each instruction change happened after 25 actions with no reset or weight change. Each table started from the same scene for all four tests.

On the second five of those tables the familiar instructions gave 20/20. With the first new wording, the original paired fit scored 9/20 and the instruction-tuned version scored 17/20. The placement command was “Please put the block in the open container.” The hold command was “Raise the cube off the table and keep it in your grasp.” The original paired fit failed all ten trials ending with this hold request. The instruction-tuned file succeeded on seven of those ten. These are live instructions and do not test the descriptions used to generate weights.

### Further wording experiments

Each row uses a separate file. The last row is the planned training target. Both follow-up fits started from the same paired policy. They learned from 31 placement commands and 29 hold commands with two more variants per goal reserved for validation. The second rephrasing uses different words and five different tables. No generated weights are involved.

| Box training | Ordinary placement screen | Familiar commands | First rephrasing | Second rephrasing |
|---|---:|---:|---:|---:|
| Paired training | 5/5 | 20/20 | 9/20 | 17/20 |
| More wording, all weights updated | 3/5 | 20/20 | 14/20 | 18/20 |
| More wording, instruction layer updated | 4/5 | 20/20 | 17/20 | 19/20 |

The second rephrasing asks “Can you tuck this cube into the container for me?” or “Could you pick this up and keep it in midair?” Each set includes both starting commands and both changes after 25 turns.

## What changed when the observations changed

On the first five paired tables, after ten turns, the simulator changed one input at a time. Movement before the change matched exactly.

| Condition | Placements |
|---|---:|
| Unchanged | 4/5 |
| Substitute the scene camera from another rollout | 2/5 |
| Substitute the wrist camera from another rollout | 4/5 |
| Hide the scene camera | 0/5 |
| Hide the wrist camera | 0/5 |
| Shift the cube sideways by 15 mm | 5/5 |

The earlier two-goal file placed the cube on 5/5 unchanged trials and 4/5 wrist substitutions. With the later file, switching wrist views changed its joint commands but left total success at 4/5. Hiding either camera prevented all completions in this small study.

The separate request to leave everything in place failed on all five tables. The policy lifted the cube every time. This shows a limit on instruction following even though the two trained goals worked.

## Separate measurements

- No generated-policy simulation score or numerical weight reconstruction score is available.
- The desktop scene index matched 16/16 familiar and 16/16 tuning requests in an early check. This only measures which simulator scene the app chooses. It provides no evidence of arm control.
- [Training and reproduction guide](../../docs/vla-training.md). The original trial files and weight hashes are under `.runs/vla/selected`, `.runs/vla/fit-teachers`, `.runs/vla/archive`, `.runs/vla/two_goals/redirect/`, `.runs/vla/steady`, `.runs/vla/transfer` and `.runs/vla/resume`.
