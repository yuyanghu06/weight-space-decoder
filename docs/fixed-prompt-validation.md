# Does one set of weights work across different tables?

On December 13, 2026 we generated one policy per request and replayed each file unchanged in MuJoCo. This measures generalization to new scenes with the same words. The simulator was given the correct task family. The table describes the development model before the beta training.

| Request | Successful layouts | What changed |
| --- | ---: | --- |
| sort multiple items into boxes by color | 1,000 / 1,000 | 457 two-item tables and 543 three-item tables, 2,543 total pieces |
| sort blocks into boxes by color | 1,000 / 1,000 | Separate saved app file, 2,504 rectangular blocks across 1,000 other tables |
| push the ball to the target | 1 / 320 | 64 configurations with five fresh starting poses each |
| sort three cubes onto matching pads | 0 / 180 | Six setups, five starts each, and all six pad permutations per start |

The ball policy touched the ball 195 times. It finished closer on 51 trials and rolled at least 3 cm toward the goal on 17. Only one trial passed all requirements. The generated description referred to pulling a puck. The three-cube file contained only two moves. It achieved no correct placements even when pickup order was ignored. On 29 of 30 starts the commands stayed identical for all six pad arrangements.

## Did the box search converge?

Only the box writer had been improved through simulation. In each of 100 rounds we tried one change against the previous generator on 100 matching layouts. It kept 38 changes including six in the last ten rounds. It stopped at 10,000 training layouts. For comparison we replayed six checkpoints on the same 1,000 fresh mixed-shape tables. Every checkpoint completed every table.

| Round | Mean distance from box center |
| ---: | ---: |
| 0 | 2.155 mm |
| 60 | 1.452 mm |
| 80 | 1.367 mm |
| 90 | 1.348 mm |
| 99 | 1.356 mm |
| 100 | 1.357 mm |

Mean error fell 37%. The last 20 rounds reduced it by 0.010 mm, with a paired 95% interval from −0.004 to 0.024 mm. That is consistent with leveling off. The run had no automatic convergence criterion.

The local records are in `.runs/fixed-prompt-check`. Every trial records the policy checksum, seed and action checksum. One replay per family also reproduced the desktop simulation commands and measurements. Box layout indices start at 17000000 and 18000000. The ball and pad base seeds are 978300000 and 978400000 respectively. The original [training procedure](general-sorting.md) and subsequent beta runs use separate layouts.
