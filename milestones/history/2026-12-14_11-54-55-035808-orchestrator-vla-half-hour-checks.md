# Verify the new pushing policy and start half-hour reports

- Local timestamp / acting role / milestone: 2026-12-14T11:54:55.035808-05:00 / orchestrator / generated VLA
- Requested scope: Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.
- Starting repository state: Check the box fit in practice-more.log and the full recordings run in combined.log. Continue specialist training and fresh simulation checks. Require complete evidence before starting generator training.
- Work performed / changed files: Updated milestones/generated-vla/results.md after the first combined run. Verified an active local check in the current chat every 30 minutes through final evaluation.
- Decisions: Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.
- Checks and evidence: The combined push run found all 1,224 expected recordings across training and validation. Continuation reached 2/5. The fresh fit reached 4/5 and then 7/10 on ten disjoint additional starts using one unchanged file. The two practice attempts for sorting into boxes both scored 0/5. Independent checks agreed with the results.
- Resulting state / acceptance: At 11:54 ET, 11/16 broad policies passed, with 87/110 additional completions. Of the 592 specialists, 117 passed, 82 finished below threshold and 393 remained unfinished. Passing specialists scored 975/1,170 additional successes. Rotation recordings and both specialist workers are active. The generator is waiting.
- Remaining work and handoff: Check the combined rotation run, then tool use and three sorting behaviors. Track ongoing specialist decisions and report here every 30 minutes through the final comparison.
