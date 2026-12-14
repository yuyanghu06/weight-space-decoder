# Check five new specialist passes and the dial recordings

- Local timestamp / acting role / milestone: 2026-12-14T12:25:26.829184-05:00 / orchestrator / generated VLA
- Requested scope: Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.
- Starting repository state: Check the combined rotation run, then tool use and three sorting behaviors. Track ongoing specialist decisions and report here every 30 minutes through the final comparison.
- Work performed / changed files: Refreshed milestones/generated-vla/results.md and compared live processes, training reports and saved simulation evidence with the previous check.
- Decisions: Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.
- Checks and evidence: Five more specialists passed and four more fell below threshold after three fits. The 11 qualifying broad files still scored 87/110 in additional simulations. The 121 specialists with completed follow-up trials scored 1,006/1,210. One more was being tested. The two specialist workers and rotation recording worker were making progress. Independent verification agreed and git diff --check passed.
- Resulting state / acceptance: At 12:25 PM ET, stage one had 11 of 16 broad passes. Of 592 specialists, 122 passed, 86 finished below threshold and 384 remained unfinished. There was no sign of a stopped or stalled job. Generator training and hill climbing have not started.
- Remaining work and handoff: Finish preparing rotation recordings and train that policy to a plateau. Continue the specialist fits and separate checks. The generator needs all 16 broad passes and 592 specialist outcomes.
