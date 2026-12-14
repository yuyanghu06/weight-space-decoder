# Resume training and restore the demonstration set

- Local timestamp / acting role / milestone: 2026-12-13T19:46:07.211944-05:00 / orchestrator / generated VLA
- Requested scope: Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.
- Starting repository state: Wait for a new training request. On resumption read docs/vla-training-handoff.md, collect sort_three indices 20–31 and finish the per-turn VLA before fitting the generator.
- Work performed / changed files: Read the handoff, beta and extrapolation records, confirmed the local checkpoint identities, assigned eight independent roles and resumed the 12 missing three-cube replays. Updated notes.md. The new shared encoder in vla_encoder.py reads the pinned TinyCLIP files in .runs/vla/tinyclip. Old features remain isolated.
- Decisions: Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.
- Checks and evidence: At 3de8bd2 plus local files, all 512 sparse replays succeeded. Independent checks matched 480 archived command arrays, 10,348 front/wrist pairs, 99,000 commands, 512 caches and one rerendered pair per behavior. The released generator still hashes to a656771fcb1f… and the source to 57ff3da4f4a0….
- Resulting state / acceptance: Dense capture has started for pickup and hold. Demonstrations are evidence of teacher playback only. No trained policy or generated model has yet been validated.
- Remaining work and handoff: Fit the first per-turn policy on contiguous sequences and measure performance on separate layouts. Continue collecting the other behaviors, including opposite instructions on identical tables.
