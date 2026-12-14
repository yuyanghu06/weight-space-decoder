# Generated vision-language-action models

Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.

Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.

[Measured validation results](results.md).

Acceptance requires successful per-turn simulation on fresh tables, verified use of both cameras and language, stable held-out scores and no lost successes after generator updates. Keep measurements of weight and action error separate.

The snapshot gives Windows 220 distinct unfinished specialists and leaves 153 to the Mac. The Mac also continues the four open broad behaviors. Actual Windows setup, GPU use and the eventual return from Windows await execution on the PC. Development code is on the new branch only.

Next action — On Windows, follow docs/windows-vla-handoff.md and docs/windows-start-prompt.md. Verify both devices show CUDA, run one assigned specialist to a decision, then finish and return the reserved set. The Mac will recheck private results and wait for all broad policies and specialist outcomes.

[Latest pass](../history/2026-12-14_13-19-54-988137-orchestrator-vla-windows-verified.md).
