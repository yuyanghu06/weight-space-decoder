# Current milestone

## Generated vision-language-action models

[Scope](generated-vla/info.md). Create a complete neural policy from a capability description. The policy reads the current scene and wrist images, system prompt and instruction at every active turn and predicts six joint targets.

Keep the 100M diffusion planner and autoregressive layer decoder, with one shared frozen TinyCLIP for images and language. Train each stage to a validation plateau. Require real simulation checks before advancing. Keep beta files and deployment unchanged.

Updated AGENTS.md, the Windows handoff, both startup prompts and the active training guide. Added vla_confirm and its tests. The pinned private revision d178bfda6defd8c349810b6d83f3cbc609c2c023 adds 147 files to the previous snapshot, including the remaining list and verified Mac progress. The two private global instruction files still match the originals.

Restored the original four bundles, then added all updates and six camera bundles. The 4,994 training files passed checks and a repeat added zero files. The saved evidence hash, 368 pending IDs, four broad input sets and 135 confirmation files matched in an independent review. The Mac CPU smoke check passed after supplying the local MuJoCo dependency path. All 164 VLA tests passed locally. The restored copy passed 163 and skipped the raw original demonstration comparison. Native Windows and CUDA are unverified.

Only Windows should train. The Mac jobs and 30-minute monitor are stopped. The Mac snapshot has 12/16 broad passes and 91/120 additional completions. Specialists have 135 passes, 89 below threshold, 368 unfinished and 1,132/1,350 additional completions on passing files. The interrupted tool refit needs restarting. Actual Windows progress might be newer. The generator and hill climb have no results yet.

Next action — On Windows follow docs/windows-vla-handoff.md in the existing checkout. Verify CUDA, schedule Windows reporting, preserve any active work and finish Stage 1. Start the generator only after all broad passes and all specialist decisions. Continue through hill climbing and frozen evaluation.

- [Inspect sensors and plan the VLA training run](history/2026-12-13_19-33-26-557767-orchestrator-vla-plan.md)
- [Pause training and document the VLA handoff](history/2026-12-13_19-40-10-832754-orchestrator-vla-handoff.md)
- [Resume training and restore the demonstration set](history/2026-12-13_19-46-07-211944-orchestrator-vla-resume.md)
- [Train the first policy and inspect live failures](history/2026-12-13_19-52-18-151645-orchestrator-vla-first-fit.md)
- [Test corrections learned from real camera observations](history/2026-12-13_19-59-37-266002-orchestrator-vla-recovery.md)
- [Check paired inputs and the isolated desktop replay](history/2026-12-13_20-05-47-762185-orchestrator-vla-controls.md)
- [Counted prior policy settings and checked the current trials](history/2026-12-13_20-14-46-907953-orchestrator-vla-archive-audit.md)
- [Started the expanded 608-policy training set](history/2026-12-13_20-19-16-583423-orchestrator-vla-coverage.md)
- [Checked the first new specialist in five fresh simulations](history/2026-12-13_20-26-00-499044-orchestrator-vla-first-archive-fit.md)
- [Separated held-out wording and paired two physical goals](history/2026-12-13_20-32-58-476482-orchestrator-vla-instruction-pairs.md)
- [Tested paired goals and reused real grasp demonstrations](history/2026-12-13_20-42-29-496481-orchestrator-vla-lift-transfer.md)
- [Practiced changing instructions during matching pickup examples](history/2026-12-13_21-01-48-769690-orchestrator-vla-changed-goals.md)
- [Measured static instructions and mid-reach changes on matched layouts](history/2026-12-13_21-14-19-792814-orchestrator-vla-switching-results.md)
- [Completed all initial broad fits and three independent retests](history/2026-12-13_21-48-47-494709-orchestrator-vla-all-first-fits.md)
- [Separate failed specialists from unfinished training](history/2026-12-13_21-55-16-474877-orchestrator-vla-verify-archive.md)
- [Confirm the drawer policy and separate related training instructions](history/2026-12-13_21-57-42-096551-orchestrator-vla-drawer-confirm.md)
- [Check wrong-goal corrections and retry weak specialists](history/2026-12-13_22-09-44-111433-orchestrator-vla-correct-goals.md)
- [Recheck nine unchanged policies on ninety additional layouts](history/2026-12-13_22-25-08-999127-orchestrator-vla-verify-teachers.md)
- [Compare original and generated policies on identical test tables](history/2026-12-13_22-29-23-928183-orchestrator-vla-compare-individuals.md)
- [Demonstrate different outcomes from the same cameras and policy](history/2026-12-13_22-38-16-921976-orchestrator-vla-dual-goal.md)
- [Check cameras and language on one unchanged box policy](history/2026-12-13_22-51-28-019899-orchestrator-vla-paired-observations.md)
- [Expand weak behaviors one at a time and verify task-only updates](history/2026-12-13_22-55-15-278150-orchestrator-vla-wider-sets.md)
- [Compare the same instructions across three box fits](history/2026-12-13_23-16-41-354905-orchestrator-vla-command-transfer.md)
- [Choose the revised box and screwdriver files after matched checks](history/2026-12-13_23-39-10-879242-orchestrator-vla-choose-paired.md)
- [Check overnight simulation results and resume the six weak behaviors](history/2026-12-14_06-51-44-829010-orchestrator-vla-overnight.md)
- [Compare five retries and restore earlier demonstrations](history/2026-12-14_10-03-50-727407-orchestrator-vla-morning-comparison.md)
- [Verify the new pushing policy and start half-hour reports](history/2026-12-14_11-54-55-035808-orchestrator-vla-half-hour-checks.md)
- [Check five new specialist passes and the dial recordings](history/2026-12-14_12-25-26-829184-orchestrator-vla-midday-progress.md)
- [Check the new dial policy on ten additional layouts](history/2026-12-14_12-55-35-123557-orchestrator-vla-dial-screen.md)
- [Measure how long each specialist training step takes](history/2026-12-14_13-01-34-807349-orchestrator-vla-specialist-timing.md)
- [Prepare a verified private Windows training handoff](history/2026-12-14_13-17-17-779404-orchestrator-vla-windows-package.md)
- [Verify a clean clone against the private Windows snapshot](history/2026-12-14_13-19-54-988137-orchestrator-vla-windows-verified.md)
- [Check the Mac training runs and Windows results](history/2026-12-14_13-26-24-369490-orchestrator-vla-specialist-223.md)
- [Stop Mac training for a full Windows transfer](history/2026-12-14_13-34-27-890413-orchestrator-vla-windows-only.md)
- [Verify the full Windows takeover and keep existing PC work](history/2026-12-14_13-40-21-164386-orchestrator-vla-windows-takeover.md)
