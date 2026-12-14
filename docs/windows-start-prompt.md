# Prompt for a fresh Windows Codex session

Copy the text below into a new session in an empty local folder.

```text
Resume Weight Space Decoder on this Windows PC with an RTX 5060 Ti 16 GB and Ryzen 7 9850X3D. In this empty folder run
git clone --branch codex/vla-windows-dev --single-branch https://github.com/yuyanghu06/weight-space-decoder.git .

Read AGENTS.md and docs/windows-vla-handoff.md first. Follow that guide autonomously. Retrieve the exact Mac global AGENTS.md and AGENT_WORKFLOW.md from the pinned private Hugging Face handoff using --instructions-only. Back up the Windows global files under the active Codex home, then sync both files. Apply the December 11 subagent prompting changes now. Preserve Windows-specific settings and paths. Verify the sync and keep all personal instructions and credentials out of Git and chat.

Orchestrate all eight subagents. Write a task-specific prompt for each with its objective, context, file ownership, boundaries, checks and expected report. Parallelize independent work, sequence dependencies, handle further delegation yourself and independently review and retest before integrating. You own the milestone journal.

Set up native Windows CUDA, restore and verify the private training snapshot, and run the hardware and two-camera checks. Train one assigned specialist to convergence, confirm the saved simulation evidence, then run and monitor the rest of the 220 IDs in .runs/vla/handoff/windows.txt. Start with two training workers and measure before scaling. The Mac is active and owns the remaining jobs. Do not duplicate them or start the shared generator here. Once the Windows list is complete, validate and upload its results with vla_return upload to the same private branch. Report the returned commit and actual successes, failures and unfinished counts. If authentication is missing, have me sign in locally without pasting credentials into chat.

Keep the 100M diffusion planner, autoregressive layer decoder and complete neural VLAs. Shared frozen TinyCLIP reads both cameras and language. Each policy predicts six joint targets every turn from those observations. No simulator coordinates, scripted controllers, policy selection or action routing. Keep all training to convergence, preserve the beta, and ask before any architecture change or release.
```
