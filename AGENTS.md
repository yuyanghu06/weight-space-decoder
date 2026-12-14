# Weight Space Decoder

Follow the shared coding workflow in your Codex home (`AGENT_WORKFLOW.md`). The orchestrator chooses the prompt and scope of each assignment, gives writers separate files, and reviews results before integration.

## Active Windows development branch

Start with [the Windows handoff](docs/windows-vla-handoff.md). The active experiment generates complete vision-language-action policy weights. The shared frozen TinyCLIP encodes both views and language. Every turn the policy predicts the next six joint targets. Keep the approximately 100M-parameter diffusion planner and autoregressive weight decoder. Discuss architecture changes with the user first.

- Simulation only. Give the policy no scene coordinates, preselected controllers, demonstration paths or scripted actions.
- Windows owns all remaining broad and specialist training, generator fitting, hill climbing, evaluation and half-hour reports. The Mac is stopped. Preserve existing Windows results. Use the full handoff and skip the obsolete 220-policy return. Keep the beta and deployment unchanged.
- Use `.runs/` for all private artifacts. Keep global user instructions, credentials and private training files out of Git. Update the milestone records after meaningful changes.

## Earlier pilot

- This project generates LoRA weights for `lerobot/smolvla_base`. For the public pilot, condition on what each policy was trained to handle and its documented setting, paired with its adapter file. Preserve original demonstration commands separately. Keep the base model, revision, layer order, shapes and rank in the saved schema.
- Validate with saved tensors or offline model inputs. Training and export commands do not connect to the robot. Record how tests were run and distinguish matching weight updates from successful robot behavior.
- Keep `milestones/` up to date after each meaningful pass. Store in-progress runs and downloaded weights under `.runs/`.
