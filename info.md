# Project layout

- `weight_space_decoder/` contains the Python implementation and command line entry points.
- `examples/` contains the public pilot task list and training configuration.
- `tests/` checks the weight calculations and generation logic with small tensors.
- `docs/` contains the model design and milestone history template.
- `milestones/` records what has been implemented and verified.
- [HANDOFF.md](HANDOFF.md) gives the current results, runnable examples and links to local evidence. The SO-101 source lists, rewordings, profile and launch script are in `examples/`. Generated checkpoints, physics recordings, downloaded assets and isolated environments are under `.runs/`. Keep that folder to use the checked models.
- Start with [DEMO.md](DEMO.md) for the hackathon video, live walkthrough and earlier SmolVLA research commands. The [handoff](HANDOFF.md) summarizes the latest training and preserves the [earlier study](HANDOFF.md#earlier-so-101-study).
- [The Mac app](app/info.md) uses the v0.2.0 movement model to pick up an object and hold it or place it to the left or right. You can replay the simulation in Three.js and save the weights for that movement.

Run [install.sh](install.sh) from an Apple Silicon Mac to fetch the pinned models from Hugging Face and build the desktop alpha.
