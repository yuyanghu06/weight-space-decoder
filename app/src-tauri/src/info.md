# Local model commands

[main.rs](main.rs) creates a folder for each request and passes the prompt to Python in a file. Generate runs in `.venv`. It matches the request to a scene and writes the pickup and selected left, right or hold weights to `adapter.safetensors`. The internal filename also appears in older runs. The `model_kind` field in `generate.json` identifies the new files as `movement-v1`.

Simulate runs in `.runs/policy-env`. It reads the exported weights directly, runs 450 steps in MuJoCo and returns measured poses for playback. [The Mac guide](../../info.md) explains how the simulator uses the wrist camera.

Download opens a native Save dialog. A successful save records the path, scene, direction and wrist correction setting in the run folder and the app’s local data. Last download reads that record after a restart. Old records without movement fields reopen the SmolVLA guide.

From `app/src-tauri`, run `cargo test --locked` for the input and save checks. After installation, `cargo test --locked offline_model_roundtrip -- --ignored --nocapture` checks six prompts covering both red-cube skills, a green toy, fruit sorting and two low-similarity prompts. It compares downloads with the exported files. Test copies stay under `.runs/desktop/`.
