# Local model commands

main.rs creates a new folder for each prompt and passes the text to Python in a file. Generate runs the v3 generator in .venv. Simulate reads the generated adapter in .runs/policy-env and returns measured poses. Download uses a native Save dialog. A successful save records the selected path in the run folder and in the app’s local data. Last download reads that record after a restart.

From app/src-tauri run `cargo test --locked` for the input checks. With the full local model cache, `cargo test --locked offline_model_roundtrip -- --ignored --nocapture` checks six prompts covering both red-cube skills, a green toy, fruit sorting and two low-similarity prompts. It verifies downloads against the model files. Test copies stay under .runs/desktop.
