# Weight Space Decoder for Mac

In either view, the glass arrow at top right saves the whole replay as an MP4. Expand and drag to choose the angle, scroll to zoom or double-click to reset. The recording keeps the framing you selected at the start of export. Download Weights saves the model separately.

## Try the beta

[Install from source](../README.md#install-the-beta). Open the built app or run `npm run tauri -- dev` from the app directory. A browser alone cannot run the native commands.

Try “sort multiple items into boxes by color”, “sort three cubes onto matching pads”, “push the ball to the target” or “turn the dial to the gold mark”.

## How the app uses your prompt

The [generator](../docs/general-beta.md) writes the entire policy before the app searches the scene descriptions. A learned score chooses between two observation formats. The box sorter sees overhead images. Other tasks use tracked object geometry and joint angles. The app runs the selected scene once and saves the physical poses for playback. Tracked scenes last 450 frames at 30 Hz. A box replay can be longer or shorter.

Check the scene in the preview. The nearest description can differ in object, side or action. Results with similarity under 0.92 remain unscored. The similarity measures the match between descriptions, not how likely the task is to succeed. Broad pad sorting accepts any pickup order. Detailed sequences are less reliable.

## Save and test the weights

**Download Weights** opens a native save dialog. Pick a new filename ending in `.safetensors`. The model runs without the generator, text encoder or SmolVLA. The app remembers your last path and opens a guide for a coding agent. Reopen it with the document button on the start screen.

The guide supplies a command with the actual run ID and absolute path. To run it manually from the repository root, replace both example values below.

```sh
run_id='123456789'
weights='/absolute/path/to/so101-movement-123456789.safetensors'
PYTHONPATH=.:.runs/policy-eval-mujoco HF_HUB_OFFLINE=1 .runs/policy-env/bin/python \
  -m weight_space_decoder.desktop check-saved "$run_id" "$weights"
```

Keep the original `.runs/desktop/<run_id>/` folder. Its `generate.json` records your prompt, the match and the selected task. The app compares your file byte for byte with that run’s `adapter.safetensors` before repeating the same starting conditions. It saves the new joint targets and replay under `.runs/desktop/checks/`, leaving the original run intact.

### Earlier downloads

- **v0.3.0** and the earlier 103M development model used wrist observations. Their saved weights retain their original playback behavior.

- **v0.2.0** saved the pickup and one selected movement. Holds used the initial wrist image only. Placements also used a second wrist image after command 88. The files are standalone and use the original run folder for `check-saved`.
- **v0.1.0** saved LoRA updates, which change the weights of a SmolVLA base model. Rechecking one requires the original SmolVLA setup and run folder. [Earlier demo instructions](../DEMO.md#earlier-v3-demonstration)

## Build the Mac app

Run [install.sh](../install.sh) from the project root. It verifies the [beta files](https://huggingface.co/yuyanghu06/weight-space-decoder/tree/v0.4.0-beta.1), sets up both Python environments and builds the app using the local checkout. Keep this folder in place.

From the `app` folder, rebuild and reopen the window with these commands.

```sh
npm ci
npm run tauri -- build --bundles app
open "src-tauri/target/release/bundle/macos/Weight Space Decoder.app"
```

Use `npm run tauri -- dev` to open the prompt directly. Run `VITE_SHOW_INTRO=1 npm run tauri -- dev` to replay the intro on every development launch or reload. This flag leaves the saved release setting unchanged. The [interface](src/info.md) uses the [Rust commands](src-tauri/info.md). Running Vite alone previews the page without access to those commands.
