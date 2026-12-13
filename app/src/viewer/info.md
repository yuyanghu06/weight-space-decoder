# Replaying the simulated arm

[video.ts](video.ts) renders the whole trace offscreen from a snapshot of the live orthographic camera. Mediabunny encodes H.264 in an MP4 at the saved frame rate. The player clock, controls and window never appear in those frames. Returning to the card retains the orbit and zoom.

Development traces can include multiple cubes, pads and jointed props. Each moving body has a separate pose. The painted pull mark uses a fixed world position. The camera looks down toward the dial and across the sorting pads to keep the targets visible.

The Python simulator supplies a measured position and rotation for each moving part in every frame. Objects move independently of the arm, so a drop stays visible. scene.ts draws the arm and builds each table and prop from the simulator’s measured scene. Box, sphere, cylinder, capsule and ellipsoid parts use MuJoCo dimensions, colors and rotations. replay.ts handles the camera, play button, slider and cleanup. index.ts describes the frame format.

Drag to rotate the view, scroll to zoom, and double-click to reset the camera. Scrubbing and replaying do not generate new actions.

The bundled so101.glb comes from the pinned SO-101 Menagerie meshes. It embeds the source, changes and Apache 2.0 license. To rebuild it from the downloaded assets, run `uv run app/src/viewer/export_arm.py` from the project root.

The preview draws one still frame of the actual simulation. Its controls share a player, camera and canvas with the expanded view. Expanding during playback keeps the same time. Returning pauses at the current frame. A paused scene draws only when its pose, camera or size changes. Hardware antialiasing and a larger drawing buffer soften the edges of the model. The buffer uses at least the screen's pixel density and caps extra sampling at five million pixels.

The time slider reads the full trace. At 30 Hz the desktop usually supplies an initial pose followed by 450 actions for 15 seconds of playback. The visual sorter takes 150 steps per pickup plus a final second of settling, usually 11 or 16 seconds. The camera looks into the open boxes. A rolling ball carries a small white spot so rotation is visible.
