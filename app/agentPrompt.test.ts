import assert from "node:assert/strict";
import test from "node:test";
import { agentPrompt, type SavedDownload } from "./src/agentPrompt.ts";

const run = {
  id: "123",
  path: "/Users/Test/Robot's models/demo.safetensors",
  project: "/Users/Test/Robot Project",
  sceneId: "cube-tray",
};

test("a generated model carries its own pickup and wrist correction", () => {
  const saved: SavedDownload = { ...run, modelKind: "generated-movement-v2" };
  const guide = agentPrompt(saved);
  assert.match(guide, /complete model, including the pickup weights/);
  assert.match(guide, /25,576 values in 21 tensors/);
  assert.match(guide, /no base model or generator/);
  assert.match(guide, /After command 88, the model always takes a second wrist image/);
  assert.doesNotMatch(guide, /SmolVLA|LoRA|place it on the (left|right)/i);
  assert.match(guide, /Scene "cube-tray" from run 123/);
  assert.ok(guide.includes("cd '/Users/Test/Robot Project' &&"));
  assert.ok(guide.includes("check-saved '123' '/Users/Test/Robot'\\''s models/demo.safetensors'"));
  assert.match(guide, /450 actions at 30 Hz/);
});

test("movement-v1 still uses its saved direction and optional second view", () => {
  const hold = agentPrompt({ ...run, modelKind: "movement-v1", direction: 0, late: false });
  assert.match(hold, /hold the object/);
  assert.match(hold, /first observation supplies the entire movement plan/);
  const left = agentPrompt({ ...run, modelKind: "movement-v1", direction: -1, late: true });
  assert.match(left, /place it on the left/);
  assert.match(left, /After command 88, a second wrist view/);
  assert.doesNotMatch(left, /25,576/);
});

test("a record without a model kind retains the SmolVLA guide", () => {
  const guide = agentPrompt(run);
  assert.match(guide, /lerobot\/smolvla_base/);
  assert.match(guide, /rank-16 LoRA/);
  assert.match(guide, /new wrist image every 50 steps/);
});
