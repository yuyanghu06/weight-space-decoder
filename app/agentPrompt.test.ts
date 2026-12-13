import assert from "node:assert/strict";
import test from "node:test";
import { agentPrompt, type SavedDownload } from "./src/agentPrompt.ts";

const run = {
  id: "123",
  path: "/Users/Test/Robot's models/demo.safetensors",
  project: "/Users/Test/Robot Project",
  sceneId: "cube-tray",
};

test("the beta guide uses simulator measurements and checks each pad placement", () => {
  const guide = agentPrompt({ ...run, sceneId: "sort-three", modelKind: "generated-general-v1" });
  assert.match(guide, /Scene "sort-three" from run 123/);
  assert.match(guide, /standalone.*general_policy\.load.*no base model or generator/);
  assert.match(guide, /shared set of motor weights.*selector.*calibration.*optional color priority/);
  assert.match(guide, /MuJoCo measures the positions, sizes, orientations and colors.*six joint angles/);
  assert.match(guide, /checks the scene again after each pickup and placement/);
  assert.match(guide, /holding objects.*bowl or box.*target.*food.*screwdriver/);
  assert.match(guide, /stacking.*two or three cubes.*pads.*ball.*flat piece.*pulling.*dial.*drawer.*tool/);
  assert.match(guide, /planned_steps in targets\.json.*150, 300 or 450.*450 actions at 30 Hz/);
  assert.match(guide, /every placement and any requested pickup order/);
  assert.ok(guide.includes("weight_space_decoder.desktop check-saved '123' '/Users/Test/Robot'\\''s models/demo.safetensors'"));
  assert.match(guide, /Never send these targets to motors or connect to a physical arm/);
  assert.doesNotMatch(guide, /camera|wrist|image|planned_steps in generate|SmolVLA|LoRA/i);
});

test("color sorting uses each new overhead view and reports the actual run length", () => {
  const guide = agentPrompt({ ...run, sceneId: "sort-boxes", modelKind: "generated-color-sort-v1" });
  assert.match(guide, /Scene "sort-boxes" from run 123/);
  assert.match(guide, /\.runs\/desktop\/123\/generate\.json/);
  assert.match(guide, /standalone color sorting model.*no base model or generator/);
  assert.match(guide, /Before each pickup.*fresh overhead RGB image.*matching box/);
  assert.match(guide, /current joint angles.*150 actions at 30 Hz/);
  assert.match(guide, /no items left to sort.*attempt limit/);
  assert.match(guide, /actual step count.*number of movements can vary/);
  assert.match(guide, /target_bin and settled_bin in targets\.json/);
  assert.match(guide, /overhead camera orientation/);
  assert.ok(guide.includes("weight_space_decoder.desktop check-saved '123' '/Users/Test/Robot'\\''s models/demo.safetensors'"));
  assert.match(guide, /leave hardware disconnected/);
  assert.doesNotMatch(guide, /wrist (camera|image|view)|450 actions|two cubes|planned_steps|SmolVLA|LoRA/i);
});

test("the 103M guide replays the saved movements in the recorded scene", () => {
  const guide = agentPrompt({ ...run, sceneId: "sort-two", modelKind: "generated-movement-103m" });
  assert.match(guide, /Scene "sort-two" from run 123/);
  assert.match(guide, /\.runs\/desktop\/123\/generate\.json/);
  assert.match(guide, /skill_train\.load_movements/);
  assert.match(guide, /one or two complete movements.*25,576 values each/);
  assert.match(guide, /no base model or generator/);
  assert.match(guide, /stack.*sort two cubes.*push.*pull.*rotate a dial.*drawer.*tool/);
  assert.ok(guide.includes("cd '/Users/Test/Robot Project' &&"));
  assert.ok(guide.includes("weight_space_decoder.desktop check-saved '123' '/Users/Test/Robot'\\''s models/demo.safetensors'"));
  assert.match(guide, /leave hardware disconnected/);
  assert.doesNotMatch(guide, /SmolVLA|LoRA|single-object|62 pickup commands|21 tensors/i);
});

test("the 103M guide uses the recorded length for wrist views and the final hold", () => {
  const guide = agentPrompt({ ...run, modelKind: "generated-movement-103m" });
  assert.match(guide, /planned_steps.*150.*300/);
  assert.match(guide, /steps 0 and 88.*steps 150 and 238/);
  assert.match(guide, /simulation_steps.*450 actions at 30 Hz/);
  assert.match(guide, /holds its last target.*remaining/);
  assert.doesNotMatch(guide, /after the first 150 actions/);
});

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
