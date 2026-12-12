#!/usr/bin/env bash
# From the repository root, supply hold, place, or a quoted description and a new output folder.
set -euo pipefail
request=${1:?"Use hold, place, or a quoted description"}
out=${2:?"Supply a new output folder"}
generator=${GENERATOR_PYTHON:-.venv/bin/python}
checkpoint=${GENERATOR_CHECKPOINT:-.runs/hackathon/generator.pt}
policy=${POLICY_PYTHON:-.runs/policy-env/bin/python}
mkdir -p "$(dirname "$out")"
mkdir "$out"

case "$request" in
  hold|place)
    description=$("$generator" -c 'import sys; from weight_space_decoder.sim_skills import SKILLS; print(SKILLS["sim-"+sys.argv[1]])' "$request")
    ;;
  *) description="$request" ;;
esac
printf '%s\n' "$description" > "$out/description.txt"
echo "Generating a SmolVLA adapter from the description…"
"$generator" -m weight_space_decoder.demo generate "$checkpoint" \
  --description "$description" --output "$out/adapter.safetensors" \
  > "$out/generation.log" 2> "$out/generation.stderr" || { cat "$out/generation.stderr" >&2; exit 1; }

skill=$("$generator" - "$out/generation.log" "$request" <<'PY'
import json
import sys

with open(sys.argv[1]) as log:
    task = json.load(log).get("matched_task")
if task not in ("sim-hold", "sim-place"):
    sys.exit(f"Generated {task!r}. The simulated scene supports the cube hold and placement tasks.")
skill = task.removeprefix("sim-")
if sys.argv[2] in ("hold", "place") and skill != sys.argv[2]:
    sys.exit(f"Requested {sys.argv[2]} but the generator selected {skill}.")
print(skill)
PY
)
echo "Matched the $skill task. Running the generated adapter in the SO-101 simulator…"
export PYTHONPATH=".runs/policy-eval-mujoco:.${PYTHONPATH:+:$PYTHONPATH}"
"$policy" -m weight_space_decoder.policy --profile examples/simulation-profile.json \
  --adapter "$out/adapter.safetensors" --command "Pick up the red cube." --scene red \
  --frames 150 --replan 50 --num-steps 1 --seed 17 --fixed-noise --draws 8 \
  --output "$out/targets.json" > "$out/policy.log" 2>&1 || { cat "$out/policy.log" >&2; exit 1; }

echo "Checking the recorded angles and rendering the replay…"
"$policy" -m weight_space_decoder.so101 replay "$out/targets.json" --output "$out/replay.json" >/dev/null
"$policy" examples/render_demo.py "--$skill" "$out" --output "$out/replay.mp4"
