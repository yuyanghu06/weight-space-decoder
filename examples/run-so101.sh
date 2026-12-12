#!/usr/bin/env bash
# Run from the project root. The generator and LeRobot have separate Transformers versions.
set -euo pipefail
request=${1:?"Use hold, place or a quoted description as the first argument"}
out=${2:?"Supply a new output folder as the second argument"}
generator=${GENERATOR_PYTHON:-.venv/bin/python}
policy=${POLICY_PYTHON:-.runs/policy-env/bin/python}
mkdir -p "$(dirname "$out")"
mkdir "$out"
case "$request" in
  hold|place)
    description=$("$generator" -c 'import sys; from weight_space_decoder.sim_skills import SKILLS; print(SKILLS["sim-"+sys.argv[1]])' "$request")
    checkpoint=${SO101_GENERATOR:-.runs/quad-so101/varied-run/generator.pt}
    match=no
    flags=(--seed 17)
    ;;
  *)
    description="$request"
    checkpoint=.runs/quad-so101/deploy/generator.pt
    match=yes
    flags=(--seed 17 --match-known)
    ;;
esac
printf '%s\n' "$description" > "$out/description.txt"
"$generator" -m weight_space_decoder.study generate "$checkpoint" \
  --description "$description" "${flags[@]}" --output "$out/adapter.safetensors" | tee "$out/generation.log"
if [[ $match == yes ]] && ! grep -Eq '"matched_task": "sim-(place|hold)"' "$out/generation.log"; then
  echo "This adapter was generated for a different camera and joint setup. The tabletop runner supports sim-place and sim-hold." >&2
  exit 1
fi
export PYTHONPATH=".runs/policy-eval-mujoco${PYTHONPATH:+:$PYTHONPATH}"
"$policy" -m weight_space_decoder.policy --profile examples/simulation-profile.json \
  --adapter "$out/adapter.safetensors" --command "Pick up the red cube." --scene red \
  --frames 150 --replan 50 --num-steps 1 --seed 17 --fixed-noise --draws 8 \
  --output "$out/targets.json"
"$policy" -m weight_space_decoder.so101 replay "$out/targets.json" --output "$out/replay.json"
"$generator" - "$out" <<'PY'
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
metrics = json.loads((out / "replay.json").read_text())
assert metrics == json.loads((out / "targets.json").read_text())["metrics"]
x, y = metrics['cube_xyz_m'][:2]
held = metrics["hold_seconds"] >= 1 and (x - .25)**2 + y**2 <= .04**2
print("Held above center:", held, "  Placed in tray:", metrics["success"], "  Replay matched.")
PY
