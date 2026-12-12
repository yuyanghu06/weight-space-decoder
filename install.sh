#!/bin/bash
# Build the source alpha in place. The app runs Python from this checkout.
set -euo pipefail
unset CDPATH
cd "$(dirname "$0")"

fail() {
    printf 'Setup stopped. %s\n' "$1" >&2
    exit 1
}

[[ "$(uname -sm)" == "Darwin arm64" ]] || fail "Run this in a native Apple Silicon Mac terminal."
xcode-select -p >/dev/null 2>&1 || fail "Install the Mac developer tools with xcode-select --install."
for tool in uv rustc cargo node npm; do
    command -v "$tool" >/dev/null || fail "Install $tool and make sure it is on your PATH."
done
rustc --version | awk -F '[ .]' '{exit !($2 > 1 || ($2 == 1 && $3 >= 92))}' \
    || fail "The locked Tauri packages need Rust 1.92 or newer. Use a current stable Rust toolchain."
node -e '
    const [major, minor] = process.versions.node.split(".").map(Number);
    process.exit((major === 20 && minor >= 19) || (major === 22 && minor >= 12) || major > 22 ? 0 : 1);
' || fail "Vite needs Node 20.19 or later in the 20 series, or Node 22.12 or newer."

prepare_python() {
    local directory="$1"
    shift
    if [[ ! -e "$directory" ]]; then
        uv venv --python 3.12 "$directory"
    fi
    local python="$directory/bin/python"
    [[ -x "$python" ]] && "$python" -I -c '
import platform, sys
sys.exit(sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 12) or platform.machine() != "arm64")
' || fail "Expected an Apple Silicon Python 3.12 virtual environment in $directory. Move it aside before retrying."

    # The original development checkout provides MuJoCo to both environments
    # via PYTHONPATH. New checkouts install it alongside each Python runtime.
    if [[ ! -d .runs/policy-eval-mujoco/mujoco ]]; then
        set -- "$@" 'mujoco==3.17.0'
    fi
    uv pip install --python "$python" "$@"
}

printf 'Preparing the generator and the separate LeRobot environment…\n'
mkdir -p .runs
prepare_python .venv -r pyproject.toml
prepare_python .runs/policy-env 'lerobot[smolvla]==0.5.1' 'av==15.1.0' pyarrow

# Match the offline desktop launcher. Store no weights inside the app bundle.
export PYTHONPATH=.:.runs/policy-eval-mujoco
policy_python=.runs/policy-env/bin/python
printf 'Fetching missing files for the pinned SO-101 arm…\n'
"$policy_python" -m weight_space_decoder.so101 fetch

load_policy() {
    "$policy_python" - <<'PY'
from weight_space_decoder.desktop import PROFILE
from weight_space_decoder.policy import Profile, SO101Policy

SO101Policy(Profile.load(PROFILE), num_steps=1, fixed_noise=True, draws=8)
PY
}

printf 'Checking the SmolVLA base model and tokenizer…\n'
if ! HF_HUB_OFFLINE=1 load_policy >/dev/null 2>&1; then
    printf 'Loading missing SmolVLA files from Hugging Face…\n'
    HF_HUB_OFFLINE=0 load_policy
fi

printf 'Preparing the generator, text encoder and simulation scenes…\n'
HF_HUB_OFFLINE=0 .venv/bin/python -m weight_space_decoder.install_models

printf 'Building the Mac app…\n'
cd app
npm ci --include=dev
npm run tauri -- build --bundles app
printf '\nKeep this checkout in place. To launch the app, run\n  open %q\n' \
    "$PWD/src-tauri/target/release/bundle/macos/Weight Space Decoder.app"
