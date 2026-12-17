#!/usr/bin/env bash
# Set up (or refresh) a GPU pod for SuperMimic. Idempotent: safe to rerun on a
# network volume that already holds the checkouts, the uv cache and the data.
#
#   curl -fsSL https://raw.githubusercontent.com/bwscampus/rl-training/main/infra/bootstrap.sh | bash
#
# Layout on the volume (WS, default /workspace):
#   rl-training/                        this repo at RL_REF (default main)
#   supermimic_ws/supermimic/           pinned by pins.json, uv env in .venv/
#   supermimic_ws/mjlab_research/       pinned by pins.json (supermimic resolves it as ../mjlab_research)
#   motions/  runs/  .cache/uv  .cache/uv-python
set -euo pipefail
export -n HF_TOKEN

WS=${WS:-/workspace}
staged=false
if [[ ${1:-} == --staged ]]; then
  staged=true
  unset HF_TOKEN WANDB_API_KEY RUNPOD_API_KEY
  export GIT_TERMINAL_PROMPT=0
elif [[ $# -ne 0 ]]; then
  echo "usage: bootstrap.sh [--staged]" >&2
  exit 2
fi
RL_URL=${RL_URL:-https://github.com/bwscampus/rl-training.git}
RL_REF=${RL_REF:-main}
RL=$WS/rl-training
SMWS=$WS/supermimic_ws

export UV_CACHE_DIR=${UV_CACHE_DIR:-$WS/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$WS/.cache/uv-python}
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$WS" "$UV_CACHE_DIR" "$SMWS" "$WS/motions" "$WS/runs"

# checkout URL REF DIR: clone once, then fetch and check out REF (a branch or a commit).
# An existing clone is repointed to URL first (e.g. one cloned from the old bwscampus forks).
checkout() {
  local url=$1 ref=$2 dir=$3
  [ -d "$dir/.git" ] || git clone --quiet "$url" "$dir"
  git -C "$dir" remote set-url origin "$url"
  git -C "$dir" fetch --quiet --prune origin
  if git -C "$dir" rev-parse --verify --quiet "origin/$ref" >/dev/null; then
    git -C "$dir" checkout --quiet -B "$ref" "origin/$ref"
  else
    git -C "$dir" checkout --quiet --detach "$ref"
  fi
  echo "[bootstrap] $dir at $(git -C "$dir" rev-parse --short HEAD)"
}

pin() {  # pin NAME FIELD: a field of pins.json, read without python (bare CUDA images have none)
  tr -d '\n ' < "$RL/pins.json" | grep -o "\"$1\":{[^}]*}" | grep -o "\"$2\":\"[^\"]*\"" | cut -d'"' -f4
}

for tool in git curl; do
  command -v $tool >/dev/null || { apt-get update -qq && apt-get install -y -qq git curl ca-certificates; break; }
done
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# On a bare CUDA image: EGL for mujoco's renderer (imported by mjlab's scripts), and a C/C++
# compiler for torch.compile (inductor's CPU kernels and triton's launchers).
dpkg -s libgl1 libegl1 build-essential >/dev/null 2>&1 || {
  apt-get update -qq && apt-get install -y -qq libgl1 libegl1 libglib2.0-0 build-essential
}

if $staged; then
  command -v python3 >/dev/null || { apt-get update -qq && apt-get install -y -qq python3; }
  grep -Eq '^[a-f0-9]{40}$' "$RL/rl-training.sha"
  python3 "$RL/infra/packed.py" "$WS/motions/lafan1/packed"
else
  checkout "$RL_URL" "$RL_REF" "$RL"
  if [ -n "${RUNPOD_POD_ID:-}${HF_TOKEN:-}" ]; then
    HF_TOKEN=${HF_TOKEN:-} "$RL/infra/sync.sh" ls library/lafan1/packed >/dev/null
    echo "[bootstrap] private HF bucket reachable"
  fi
fi
for name in supermimic mjlab_research; do
  checkout "$(pin $name url)" "$(pin $name sha)" "$SMWS/$name"
done

(cd "$SMWS/supermimic" && uv sync --locked)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "[bootstrap] no GPU visible"
"$SMWS/supermimic/.venv/bin/python" - "$staged" <<'PY'
import sys
import torch

print("[bootstrap] torch", torch.__version__, "cuda", torch.cuda.is_available())
if sys.argv[1] == "true" and not (torch.cuda.is_available() and "H100" in torch.cuda.get_device_name()):
    raise SystemExit("Staged training requires a visible H100")
PY

echo "[bootstrap] done"
