#!/usr/bin/env bash
# Copy only. Run the bucket client separately from upstream's locked environment.
set -euo pipefail
case "${HF_TOKEN:-}" in
  "" | *'{{'*) echo "Set HF_TOKEN for the private SuperMimic bucket" >&2; exit 1 ;;
esac
infra=$(cd "$(dirname "$0")" && pwd)
unset HF_ENDPOINT HF_DEBUG WANDB_API_KEY RUNPOD_API_KEY
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_LOG_DEST=/dev/null
exec uv run --no-project --isolated --python 3.12 --with-requirements "$infra/requirements.txt" \
  python -I "$infra/bucket.py" "$@"
