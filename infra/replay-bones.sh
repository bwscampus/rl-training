#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 RUN_OR_DIR PACKED_INDEX [PACKED_INDEX ...]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
run=$1
shift
case "$run" in
  */*) ;;
  *)
    while read -r id label; do
      if [ "$run" = "$label" ]; then run=$id; break; fi
    done < "$here/legacy-runs.txt"
    run="${REPLAY_DATA:-$HOME/supermimic-data}/$run"
    ;;
esac
unset HF_TOKEN
echo "Simulation: $run | BONES-SEED v1 IDs: $*"
exec "${SUPERMIMIC_WS:-$HOME/supermimic_ws}/supermimic/.venv/bin/python" -B \
  "$here/replay.py" "$run" --port "${REPLAY_PORT:-8080}" --bones "$@"
