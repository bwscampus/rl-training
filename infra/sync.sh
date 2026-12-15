#!/usr/bin/env bash
# Copy between this machine and the R2 bucket. Nothing is ever deleted.
#
#   infra/sync.sh push LOCAL_PATH REMOTE_PATH   # e.g. push /workspace/motions/lafan1 supermimic/motions/lafan1
#   infra/sync.sh pull REMOTE_PATH LOCAL_PATH [rclone filter flags, e.g. --include /args.txt]
#   infra/sync.sh ls [REMOTE_PATH]
#
# REMOTE_PATH is relative to the bucket root.
set -euo pipefail
# shellcheck source=infra/r2env.sh
source "$(dirname "$0")/r2env.sh"
cmd=${1:?push|pull|ls}
case "$cmd" in
  push) rclone copy --fast-list --transfers 8 --checksum --skip-links "${2:?}" "r2:$R2_BUCKET/${3:?}" ;;
  pull) rclone copy --fast-list --transfers 8 --checksum --skip-links "r2:$R2_BUCKET/${2:?}" "${3:?}" "${@:4}" ;;
  ls) rclone lsl "r2:$R2_BUCKET/${2:-}" ;;
  *) echo "usage: $0 push|pull|ls ..." >&2; exit 2 ;;
esac
