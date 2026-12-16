#!/usr/bin/env bash
# Replay the M0 checkpoint locally in upstream's MuJoCo/Viser viewer: one command.
#
#   cp .env.example .env      # once; fill in R2_* or set both local paths
#   ./infra/replay.sh         # pins upstream, syncs its uv env, refreshes R2 assets, opens the viewer
#   ./infra/replay.sh check   # prerequisites, config and files only; no network, no changes
#
# Settings come from the environment, then .env (repo root, or REPLAY_ENV_FILE), then defaults.
# .env is parsed as KEY=VALUE lines, never sourced: nothing in it is executed or expanded
# (a leading ~/ in a path is the one exception). Only the keys in .env.example are read.
# R2 keys reach rclone alone, as RCLONE_CONFIG_R2_* variables (infra/r2env.sh): no rclone.conf,
# no .netrc, and no secret is written or printed. The viewer process never sees them.
set -euo pipefail

RL=$(cd "$(dirname "$0")/.." && pwd)
KEYS=" SUPERMIMIC_WS REPLAY_DATA REPLAY_RUN REPLAY_RUN_DIR REPLAY_MOTION REPLAY_DEVICE REPLAY_PORT \
REPLAY_OPEN_BROWSER R2_ACCOUNT_ID R2_BUCKET R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY UV_CACHE_DIR "

say() { printf '[replay] %s\n' "$*"; }
die() { printf '[replay] error: %s\n' "$*" >&2; exit 1; }

load_env() {  # load_env FILE: KEY=VALUE lines; the environment wins over the file
  local file=$1 n=0 line key value
  [ -f "$file" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    line=${line%$'\r'}
    [[ $line =~ ^[[:space:]]*(#.*)?$ ]] && continue
    line=${line#export }
    if ! [[ $line =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      die "$file line $n is not KEY=VALUE (its content is not shown: it may hold a secret)"
    fi
    key=${BASH_REMATCH[1]}
    value=${BASH_REMATCH[2]}
    if [[ $value =~ ^\"(.*)\"[[:space:]]*$ ]] || [[ $value =~ ^\'(.*)\'[[:space:]]*$ ]]; then
      value=${BASH_REMATCH[1]}
    else
      value=${value%%[[:space:]]#*}
      value=${value%"${value##*[![:space:]]}"}
    fi
    case "$KEYS" in
      *" $key "*) ;;
      *) say "warning: $file line $n: unknown key $key ignored"; continue ;;
    esac
    [ -n "${!key+x}" ] && continue
    case "$value" in \~/*) value="$HOME/${value#\~/}" ;; esac
    printf -v "$key" '%s' "$value"
  done < "$file"
}

ENV_FILE=${REPLAY_ENV_FILE:-$RL/.env}
load_env "$ENV_FILE"
export -n R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY

SM_WS=${SUPERMIMIC_WS:-$HOME/supermimic_ws}
DATA=${REPLAY_DATA:-$HOME/supermimic-data}
RUN_NAME=${REPLAY_RUN:-m0-full-20261214-1907}
RUN_DIR=${REPLAY_RUN_DIR:-$DATA/$RUN_NAME}
MOTION=${REPLAY_MOTION:-$DATA/lafan1-packed}
DEVICE=${REPLAY_DEVICE:-cpu}
PORT=${REPLAY_PORT:-8080}
OPEN_BROWSER=${REPLAY_OPEN_BROWSER:-1}
if [ -n "${UV_CACHE_DIR:-}" ]; then export UV_CACHE_DIR; fi
export PATH="$HOME/.local/bin:$PATH"
SM=$SM_WS/supermimic
OPENER_PID=""
STAGE=""

pin() {  # pin NAME FIELD from pins.json (no python needed)
  tr -d '\n ' < "$RL/pins.json" | grep -o "\"$1\":{[^}]*}" | grep -o "\"$2\":\"[^\"]*\"" | cut -d'"' -f4
}

have_run() {  # args.txt, and a world model beside the newest actor.pt (the one replay.py loads)
  local actor newest=""
  [ -f "$RUN_DIR/args.txt" ] || return 1
  for actor in "$RUN_DIR"/logs/*/*/actor.pt; do [ -f "$actor" ] && newest=$actor; done
  [ -n "$newest" ] && [ -f "$(dirname "$newest")/world_model.pt" ]
}
have_motion() {
  if [ -d "$MOTION" ]; then [ -f "$MOTION/motion_names.json" ]; else [ -f "$MOTION" ] && [[ $MOTION == *.npz ]]; fi
}
r2_missing() {
  local k out=""
  for k in R2_ACCOUNT_ID R2_BUCKET R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY; do [ -n "${!k:-}" ] || out="$out $k"; done
  echo "${out# }"
}

check_platform() {
  case "$(uname -s)" in
    Darwin)
      [ "$(uname -m)" = arm64 ] || die "this Mac reports $(uname -m): the pinned torch, warp-lang and mujoco ship
  macOS wheels for Apple Silicon (arm64) only. On an M-series Mac use a native (non-Rosetta)
  terminal; Intel Macs cannot run the pinned upstream."
      local major
      major=$(sw_vers -productVersion | cut -d. -f1)
      [ "$major" -ge 14 ] || die "macOS $(sw_vers -productVersion): the pinned torch needs macOS 14 or newer"
      xcode-select -p >/dev/null 2>&1 ||
        die "Xcode Command Line Tools are needed (git, and the C++ compiler torch.compile uses): xcode-select --install"
      ;;
    Linux)
      if command -v ldconfig >/dev/null && ! ldconfig -p 2>/dev/null | grep -q 'libEGL.so.1'; then
        say "warning: libEGL.so.1 not found; MuJoCo may fail to load (Ubuntu: sudo apt-get install libegl1 libgl1)"
      fi
      command -v c++ >/dev/null || die "a C++ compiler is needed for torch.compile on CPU (Ubuntu: sudo apt-get install build-essential)"
      ;;
    *) die "unsupported OS $(uname -s): use macOS on Apple Silicon or Linux" ;;
  esac
}

check_settings() {
  local missing=""
  command -v git >/dev/null || missing="$missing git (macOS: xcode-select --install);"
  command -v uv >/dev/null || missing="$missing uv (brew install uv);"
  command -v curl >/dev/null || missing="$missing curl;"
  [ -z "$missing" ] || die "missing:$missing"
  case "$PORT" in '' | *[!0-9]*) die "REPLAY_PORT must be a number, not '$PORT'" ;; esac
  case "$DEVICE" in cpu | cuda:[0-9]*) ;; *) die "REPLAY_DEVICE must be cpu or cuda:N, not '$DEVICE'" ;; esac
  if [ "$(uname -s)" = Darwin ] && [ "$DEVICE" != cpu ]; then die "REPLAY_DEVICE=$DEVICE: macOS replays on cpu only"; fi
  case "$OPEN_BROWSER" in 0 | 1) ;; *) die "REPLAY_OPEN_BROWSER must be 0 or 1" ;; esac
}

check_pull() {
  local missing
  if [ -n "${REPLAY_RUN_DIR:-}" ]; then
    have_run || die "no checkpoint at REPLAY_RUN_DIR=$RUN_DIR (needs args.txt and actor.pt with world_model.pt under logs/*/*/)"
    say "local checkpoint $RUN_DIR"
  else
    case "$RUN_NAME" in .|..|*/*|lafan1-packed) die "REPLAY_RUN must name a single run directory" ;; esac
    say "todo  checkpoint $RUN_DIR: refresh from R2"
  fi
  if [ -n "${REPLAY_MOTION:-}" ]; then
    have_motion || die "no motions at REPLAY_MOTION=$MOTION (a packed directory with motion_names.json, or one .npz)"
    say "local motions $MOTION"
    [ -z "${REPLAY_RUN_DIR:-}" ] || return 0
  else
    say "todo  motions $MOTION: refresh from R2"
  fi
  if [[ "$RUN_DIR" -ef "$MOTION" ]]; then die "checkpoint and motion paths must be separate"; fi
  missing=$(r2_missing)
  if [ -n "$missing" ]; then
    have_run || say "no checkpoint at $RUN_DIR (needs args.txt, and actor.pt with world_model.pt under logs/*/*/)"
    have_motion || say "no motions at $MOTION (a packed directory with motion_names.json, or one .npz)"
    die "set $missing in $ENV_FILE to refresh from R2 on every launch, or set both REPLAY_RUN_DIR and REPLAY_MOTION for local replay"
  fi
  command -v rclone >/dev/null || die "rclone is needed to pull from R2 (brew install rclone)"
  say "ok    R2 settings and rclone present (R2 not contacted)"
}

port_busy() { curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/"; }

checkout() {  # checkout NAME: SM_WS/NAME at the pinned commit, cloned once
  local name=$1 url sha dir=$SM_WS/$1
  url=$(pin "$name" url)
  sha=$(pin "$name" sha)
  [ -n "$url" ] && [ -n "$sha" ] || die "pins.json has no url/sha for $name"
  if [ ! -d "$dir/.git" ]; then
    mkdir -p "$SM_WS"
    say "cloning $name into $SM_WS"
    git clone --quiet "$url" "$dir"
  fi
  if [ "$(git -C "$dir" rev-parse HEAD)" != "$sha" ]; then
    [ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ] ||
      die "$dir has local changes; commit or stash them, or set SUPERMIMIC_WS to another directory"
    git -C "$dir" remote set-url origin "$url"
    git -C "$dir" cat-file -e "$sha^{commit}" 2>/dev/null || git -C "$dir" fetch --quiet origin
    git -C "$dir" checkout --quiet --detach "$sha"
  fi
  say "$name at ${sha:0:7}"
}

r2() {  # r2 sync.sh-args...: a subshell, so the R2 keys reach rclone and nothing else
  (
    export R2_ACCOUNT_ID R2_BUCKET R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY
    bash "$RL/infra/sync.sh" "$@"
  )
}

pull() {
  local run_cache="" pack_cache=""
  if [ -n "${REPLAY_RUN_DIR:-}" ] && [ -n "${REPLAY_MOTION:-}" ]; then return 0; fi
  mkdir -p "$DATA"
  STAGE=$(mktemp -d "$DATA/.replay.XXXXXXXX")
  if [ -z "${REPLAY_RUN_DIR:-}" ]; then
    say "refreshing supermimic/runs/$RUN_NAME (args.txt, actor.pt, world_model.pt) from R2"
    run_cache=$RUN_NAME
    RUN_DIR=$STAGE/$RUN_NAME
    r2 pull "supermimic/runs/$RUN_NAME" "$RUN_DIR" \
      --include /args.txt --include '/logs/*/*/actor.pt' --include '/logs/*/*/world_model.pt' ||
      die "R2 checkpoint refresh failed; not launching with cached files"
  fi
  if [ -z "${REPLAY_MOTION:-}" ]; then
    say "refreshing supermimic/motions/lafan1/packed from R2"
    pack_cache=lafan1-packed
    MOTION=$STAGE/$pack_cache
    r2 pull supermimic/motions/lafan1/packed "$MOTION" --include '/*.npy' --include '/*.json' ||
      die "R2 motion refresh failed; not launching with cached files"
  fi
  uv run --locked --project "$SM" python -B "$RL/infra/cache_replay.py" "$STAGE" "$run_cache" "$pack_cache"
}

open_when_ready() {  # background: open the browser once the viewer answers
  local url=http://127.0.0.1:$PORT opener=""
  [ "$OPEN_BROWSER" = 1 ] || return 0
  if [ "$(uname -s)" = Darwin ]; then opener=open; elif command -v xdg-open >/dev/null; then opener=xdg-open; fi
  [ -n "$opener" ] || return 0
  (
    for _ in $(seq 1800); do
      if port_busy; then
        "$opener" "$url" >/dev/null 2>&1 || true
        exit 0
      fi
      sleep 1
    done
  ) &
  OPENER_PID=$!
}

cleanup() {
  if [ -n "$OPENER_PID" ]; then kill "$OPENER_PID" 2>/dev/null || true; fi
  if [ -n "$STAGE" ]; then rm -rf -- "$STAGE"; fi
}

check() {
  local name sha
  check_platform
  check_settings
  for name in supermimic mjlab_research; do
    sha=$(pin "$name" sha)
    if [ -d "$SM_WS/$name/.git" ] && [ "$(git -C "$SM_WS/$name" rev-parse HEAD)" = "$sha" ]; then
      say "ok    $name at ${sha:0:7} in $SM_WS"
    else
      say "todo  $name: will be checked out at ${sha:0:7} in $SM_WS"
    fi
  done
  check_pull
  say "ready: ./infra/replay.sh opens the viewer at http://127.0.0.1:$PORT"
}

run() {
  check_platform
  check_settings
  check_pull
  if port_busy; then die "port $PORT is in use (another replay?); stop it or set REPLAY_PORT"; fi
  checkout mjlab_research
  checkout supermimic
  say "uv sync --locked (quick when nothing changed)"
  uv sync --locked --quiet --project "$SM"
  trap cleanup EXIT
  pull
  say "starting the viewer on $DEVICE; the first start compiles MuJoCo Warp kernels (cached for reruns)"
  say "viewer: http://127.0.0.1:$PORT (pick a clip in the motion dropdown); Ctrl-C stops"
  open_when_ready
  env -u R2_ACCESS_KEY_ID -u R2_SECRET_ACCESS_KEY \
    uv run --locked --project "$SM" python "$RL/infra/replay.py" "$RUN_DIR" \
    --motion "$MOTION" --device "$DEVICE" --port "$PORT"
}

case "${1:-run}" in
  run) run ;;
  check) check ;;
  -h | --help | help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "usage: $0 [run|check]" ;;
esac
