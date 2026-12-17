#!/usr/bin/env bash
# Milestone 0 on one GPU pod: upstream train.py on Unitree's LAFAN1 retarget.
#
#   bash infra/m0.sh test     # upstream pytest
#   bash infra/m0.sh prep     # LAFAN1 -> /workspace/motions/lafan1 (+ local-only smoke set)
#   bash infra/m0.sh smoke    # stock train.py on run1_subject5, 15 min
#   bash infra/m0.sh full     # all 40 clips with the paper's deployable actor, 2 h
#   bash infra/m0.sh all      # the four in order, then terminate the pod
#
# Every run lives in /workspace/runs/<name>/, outside every repo: train.py's logs/
# (checkpoints) and wandb/, train.log, the commits, the command and nvidia-smi, the
# return curve and export/ (actor.onnx). Full runs sync under their recovery ID
# every SYNC_EVERY_S and publish under a measured name at successful completion.
# W&B is online for full runs when WANDB_API_KEY is set, offline otherwise.
set -uo pipefail
export -n HF_TOKEN

WS=${WS:-/workspace}
RL=${RL:-$(cd "$(dirname "$0")/.." && pwd)}
SM=$WS/supermimic_ws/supermimic
MJ=$WS/supermimic_ws/mjlab_research
MOTIONS=$WS/motions
TASK=SuperMimic-GenCoord-G1
SMOKE_S=${SMOKE_S:-900}
FULL_S=${FULL_S:-7200}
SYNC_EVERY_S=${SYNC_EVERY_S:-600}
if [ "${1:-}" = smoke ]; then
  unset WANDB_API_KEY
  export WANDB_MODE=offline
elif [ -n "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE=${WANDB_MODE:-online}
else
  export WANDB_MODE=${WANDB_MODE:-offline}
fi
# train.log is read while the run goes (curve.py, bucket syncs): no block buffering.
export PYTHONUNBUFFERED=1
# torch.compile and triton caches on the volume: the next run (or pod) skips most of the compile.
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$WS/.cache/torchinductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WS/.cache/triton}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WS/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$WS/.cache/uv-python}
export PATH="$HOME/.local/bin:$PATH"
publish() { HF_TOKEN=$HF_TOKEN "$RL/infra/sync.sh" push "$@"; }
upy() { uv run --project "$SM" python "$@"; }

train() {  # train NAME SECONDS train.py-args...
  local name=$1 secs=$2; shift 2
  local dir=$WS/runs/$name
  mkdir -p "$WS/runs" || return 1
  mkdir "$dir" || return 1
  git -C "$SM" rev-parse HEAD > "$dir/supermimic.sha"
  git -C "$MJ" rev-parse HEAD > "$dir/mjlab_research.sha"
  git -C "$RL" rev-parse HEAD > "$dir/rl-training.sha"
  nvidia-smi > "$dir/nvidia-smi.txt" 2>&1 || true
  if [[ $name == m0-full-* ]]; then
    nvidia-smi --query-gpu=name --format=csv,noheader > "$dir/gpu.txt" || return 1
  fi
  echo "train.py $TASK $* (WANDB_MODE=$WANDB_MODE)" > "$dir/command.txt"
  printf '%s\n' "$TASK" "$@" > "$dir/args.txt"
  local syncer=""
  if [[ $name == m0-full-* && -n ${HF_TOKEN:-} ]]; then
    (
      timer=""
      trap 'if [ -n "$timer" ]; then kill "$timer" 2>/dev/null; fi; exit 0' TERM
      while true; do
        sleep "$SYNC_EVERY_S" &
        timer=$!
        wait "$timer" || exit
        timer=""
        publish "$dir" "runs/$name" || echo "[m0] $name periodic HF push failed" >&2
      done
    ) &
    syncer=$!
  fi
  date -u +%FT%TZ > "$dir/started"
  # SIGINT at the limit: train.py has saved a checkpoint every save_interval iterations.
  (cd "$dir" && timeout --signal=INT --kill-after=120 "$secs" uv run --project "$SM" python "$SM/src/supermimic/scripts/train.py" "$TASK" "$@") \
    > "$dir/train.log" 2>&1
  local rc=$?
  date -u +%FT%TZ > "$dir/finished"
  echo "$rc" > "$dir/exit_code"
  python3 "$RL/infra/curve.py" "$dir" > "$dir/curve.txt" 2>&1 || upy "$RL/infra/curve.py" "$dir" > "$dir/curve.txt" 2>&1 || true
  local ok=0
  [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ] || ok=1
  if [ "$ok" -eq 0 ]; then
    uv run --project "$SM" --with onnxruntime python "$RL/infra/export_onnx.py" "$dir" --clip "$MOTIONS/lafan1/npz/run1_subject5.npz" > "$dir/export.log" 2>&1
    local xrc=$?
    echo "$xrc" > "$dir/export_exit_code"
    tail -2 "$dir/export.log"
    [ "$xrc" -eq 0 ] || { echo "[m0] $name export failed ($xrc)"; ok=1; }
  fi
  if [ -n "$syncer" ]; then
    kill "$syncer" 2>/dev/null
    wait "$syncer"
    if [ "$ok" -eq 0 ]; then
      HF_TOKEN=$HF_TOKEN "$RL/infra/sync.sh" m0-push "$dir" || { echo "[m0] $name final HF push failed"; ok=1; }
    else
      publish "$dir" "runs/$name" || echo "[m0] $name recovery HF push failed" >&2
    fi
  fi
  echo "[m0] $name exit $rc (124 = stopped at the time limit)"
  tail -3 "$dir/curve.txt"
  return "$ok"
}

stamp=$(date -u +%Y%m%d-%H%M%S)-$RANDOM
if [[ ${1:-} == prep || ${1:-} == full ]] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  case "${HF_TOKEN:-}" in
    "" | *'{{'*) echo "[m0] set Runpod secret HF_TOKEN before prep or full" >&2; exit 1 ;;
  esac
fi
case "${1:?test|prep|smoke|full|all}" in
  test) (cd "$SM" && uv run pytest -q) ;;
  prep)
    upy "$RL/infra/prep_lafan.py" --out "$MOTIONS/lafan1" || exit 1
    upy "$RL/infra/prep_lafan.py" --out "$MOTIONS/lafan1_run1_subject5" --clips run1_subject5 || exit 1
    if [ -n "${HF_TOKEN:-}" ]; then
      publish "$MOTIONS/lafan1" library/lafan1
    fi
    ;;
  smoke)
    # Stock train.py: upstream's defaults and upstream's default clip, read from disk
    # instead of the authors' wandb registry.
    train "m0-smoke-$stamp" "$SMOKE_S" --motion-file "$MOTIONS/lafan1_run1_subject5/packed" ;;
  full)
    # The paper's deployable actor (proprioception + 10-step history, Table A.1 / App. A)
    # and its iteration budget (Table A.5); everything else as released.
    train "m0-full-$stamp" "$FULL_S" --motion-file "$MOTIONS/lafan1/packed" \
      --runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations 320000 ;;
  all)
    bash "$0" test && HF_TOKEN=${HF_TOKEN:-} bash "$0" prep && bash "$0" smoke && HF_TOKEN=${HF_TOKEN:-} bash "$0" full
    rc=$?
    if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
      echo "[m0] terminating pod $RUNPOD_POD_ID"
      if ! curl -fsS --retry 10 --retry-delay 15 --retry-all-errors -X POST \
        -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d '{"action":"terminate"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"; then
        echo "[m0] TERMINATION FAILED: pod $RUNPOD_POD_ID is still running and billing; terminate it by hand" >&2
        exit 3
      fi
    fi
    exit $rc ;;
  *) echo "usage: $0 test|prep|smoke|full|all" >&2; exit 2 ;;
esac
