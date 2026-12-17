# Packed-only LAFAN1

Use the private **HF Storage Bucket `bwscampus/supermimic`**. The trusted host
handles all transfers. No bucket, GitHub, RunPod or W&B token goes to the worker.
No network volume, registry motion, CSV, NPZ, previous setup, single-clip smoke,
viewer or legacy `m0.sh` is involved. Nothing here creates or terminates a pod.

## Stage on the host, before any rental

From an approved, clean source revision, with `uv` and a read-scoped `HF_TOKEN`
in the environment for the download only:

```bash
ID="lafan1-$(date -u +%Y%m%d-%H%M%S)-$(openssl rand -hex 4)"
BASE="$HOME/supermimic-data"
RUN="$BASE/$ID"
PACK="$BASE/$ID-input"
STAGE=$(mktemp -d)
mkdir "$STAGE/rl-training"
bash infra/sync.sh packed-pull "$PACK"
git archive HEAD pins.json infra/{bootstrap.sh,curve.py,packed.py,lafan1.sha256,train_packed.py} |
  tar -xf - -C "$STAGE/rl-training"
git rev-parse HEAD > "$STAGE/rl-training/rl-training.sha"
```

`packed-pull` requires a new directory and selects only `library/lafan1/packed/`
plus the ten names in `infra/lafan1.sha256`. A pre-existing cache is also usable:
`python3 infra/packed.py "$PACK"` must pass. The digest check pins every byte of
the eight arrays and two JSON lists, including order, frame boundaries and FPS.
Do not stage the containing library, local `.env`, archives of worktrees or `.git`.

## Train only (separate authorization required)

Use one fresh H100 80 GB SXM, CUDA driver supporting ≥13.0, Ubuntu 24.04 with
GNU timeout, root package installation and outbound public GitHub/PyPI access.
Allow roughly 80 GB disposable disk for the CUDA wheels, caches and outputs.
From creation, enforce an **external** termination deadline at the earlier of
60 minutes or the approved spend limit ($4.50 including storage for this run).
Check the actual quote. Budget staging, shutdown, transfer and confirmed deletion
inside that deadline; a command timeout is **not** rental termination.

Over authenticated SSH, transfer only the contents of `$STAGE/rl-training/` to
`/workspace/rl-training/` and `$PACK/` to `/workspace/motions/lafan1/packed/`.
Use fresh destinations; set the same `ID` on both sides. On the worker:

```bash
cd /workspace/rl-training
timeout -k 10 900 bash infra/bootstrap.sh --staged
```

Stop on failure. This verifies the pack, checks out the two public SHAs from
`pins.json`, runs `uv sync --locked`, and checks H100 visibility. At launch,
recompute `REMAINING` from the external deadline in seconds. Leave **at least**
300 s (20 s trainer kill grace plus bookkeeping, ≤180 s final transfer and
time to terminate); reserve more on slower links. Do not start if insufficient.

```bash
N=$((REMAINING - 300))
if [ "$N" -gt 3300 ]; then N=3300; fi
if [ "$N" -ge 600 ]; then
  python3 infra/train_packed.py "$ID" --seconds "$N"
fi
```

This starts stock `SuperMimic-GenCoord-G1` with a local `--motion-file`, 4096
envs, proprio, history 10, max 320000 iterations, save interval 1000 and the
unchanged learning schedule. M0 did **not** specify a seed (`None`); here
`--env.seed 0` is explicit. Do not expect identical GPU training or compare
equal wall time to the original two-hour run. Compile/startup count against N.
W&B is disabled; upstream may warn that artifact pruning lacks an API key.
The learning curve is extracted from stdout; no policy comparison runs.

Read `/workspace/runs/$ID/train.log` for progress. The upstream actor and world
model are overwritten in place, so retrieve **`checkpoint.tar`**, not live `logs/`.
The worker checks for a completed pair every 3 s and at exit, verifies both ZIP
CRCs and write order/stability, then atomically replaces the recovery tar.
It may lag the last iteration. It restores inference, not optimizer state.
Safeguard an intermediate copy over SSH before the cap; only the chosen final
pair is published. Never mark a run successful without a complete pair and a
usable curve. Exit code file `124` means timeout, `0` means normal completion;
other codes require investigation.

Final copy example from the host (`POD` is an existing SSH alias; GNU `timeout`
is `gtimeout` on some Macs). Use a trusted transport with host verification:

```bash
mkdir "$RUN"
timeout -k 5 180 ssh "$POD" "cd /workspace/runs/$ID && tar cf - checkpoint.tar args.txt train.log supermimic.sha mjlab_research.sha rl-training.sha started finished gpu.txt exit_code command.txt nvidia-smi.txt curve.txt curve.csv lafan1.sha256" > "$STAGE/final.tar"
tar -xf "$STAGE/final.tar" -C "$RUN"
tar -xf "$RUN/checkpoint.tar" -C "$RUN"
```

Check transfer status, the two `logs/SuperMimic-GenCoord-G1/<timestamp>/*.pt`
members and source digests. On errors recover available logs/last archive within
the reserve. **Terminate the pod and verify deletion on every exit**, even on
transfer failure. Do not leave it running to export, evaluate or publish.

## Export and publish a run (host only)

Use the same local sibling checkouts at `pins.json` with SuperMimic's locked
venv (see [local setup](README.md#replay-m0-locally)). No registry or motion
prep is required. Use a new output path. This does not run the evaluator.

```bash
SM="$HOME/supermimic_ws/supermimic"
MUJOCO_GL=disable "$SM/.venv/bin/python" infra/export_actor.py "$RUN" \
  --motion "$PACK" --output "$RUN/export"
```

Keep the working `$ID` and `$RUN` unchanged. After recovery, preview the
[measured name](README.md#run-names) offline. On the host with bucket write
access, **only when approved**:

```bash
NAME=$(python3 infra/run_name.py "$RUN")
bash infra/sync.sh packed-push "$RUN"
bash infra/sync.sh ls "runs/$NAME"
```

Publication is independent of evaluation. It accepts the complete unevaluated
run with or without `export/`; export first to include it. Only the checkpoint
pair, args, three SHAs, pack manifest, start/end, GPU model, exit code, curve CSV
and optional `export/{actor.onnx,contract.json}` go to `runs/$NAME/`, followed
by `run.json` with the working ID, final name and actor/optional ONNX digests.
The console log, full command, full hardware report, tar, hidden files and W&B
files stay local. Restore to a new directory with
`bash infra/sync.sh pull "runs/$NAME" "$BASE/$NAME"`.
Both publishers reject linked files and existing destinations. A new run also
refuses a reserved legacy alias or an existing evaluation with that name. Use
one publisher at a time: HF batch writes are not compare-and-swap. If a batch
fails, inspect the remote prefix; never retry by overwriting existing data.

### Actor contract

ONNX opset 18, dynamic batch `B`, float32 `obs[B,1570] → actions[B,29]`.
`contract.json` carries the exact ordered joint names, defaults, action scales
and digests. Joint vectors use that order throughout (left leg, right leg,
waist, left arm, right arm). At each 20 ms step concatenate:

1. **930 history values**, term-major. For each term append its 10 consecutive
   vectors, oldest through current, before the next term: projected gravity (3),
   base-frame IMU angular velocity (3), measured joint position minus defaults
   (29), joint velocity relative to default (29), previous raw action (29).
   Repeat the initial observation to fill history; previous action starts at zero.
2. **580 target values**: for each offset `0,5,…,45` from the current **target**
   frame, append that frame's 29 absolute joint positions and 29 velocities
   (rad, rad/s). Clamp indices to the current clip's last frame. Fixed-start
   simulation initializes at frame 0 and first targets frame 1.
3. **60 orientation values**: for those same ten frames, take the reference
   pelvis orientation relative to the current simulated pelvis (quaternions
   wxyz), flatten the first two rotation-matrix columns in row-major order
   (`R00,R01,R10,R11,R20,R21`). No target translation or world-model state.

Normalizers are inside the graph. Outputs are raw simulated actions, not angles;
the simulator applies `default_joint_pos + action_scale * actions`. The pinned
upstream `_MotionDeployWrapper` without a command table feeds `obs` straight
to `_SingleEncoderOnnx`; `time_step` indexes *other outputs* only. Export that
encoder/decoder slice, not the clip tables. This is not the legacy seven-output
viewer graph or a physical controller.

## Separate offline evaluation

After teardown, independently select an exported run. To establish a baseline
use `RUN=$BASE/m0-full-20261214-1907`, export to a new directory outside M0,
point `--export` there and omit `--baseline`. Keep its `torch.csv` as `M0_CSV`.
For the new run:

```bash
NAME=$(python3 infra/run_name.py "$RUN")
CHECK="$BASE/evaluations/$NAME"
MUJOCO_GL=disable uv run --no-sync --project "$SM" --with onnxruntime==1.23.2 \
  python infra/validate_actor.py "$RUN" --motion "$PACK" --export "$RUN/export" \
  --output "$CHECK" --baseline "$M0_CSV"
```

`parity.json` compares all 29 actions to the native PyTorch actor on the **same**
live observation windows sampled at first, quarter, half, three-quarter and last
steps that each clip reaches. Nonfinite values or a maximum absolute difference
above `1e-5` fail. `torch.csv` and `onnx.csv` are **independent** closed loops,
not teacher-forced playback. See [metric definitions](README.md#evaluate-m0-locally).
`summary.json` reports clip means and differences on the same 40 ordered budgets.
Inspect stops, fall proxies, return, both error frames and individual regressions;
rounding differences can accumulate. Numerical parity alone does not establish
tracking quality, generalization or safety. Only if separately approved:

```bash
bash infra/sync.sh evaluation-push "$RUN" "$CHECK"
bash infra/sync.sh ls "evaluations/$NAME"
```

Only those four metric files are sent to `evaluations/$NAME/`. Publication
checks the local parity report against the actor and graph, and requires the
matching `runs/$NAME/run.json` from a successful packed publication. Scoring
itself stays offline and does not require a published run. No training, run
publication or evaluation invokes another stage automatically.
