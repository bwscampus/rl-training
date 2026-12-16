# rl-training

Infrastructure for training Unitree G1 motion-tracking policies with **SuperMimic**
([paper](https://arxiv.org/abs/2610.28480), [code](https://github.com/HybridRobotics/supermimic)):
one generalist tracker over a motion library, trained on one rented GPU.

The algorithm stays upstream. This repo pins HybridRobotics'
[supermimic](https://github.com/HybridRobotics/supermimic) and
[mjlab_research](https://github.com/HybridRobotics/mjlab_research) at fixed commits
(`pins.json`, unpatched) and adds what is needed around them: a Runpod pod and its network
volume, the bootstrap, motion preparation, the run wrapper, storage in Cloudflare
R2, the return curve and ONNX export.

The old g1-training code (`g1t bench`, `g1t trace`) is parked in [archive/](archive/).

## Milestone 0

Upstream `train.py SuperMimic-GenCoord-G1` on Unitree's G1 retarget of LAFAN1
(40 clips, 2.45 h) on one H100 80GB SXM. The target is the paper's training return of
**0.82 within 2 h** (paper Fig. 4c reports 1.2 h).

- **smoke**: stock `train.py` with every default as released, on upstream's default
  clip `run1_subject5` read from disk (`--motion-file`) instead of the authors' wandb
  registry. 15 min.
- **full**: all 40 clips with the paper's deployable actor and iteration budget:
  `--runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations 320000`.
  Stopped with SIGINT at 2 h; train.py checkpoints every 1000 iterations.

The paper's cosine LR schedule isn't in the release, so the LR stays at a constant 2e-4.

## Layout

| Path | What it is |
|---|---|
| `pins.json` | The upstream URLs and commits the pod runs |
| `infra/pod.py` | Runpod REST API v2 from any machine: GPU stock per data center, the network volume, pod up/exec/run/tail/stop/terminate/cost |
| `infra/bootstrap.sh` | On the pod: git, uv, rclone; this repo, then the pinned upstream repos; `uv sync --locked`. Idempotent on a populated volume, including checkouts cloned from an earlier URL |
| `infra/r2env.sh`, `infra/sync.sh` | rclone's `r2:` remote from `R2_*` env vars (no rclone.conf anywhere); push/pull/ls, copy only |
| `infra/prep_lafan.py` | LAFAN1 from Hugging Face (`lvhaidong/LAFAN1_Retargeting_Dataset`, `g1/`) through mjlab's own `csv_to_npz` and `pack_motions` |
| `infra/prep_bones.py` | Local BONES-SEED G1 pilot: named CSV columns, CPU resampling and body-height filters, packed clips and a hashed manifest |
| `infra/m0.sh` | `test`, `prep`, `smoke`, `full`, `all` (then the pod terminates itself) |
| `infra/curve.py` | The paper's normalized return, hours and the world model's 8-step `Loss/state`, from train.log |
| `infra/export_onnx.py` | A run's actor through upstream's exporter (one clip baked in), with an onnxruntime-vs-torch check |
| `infra/replay.py` | Play a saved actor against local motion clips in upstream's MuJoCo/Viser viewer, without W&B |
| `infra/replay.sh`, `infra/cache_replay.py`, `.env.example` | Local replay: pinned upstream, its uv env, fresh R2 playback files, then `replay.py` |
| `infra/evaluate.py` | Score the saved M0 actor from fixed starts on every packed LAFAN1 clip in local CPU MuJoCo |
| `tests/` | CPU-only tests, run in CI |
| `archive/g1-training/` | Parked |

On the pod's volume (`/workspace`):

```
rl-training/                       this repo
supermimic_ws/supermimic/          pinned; its uv env in .venv/
supermimic_ws/mjlab_research/      pinned; supermimic resolves it as ../mjlab_research
motions/lafan1/{csv,npz,packed}/   motion clips
runs/<run>/                        train.log, logs/ (checkpoints), wandb/, export/actor.onnx,
                                   curve.csv, the three commits, command, args, nvidia-smi
.cache/uv  .cache/uv-python        uv's cache and Python
jobs/                              logs of pod.py run
```

R2 holds the durable copy: `supermimic/motions/` and `supermimic/runs/<run>/`, pushed every
10 minutes during a run and once at the end. W&B is online when `WANDB_API_KEY` is set
(use a private project), offline otherwise.

## Use

```bash
# Once: Runpod secrets R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY (the bucket-scoped R2 token's S3 pair);
# the pod reads them as {{ RUNPOD_SECRET_<name> }}, so their values never sit in the pod config.
export RUNPOD_API_KEY=... R2_ACCOUNT_ID=... R2_BUCKET=bws-supermimic
export WANDB_API_KEY=...                          # optional
python infra/pod.py gpus                          # data centers with an H100 SXM in stock now
python infra/pod.py volume --dc DC                # once; prints the volume id
python infra/pod.py up --volume VOLUME_ID         # prints the pod id
python infra/pod.py run POD boot 'apt-get update -qq && apt-get install -y -qq curl; curl -fsSL https://raw.githubusercontent.com/bwscampus/rl-training/main/infra/bootstrap.sh | bash'
python infra/pod.py tail POD boot
python infra/pod.py run POD m0 'bash /workspace/rl-training/infra/m0.sh all'
python infra/pod.py tail POD m0                   # m0.sh all terminates the pod when it ends
python infra/pod.py terminate POD                 # always, if anything stops early
```

Set `RL_REF` (and the raw URL's branch) to bootstrap another branch. `torch 2.15.0`
bundles CUDA 13.2, so `pod.py up` asks for a host with CUDA >= 13.0. If no data center
has H100 stock, `M0_GPU="NVIDIA H200"` is the fallback; its timing isn't comparable to
the paper's.

## Replay M0 locally

One command plays the M0 checkpoint in upstream's MuJoCo/Viser viewer on your own
machine, on CPU: no Runpod pod, no W&B login, nothing deployed.

**Supported:** macOS 14+ on Apple Silicon, or Linux (x86_64/arm64). Intel Macs can't run
it: the pinned torch, warp-lang and mujoco have no macOS x86_64 wheels.

Once, on a Mac:

```bash
xcode-select --install          # git and the C++ compiler torch.compile uses on CPU (skip if installed)
brew install uv rclone          # rclone is required for the default R2 refresh
cd rl-training
cp .env.example .env            # git-ignored; fill in R2_ACCOUNT_ID and the read-only R2 key pair
```

(Linux: install uv, rclone, `build-essential`, `libegl1` and `libgl1` instead.)

Then, every time:

```bash
./infra/replay.sh               # or: ./infra/replay.sh check   (local preflight; no network, no changes)
```

**Every launch downloads fresh playback files from private R2**, even when identical
files are cached. The current default is about 197 MiB: the selected run's `args.txt`,
`actor.pt` and `world_model.pt` plus the 40-clip packed LAFAN1 library. No CSVs,
individual NPZs, smoke pack, training logs or ONNX exports are needed. Replay stages
the downloads under `REPLAY_DATA`, checks for a complete set, then updates the cache
and plays from that launch's files. A failed transfer or incomplete set stops startup
without falling back to stale files or replacing the previous cache. Use a local
filesystem that supports hard links and leave room for one extra copy during refresh.
`check` verifies local prerequisites and settings, not remote access or port availability.

**Local inputs.** Set `REPLAY_RUN_DIR` for an existing checkpoint directory, or
`REPLAY_MOTION` for an existing pack or one `.npz`. Each explicit path skips its own
download and is never populated from R2. Set **both** to replay without rclone or R2
credentials, including when reusing the default cache:

```bash
REPLAY_RUN_DIR="$HOME/supermimic-data/m0-full-20261214-1907" \
REPLAY_MOTION="$HOME/supermimic-data/lafan1-packed" \
./infra/replay.sh
```

The first run still needs the pinned upstream repos in `~/supermimic_ws` and their
uv environment (`uv sync --locked`, a few GB, mostly torch). Subsequent launches
reuse the pins and compiled MuJoCo Warp kernels. For fully offline replay, prepare
the repos and dependencies first, then use both local paths and `UV_OFFLINE=1`.

**Browser.** When the viewer answers, the script opens `http://127.0.0.1:8080` in your
default browser (`REPLAY_OPEN_BROWSER=0` only prints the URL). It listens on loopback only.
Pick a reference clip in the viewer's **Motion Clip** dropdown; the saved actor tracks it
in simulation (the ghost is the reference). Upstream's viewer resets to a frame in the
selected clip, so this is visual inspection, not a fixed-start benchmark. Pause, Step,
Reset Environment and speed are in the Controls panel. A "software WebGL" banner is
harmless. **Ctrl-C** in the terminal stops the viewer.

**Settings** (all optional, in `.env` or the environment, which wins): `SUPERMIMIC_WS`,
`REPLAY_DATA`, `REPLAY_RUN`, `REPLAY_RUN_DIR`, `REPLAY_MOTION` (a packed directory or one
clip `.npz`), `REPLAY_DEVICE` (`cpu`; `cuda:0` on Linux with an NVIDIA GPU), `REPLAY_PORT`,
`REPLAY_OPEN_BROWSER`, `UV_CACHE_DIR`. See [.env.example](.env.example).

**Secrets.** `.env` is read as plain `KEY=VALUE` lines, never sourced, so nothing in it runs
or expands (except a leading `~/`), and unknown keys are ignored with a warning. The R2 keys
are handed only to rclone, as environment variables (`infra/r2env.sh`). No rclone.conf or
.netrc is written, no value is printed, and the viewer process doesn't see them. Use a
read-only token scoped to the `bws-supermimic` bucket.

Use the PyTorch checkpoint for this: the ONNX export contains only one baked-in
reference clip. Under the hood the script runs `infra/replay.py RUN --motion MOTION`
in the pinned upstream environment.

## Evaluate M0 locally

After the replay setup above, run this from `rl-training` with the cached full checkpoint
and 40-clip library. It uses the same pinned environment, not the browser or a GPU:

```bash
~/supermimic_ws/supermimic/.venv/bin/python infra/evaluate.py \
  ~/supermimic-data/m0-full-20261214-1907 --motion ~/supermimic-data/lafan1-packed
```

The script writes a private `evaluation.csv` beside the run's `args.txt`. Use `--output`
to choose another **new** file outside Git. Nothing is downloaded, uploaded or trained.
Expect a longer wait than viewer startup: all clips run in parallel until the longest
surviving clip ends. Compare reports on the same library, pins and device.

Each row scores one simulation, starting in the first reference pose and velocity
(not from standing), with the first sensor observation repeated to seed actor history.
Foot friction is fixed at 1.0; pose, velocity, joint, center-of-mass and encoder perturbations
are zero. The 10-second training timeout is omitted so a trial can cover the entire clip.
The tracking termination rules stay on.

- `steps` counts scored transitions including the last one. `budget` is the clip's frame
  count minus one: frame zero initializes the robot, frame one is the first target.
  `stop` reports all triggered terms. `motion_end` alone means completion; `anchor_pos`
  and `anchor_ori` indicate pelvis tracking failures. `early` means steps below budget.
- `fall_proxy` flags the simulated pelvis dropping more than the task's height threshold
  (0.25 m) **below the reference**. It is not a count of ground contacts or intentional
  falls in the motion, and an orientation failure alone does not trigger it.
- `mpkpe_m` is mean global key-body position error in meters over scored steps, sampled
  with mjlab's reward before any automatic reset. It includes drift. Compare it with
  `root_relative_mpkpe_m`, which aligns the reference to the simulated pelvis's horizontal
  position and heading, retaining height and pose error.
- `normalized_return` divides summed reward by `budget × 0.1` (M0's maximum step reward).
  Unplayed steps earn zero. This full-clip score is not the training curve's 10-second
  return. `actor_sha256` identifies the checkpoint.

These are simulated results on training motions, not evidence of unseen-motion tracking,
safe entry or exit, or physical joint readings.

## Milestone 1: local BONES-SEED pilot

Once authorized to use BONES-SEED, stage up to 50 G1 CSVs in a private directory with
the original `<date>/<clip>.csv` layout. Run from this repo using the pinned SuperMimic
environment (CPU is enough):

```bash
uv run --project /path/to/supermimic python infra/prep_bones.py /private/g1/csv /private/bones-pilot
cd /private/bones-pilot && sha256sum -c manifest.sha256
```

The [documented CSV format](https://nvlabs.github.io/ProtoMotions/getting_started/seed_g1_csv_preparation.html)
uses 120 Hz frames, centimeters, and degrees. The converter maps named joints into mjlab's G1
model order, converts extrinsic XYZ Euler angles to quaternions, and uses mjlab to resample
to 50 Hz and pack the accepted clips. The output directory must be new and outside Git. It
contains `npz/`, `packed/`, and the manifest with source file hashes, rejection reasons,
and stage counts. Nothing is downloaded or uploaded.

This pilot runs the published Appendix E name examples and the two body-height rules
(elevated support and ground penetration). It is **not** the paper's full filter: the exact
keyword list and the standing/stationary gates for floating feet are unpublished.
Full-library packing also needs memory validation: upstream's packer loads all clips at once.
Do not treat pilot output as the M1 acceptance dataset.

## Licences

LAFAN1 and its retargets are CC BY-NC-ND 4.0; BONES-SEED is used under its academic
licence. Motion data and checkpoints go to the volume and the private bucket, **never to
git** (`tests/test_repo.py` checks every tracked file).

## Develop

```bash
pip install pytest ruff numpy scipy
pytest && ruff check . && ruff format --check . && shellcheck infra/*.sh
```

Run `pytest tests/test_prep_bones.py` in the pinned mjlab environment to also exercise
resampling, forward kinematics, and packing on synthetic inputs. That test is skipped
when mjlab is not installed.
