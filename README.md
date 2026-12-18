# rl-training

Infrastructure for training Unitree G1 motion-tracking policies with **SuperMimic**
([paper](https://arxiv.org/abs/2610.28480), [code](https://github.com/HybridRobotics/supermimic)):
one generalist tracker over a motion library, trained on one rented GPU.

The algorithm stays upstream. This repo pins HybridRobotics'
[supermimic](https://github.com/HybridRobotics/supermimic) and
[mjlab_research](https://github.com/HybridRobotics/mjlab_research) at fixed commits
(`pins.json`, unpatched) and adds what is needed around them: a Runpod pod and its network
volume, the bootstrap, motion preparation, the run wrapper, private Hugging Face
bucket storage, the return curve and ONNX export.

The old g1-training code (`g1t bench`, `g1t trace`) is parked in [archive/](archive/).

**New LAFAN1 runs:** use the [packed-only workflow](packed-lafan1.md). Ten existing
bucket files, no motion prep, credential-free worker, and a reusable motion actor.
Training, export, offline evaluation and publication are separate commands. The M0
recipe below documents the historical run, not the new budget or storage procedure.

**New motion libraries:** [offline preprocessing](motion-library.md) takes staged
G1 CSVs, bounded BONES-SEED archive samples or an experimental phone input. It
stops at a verified 50 Hz pack. Publication is separate and never updates M0.
For the complete BONES-SEED G1 archive use the [separate restartable build](motion-library.md#full-bones-seed-g1).

## Run names

New full runs publish as `runs/<dataset>-<YYYYMMDD>-<GPU-hours>h-<gpu>/`.
Both training recipes use LAFAN1 and one GPU. Use the trainer's **UTC start date**,
even across midnight. GPU-hours are elapsed `started` → `finished` seconds on that
GPU divided by 3600, rounded half up to two decimal places. This includes trainer
startup, not rental setup, transfer, export, evaluation or the requested time limit.
The worker records the actual `nvidia-smi` model in `gpu.txt`; the publisher refuses
missing, ambiguous or unsupported hardware and invalid time intervals.

The local directory keeps its unique working ID. Preview the final name offline with
`python3 infra/run_name.py "$RUN"`. Use that name for `REPLAY_RUN`. For historical
runs, replay accepts either column below and reuses the **original** bucket and cache
path. Explicit `REPLAY_RUN_DIR` paths still take precedence. For direct `sync.sh`
commands, use the stored ID, not a historical alias.

| Existing stored ID | Readable name | Training time |
|---|---|---|
| `m0-full-20261214-1907` | `lafan1-20261214-2.00h-h100-sxm` | 2 h |
| `lafan1-20261217-0130-packed` | `lafan1-20261217-0.80h-h100-sxm` | 48 min 10 s |

The [aliases](infra/legacy-runs.txt) reserve both names without moving or rewriting
checkpoints, caches or evaluations. Two runs can round to the same name. Final
publication refuses a collision rather than overwriting a run or mixing evaluations.
Keep the working directory and investigate; do not change measurements to force a new name.
Use one publisher at a time: HF does not offer an atomic prefix reservation.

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
| `infra/bootstrap.sh` | On the pod: git, uv, this repo, private bucket access check, pinned upstream repos, `uv sync --locked`. Idempotent on a populated volume |
| `infra/sync.sh`, `infra/bucket.py` | List, push and pull via the Hub bucket SDK in an isolated uv environment, separate from upstream |
| `infra/prep_lafan.py` | LAFAN1 from Hugging Face (`lvhaidong/LAFAN1_Retargeting_Dataset`, `g1/`) through mjlab's own `csv_to_npz` and `pack_motions` |
| `infra/prep_bones.py` | Local BONES-SEED G1 pilot: named CSV columns, CPU resampling and body-height filters, packed clips and a hashed manifest |
| `infra/preprocess.py`, `infra/phone_pose.py` | One-shot staged CPU build; optional in-place phone pose stage |
| `infra/motion_library.py`, `infra/publish_library.py` | Offline integrity and M0 comparison; separate host-only private version publisher |
| `infra/m0.sh` | `test`, `prep`, `smoke`, `full`, `all` (then the pod terminates itself) |
| `infra/train_packed.py` | Time-limited local worker for the verified 40-clip pack; rotating recovery archive, no remote side effects |
| `infra/export_actor.py`, `infra/validate_actor.py` | Standalone motion actor export; separately, same-input parity and matched-start rollouts |
| `infra/curve.py` | The paper's normalized return, hours and the world model's 8-step `Loss/state`, from train.log |
| `infra/export_onnx.py` | A run's actor through upstream's exporter (one clip baked in), with an onnxruntime-vs-torch check |
| `infra/replay.py` | Play a saved actor against local motion clips in upstream's MuJoCo/Viser viewer, without W&B |
| `infra/replay.sh`, `infra/cache_replay.py`, `.env.example` | Local replay: pinned upstream, its uv env, staged downloads for missing assets, then `replay.py` |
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

## Private storage

The only remote is the private [bwscampus/supermimic HF Storage Bucket](https://huggingface.co/buckets/bwscampus/supermimic),
not a model or dataset repository. Keys are case-sensitive and start at the bucket root:

| Bucket key | Contents |
|---|---|
| `library/lafan1/{csv,npz,packed}/` | Full 40-clip set including `run1_subject5`; the packed directory contains `motion_names.json` and the arrays |
| `library/bones-seed/g1.tar.gz` | Original G1 archive only; no bucket transfer or changes by the pilot converter |
| `library/<source>/v-<nonce>-<manifest digest>/` | New private packed libraries only; `manifest.sha256` is the completion marker |
| `runs/m0-full-20261214-1907/` | M0 baseline: `args.txt`, `logs/` checkpoints, `export/`, curves and logs. New full runs use `runs/<run>/` |
| `evaluations/<run>/` | Separate opt-in `evaluation-push` of offline metrics; neither training nor scoring publishes |

Use separate [fine-grained HF tokens](https://huggingface.co/docs/hub/security-tokens)
scoped to **bucket `bwscampus/supermimic`**. The account must have organization access.
Replay and list/pull need read only; the publisher needs read and write. The client
requires `HF_TOKEN` and checks the bucket ID and private flag before transferring. No
`hf auth login` or stored credentials are used. Keep tokens out of command lines and logs.

For migration, keep the existing local cache and `REPLAY_*` settings. Replace legacy
storage entries in the ignored `.env` with `HF_TOKEN` only if downloads are needed.
For direct copies, supply `HF_TOKEN` via the environment, not `.env`:

```bash
./infra/sync.sh ls library/lafan1/packed
./infra/sync.sh ls runs/m0-full-20261214-1907
./infra/sync.sh pull library/lafan1/packed ~/supermimic-data/lafan1-packed
```

`pull PREFIX LOCAL_DIR` copies a LAFAN1 or run directory. Repeat `--include /pattern`
to require specific files relative to that prefix (each `*` matches one path component).
Downloads stage locally and check sizes before replacement. `push LOCAL_DIR PREFIX`
copies the full LAFAN1 set or a recovery directory under `runs/<same-directory-name>`.
Recovery copies can replace matching files but do not delete extras. For new runs
use the [packed publisher](packed-lafan1.md#export-and-publish-a-run-host-only).

`m0.sh prep` publishes only the full set. Historical `full` syncs every 10 minutes
under its unique `m0-full-…` recovery ID. After successful training and export,
`m0-push` publishes under the measured name; recovery copies remain in place.
Failed jobs keep the recovery ID only. Inspect any partial publication before retrying.
The separate one-clip smoke set and smoke run stay local, including offline
W&B. Full runs use online W&B only with `WANDB_API_KEY` (use a private project).
Outside Runpod, omitting `HF_TOKEN` keeps `m0.sh` local.

## Historical M0 recipe on Runpod

Before creating a pod, set one [Runpod secret](https://docs.runpod.io/pods/templates/secrets)
named **`HF_TOKEN`** to the bucket-scoped training token. `pod.py up` uses the reference
`{{ RUNPOD_SECRET_HF_TOKEN }}`. Local `HF_TOKEN` is never forwarded. An existing pod with
the old environment needs a new pod configuration with that reference; reuse the volume
and rerun bootstrap. Check that bootstrap reports private bucket access and exits 0 before
training. This verifies read access, not write permission.

```bash
# Locally inject RUNPOD_API_KEY and optionally WANDB_API_KEY via the environment.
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
brew install uv
cd rl-training
cp -n .env.example .env         # git-ignored; set read-only HF_TOKEN for missing files
```

(Linux: install uv, `build-essential`, `libegl1` and `libgl1` instead.)

Then, every time:

```bash
./infra/replay.sh               # or: ./infra/replay.sh check   (local preflight; no network, no changes)
```

**Replay is cache-first.** It reuses the complete checkpoint and motion pack under
`~/supermimic-data/{m0-full-20261214-1907,lafan1-packed}/` without contacting HF
or requiring a token. Only missing or incomplete default assets are downloaded.
The current default is about 197 MiB: the selected run's `args.txt`,
`actor.pt` and `world_model.pt` plus the 40-clip packed LAFAN1 library. No CSVs,
individual NPZs, smoke pack, training logs or ONNX exports are needed. Replay stages
the downloads under `REPLAY_DATA`, checks for a complete set, then updates the cache
and plays from that launch's files. A failed transfer or incomplete set stops startup
without falling back to stale files or replacing the previous cache. Use a local
filesystem that supports hard links and leave room for one extra copy during refresh.
`check` verifies local prerequisites and settings, not remote access or port availability.

**Local inputs.** Set `REPLAY_RUN_DIR` for an existing checkpoint directory, or
`REPLAY_MOTION` for an existing pack or one `.npz`. Each explicit path skips its own
download and is never populated from HF. For example, to use both local inputs explicitly:

```bash
REPLAY_RUN_DIR="$HOME/supermimic-data/m0-full-20261214-1907" \
REPLAY_MOTION="$HOME/supermimic-data/lafan1-packed" \
./infra/replay.sh
```

The first run still needs the pinned upstream repos in `~/supermimic_ws` and their
uv environment (`uv sync --locked`, a few GB, mostly torch). Subsequent launches
reuse the pins and compiled MuJoCo Warp kernels. For fully offline replay, prepare
the repos, dependencies and playback files first, then use `UV_OFFLINE=1`.

**Browser.** When the viewer answers, the script opens `http://127.0.0.1:8080` in your
default browser (`REPLAY_OPEN_BROWSER=0` only prints the URL). It listens on loopback only.
Pick a reference clip in **Motion Clip**. The solid robot is controlled by the saved
actor in simulation. The ghosts show the reference and SuperMimic's world-model prediction.
Playback starts at the first frame. Changing **Motion Clip** or pressing **Reset Environment**
starts the selected clip at its own frame zero. A normal loop plays through the last
frame and restarts the same clip. Pause, Step, Reset Environment and speed are in
the Controls panel. A "software WebGL" banner is harmless. **Ctrl-C** stops the viewer.

**Drift stays visible.** Interactive replay skips the training episode timeout and
keeps timed resampling beyond the clip length. It reports the first crossing of each
tracking threshold in **Info** and the terminal, then continues simulating the saved
controller, even if the robot falls. For M0, `anchor_pos` means a pelvis height
difference greater than 25 cm; `anchor_ori` means the pelvis-local vertical components
of unit gravity differ by more than 0.8 (not radians). Neither tests horizontal drift
or yaw. A loop with warnings means the reference finished, not that tracking succeeded.
Replay reserves at least 128 contacts to avoid dropping contacts during falls and
pauses on nonfinite physics or other unexpected terminations. Training and evaluation
keep their original termination rules.

**Settings** (all optional, in `.env` or the environment, which wins): `SUPERMIMIC_WS`,
`REPLAY_DATA`, `REPLAY_RUN`, `REPLAY_RUN_DIR`, `REPLAY_MOTION` (a packed directory or one
clip `.npz`), `REPLAY_DEVICE` (`cpu`; `cuda:0` on Linux with an NVIDIA GPU), `REPLAY_PORT`,
`REPLAY_OPEN_BROWSER`, `UV_CACHE_DIR`. See [.env.example](.env.example).

**Secrets.** `.env` is read as plain `KEY=VALUE` lines, never sourced, so nothing in it runs
or expands (except a leading `~/`), and unknown keys are ignored with a warning. Only
the bucket download command receives `HF_TOKEN`; the viewer does not. `check` never
contacts the bucket or installs the SDK.

This uses the PyTorch checkpoint, not an ONNX export. Under the hood the script runs
`infra/replay.py RUN --motion MOTION` in the pinned upstream environment.

### Replay a controller on selected BONES-SEED clips

With the replay environment, checkpoint and [reference cache](#review-saved-bones-seed-references-no-policy)
already on this machine:

```sh
./infra/replay-bones.sh m0-full-20261214-1907 143 17 1856
```

Open `http://127.0.0.1:8080` yourself. The first argument is the local training run
ID, its alias, or a run directory path (use `./` for a relative directory). The rest
are 1–16 distinct **original packed indices** in dropdown order. For example,
`BONES-SEED v1 · 1856` means original packed index 1856. This uses the same upstream CPU viewer
and controller, not the raw pose preview or a training eligibility check.

**To inspect a later frame:** click **Pause**, select the clip, then set
**Controls → Commands → Motion → Frame**, click **Start Here**, and **Play**.
The slider spans all loaded clips: stay within the selected range printed in the
terminal (0–163, 164–567 and 568–842 for the example). **Start Here** overrides
the current frame, not the dropdown selection or where the next loop starts.

This offline shortcut uses exported `SUPERMIMIC_WS`, `REPLAY_DATA` and `REPLAY_PORT`
or their usual defaults, not `.env`. It verifies the cached clips and passes temporary
NPZs with all six arrays to mjlab, removing them after loading. All selected clips
stay in RAM (about 0.85 MiB per minute of motion for M0's six arrays and velocity
table, plus temporary copies during loading). They share one controller and simulation.
If clips are missing, use `preview_bones.py fetch` below first.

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

Only for authorized academic use. Run from this repo with the pinned SuperMimic Python
or, for a Linux x86-64 CPU-only install, use the **mjlab_research** checkout from
`pins.json` directly (its own lock has the CPU extra):

```bash
MJ=/path/to/mjlab_research
(cd "$MJ" && uv sync --locked --python 3.13 --extra cpu --no-dev)
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable
"$MJ/.venv/bin/python" infra/prep_bones.py /private/g1.tar.gz /private/bones-pilot --limit 50
(cd /private/bones-pilot && sha256sum -c manifest.sha256)
```

`--limit N` (1–50) takes the first N regular `g1/csv/<date>/*.csv` entries in archive
order, **before** filtering. It stops there without checking the rest of the archive.
Use a trusted source; verify the archive separately if you have the whole file. `-`
instead of the filename reads gzip data from stdin; expect the reader to close early.
Only the sample is staged temporarily beside the output. The pilot fails if it cannot
collect N files within 4,096 members and 256 MiB of uncompressed tar data, or a selected
CSV exceeds 16 MiB. These are resource limits, not motion criteria. To use a private
directory of up to 50 `<date>/*.csv` files instead, pass `/private/g1/csv` without `--limit`.

The [documented CSV format](https://nvlabs.github.io/ProtoMotions/getting_started/seed_g1_csv_preparation.html)
uses 120 Hz frames, centimeters, and degrees. The converter maps named joints into mjlab's G1
model order, converts extrinsic XYZ Euler angles to quaternions, and uses mjlab to resample
to 50 Hz and pack the accepted clips. The output directory must be new and outside Git. It
contains `npz/`, `packed/`, and the manifest with accepted source hashes, rejection reasons,
stage and per-reason counts. No output is published if no clips pass or conversion fails.
The converter does not download or upload data.

This pilot matches [SuperMimic Appendix E](https://hybrid-robotics.berkeley.edu/publications/CoRL2026_SuperMimic.pdf)
name examples as words and checks the lowest non-world body-link origin at 50 Hz:
above 0.20 m for 30 consecutive samples, below −0.12 m once, or below −0.08 m for
more than 80% of samples. It is **not** the paper's full filter. Neither the paper nor
the pins specify the full keyword list or numerical upright, standing-height and
stationarity gates for floating feet. The pilot does not reject clips on foot clearance.
Full-library packing also needs memory validation: upstream's packer loads all clips at once.
Do not treat pilot output as the M1 acceptance dataset.

### Review saved BONES-SEED references (no policy)

For authorized academic use on a Mac with the pinned checkouts and environment
already installed. Unlike `replay.sh`, this shows just the saved G1 world poses,
not a tracker or a ghost. No checkpoint, training, browser or robot is involved.

```bash
bin="$HOME/supermimic_ws/supermimic/.venv/bin"
"$bin/python" infra/preview_bones.py fetch
env -u HF_TOKEN "$bin/mjpython" infra/preview_bones.py play
```

`fetch` needs a read-only `HF_TOKEN` only on a cache miss (environment, otherwise
the repo's `.env` or `REPLAY_ENV_FILE`). `play` is offline. For a smaller selection,
append the same **zero-based packed indices** to both commands, e.g. `fetch 1844 143`
and `play 1844 143`. Pick up to 16 distinct clips in playback order. These are
indices in the pinned eligible v004 pack, **not** inventory line numbers, excluded
indices, or an exhaustive list of flagged clips.

| Default index | Clip-local frames, inclusive at 50 Hz | Cue, not a verdict |
|---:|---:|---|
| 1844 | 264–288 | Possible hover |
| 1857 | 239–263 | Possible hover |
| 127487 | 665 | Deep foot intersection |
| 11053 | 0–830 | Inverted, unresolved |
| 143 | 75–99 | Jump-like |
| 17 | 17–342 | Possible floor work |
| 113930 | 108 | Deep non-foot intersection |

The native MuJoCo window starts paused at the cue (frame zero for other clips).
**N/P** switch clips, **Space** plays/pauses the looping clip, **Left/Right**
step one frame, **Down/Up** step 25, **R** returns to the cue, **Home** goes to
frame zero. The terminal prints the clip ID. Inspect against the plane at z=0;
mesh appearance alone is not a collision or support measurement.

Cache: `~/supermimic-data/bones-review/<version>/` (override the data root with
`REPLAY_DATA` in the environment, outside Git). The first fetch checks the pinned
manifest SHA-256 and downloads its inventory once (128 MiB limit, cached compressed).
Motion arrays require exact HTTP 206 byte ranges: six 128-byte headers per cold batch
plus 284 bytes per missing frame, at most 16 MiB of clip data per selection. This
includes velocities to verify each complete clip's SHA-256 before caching or playing;
only XYZ, WXYZ and joint angles drive the viewer. No whole-array fallback. If a
checksum fails, remove the affected cache file and fetch again. No release changes.

#### Review excluded clips

Open `excluded-review.csv` in the versioned cache above. To create it **once**
from the verified cached inventory, run `"$bin/python" infra/preview_bones.py list-excluded`.
This is offline, writes a private file (0600) and refuses to overwrite it. Keep
the file and terminal output local: they include private motion names. Descriptions
are readable filenames, not new annotations.

Filter `reason` to review the 6,358 name matches, 316 ground penetrations or 233
elevated-support exclusions. Rows follow `excluded/` inventory order, including
mirrors. Use `excluded_index` (0–6906), **not the spreadsheet row number**:

```bash
bin="$HOME/supermimic_ws/supermimic/.venv/bin"
"$bin/python" infra/preview_bones.py fetch --excluded 0 1
env -u HF_TOKEN "$bin/mjpython" infra/preview_bones.py play --excluded 0 1
```

Use `--excluded` on **both** commands. It requires explicit indices, uses a
separate `excluded-<index>.bin` cache and starts at frame zero even when a packed
cue has the same number. Controls and batch limits are unchanged. Record `include`,
`keep excluded` or `unsure` in `decision`, plus optional `notes`. Blank means
pending. No decision is applied automatically.

Separately, the [reviewed selection](motion-library.md#reviewed-bones-seed-selection)
removes original packed indices **39948, 40072, 127487, 127660, 127749 and 129557**.
127487 had a foot below ground; the other five appeared static. 128246 stays in.
These decisions do not change the 6,907 pending rows. Playback still uses original
indices (`play 127487`); use only the verified reviewed pack for training and
separate coverage, never the original `packed/`.

## Licences

LAFAN1 and its retargets are CC BY-NC-ND 4.0; BONES-SEED is used under its academic
licence. Motion data and checkpoints go to the volume and the private bucket, **never to
git** (`tests/test_repo.py` checks every tracked file).

## Develop

```bash
pip install pytest ruff numpy scipy -r infra/requirements.txt  # Python 3.12
pytest && ruff check . && ruff format --check . && shellcheck infra/*.sh
```

Run `pytest tests/test_prep_bones.py` in the pinned mjlab environment to also exercise
resampling, forward kinematics, and packing on synthetic inputs. That test is skipped
when mjlab is not installed.
