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

Use a local Linux machine with Git, uv, and MuJoCo's EGL/GL libraries (`libegl1`,
`libgl1` on Ubuntu). The viewer runs on CPU by default; no Runpod pod or W&B
login is needed. From this repository, install the two pinned upstream repos
side by side in a new directory:

```bash
SM_WS="$HOME/supermimic_ws"
python3 - "$SM_WS" <<'PY'
import json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
pins = json.loads(pathlib.Path("pins.json").read_text())
for name in ("supermimic", "mjlab_research"):
    pin = pins[name]
    subprocess.run(["git", "clone", pin["url"], str(root / name)], check=True)
    subprocess.run(["git", "-C", str(root / name), "checkout", "--detach", pin["sha"]], check=True)
PY
uv sync --locked --project "$SM_WS/supermimic"
```

Keep the private run and motions outside Git. With bucket-scoped R2 read
credentials set in the environment (see `infra/r2env.sh`), pull the M0 run and
packed motion library. If you already have these files locally, skip the pulls
and point `replay.py` at them instead.

```bash
DATA="$HOME/supermimic-data"
RUN="$DATA/m0-full-20261214-1907"
bash infra/sync.sh pull supermimic/runs/m0-full-20261214-1907 "$RUN"
bash infra/sync.sh pull supermimic/motions/lafan1/packed "$DATA/lafan1-packed"
uv run --locked --project "$SM_WS/supermimic" python infra/replay.py "$RUN" \
  --motion "$DATA/lafan1-packed"
```

Open `http://127.0.0.1:8080` and select a reference clip in the viewer's motion
dropdown. The saved actor tracks it in simulation; the upstream viewer resets
to a frame in the selected clip, so this is visual inspection, not a fixed-start
benchmark. To load just one clip, pass its `.npz` to `--motion`. Use
`--device cuda:0` for a local CUDA GPU, or `--port` if 8080 is already in use.
Use the PyTorch checkpoint for this: the ONNX export contains only one baked-in
reference clip.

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
