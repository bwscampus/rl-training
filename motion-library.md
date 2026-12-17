# Build a private 50 Hz G1 reference library

This is an offline pilot, not the training bootstrap. It never provisions a pod,
fetches input, uploads, opens the viewer, trains, evaluates or controls hardware.
Use only approved, trusted inputs in private directories outside Git. Keep the
inputs immutable during a run. Do not put video, archive members, names, logs or
packs in release repositories. LAFAN1 is CC BY-NC-ND; BONES-SEED is academic-only
(`Motion Data by Bones Studio`). Check usage rights separately for every source.

## One local job

Use the editable checkout of `mjlab_research` at the SHA in `pins.json`, not
PyPI mjlab. In a separate, clean CPU checkout the setup is
`uv sync --locked --python 3.13 --extra cpu --no-dev`. Git must be available for
pin checks. The environment needs NumPy, SciPy, CPU Torch and MuJoCo, not a GPU
or Hub credentials. An already prepared matching SuperMimic environment also
works. Never run `bootstrap.sh`, `m0.sh` or `pod.py up` for this job.

Copy `infra/.env.example` to git-ignored `infra/.env` **only if needed**.
The replay `.env` file stays separate and isn't read by this worker. It reads
plain `MOTION_*` settings as data, not shell; explicit environment values win.
Use `--env-file PATH` for an alternate file. Set `MOTION_INPUT` and
`MOTION_OUTPUT` to local paths; a leading `~/` is supported. `MOTION_OUTPUT` must
not exist, even after a failed attempt. `MOTION_OUTPUT_PREFIX`, if set, must be
`library/<source>` without a trailing slash. No arbitrary bucket key is allowed.

Example for staged fixtures, from the repo root:

```bash
umask 077
PY="$HOME/supermimic_ws/supermimic/.venv/bin/python"
JOB=/private/scratch/g1-fixture-01
MOTION_SOURCE=lafan1 MOTION_SOURCE_VERSION=fixture-1 \
MOTION_INPUT=/private/scratch/g1-csv MOTION_OUTPUT="$JOB" \
MOTION_WORKERS=1 MOTION_SCRATCH_GIB=1 MOTION_TIMEOUT_SECONDS=300 \
  "$PY" infra/preprocess.py
"$PY" infra/motion_library.py "$JOB/library"
```

The output is `worker.log`, `metrics.json` and, **only on success**, `library/`.
The private job log can contain filenames. `library/` contains just
`manifest.json`, `manifest.sha256` and mjlab's ten `packed/` files.
The manifest records source/version, SHA-256 for each selected input (including
rejections), input/output conventions, converter file hashes and upstream pins,
clip lengths, counts/reasons and all packed checksums. The source version is an
operator declaration, not proof of origin. A hash detects changes, not forgery.
The verifier checks ordering, exclusive ends, 50 Hz, 29 G1 joints, finite float32
root and joint trajectories, unit WXYZ rotations and the exact file set.
The six arrays use world Z-up, metres, radians and velocities per second.
Private intermediate NPZs are discarded. Never mix the job directory with its
`library/` or point a consumer at the job directory.

### Input choices

* **`lafan1`** — one directory with 1–40 headerless `*.csv` files from
  `lvhaidong/LAFAN1_Retargeting_Dataset/g1`, 30 Hz, XYZ metres + XYZW quaternion
  + 29 angles in radians in the pinned MJCF order. No pose extraction or IK.
  Use the source revision as `MOTION_SOURCE_VERSION`. `MotionLoader` from
  `mjlab.scripts.csv_to_npz` computes interpolation and velocities; invoking the
  class avoids the script's fixed `/tmp/motion.npz` and W&B calls. `pack_motions`
  packs the sorted clips. To compare a complete result **after data approval**:
  `"$PY" infra/motion_library.py "$JOB/library" --m0 /private/reference/packed`.
  This first authenticates all ten reference files against `infra/lafan1.sha256`,
  requires equal metadata and reports maximum absolute error per trajectory.
  Any difference exits nonzero; inspect CPU vs GPU differences rather than
  changing the M0 pins or silently accepting a tolerance.
* **`bones-seed`** — a staged, separately authenticated `bones-studio/seed`
  `g1.tar.gz` and `MOTION_LIMIT=1..50`. Supply the dataset revision. Reuses
  [the bounded sampler and pilot](README.md#milestone-1-local-bones-seed-pilot):
  first N matching members in archive order **before** filtering, 4,096 members,
  256 MiB decompressed scan and 16 MiB per CSV maximum. Preserves `date/clip.csv`
  → `date__clip`; checks named columns, cm, extrinsic xyz degrees, joint degrees
  and consecutive 120 Hz frames. Hashes selected CSVs, **not** the unread archive
  tail. The filter covers name examples and body-height checks only, not all
  of Appendix E. Malformed input or no survivors fails the job; see the log.
  No full-archive mode: the pinned packer materializes clips in memory.
* **`phone`** — one private clip or an already authorized converter output as
  described below. Use an opaque source version, not a person's name. Never
  relabel a phone clip as LAFAN1. Leave `MOTION_LIMIT` empty for non-archives.

### Phone: two interchangeable producers, one CSV convention

**Experimental CPU path.** Use a separate Python 3.13 environment with a clean
editable [GMR checkout at 25f56db](https://github.com/YanjieZe/GMR/tree/25f56db79ac411258b377b6d4ccba0c8ff3372ac)
(including its `assets/`, CPU Torch, SciPy ≥1.14 and `qpsolvers[proxqp]`),
`mediapipe==0.10.32`, `av==16.1.0`. Do not modify the pinned mjlab environment.
Set `MOTION_POSE_PYTHON` to that interpreter and `MOTION_POSE_BACKEND` to the
MediaPipe value in `infra/.env.example`. Stage a reviewed
[Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
full model locally and supply `MOTION_POSE_MODEL` and its trusted
`MOTION_MODEL_SHA256`. No model is bundled or fetched. Check model, robot asset
and dependency terms before use; GMR's code licence alone doesn't cover them.

Use one upright, unmirrored, constant-rate MP4/MOV, fixed level camera, one
person moving **in place** with both feet visible. Bake rotation into pixels.
Limits: 256 MiB, 1080p pixel count, 600 frames, 1–120 Hz, timestamps within
2 ms of the uniform grid. Missing/ambiguous detections, low landmark confidence,
cropping or degenerate pose abort conversion; no fabricated gap fill.
The bridge maps MediaPipe world landmarks to `(-z,x,-y)`, recentres on the hips,
estimates segment orientations by swing (twist is underdetermined), accounts for
GMR's rotation offsets, uses its `bvh_lafan1` targets without writing BVH, and
reorders G1 `qpos` by joint name. GMR's per-frame ankle grounding is a heuristic.
It does **not** reconstruct global travel, jumps, accurate contacts or wrist twist.
Real video quality, model installation and CPU throughput remain unverified.

**Staged CSV path.** `MOTION_POSE_BACKEND=staged-g1-csv`, `MOTION_INPUT` one
pre-retargeted 30 Hz G1 CSV in the LAFAN1 *layout only*. Supply
`MOTION_VIDEO_SHA256` (original video, from its private receipt) and
`MOTION_RETARGET_REVISION` (40-hex converter commit). The worker hashes the CSV,
not a video it hasn't received. This boundary matches
[NJU video2motion](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7bbdba68468c050ef100af02d752ca238e/tools/video2motion/g1_model.py).
That pipeline's GVHMR → GMR, joint clipping and foot grounding are useful
alternatives for travel. It is **not invoked here**: CUDA, [GVHMR project
registration](https://github.com/zju3dv/GVHMR/blob/main/LICENSE), SMPL-X terms
and separate compute/data approval need review first.
[ProtoMotions](https://github.com/NVlabs/ProtoMotions/blob/main/data/scripts/convert_g1_csv_to_proto.py)
documents another BONES converter, and [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced/blob/main/src/supermimic/data/motion_convert.py)
has a vectorized CPU implementation. Their `.motion` / body-state NPZ outputs
aren't this pin's packed root-and-joint format. Don't substitute them silently.

To inspect an approved result, keep the [existing cache-first native
viewer](README.md#replay-m0-locally) unchanged. Set `REPLAY_MOTION` to
`$JOB/library/packed` and `REPLAY_RUN_DIR` to an already complete authorized
local run. Don't start replay during preprocessing. Before scaling, visually check
left/right mapping, foot sliding through stance, sole height and discontinuities
against the source. Loader tests alone do not validate motion quality.

## Separate host publication, only after approval

Use a clean host environment with `numpy`, `scipy`, `infra/requirements.txt`
and `hf-xet==1.8.2`. `plan` is local and requires no token. Use the exact final
path component printed by that plan for both subsequent commands. Only after
authorization inject bucket-scoped `HF_TOKEN` securely on the host, **not**
in `.env`, argv, a saved login or a pod. Keep all logs private.

```bash
python infra/publish_library.py plan "$JOB/library"
# After reviewing the plan and obtaining permission, set VERSION to its last component.
python infra/publish_library.py publish "$JOB/library" --version "$VERSION"
python infra/publish_library.py verify "$JOB/library" --version "$VERSION"
```

Only private `bwscampus/supermimic/library/<source>/v-<nonce>-<manifest-sha256>/`.
The publisher snapshots exactly 12 files, revalidates them, refuses existing or
partial versions, adds data first, checks remote sizes and Xet hashes, writes
`manifest.sha256` last, then verifies the full tree. **One writer per version**:
the Hub SDK has no atomic create-if-absent for a prefix. Use a fresh random plan
for each new library and never share a plan across writers. On a timeout,
partial listing or conflict, stop; use read-only `verify` after consistency
catches up. No automated retry, deletion, repair or overwrite.

## RunPod CPU pilot design (not a launcher)

1. Get separate approval for inputs, cost ceiling and time window. Check a Secure
   CPU flavor (initial candidate 8 vCPU / 32 GiB, **not** measured sizing), disk
   price and independent termination deadline. Keep `RUNPOD_API_KEY` on the
   launcher only. Estimate the ceiling from **all** billed time, including
   provisioning and recovery, times the quoted hourly rate plus storage.
2. Host creates one ephemeral CPU job, no network volume or reusable credentials.
   Record its new ID immediately. Arm an independent watchdog before staging.
   Stage only authorized inputs over authenticated transport; verify trusted
   source digests first. Pass an explicit non-secret job config. Set
   `MOTION_CPU_FLAVOR` for the receipt, `MOTION_VCPUS` and `MOTION_RAM_GIB` for
   visible resource checks (not cgroup guarantees), `MOTION_WORKERS=1`,
   `MOTION_TIMEOUT_SECONDS` ≤ 3600, and a measured `MOTION_SCRATCH_GIB`.
3. Run the same one-shot command. The parent limits the process group, samples
   job-directory bytes every 100 ms, and records elapsed and child CPU seconds,
   child peak RSS, counts and status. Sampling can miss spikes; RSS is not
   simultaneous process-tree memory. Account separately for staged input,
   dependencies, transfer caches and OS headroom. Use provider/cgroup hard
   bounds. Recover the private job on the host; reverify before publication.
4. Host `finally` on success, timeout or any error: **terminate that new pod**
   and independently verify deletion. A local timeout does not stop billing.
   Record actual charges and timings. Publish and verify separately on the host
   after release, only when authorized. Keep the watchdog until confirmed gone.
   No pod creation or teardown is automated by the offline worker.
5. Before any larger run, record measured CPU, RAM, disk peaks and durations at
   increasing bounded samples. Do not infer full-archive costs from compression
   ratio or assume the in-memory packer scales. Require a separate sizing review.
