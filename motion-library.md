# Build a private 50 Hz G1 reference library

These are offline builds, not the training bootstrap. Neither provisions a pod,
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
  The full pass below is a separate command: the pinned packer materializes clips in memory.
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

## Full BONES-SEED G1

Use a separately approved private Linux CPU worker with a clean checkout of this
code, the same pinned CPU mjlab environment as above and **no credentials**.
Do not unpack or convert the full archive on a workstation. Stage immutable
`g1.tar.gz` from the private bucket and `metadata/seed_metadata_v004.csv` from
[bones-studio/seed at 2f59b20](https://huggingface.co/datasets/bones-studio/seed/tree/2f59b2077b9da34dd4e43618e705c7cb962c9a66)
outside Git and the new private job. These commands do not download data.

```bash
umask 077
export MUJOCO_GL=disable CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
PY=/workspace/mjlab_research/.venv/bin/python
RAW=/workspace/input/g1.tar.gz
META=/workspace/input/seed_metadata_v004.csv
JOB=/workspace/bones-full
"$PY" infra/prep_bones_full.py "$RAW" "$META" "$JOB"
"$PY" infra/bones_library.py "$JOB/library" "$META"
```

The worker checks the 23,499,973,647-byte archive SHA-256 before and after
processing and authenticates the 146,411,608-byte CSV via the pinned Git LFS
pointer blob reconstructed from its SHA-256 and size. The catalog must have
142,220 distinct paths (71,088 mirrors) and 124,554,605 source frames. The
worker reads gzip in tar order, never extracts a member path, rejects links,
special files and traversal, and stages a single CSV at a time. Resource guards:
300,000 members, 160 GiB expanded, 16 MiB per file. Unsafe entries abort.
Duplicate, extra, missing or mismatched-length members go to private
`discrepancies.jsonl` and block release. Do not relax a guard on failure.

Use `--resume` on the identical command after interruption, **only** with
the original trusted job and intact local SQLite checkpoint. The worker checks
the input, code, runtime versions and checkpoint identity, rescans gzip and
checks committed IDs and input hashes. It skips their conversion and redoes
the unfinished batch (128 clips) and final assembly. It never overwrites
`library/`. Keep the whole job, including any SQLite journal, for recovery.
Use a private local filesystem with reliable locking, not a network share.
Check disk, quotas, timeout and termination independently: budget for the
compressed source, a ~15 GB checkpoint plus database overhead and a ~15 GB
release, environment, logs and headroom. These are estimates. Only the catalog,
index and a bounded number of clips are in memory. Progress includes new frames,
elapsed seconds, free bytes and peak RSS (`ru_maxrss`, KiB on Linux).

**Release layout (schema 2):**

* `packed/` is the baseline candidate set for training and the separate coverage test.
  `excluded/`, when present, is a second disjoint conventional pack of valid
  filtered clips. Never pass a recursive glob or the release root to the loader.
  No NPZ collection, family grouping, mirror removal, holdout or LAFAN1 mixing.
* `inventory.jsonl` covers every catalog row in archive order. It links the
  source SHA-256, catalog row (1-based, excluding header), category, mirror flag
  and `date__stem` ID to either an invalid reason or a pack, `[start,end)`
  offsets and payload SHA-256 (C-order float32 in `motion_library.WIDTHS` order).
  `reason=null` identifies the original packed set. Invalid CSVs, nonfinite results and invalid
  rotations have no output. Review every reason and unexpected count before
  publishing; malformed input is not an Appendix E exclusion.
* `manifest.json` binds versions, converter hashes, rates, filter profile,
  counts, inventory and both packs; `manifest.sha256` is the last marker.
  The simulator-free verifier requires the same converter files and catalog,
  checks those hashes and reconciles every row, name, exclusive end, 29-joint
  order, finite trajectory and unit rotation, one clip at a time. The implicit
  grid is `t=i/50`, `floor((N-1)*50/120)+1` samples. As in the pilot, use
  named 120 Hz channels, cm and extrinsic xyz degrees → metres, XYZW and
  radians, then pinned `MotionLoader` → WXYZ and velocities on CPU.

`appendix-e-partial-v1` applies the [pilot name examples and body-height
rules](README.md#milestone-1-local-bones-seed-pilot), **after** converting
valid inputs. First reason wins: name, penetration, elevated support.
The paper does not specify every keyword or how to gate upright, standing
height and stationary posture. Do not use both feet >2 cm for 0.5 s by
itself: that could remove jumps. Review this partial profile explicitly or
defer release pending a reviewed new profile. Never tune to 129,514.

Before a full run, measure a separately authorized sample across dates, categories
and durations; interrupt/restart, measure frame rate, scan time, RSS, peak disk,
transfer and verification, and set a separate spend/time ceiling. Before
acceptance inspect samples and round-trip on a sized worker with the pinned
reader: unlike the streaming verifier it eagerly allocates the entire selected
pack **twice** on CPU. The existing training launcher still requires LAFAN1.

### Reviewed BONES-SEED selection

Do not train or measure coverage on the original v004 `packed/`. The [manual
ledger](infra/bones-review-overrides.json) removes **only** original zero-based
packed indices 39948, 40072, 127487, 127660, 127749 and 129557. No inferred
mirror decisions, no approvals from `excluded/`. The reviewed selection has
135,307 clips and 49,861,596 frames at 50 Hz (−6 clips, −4,020 frames).
Original 128246 is reviewed index 128241. Playback still takes original indices.

From the offline preview cache, create a **new** directory outside Git and
the release (or use `--cache` with the directory holding `manifest.json` and
`inventory.jsonl.gz`). This never downloads data or edits the cache. Only the
repository ledger is authoritative, not an old cache copy or editable CSV.

```bash
VIEW="$HOME/supermimic-data/bones-reviewed/29f9ab21e80b"
python infra/reviewed_bones.py select "$VIEW"
```

`selection.json` is the pinned index, **not** a loadable pack. Each entry maps
its dense array position to the original packed index, original `[start,end)`,
reviewed exclusive end and payload hash. The selection digest binds the pinned
release, ledger bytes, ordered identities, offsets and payloads. Overrides must
match the release, tree, index, review ID and `inventory_row_sha256` (SHA-256 of
the UTF-8 bytes of `json.dumps(row, sort_keys=True, ensure_ascii=True,
separators=(",", ":"))`). A policy change needs a new reviewed digest and new
directory. Keep all outputs private.

On an approved staging host only, place just `selection.json` in a fresh
private `$VIEW` outside Git. `$SOURCE` is a separate staged directory holding
the pinned original `packed/` (ten files; `excluded/` is not needed). Allow
~14.2 GB **additional** disk for dense output, plus headroom.

```bash
python infra/reviewed_bones.py build "$VIEW" "$SOURCE" || exit 1
PACK=$(python infra/reviewed_bones.py verify "$VIEW") || exit 1
```

`build` checks the ten source hashes, copies retained ranges from all six
arrays, rebuilds the names and offsets, and verifies before renaming into
`$VIEW/packed`. Run `verify` immediately before **each** consumer and use only
the returned `$PACK` path (Python: `reviewed_bones.verified_pack(view_root)`).
Record the same selection SHA-256 for training and separate coverage.
Verification checks the exact index, names, ends, joints, fps, array layout,
each retained payload and EOF. The stock loader reads every dense frame and
ignores sidecars: never fall back to the original path or shorten only its index.

### Bounded cost benchmark

Append `--benchmark` to **both** full-build commands for a **different,
non-publishable** job. It requires the full pinned inputs and scans all archive
IDs but converts exactly 2,048 inputs before filtering, with no replacements.
Stratify by path date, source-frame quartile (ties at cuts go up) and mirror
flag. Allocate proportionally by largest remainder; break ties and rank paths
within strata by SHA-256 seeded with `bones-seed-cost-v1`. Output order is
archive order. The manifest records the cuts and `[date, band, mirror, population,
selected]` rows, including empty quotas. Measure representation rather than
assuming every rare activity appears. Only selected CSVs are parsed for length.

The benchmark reports converted exclusions but **omits their arrays**. Only
`packed/`, `manifest.json`, `manifest.sha256` and `inventory.jsonl` return;
the build rejects a result over 1,000,000,000 bytes. Each row records monotonic
conversion and serialization ns plus CPU ns for their combined work. This
single-process implementation has no queue. Time the complete command, I/O
and external transfer separately; the scan total includes worker service and
checkpoint commits. The worker rechecks allocation against the full catalog.
After transport, `python infra/bones_library.py PATH --benchmark` can check
the sealed sample offline without the catalog, including stratum counts and
the catalog digest against its pinned pointer. This cannot independently
reconstruct source selection; pass the catalog as the second positional
argument for that. Neither publication path accepts a benchmark.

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
For full BONES-SEED, recover **only** `library/` to a private host, supply
the authenticated v004 catalog separately and append `--catalog "$META"` to
**all three commands**. Allow an additional snapshot of the release in a
private `TMPDIR` plus Xet scratch. Confirm available private storage first.
The publisher snapshots exactly 12 files (full: 13 or 23), revalidates them, refuses existing or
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
