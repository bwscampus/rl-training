# SuperMimic in g1-training: reproduction and deployment spec

Status: spec only, no code. This is the second revision. The authors released their code, so g1-training now
builds on it instead of reimplementing the paper.

- Paper: Liao, Shao, Long, Zakka, Horowitz, Abbeel, Sreenath, *SuperMimic: Scaling Humanoid Whole-Body Control
  with One Differentiable World Model*, CoRL 2026, arXiv 2610.28480v3 (19 Nov 2026).
- Code: https://github.com/HybridRobotics/supermimic at 5fb92297ab4fe3d86629d9f0c635334791bb0d5f (2026-11-21),
  Apache-2.0. Cited below as `SM:path:line` (paths under `src/supermimic/`).
- Its simulator framework: https://github.com/HybridRobotics/mjlab_research at
  379c55e88b1dec73f93943e524a879b2ebbf45c5 (2026-11-20), public, Apache-2.0. Cited below as `MR:path:line`
  (paths under `src/mjlab/`).

Goal (Alex, 2026-12-09): train custom G1 whole-body policies on one rented GPU and run them through g1-lab.

Decided (Alex, 2026-12-09):
- Training runs on a **rented cloud GPU**.
- BONES-SEED is used under the **Academic User** terms.

Still open (§7): which GPU provider, and which storage.

Markers: **[A]** is an assumption this spec makes. **[Q]** is an open question that is still real after
reading the code.

## 0. Summary

SuperMimic trains **one** goal-conditioned tracker over a whole motion library: 129,514 BONES-SEED clips,
264.56 h (paper §3.1, §4.1, App. E). One loop repeats three phases (paper Fig. 2, Alg. A.1):

1. The policy, with action noise, steps 4096 MuJoCo Warp envs and logs transitions to a FIFO buffer.
2. A deterministic MLP world model is fit to 8-step autoregressive windows from the buffer.
3. The actor is trained by BPTT through H=32 imagined steps from buffer states, and a privileged critic
   bootstraps the return.

Results: 3 h on one H100 passes SONIC's return with 25 failed motions, and 9.8 h on two H100s fails none.
The policy runs on a real G1.

The released code implements all of this as two mjlab tasks, `SuperMimic-GenCoord-G1` (the paper's) and
`SuperMimic-MaxCoord-G1` (per-body coordinates, a ControlVAE-style alternative the paper does not report).
It runs `train.py` and `play.py` against wandb. **g1t becomes a thin layer around it** (§3):

- data preparation (BONES-SEED to mjlab npz, the App. E filters)
- train and eval wrappers (including the App. F failure benchmark, which upstream lacks)
- ONNX export into g1-lab's policy folder
- sim-to-sim on g1-lab's twin
- the storage sync and the GPU-box bootstrap

## 1. The method, as the code implements it

### 1.1 Gaps from revision 1, closed by the code

| Revision-1 gap | Answer in the code | Citation |
|---|---|---|
| World-model state s | GenCoord rep state = [z(1), g_b(3), v_b(3), ω_b(3), q(29), q̇(29)], 68 dims. It is heading- and xy-invariant. The aux state [root_pos(3), root_quat(4)] is carried alongside, not predicted | SM:representations.py:453-460, 486-487 |
| What the network predicts | Velocity-level deltas [Δv_b, Δω_b, Δq̇] (35 dims) in the current root frame. q and the root pose are integrated **analytically** (semi-implicit, weighted by substep_coeff = (dec+1)/(2·dec)), and z and g_b are derived. Every prediction is therefore kinematically consistent | SM:representations.py:473, 489-538, 86-88 |
| Normalization and architecture | Running mean/std normalizers on the state and the processed action (action·scale+offset). The MLP is (Linear→LayerNorm→GELU)×3 at 2048, then Linear. The input is [norm state, norm action, sim context] | SM:models.py:31-43, 73-98 |
| Which heads are learned | **Only the dynamics.** The reward is analytic: the BeyondMimic tracking reward from FK of the predicted state. Termination is analytic and soft: sigmoid((max(height_err/0.25, tilt_err/0.8) − 1)/0.05). The observation is synthesized from the state. The code has no BCE or reward-regression term | SM:representations.py:410-440; SM:envs/world_model_env.py:132-151; SM:runners/supermimic_runner.py:62 |
| World-model loss and "nominal error" | Squared error per channel group, each divided by a nominal error. Root position 0.01 m, root orientation 0.02 rad (as 0.5‖ΔR‖²_F), joint position 0.1 rad, joint velocity 3.14 rad/s. This is also Fig. 3c's normalization | SM:learners/wm_learner.py:25-43, 177; SM:representations.py:147-154 |
| What one "iteration" is | One parallel env step of all envs (SM:runners/supermimic_runner.py:600-601). The training updates per iteration are num_envs/(wm.num_batches·wm.batch_size·wm.horizon)·replay_ratio = 4096/(10·2048·8)·16 = **0.4**, which is Table A.5's UTD. So 320k iterations ≈ 1.31 B sim steps and ≈ 128k updates | SM:runners/supermimic_runner.py:583-603, 66; SM:learners/wm_learner.py:27-29 |
| Goal format | 10 future frames at **stride 5** (0.1 s apart, 0.9 s lookahead). Each frame holds the reference [q(29), q̇(29)], plus the reference anchor's rot6d relative to the robot root (10×6), giving the actor 640 dims. The world model and critic also get the anchor position relative to the root (10×3). The deployed actor drops it | SM:representations.py:95-106, 141-144, 173-234; SM:tasks/env_cfgs.py:145-159 |
| Anchor body | The pelvis (mjlab's G1 tracking uses torso_link) | SM:tasks/env_cfgs.py:166 |
| Actor observation | [projected gravity(3), IMU ω(3), q−q⁰ with encoder bias(29), q̇(29), last action(29)], 93 dims. Noise half-widths are 0.05, 0.2, 0.01, 0.5 and 0, added in one place for both sim and imagination | SM:tasks/env_cfgs.py:125-142; SM:representations.py:114-120, 341-344 |
| PD gains and α | mjlab G1: kp = I_reflected·ω², kd = 2·ζ·I·ω, with ω = 2π·10 Hz and ζ = 2. α = 0.25·τ_max/kp. That gives hip pitch/yaw and waist yaw 40.2/2.56 (α 0.548); hip roll and knee 99.1/6.31 (0.351); shoulders, elbow and wrist roll 14.3/0.91 (0.439); wrist pitch/yaw 16.8/1.07 (0.075); ankles and waist roll/pitch 28.5/1.81 (0.439) | MR:asset_zoo/robots/unitree_g1/g1_constants.py:91-118, 125-178, 253-262, 288 |
| Default pose q⁰ | KNEES_BENT keyframe (hip pitch −0.312, knee 0.669, ankle −0.363, elbow 0.6, shoulders 0.2/±0.2) | MR:asset_zoo/robots/unitree_g1/g1_constants.py:198-210, 273 |
| Tracked bodies | mjlab G1 tracking's 14 bodies | MR:tasks/tracking/config/g1/env_cfgs.py (motion_cmd.body_names) |
| Domain randomization and sim context | Foot friction U[0.3,1.2] (shared across foot geoms), torso CoM offset, encoder bias U[±0.01]. All other mjlab events are removed, pushes included. ξ is these values, normalized, and is fed to the dynamics and the critic | SM:tasks/env_cfgs.py:187-191; MR:tasks/tracking/tracking_env_cfg.py:178-200; SM:sim_context.py:58-153 |
| Reward changes | Self-collision term removed, joint-limit weight −2, end-effector termination removed | SM:tasks/env_cfgs.py:193-198 |
| Critic input | [rep_state, wm_goal, ξ], privileged. Its bootstrap is clamped to v_max = max_step_reward/(1−γ) | SM:envs/world_model_env.py:129; SM:learners/policy_learner.py:163-171 |
| Sim timing | 5 ms physics, decimation 4 (50 Hz control) | MR:tasks/tracking/tracking_env_cfg.py:309-314 |
| Reset sampling | Return-based: γ 0.99, 20-step windows, memory 256, steepness 25, 50% explore, 10% keep. The bins are **0.2 s** in the code, against 1 s in the paper | SM:runners/reset_sampling.py:18-32; MR:tasks/tracking/mdp/commands.py:213 |
| Buffer history for imagination | Imagined rollouts warm-start the past sensor frames from the buffer | SM:envs/world_model_env.py:175, 186 (sample_start) |

### 1.2 The release does not run the paper's config by default

The defaults in `SuperMimicRunnerCfg` (SM:runners/supermimic_runner.py:51-86) and the learner configs differ
from Table A.5. A g1t run config has to set them explicitly.

| Setting | Code default | Paper / deployable | What g1t passes |
|---|---|---|---|
| actor_obs | "rep_state": the actor sees the true sim state, which is **not deployable** | proprio (Table A.1) | `--runner.actor-obs proprio` |
| history_length | 1 | 10 (App. A) | `--runner.history-length 10`. Only allowed together with proprio (SM:runners/supermimic_runner.py:119-122) |
| max_iterations | 1,000,000 | 320,000 (Table A.5) | `--runner.max-iterations 320000` |
| LR schedule | none (constant 2e-4) | cosine to 0.03× over 250k | **[Q]** not in the release. Either run constant, or add the schedule upstream as a PR |
| Optimizer | **Muon** on the hidden Linear weights, fused Adam on the rest (SM:learners/learner_utils.py:13-36) | Adam (Table A.5) | Use the code. Muon needs torch ≥ 2.9, and the lock pins 2.15.0 |
| World-model precision | bf16 autocast (SM:models.py:96) | TF32 (Fig. 5) | Use the code |
| Policy learner | ActorCritic (γ 0.99, λ 0.95, β₂ 0.95, clips 1.0 / 0.1) is the default. BPTT-only has γ 1.0 | as the paper | the default |
| Motion source | a wandb registry, `supermimic/wandb-registry-motions/lafan_run1_subject5` (SM:scripts/train.py:30), in the **authors'** org | — | `--motion-file <packed dir or glob>` (SM:scripts/train.py:61-70) |

**[Q] Q1. Which exact flags produced the paper's runs.** The repo has no preset for them. Ask in an issue on
HybridRobotics/supermimic (it is public). Until then, the table above is our reconstruction.

### 1.3 Gaps that are still real

1. **The App. E filters and the BONES-SEED converter.** Neither repo mentions BONES-SEED. mjlab's
   `csv_to_npz` reads Unitree's LAFAN CSV layout: base position(3), base quaternion xyzw(4), 29 joints, at
   30 fps by default (MR:scripts/csv_to_npz.py:45-70, 163-167). **[Q]** BONES-SEED's g1/csv column layout and
   frame rate (the dataset card says 120 fps). **[Q]** The full keyword list of the name filter (paper App. E
   names only examples) and the gate thresholds of the "floating feet" rule. These go into g1t (§3.2).
2. **The App. F failure benchmark.** `scripts/benchmark.py` measures speed only (SM:scripts/benchmark.py:1),
   and `play.py` is a viewer (SM:scripts/play.py). g1t eval implements App. F: every clip from frame 0, friction
   1.0, no DR or noise, failure = the training termination, and counts per Table A.8 group.
3. **LR schedule and paper flags** (§1.2).
4. **Deploying a windowed goal.** The exported ONNX takes (obs, time_step) and returns the action plus the
   reference at frame t. The clip is baked into the graph (SM:runners/exporter.py:110-163). But obs must
   already contain the 10-frame stride-5 goal window and the anchor rot6d relative to the robot root
   (SM:runners/exporter.py:215-236), so the deployer has to build the window itself from the clip.
   **[Q]** Whether HybridRobotics/motion_tracking_controller (ROS 2, last commit 2026-08-18, before the
   release) supports this layout. Assume it does not. g1-lab builds the goal itself (§4.2).
5. **The real-robot path the authors used** (latency, yaw alignment of the reference, start-up) is not in the
   release. Assume BeyondMimic's: align the reference's yaw to the robot's at the start, zero action history,
   and start at the clip's first frame.
6. **Generalization.** The paper's benchmark is the training set (App. F.2). Tracking clips outside the library
   is unmeasured. This matters for "custom" motions (M5).

## 2. Dependencies

| Dependency | Pin | Licence | Role |
|---|---|---|---|
| HybridRobotics/supermimic | 5fb92297ab4fe3d86629d9f0c635334791bb0d5f | Apache-2.0 | the algorithm, the tasks, train/play, the ONNX exporter |
| HybridRobotics/mjlab_research | 379c55e88b1dec73f93943e524a879b2ebbf45c5 | Apache-2.0, public, not a GitHub fork | the env framework, the G1 asset, the tracking MDP, csv_to_npz, pack_motions |
| mujoco-warp | 4.0.1 (uv.lock) | Apache-2.0 | the simulator (paper §4) |
| torch | 2.15.0 (uv.lock) | BSD-3 | training (Muon needs ≥ 2.9) |
| rsl-rl-lib, wandb, onnx | 5.5.2, 0.24.2, 1.20.1 (uv.lock) | BSD-3, MIT, Apache-2.0 | normalizers, logging and checkpoints, export |
| Python | **3.13 only** (`requires-python = ">=3.13,<3.14"`) | — | g1-lab (>=3.10) and g1-training (>=3.10) both install into it |
| BONES-SEED (huggingface bones-studio/seed) | a dataset manifest hash recorded per run | BONES-SEED Dataset License, **Academic User** (§2.2) | the full library |
| LAFAN1, Unitree's G1 retarget (HF lvhaidong/LAFAN1_Retargeting_Dataset) | manifest hash | CC BY-NC-ND 4.0 | M0's library: 40 clips, 2.45 h, already in csv_to_npz's format |
| GMR (General Motion Retargeting) | later | MIT | retargets Alex's own clips (M5) |

### 2.1 What mjlab_research changes compared with mjlab

mjlab_research is mujocolab/mjlab at **55182f0** ("Score tracking body velocities relative to the anchor heading
(#1274)", 2026-11-19) plus three commits by Qiayuan Liao, 2026-11-20 (+1158/−359 lines over 20 files). Upstream
mjlab has added 4 commits since.

1. **4524fe2 "Load multi-clip motions and compute tracked bodies with forward kinematics."** `MotionLoader` takes a
   file, a glob or a packed directory of clips (`motion_ends` marks clip boundaries). Body poses come from a
   new `utils/forward_kinematics.py` at load time instead of being stored, so a packed clip holds only root
   pose and velocities, q and q̇: 71 floats per frame (MR:tasks/tracking/mdp/commands.py:40-46). Also adds
   `scripts/pack_motions.py` and rewrites `csv_to_npz.py`. Each episode tracks one clip and times out at its
   last frame. A multi-clip ONNX holds no motion.
2. **2cf7313 "Sample resets from an external distribution in 0.2 s bins."** Adds
   `sampling_mode="external"` and `set_sampling_distribution`, which SuperMimic's ReturnSampler drives
   (SM:scripts/train.py:81-83; MR:tasks/tracking/mdp/commands.py:213, 404-426).
3. **379c55e "Add ghost entities and ghost bodies to the debug visualizers."** Viewer only.

**[A]** Pin mjlab_research, not mjlab: supermimic's `pyproject.toml` resolves `mjlab` from
`../mjlab_research` (`[tool.uv.sources]`). Watch for these changes landing in mjlab upstream and switch
when they do.

How to pin: use **sibling checkouts at fixed SHAs**, recorded in `g1-training/upstream.json`
(`{"supermimic": {"url", "sha"}, "mjlab_research": {"url", "sha"}}`). The bootstrap (§3.4) clones them
next to rl-training and g1-lab. Why not the alternatives:
- Git submodules would put them inside rl-training, while supermimic expects mjlab_research as its sibling.
- A pip git dependency would bypass upstream's uv.lock.
- g1-lab is already a sibling checkout, so this matches g1-training's existing rule.

Bumping a pin is a PR that changes upstream.json and re-runs M0's acceptance.

### 2.2 Data licence (BONES-SEED, Academic User)

- **Academic User** means the licence covers non-commercial scientific research by a non-profit academic
  institution, "intended to be and subsequently made publicly available". **[Q] Q2.** Confirm the work will be
  published openly.
- Results (trained models) are the licensee's, **provided the raw data cannot be extracted from them**. An
  ONNX file with a baked reference clip contains raw motion data (SM:runners/exporter.py:157-162), so it counts
  as data and not as a Result.
- The licence also forbids redistribution, **public mirrors or forks**, re-identification of actors, and
  high-risk use. Attribution is required: "Motion Data by Bones Studio".
- **rl-training is a public repo.** Never commit any of these to it, or put them anywhere public:
  - BONES-SEED files, converted npz/npy, or packed directories
  - ONNX files with a baked clip (`policy.onnx`) or reference clips (`motion.npz`) from a policy folder
  - wandb runs that log motion artifacts to a **public** project
  - **[A]** a CI check that fails on any `.npz/.npy/.csv/.onnx` over 100 kB
  - **[A]** **The ignore list**, the same in rl-training's `.gitignore` and in g1-lab's (added by the §4 g1-lab
    PR): `/data/`, `/policies/*/motion.npz` and `/policies/*/policy.onnx`. All three are anchored at the repo root
    (a guard against a misplaced `$G1T_DATA` or a pulled policy folder), so directories named `data` deeper in the
    tree and ONNX files elsewhere (g1-lab's walker assets, for example) are unaffected
  - Policy folders live under `$G1T_DATA`, outside any git tree. **Of a policy folder, only `policy.json` may
    be committed**: it holds gains, layouts and provenance, and no motion data
- LAFAN1 (CC BY-NC-ND) is non-commercial with no derivatives. Retargets and converted clips are derivatives,
  so they get the same private storage.

## 3. g1t: a thin layer

g1t never reimplements the algorithm. Its GPU-side modules import `supermimic` and `mjlab` and run only in
upstream's uv environment on the GPU box. The CPU-side modules and CI stay as they are (`pytest -m "not twin"`,
plus a new `gpu` marker that is skipped on CPU). New `COMMANDS` entries, settings in JSON files, no new flags
beyond the arguments:

| Command | What it does | Runs on |
|---|---|---|
| `g1t data bones` or `g1t data lafan` | Download (HF_TOKEN) → convert to csv_to_npz's layout (map BONES-SEED columns, xyzw quaternion, resample 120 → 50 Hz via `input_fps`) → `csv_to_npz` per clip → App. E name and feasibility filters → `pack_motions` → a manifest (clip list, counts per filter stage, sha256) | GPU box. **[A]** CPU MuJoCo works for the FK, but a box has more cores |
| `g1t train CONFIG` | Read `configs/supermimic/<name>.json` (task id, the §1.2 overrides, num_envs, motion set, wandb project), check that upstream.json's SHAs are checked out, then exec upstream `src/supermimic/scripts/train.py` with `--motion-file` pointing at the local packed set. Checkpoints go to wandb (upstream's own path, SM:runners/supermimic_runner.py:650-677) | GPU |
| `g1t eval RUN [SET]` | App. F benchmark on a wandb run (world_model.pt, actor.pt): normalized return, failures per group, a JSON report | GPU |
| `g1t export RUN CLIP...` | For each clip, build the env with that one clip and call upstream `export_actor_as_onnx`. This is needed because multi-library runs above 15k frames skip export (SM:runners/supermimic_runner.py:665-669). Writes g1-lab's policy folder (§4.1) and checks torch against onnxruntime to 1e-5 | GPU or CPU |
| `g1t sync push PATH` or `g1t sync pull PATH` | One storage interface (§3.3) for motion sets and policy folders | any |
| `g1t bench SUITE` (existing) | Now also runs policy routines on g1-lab's twin (M3) | CPU |

### 3.1 Run configs (files, not flags)

Under `g1-training/configs/supermimic/`:
- `m0_lafan1.json`
- `m2_bones_full.json`
- `m2_bones_full_2gpu.json`

Each fixes: task `SuperMimic-GenCoord-G1`; `actor_obs` proprio; `history_length` 10; `max_iterations`;
`num_envs` 4096; the motion set name and its manifest hash; the wandb project (**private**).

### 3.2 Data layout

Local: `$G1T_DATA` (from `.env`, never inside the repo).

Remote: `motions/<set>/<manifest-sha>/packed/` and `policies/<name>/<version>/`.

Size: a packed BONES-SEED set at 50 Hz is about 47.6 M frames × 71 float32 ≈ **13.5 GB** (MR:tasks/tracking/mdp/commands.py:40-46).
The raw G1 CSVs are smaller than the 114 GB full HF dataset (BVH included). **[Q]** Measure the exact size at M1.

### 3.3 Storage: one interface, provider still open (§7)

`g1t/storage.py` defines `Store` with `put(local, key)`, `get(key, local)`, `ls(prefix)` and `exists(key)`.
The backend is chosen by `G1T_STORE` in `.env`:
- `s3`: any S3-compatible endpoint (R2, AWS S3, GCS interop, Backblaze) through boto3, with
  `G1T_S3_ENDPOINT`, `G1T_S3_BUCKET`, `G1T_S3_ACCESS_KEY_ID` and `G1T_S3_SECRET_ACCESS_KEY`.
- `git-lfs`: a private repo.

Checkpoints stay on wandb whatever the store is, because upstream reads and writes them there (`WANDB_API_KEY`,
`WANDB_ENTITY`).

Options, for about 15 GB of motion sets plus policies, pulled fresh by every rented box (say 20 boxes/month ≈ 300 GB
egress):

| Option | Storage | Egress | ≈ $/month here | Integration effort | Notes |
|---|---|---|---|---|---|
| **Cloudflare R2** + wandb | $0.0185/GB-mo (10 GB free) | free | **≈ $0.30** | low: S3 API, boto3 | No egress fees, and boxes pull fresh every time. An R2 price change is announced for 2027 (Cloudflare changelog, 2026-12-08) |
| AWS S3 + wandb | ~$0.023/GB-mo | ~$0.09/GB to the internet | ≈ $27 | low: same backend | Egress dominates. Cheaper only if the GPUs also run in AWS |
| GCS + wandb | ~$0.02/GB-mo | ~$0.12/GB | ≈ $36 | low: S3 interop or gcsfs | as S3 |
| Private GitHub repo + LFS | $0.07/GiB-mo (10 GiB free) | $0.0875/GiB (10 GiB free) | ≈ $26 | medium: LFS on every box, repo size | Billing scales with every box download, and it mixes data with code |
| wandb artifacts only | depends on the wandb plan | wandb's | **[Q]** plan quota | lowest: already a dependency | Upstream already pulls motions from a registry (SM:scripts/train.py:30). The licence is fine only in a private project |

Recommendation: **R2 for motion sets and policy folders, wandb (a private project) for checkpoints.** It is the
cheapest here and works through the same S3 interface as AWS or GCS, so switching later is a `.env` change.

### 3.4 One box bootstrap, provider swappable

Two scripts:

`g1-training/scripts/box/bootstrap.sh` runs **on** any fresh Ubuntu + CUDA box, provider-agnostic, idempotent:
1. Install uv and git-lfs. Check `nvidia-smi`.
2. Clone rl-training, g1-lab, and supermimic + mjlab_research at the upstream.json SHAs, all as siblings.
3. `uv sync --locked` in supermimic (Python 3.13). Then `uv pip install -e ../g1-lab -e ../rl-training/g1-training[train]`
   into the same venv.
4. Write `.env` from the variables the launcher passes. Never commit or log it.
5. `g1t sync pull motions/<set>`, or `g1t data ...` if the set is missing remotely.
6. A smoke test: 200 iterations of the run config. Upstream's own tests: `uv run pytest` in supermimic.
7. `g1t train CONFIG` in tmux, then `g1t eval`, `g1t export` and `g1t sync push policies/...`.
8. Write a DONE marker with the wandb run path.

`g1-training/scripts/box/launch.py` runs **from** Alex's machine. It is the only provider-specific part, one
small adapter per provider with `create(gpu, image) → host`, `ssh(host)` and `destroy(host)`:
- It creates the box, copies the needed env vars over SSH, runs bootstrap.sh and tails the log.
- It **always destroys the box**: when the DONE marker appears, on failure, and after a hard wall-clock cap
  (`box_max_hours` in the run config). This prevents idle billing.
- Adapters: Lambda (Cloud API, `LAMBDA_API_KEY`), RunPod (REST/GraphQL, `RUNPOD_API_KEY`), and Vast.ai
  (`VAST_API_KEY`). Each is one file.

### 3.5 GPU provider options (open, §7)

Prices are on-demand list prices for 1× H100 SXM 80 GB, as indexed on 2026-12-09. Check them at order time.

| Provider | $/H100-h | ≈ cost to M2 (~25 GPU-h, §5) | Integration | Notes |
|---|---|---|---|---|
| Lambda | ~$4.7–5.0 (1× slightly above the 4× $4.69) | ~$120 | easy: Cloud API, Ubuntu + CUDA images, per-minute billing | The paper's numbers are measured on it (paper §4), so timings compare directly. 1× H100 is sometimes sold out |
| RunPod Secure Cloud | ~$4.39 | ~$110 | easy: API, Docker images | Per-second billing. Pod disks are ephemeral, which suits the pull-fresh design |
| RunPod Community Cloud | ~$2.69 | ~$67 | easy | Hosts are less reliable |
| Vast.ai | from $1.73 (typical ~$3.40) | ~$45–85 | medium: marketplace, host quality varies, interruptible offers | Cheapest. Wall-clock is less comparable with the paper |

Recommendation: **RunPod Secure Cloud** as the default (cheaper than Lambda, reliable, simple API). Use Lambda
when a run must match the paper's hardware exactly.

## 4. Integration with g1-lab (unchanged in substance; g1-lab PRs, not part of this spec)

Today g1-lab never drives the legs: rt/arm_sdk only, and the twin **ignores rt/lowcmd** (g1-lab
g1/twin/bridge.py). Every item below is a separate g1-lab PR that has to land before M3.

### 4.1 Policy folder (produced by `g1t export`, read by g1-lab)

```
policies/<name>/
  policy.json    schema version; upstream SHAs; wandb run path; joint order (DDS names); kp, kd, α, q⁰ per joint
                 (from the ONNX metadata of mjlab's get_base_metadata, MR:rl/exporter_utils.py:90-104); control_dt 0.02;
                 obs terms and history (10); goal layout (10 frames, stride 5, [q, q̇] + anchor rot6d);
                 anchor body (pelvis); modes; data licence and attribution
  policy.onnx    STORE ONLY (it bakes the clip, §2.2). Upstream's export, opset 18 (SM:runners/exporter.py:49): (obs, time_step) -> (actions, joint_pos,
                 joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w); normalizers inside
  motion.npz     STORE ONLY. The clip at 50 Hz in DDS order, for the goal window
```

`g1t export` writes the folder under `$G1T_DATA/policies/` and pushes it to the store. A machine that runs
g1-lab pulls it with `g1t sync pull` into `$G1T_DATA/policies/`, **outside every git tree**. g1-lab reads the
folder from there through a path setting in `.env` (part of the §4 g1-lab PR). That PR also adds §2.2's
ignore list to g1-lab's `.gitignore` as a second guard. Only `policy.json` may be committed (§2.2).

### 4.2 How `g1 run` steps a policy (proposed)

No new flags. NAME resolves to a *policy routine*: a routine.json whose `policy` track names a policy folder
and a clip. Each 50 Hz tick in RobotEnv:
1. Poll rt/lowstate (the ArmSdk KeepLast-1 reader). From it take q, q̇, the pelvis IMU quaternion (projected
   gravity, and root orientation for the goal) and the gyro.
2. Build the actor obs exactly as SM:tasks/env_cfgs.py:125-142 does, in term-major history order
   (SM:representations.py:123-138), and the goal window as SM:representations.py:173-234 does. At start, align the
   reference's yaw to the robot's (§1.3 item 5).
3. onnxruntime on the CPU, one thread (g1-lab already uses it for the walker). q_sp = α·a + q⁰.
4. LowCmd_ to rt/lowcmd for 29 motors: q_sp, kp and kd from policy.json, dq 0, tau 0, with CRC.
5. The whole clip is first played through the dry-run monitor (g1-lab's rule).

Golden test: g1-lab's obs and goal builders, fed a recorded mjlab rollout, reproduce mjlab's obs to 1e-5.

### 4.3 The twin

- A **released** state after motion_switcher ReleaseMode (1003, which the twin already answers). In it, rt/lowcmd's
  per-motor q/kp/kd/tau drive all 29 joints through the existing PD and torque clip at 500 Hz. New numbers become
  `twin_*` limits.
- The Evaluator scores tracking (body position error, the App. A termination, falls) into the Summary.
- **Model gap:** the twin's unitree_mujoco g1_29dof has torque motors and a uniform armature of 0.01 with
  damping 0.05 and frictionloss 0.2. mjlab's G1 uses per-actuator reflected inertia (0.0036–0.025) and an ankle
  coupling tendon (mjlab #1367, in the base). M3 measures the gap. Changing the twin is §7 Q4.

### 4.4 Safety (proposed g1-lab rules)

- Modes:
  - **Gantry** first: arms and leg swing while hanging.
  - Then **standing**, with a spotter and the rope slack.
  - Flips, rolls and floor work are not allowed on the robot until Alex lifts that.
- Entering control: FSM 200, a held stand, ReleaseMode, a 2 s lowcmd blend from the measured pose to q⁰ at the
  policy's gains, then the policy from clip frame 0 with a zero action history.
- Host-side checks every tick, as limits in g1-lab's configs/limits.json:
  - joint range minus margin
  - joint velocity
  - estimated torque kp(q_sp−q)−kd·q̇ against each joint's effort limit (MR:asset_zoo/robots/unitree_g1/g1_constants.py:91-178):
    - 88 N·m: hip pitch/yaw, waist yaw
    - 139 N·m: hip roll, knee
    - 25 N·m: shoulders, elbow, wrist roll
    - 5 N·m: wrist pitch/yaw
    - 50 N·m: ankles, waist roll/pitch (2 × 25)
  - the App. A tilt/height proxy

  Any trip means **damping**: kp 0, kd = damp, then the onboard Damp FSM.
- **Ctrl-C changes meaning for policy runs.** The arm_sdk safe return assumes Unitree's controller holds the
  legs. **[A]** Ctrl-C instead blends the goal to a stand frame over 1 s, holds a lowcmd stand, then re-engages
  the onboard controller. **[Q]** Re-entering "ai" mode while standing is untested. If that fails, damp.
  L2+B stays the emergency stop. This needs Alex's sign-off (§7 Q5).
- Every SDK return code goes through envs/sdk.call. A failed ReleaseMode aborts before any lowcmd is sent.
- Inference runs on the Jetson for M4. Its latency and jitter are measured in the first gantry step.

## 5. Compute

The paper's costs are for 1–2× H100 SXM 80 GB (paper §4). The table assumes the same GPU.

| Milestone | GPU | Wall-clock per run | Runs | GPU-h |
|---|---|---|---|---|
| M0 upstream on LAFAN1 (smoke + 40 clips) | 1× H100 | 0.3 h smoke, 1.2–2 h full | 1 + 2–3 | ~6 |
| M1 BONES-SEED data pipeline | 1× any GPU, or a CPU box | 1–3 h | 1–2 | ~4 |
| M2 full library (3 h) + App. F eval | 1× H100 | 3 h + ~1 h eval | 2–3 | ~12 |
| M2b zero failures (optional) | 2× H100 | 9.8 h | 1 | ~20 |
| M3 export + twin sim-to-sim | CPU (laptop/Capy) | — | — | 0 |
| M5 custom clips, fine-tunes | 1× H100 | 0.5–3 h | as needed | ~5–10 |
| **Total to M2 (without M2b)** | | | | **~25 H100-h** |
| **With M2b and M5** | | | | **~50 H100-h** |

At $2.7–5/h that is **≈ $70–125 to M2** and **≈ $135–250 in all**, plus storage (§3.3, <$1/month on R2).

Revision 1 estimated 60–80 GPU-hours. The new figure is lower because nothing is reimplemented and debugged
on a GPU.

## 6. Milestones, smallest first

Each milestone ends with a PR in rl-training (g1-lab PRs only at M3/M4), its numbers in the PR body, and
`pytest` green on CPU.

**M0. Upstream on a small clip set, reproducing a paper number.** Bootstrap a rented box, LAFAN1 through
`g1t data lafan`, then upstream `train.py SuperMimic-GenCoord-G1` with the §1.2 overrides.
*Acceptance:*
- A smoke run on one clip (run1_subject5, the upstream default) learns without NaNs in 15 min, and upstream's
  pytest passes on the box.
- On all 40 clips, the **training return reaches 0.82 within 2 h on one H100**. The paper reports 1.2 h (Fig. 4a/c).
- The online 8-step prediction error stays in the order of Fig. 3c (≈0.01).
- An ONNX exports for one clip and matches torch to 1e-5.
- The box destroys itself at the end.

**M1. The BONES-SEED pipeline.** `g1t data bones`: converter, App. E filters, pack, manifest, store push.
*Acceptance:*
- 142,220 → **129,667 ± 1%** after the name filter → **129,514 ± 1%** after the feasibility filter (Table A.7).
- A 50-clip visual spot check in upstream's viewer.
- The manifest hash is recorded.
- Nothing from the data is in git (the CI size check).

**M2. Full library.** `configs/supermimic/m2_bones_full.json`, 3 h on one H100, then `g1t eval`.
*Acceptance:*
- App. F normalized return **≥ 0.88** (paper > 0.90).
- **≤ 75 failed motions** (paper 25), reported per Table A.8 group.
- Stretch: ≤ 25, or 0 after M2b.

**M3. Sim-to-sim in g1-lab's twin.** Needs the §4 g1-lab PRs. Export 20 clips (walks, turns, gestures, a squat,
a small jump; no flips, rolls or floor work) and run them as policy routines in `g1t bench` on the twin.
*Acceptance:*
- Standing mode: no falls, and mean body position error ≤ 0.10 m.
- Every clip that passes in mjlab but fails in the twin is listed with its cause (gains, armature, model).
- The gantry suite passes with no limit trip.
- The golden obs test (§4.2) passes.

**M4. The real robot.** In order: gantry, an upper-body clip, an in-place standing clip, a walk, then dynamic
clips, one step at a time with Alex present.
*Acceptance (per step):*
- No host-side limit trip and no fall.
- `g1t trace compare` gives the twin-vs-robot gap.
- The robot's tracking error is ≤ 1.5× the twin's.
- Every run is recorded.

**M5. Custom motions.** Alex's clips, retargeted with GMR, are scored zero-shot by the M2 policy. If that is not
enough, add them to the library and fine-tune from the M2 checkpoint (`wandb_run_path` in the runner cfg).
*Acceptance:* a custom clip passes M3's criteria. A fine-tune takes ≤ 1 H100-h.

The velocity interface (paper App. B, G; `TasksCfg.velocity`, SM:tasks/task_spec.py:182-199) is out of scope
until after M4.

## 7. Risks and open decisions

### Risks

1. **The paper's exact config is not in the release** (§1.2). Mitigation: M0's acceptance is the check. Ask
   upstream (Q1).
2. **Upstream churn.** supermimic depends on a research fork of mjlab and Python 3.13. Mitigation: pinned SHAs, a
   bump only through M0's acceptance.
3. **The model gap between mjlab's G1 and g1-lab's twin** (§4.3). The low PD gains make the policy sensitive to
   armature.
4. **Little robustness training:** no pushes and three DR terms (paper Table A.3). Hardware transfer was shown on
   four clips (paper §4.4). Mitigation: gantry first, then motor-strength and latency DR as a flagged departure.
5. **Releasing Unitree's controller** is a new failure mode for g1-lab (§4.4).
6. **A licence breach** through a public repo, a public wandb project or a public policy folder (§2.2).
7. **Generalization** to motions outside the library is unmeasured (§1.3 item 6).
8. **Provider risk:** stock-outs and bad marketplace hosts. Mitigation: the swappable launcher (§3.4).

### Questions for Alex (open decisions)

1. **GPU provider**: RunPod Secure Cloud (recommended), Lambda (the paper's hardware) or Vast.ai (cheapest)?
   The launcher needs that provider's API key.
2. **Storage**: R2 + wandb (recommended), S3/GCS + wandb, private GitHub + LFS, or wandb artifacts only?
   This needs the bucket's keys, plus a **private** wandb entity/project with WANDB_API_KEY.
3. **BONES-SEED Academic terms**: the licence requires the research to be "made publicly available". Will this
   work be published? (This is Q2 in §2.2.)
4. **Twin model**: should g1-lab's twin move to mjlab's G1 model (reflected-inertia armature, ankle coupling) for
   closer sim-to-sim, or keep unitree_mujoco's and accept the gap?
5. **Robot safety sign-off**: may g1-lab release the onboard controller and drive the legs through rt/lowcmd? That
   changes g1-lab's "no low-level leg control until a trained controller exists" rule. If so, on what protocol,
   and which clips are banned?
6. **Which motions first** for "custom policies": dance, gestures or locomotion? This picks M3's 20 clips and M5's.
7. **The Jetson or a laptop** for inference on the robot? (The Jetson is recommended.)
8. **Upstream contact**: may we open issues or PRs on HybridRobotics/supermimic? Examples are asking for the paper's
   run flags (Q1) and upstreaming the LR schedule.
