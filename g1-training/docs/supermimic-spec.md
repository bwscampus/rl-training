# SuperMimic reproduction spec (g1-training)

Status: spec only, no code. Paper: Liao, Shao, Long, Zakka, Horowitz, Abbeel, Sreenath, *SuperMimic: Scaling
Humanoid Whole-Body Control with One Differentiable World Model*, CoRL 2026, arXiv 2610.28480v3 (19 Nov 2026),
https://supermimic.github.io. No code has been released. Every number below cites the paper's section, table or
figure. Anything the paper does not give is marked **[A]**, an assumption we make, or **[Q]**, an open question
that has to be settled before or during the milestone named.

Goal (Alex, 2026-12-09): train custom G1 whole-body policies on one GPU and run them through g1-lab.

## 0. What the method is, in one paragraph

SuperMimic trains **one** goal-conditioned tracking controller over a whole motion library (129,514 BONES-SEED
clips, 264.56 h), not one policy per clip (§3.1, §4.1, App. E). One loop repeats three phases (Fig. 2,
Alg. A.1). (1) The policy, with action noise added, runs in MuJoCo Warp and its transitions go into a FIFO
replay buffer. (2) A deterministic, differentiable MLP world model is fit to 8-step autoregressive windows from
that buffer (Eq. 1). (3) With the world model frozen, the policy is trained by BPTT through H=32 imagined steps
that start from buffer states. A critic, trained in the same phase on GAE targets, bootstraps the return past H
(Eqs. 2–3). On one H100 it passes the return of SONIC's released checkpoint in 3 h and fails 25 of 129,514
motions. On two H100s it fails none after 9.8 h. The tracker runs on a real G1 (§4.1, §4.4, App. F). The
Captain's reading is correct. Two additions: the world model is **conditioned on the domain-randomization
context ξ**, and the critic is **privileged** (it sees ŝ, g and ξ), while the actor sees only noisy
proprioception and the goal (§3.2, Table A.4).

## 1. The method as components

### 1.1 Spaces (App. A)

| Item | Definition | Source |
|---|---|---|
| Control rate | 50 Hz (Δt = 0.02 s) | Fig. 5 caption, Table A.6 caption |
| Sim step | 4 substeps of 5 ms per control step (200 Hz physics) | Fig. 5 caption |
| Proprio obs o_t | q − q⁰ (29), q̇ (29), IMU base angular velocity (3), projected gravity (3), previous action (29): **93 dims** | Table A.1 |
| Obs noise η | uniform per dim: ±0.01 rad, ±0.5 rad/s, ±0.2 rad/s, ±0.05, none on the previous action | Table A.1 |
| Actor history | last 10 observations (930 dims) | App. A |
| No base linear velocity, no anchor position | neither is in Table A.1. This matches mjlab's tracking task with has_state_estimation=False | Table A.1 **[A]** that the omission is deliberate |
| Goal g_t (tracking) | K=10 future reference frames | App. A, Table A.4 |
| Action | q_sp = α·a + q⁰. Low PD gains make it a torque proxy (BeyondMimic) | App. A |
| Termination | \|e_p,z\| > 0.25 m (root height vs. reference) or e_tilt > 0.8 (difference of the gravity z-components in the reference and robot pelvis frames, ≈78°). **No** end-effector termination | App. A |
| Sim context ξ | foot friction µ∼U[0.3,1.2]; joint calibration offset Δq⁰∼U[−0.01,0.01] rad; torso CoM offset Δx∼U[±0.025], Δy,Δz∼U[±0.05] m. **No** push perturbations | Table A.3 |

Unspecified:
- **[Q] Contents of one reference frame.** BeyondMimic's goal is reference joint position and velocity
  (58) plus the anchor (torso) orientation relative to the robot, and the anchor position when state estimation
  is on. **[A]** Use mjlab's G1 tracking command without the anchor position, stacked over K=10 future frames:
  10 × (29 + 29 + 6) = 640 dims. We also have to decide whether the future frames are expressed relative to the
  robot's current anchor (assumed yes) and how far apart they are (assumed 1 control step).
- **[A] PD gains and α.** Not given in the paper. Use BeyondMimic's armature-based gains as mjlab implements
  them (g1_constants.py): kp = I·ω², kd = 2ζIω, ω = 2π·10 Hz, ζ = 2, and α = 0.25·τ_max/kp. Computed from mjlab's
  constants: hip pitch/yaw and waist yaw kp 40.2 / kd 2.56 (α 0.548); hip roll and knee 99.1 / 6.31 (0.351);
  shoulders, elbows and wrist roll 14.3 / 0.91 (0.439); wrist pitch/yaw 16.8 / 1.07 (0.075); ankles and waist
  roll/pitch 28.5 / 1.81 (0.439). Check these against mjlab at M0. **These gains are 4–5× lower than the
  GR00T walker's in g1-lab** (walker.py: hip 150, knee 200).
- **[A] q⁰** = mjlab's G1 default pose (KNEES_BENT or HOME keyframe). **[Q]** which one.
- **[A] Tracked body set T** = mjlab G1 tracking's 14 bodies (pelvis, hip roll, knee, ankle roll ×2, torso,
  shoulder roll, elbow, wrist yaw ×2). Anchor = torso_link.

### 1.2 Reward (Table A.2)

BeyondMimic's tracking reward without the self-collision penalty, and with the joint-limit weight lowered from
−10 to −2. Every term is multiplied by Δt = 0.02 (Table A.6 caption).

| Term | Form | Weight |
|---|---|---|
| Body position | exp(−mean_b ‖p_b^des − p_b‖² / 0.3²) | 1.0 |
| Body orientation | exp(−mean_b ‖log(R_b^des R_bᵀ)‖² / 0.4²) | 1.0 |
| Body linear velocity | exp(−mean_b ‖v^des − v‖² / 1.0²) | 1.0 |
| Body angular velocity | exp(−mean_b ‖ω^des − ω‖² / 3.14²) | 1.0 |
| Root position | exp(−‖p_root^des − p_root‖² / 0.3²) | 0.5 |
| Root orientation | exp(−‖log(R^desᵀ R)‖² / 0.4²) | 0.5 |
| Action smoothness | ‖a_t − a_{t−1}‖² | −0.1 |
| Joint limit | Σ_j max(0, q−q_max) + max(0, q_min−q) | −2 |

**[A]** Body poses are compared in the anchor-aligned frame, as BeyondMimic does (reference positions shifted
to the robot's anchor, yaw only). **[Q]** Which soft joint limits apply. mjlab uses soft_joint_pos_limit_factor
0.9.

**Normalized return** (the evaluation metric, §4): the undiscounted sum of per-step rewards over the whole
episode, divided by the largest value it can take.

### 1.3 World model (§3.2, Eq. 1, Table A.4)

- Dynamics f_ω(ŝ_t, a_t, ξ) → ŝ_{t+1}: MLP (2048, 2048, 2048). Deterministic.
- Heads, "each either learned or computed analytically" (§3.2): reward r_ω(ŝ, a, g), noise-free observation
  ō_ω(ŝ, ξ), termination probability d_ω(ŝ, g) ∈ [0,1].
- Loss over k=8 autoregressive steps, seeded at the logged s₀ and run on the logged (noisy) actions:
  Σ_j ‖ŝ_j − s_j‖² + (r̂_j − r_j)² + ‖ô_j − ō_j‖² + BCE(d̂_j, d_j). An analytic head has no loss term.
- Adam, lr 2e-4 (1 GPU), global-norm clip 1.0, "10 batches of 2048 windows per update" (Table A.5).
- Precision: TF32 (Fig. 5 caption).
- Quality metric: 8-step state prediction error, normalized by a "predefined nominal error", measured online on
  policy rollouts. The paper reports 0.007–0.011 (Fig. 3c).

Gaps:
- **[Q] The state s.** The paper never defines its contents or parametrization. It is the largest gap.
  **[A]** s = the floating base in a heading-invariant frame (height; base orientation as gravity vector or 6D
  rotation without yaw; base linear and angular velocity in the body frame) + q (29) + q̇ (29), about 70 dims,
  plus the reference phase needed for the analytic heads. With yaw and xy removed, one model covers every
  heading and position. Prediction as a **residual Δs**, inputs and targets **standardized** with running
  statistics. **[A]** Integrate world-frame root pose outside the network so the analytic reward can compare
  body positions with the reference.
- **[Q] Which heads are analytic.** **[A]** The observation head is analytic (o is a deterministic function of
  s and a_{t−1}, apart from the CoM and calibration offsets in ξ, which are also known). The reward is analytic
  from s via **differentiable forward kinematics** of the G1 (torch FK over the 14 tracked bodies), and so is
  termination (a sigmoid-softened version of the App. A thresholds). The learned alternatives are fallbacks
  for M2. Analytic heads give exact reward gradients but need a torch FK, which is a real work item.
- **[Q]** Activations, normalization layers, initialization, and how "10 batches of 2048 windows" maps onto
  gradient steps per iteration. **[A]** SiLU + LayerNorm, 10 gradient steps of 2048 windows each.
- **[Q]** The "predefined nominal error" used to normalize Fig. 3c. We cannot match the 0.007–0.011 number
  until we define it. **[A]** Per-dimension std of the one-step state change.

### 1.4 Policy and critic (§3.3, Eqs. 2–3, App. B, Table A.4)

- Actor = motion encoder (K=10 reference frames → z, MLP 2048-1024-512-256, z ∈ ℝ³² bounded by tanh) +
  shared decoder (z, last 10 obs → a, MLP 2048-1024-512-256). Deterministic.
- Critic V_ψ(ŝ, g, ξ): MLP (256, 128), privileged. No EMA target network (§3.3).
- Imagination: H=32, 4096 rollouts per update, each starting from a replay state with its own ξ. At each step
  the policy sees ô + fresh η (§3.3).
- Objective: Ĵ = E[Σ_{t<H} γᵗ ĉ_t r̂_{t+1} + γᴴ ĉ_H V(ŝ_H)], where ĉ_{t+1} = ĉ_t(1 − d̂_{t+1}) is a soft survival
  weight and γ = 0.99.
- Actor optimizer: Adam β=(0.9, 0.95), lr 2e-4, global-norm clip 1.0 **then** element-wise clip 0.1.
- Critic: TD(λ)/GAE targets with λ=0.95, computed once per rollout over the imagined steps only. 5 epochs × 4
  shuffled minibatches. Adam, lr 2e-4, clip 1.0.
- The velocity interface (App. B, G, Table A.6) is **out of scope for the first reproduction** and
  listed as M6.
- **[Q]** Is the history-of-10 for imagined rollouts seeded from the buffer (the real past 10 obs) or warmed up
  inside imagination? **[A]** Store the 10-obs history with each buffer state.
- **[Q]** Is the gradient also blocked through ō → o for the actor? The paper differentiates through ŝ_t and
  a_t (§3.3). **[A]** Full gradient through the observation head as well.

### 1.5 Data loop and schedule (Table A.5, App. D.1)

| Item | Value |
|---|---|
| Sim envs per GPU | 4096 |
| Action noise during collection | N(0, 0.1²) per dim. It serves only the model fit and is optional (§3.1) |
| Replay buffer | 1000 steps per env (≈4.1 M transitions), FIFO |
| Update-to-data ratio | 0.4 |
| Policy updates per world-model update | 1 |
| LR schedule | cosine to 0.03× over 250k iterations, then constant |
| Length | 320k iterations (the 1-GPU run passes SONIC at 3 h) |
| Multi-GPU | data parallel, gradients averaged, lr ×√2 on 2 GPUs |
| Reset sampling | 1 s bins over the whole library. Mix 50% uniform, 40% softmax(−25·G_b/G_max), 10% by the bin's past softmax weight. G_b is a running discounted-return estimate |

- **[Q] What one "iteration" is**, and how UTD 0.4 maps onto it. Alg. A.1 collects, fits and improves once per
  iteration. With 4096 envs, a UTD of 0.4 most plausibly means 0.4 gradient updates per env step batch,
  i.e. ~2.5 parallel sim steps per iteration. That gives 320k × 2.5 × 4096 ≈ 3.3 B sim steps in 3 h, about
  300k steps/s sustained on top of the model and policy updates. Whether that is consistent with Fig. 5a's
  MuJoCo Warp curve is not settled. The opposite reading (one sim step per iteration and 2.5 updates per step)
  gives ~1.3 B steps. **[A]** Decide from measured throughput at M1 and calibrate to the 3 h budget.
- **[Q]** The buffer's warm-up length before the first update, and how buffer states for imagination are sampled
  (uniform assumed).
- **[Q]** The reset randomization around the reference state (BeyondMimic perturbs pose and velocity at reset).
  The paper drops *pushes* only. **[A]** Keep BeyondMimic's reset ranges.
- **[Q]** The episode length/timeout. **[A]** To the end of the clip, or 10 s for long clips with a
  random-start bin.

### 1.6 Evaluation protocol (App. F)

Each motion plays once from its first frame, with foot friction 1.0, no DR, no noise and deterministic physics.
A motion fails if it trips the App. A termination. Report the normalized return and the failure count per
motion group (Table A.8). This is a **training-set** benchmark: it measures coverage, not generalization
(App. F.2).

## 2. Dependencies

| Dependency | Use | Licence | Notes |
|---|---|---|---|
| **MuJoCo Warp** (google-deepmind/mujoco_warp) | the simulator that collects transitions (§4, ref. [32]) | Apache-2.0 | The paper names MuJoCo Warp, **not** mjlab and not Isaac |
| **mjlab** (mujocolab/mjlab) | **[A]** env framework: G1 asset, actuators, the BeyondMimic tracking task (Mjlab-Tracking-Flat-Unitree-G1), DR events, the motion npz loader | Apache-2.0 | The paper does not name it. BeyondMimic's archived Isaac repo points to it as its successor, and Zakka co-authors both. Using it saves writing the MDP. We replace only its PPO runner |
| PyTorch (CUDA) | world model, actor, critic, BPTT | BSD-3 | Through mjlab's torch interop |
| onnx / onnxruntime | policy export, CPU inference in g1-lab | MIT | g1-lab already runs the GR00T walker on onnxruntime (g1/twin/walker.py) |
| **BONES-SEED** (huggingface.co/datasets/bones-studio/seed) | the training library: 142,220 clips (half are mirrors), ~288 h at 120 fps, with an NVIDIA-made **G1 MuJoCo-compatible retarget** (g1/csv) | **BONES-SEED Dataset License** (Aidvisory sp. z o.o.): only **Academic Users** (non-profit, non-commercial, publishing research) or **Qualifying Startups** (< $1M annual revenue) may use it. No redistribution, **no public mirrors or forks**, no re-identification, no high-risk use; the attribution "Motion Data by Bones Studio" is required. Trained models are the licensee's if the raw data cannot be extracted from them | **rl-training is a public repo: no BONES-SEED file, converted npz or reference clip may ever be committed.** The gated HF download needs an HF token that has accepted the licence |
| **LAFAN1** (Ubisoft La Forge) via Unitree's G1 retarget (HF lvhaidong/LAFAN1_Retargeting_Dataset) | the 40-clip, 2.45 h library for the controlled experiments (Fig. 4) | CC BY-NC-ND 4.0 (non-commercial) | Small enough for M1/M2 |
| GMR (General Motion Retargeting) or similar | **[A]** retargets Alex's own motions (SMPL-X/BVH/video) to G1 for custom policies | MIT | Not used by the paper. BONES-SEED arrives already retargeted |

Retargeting and filtering of the library (App. E):
1. Use BONES-SEED's g1/csv as is (the NVIDIA retarget). **[Q]** CSV column order vs. MuJoCo qpos order. Map it
   once to DDS order (g1-lab's config.JOINTS) at conversion.
2. Resample from 120 fps to 50 Hz. Run forward kinematics in MuJoCo to get body poses, velocities and
   accelerations into one npz per clip (BeyondMimic's csv_to_npz pipeline, as in mjlab).
3. **Name filter** (removes 12,553 clips): drop names containing stair, ladder, box, chair, sit, climb, "jump off
   50cm", "look over fence", ..., adapted from SONIC's released keyword list. **[Q]** The full list is not printed.
   **[A]** Take SONIC's list and extend it until our count lands near 129,667.
4. **Feasibility filter** (removes 153 more): elevated support (z_min > 0.20 m for ≥ 0.6 s), ground penetration
   (z_min < −0.12 m, or < −0.08 m for > 80% of the clip), floating feet (both feet > 0.02 m above the floor for
   ≥ 0.5 s while upright and nearly still, measured with mj_geomDistance). **[Q]** The thresholds of the
   "upright / standing height / nearly stationary" gate are not given.
5. Acceptance: 129,514 ± 1% clips, as in Table A.7.

The robot model: the paper does not say which G1 MJCF it used. **[A]** mjlab's G1 (Menagerie-derived, with
armature). g1-lab's twin uses unitree_mujoco's g1_29dof (torque motors, pinned by sha256). **The two models
differ** in armature, actuator model and possibly inertias. Measuring that gap is the point of M4.

## 3. Integration with g1-lab

Today g1-lab never commands the legs. "No low-level leg control until a trained controller exists" (g1-lab
CLAUDE.md). Its only command channel is rt/arm_sdk for the upper body in FSM 200, and the twin **ignores
rt/lowcmd with a warning** (g1/twin/bridge.py). A SuperMimic policy drives all 29 joints through rt/lowcmd at
50 Hz. Every item below is therefore a **g1-lab change, proposed here and not made by this spec**. Each lands as its own
g1-lab PR before M4/M5.

### 3.1 Policy format (produced by g1-training, read by g1-lab)

ONNX, for three reasons: g1-lab already depends on onnxruntime for the walker, BeyondMimic's deployment
(motion_tracking_controller) uses ONNX with metadata, and no torch is needed on the robot's Jetson. One folder per policy,
mirroring routines/:

    policies/<name>/
      policy.json   schema version; joint order (DDS names); kp, kd, α, q⁰ per joint; control_dt 0.02;
                    obs layout and history 10; goal layout and K 10; noise-free obs normalization; modes ["gantry"|"standing"];
                    the training run's commit, config and dataset hash; licence/attribution of the data
      policy.onnx   one graph: (obs_history[1,10,93], goal[1,K,…]) -> action[1,29]; encoder + decoder fused
      motions/      reference clips as 50 Hz npz in DDS order (git-ignored when derived from BONES-SEED; see §6)

- The ONNX holds only the actor (encoder + decoder). The world model and the critic stay in the training checkpoint.
- **[A]** Normalization is baked into the graph, so g1-lab feeds raw SI values.
- The export test (g1-training): torch and onnxruntime outputs agree to 1e-5 on 1000 recorded observations.

### 3.2 How g1 run steps a policy (proposed)

g1 run POLICY --clip CLIP is not allowed: g1-lab's rule is "do not add flags". The CLI stays
'g1 run NAME --mode … [--sim]'. **[A]** NAME resolves to a *policy routine*: a routine.json with a
"policy" track that names the policy and the clip. Routines already carry modes and timelines.

The run loop at 50 Hz (control_dt_s), in RobotEnv:
1. Read rt/lowstate by polling (ArmSdk.poll's KeepLast-1 reader, never a callback): q, q̇, IMU quaternion → projected
   gravity, gyro → base angular velocity.
2. Build o_t (q − q⁰, q̇, ω, g, a_{t−1}) and push it into the 10-deep history. Read the K=10 future reference frames for
   the clip time t.
3. onnxruntime, one thread, CPU: a_t. The actor is ~5–6 M parameters, ≈1 ms on a laptop CPU. **[Q]** the latency on the
   Jetson Orin.
4. q_sp = α·a_t + q⁰ → LowCmd_ (mode 1, q = q_sp, dq = 0, kp, kd, tau = 0) for 29 motors, with CRC, published on
   rt/lowcmd. The motor drivers close the PD at their own rate. The twin closes it at 500 Hz (twin_physics_dt_s 0.002).
5. Dry-run the whole clip first, as every movement is (§3.4).

Where the policy runs: on the robot's Jetson for M5. g1-lab's rule is "never decode video in the run's process
on the Jetson", and the policy needs neither video nor the camera. A laptop over Ethernet adds a DDS round trip
and is acceptable on the twin only. **[Q]** Measure jitter on the robot before choosing.

### 3.3 The twin (g1/twin) needs

- A **released** state for lowcmd: once motion_switcher ReleaseMode (1003, already answered by the twin's
  services.py) succeeds, Onboard stops running the walker/arm blend and applies rt/lowcmd's per-motor q/kp/kd/tau.
  The PD and torque clipping in Onboard.torques stay the same. New numbers become twin_* limits.
- The twin model stays unitree_mujoco's. Any change to it to match mjlab's G1 (armature) is a separate decision
  (§6, Q4).
- The twin's Evaluator scores tracking: per-body position error vs. the reference, the App. A termination, and falls.
  It goes back in the Summary as today, so 'g1 run --sim' and 'g1t bench' judge policy runs from the simulator's truth.

### 3.4 Safety on the robot (proposed g1-lab rules)

- Modes: **gantry** first. A whole-body policy with the robot hanging tests the arms and the leg swing only. Then
  **standing** with a spotter and the gantry slack. Per g1-lab rules, a policy that leaves the ground lists only
  standing.
- Entering control: FSM 200 → a held stand pose → ReleaseMode → a lowcmd stand ramp (2 s, blending from the
  measured pose to q⁰ with the policy's gains) → the policy, with the clip starting from its first frame.
  **[Q]** BeyondMimic's controller starts from a zero action history and the clip's first frame (motion_tracking_controller
  commit 742924f). We do the same.
- Limits checked every tick, host side, from the measured state (JointMonitor and new limits in configs/limits.json):
  joint position inside the hardware range less the margin; joint velocity and estimated torque (kp·(q_sp − q) − kd·q̇)
  under the motors' limits (88/139/25/5 N·m classes); |a| bounded; the pelvis tilt beyond the App. A threshold
  (gravity-z difference > 0.8) and the root-height proxy. A violation leads to **damping**: kp 0, kd = damp gain,
  all joints, then the onboard Damp FSM. There is no "return to STAND" once released: the robot cannot be
  handed back to arm_sdk mid-motion.
- **Ctrl-C has to change meaning for policy runs.** g1-lab's safe return (last pose → STAND over 3 s, weight → 0)
  assumes the onboard controller still holds the legs. For lowcmd runs, **[A]** Ctrl-C = the policy tracks a
  1 s blend from the reference to a stand frame, then a lowcmd stand hold, then re-engage the onboard controller
  (motion_switcher SelectMode, **[Q]** "ai" mode re-entry while standing is untested) — or damp if any limit trips.
  The remote's L2+B stays the emergency stop. This needs Alex's sign-off before M5 (§6, Q6).
- Every SDK return code goes through envs/sdk.call as now. A failed ReleaseMode aborts before any lowcmd is sent.
- The training-side counterpart: train with the same joint limits, effort limits and DR as listed, and evaluate
  each exported policy on the clips it will run (§5, M4) before it is allowed near the robot.

## 4. Compute

Capy cloud machines have no GPU. Everything below except unit tests runs on a rented or owned NVIDIA box.

| Milestone | GPU | Wall-clock per run | Runs (debug + final) | GPU-h total |
|---|---|---|---|---|
| M0 environment parity (PPO baseline on 1 clip, mjlab) | 1× any ≥24 GB (4090/L40S/A100/H100) | 0.5–1 h | 2–3 | ~3 |
| M1 single-clip SuperMimic | 1× H100 80 GB (or A100 80 GB) | ≤ 1 h | 5–10 | ~10 |
| M2 LAFAN1 40 clips (Fig. 4a: 0.82 in 1.2 h) | 1× H100 | 1.5–2 h | 5–8 | ~15 |
| M3 BONES-SEED 129,514 clips (3 h → 25 failures) | 1× H100 | 3 h (+ eval ~1 h) | 3–5 | ~20 |
| M3b zero failures (optional) | 2× H100 | 9.8 h | 1 | ~20 |
| M4/M5 custom clips + fine-tunes | 1× H100 | 0.5–3 h | as needed | ~10 |
| **Total to a deployable tracker** | | | | **~60–80 H100-h** |

Notes:
- The paper's costs are on Lambda on-demand H100 SXM5 80 GB (§4). **[A]** Budget about $2–4 per H100-hour: roughly
  $150–300 to M3. Check the price when ordering.
- Memory: the 4.1 M-transition buffer is ~4–8 GB in fp32. BPTT at H=32 × 4096 rollouts through a 3×2048 MLP is
  the large term. The paper says H=128 is the most that fits on an H100 (§4.3), which leaves room at H=32 on
  80 GB. A 24 GB card (4090) **[A]** has to halve the imagined batch or use activation checkpointing. That changes
  the hyperparameters, so it suits M0/M1 only.
- MuJoCo Warp needs an NVIDIA GPU. Apple silicon (Alex's Mac) can run mjlab evaluation but not training.

How the repo supports a remote GPU box:
- An optional dependency group g1-training[train]: torch (CUDA), mjlab and mujoco-warp. The base install and CI
  stay CPU-only. CI keeps running 'pytest -m "not twin"' with a new marker "gpu" that is skipped.
- A new command 'g1t train CONFIG' (one COMMANDS entry). The config is a JSON file under
  g1-training/configs/supermimic/ (m1_single_clip.json, m2_lafan1.json, m3_bones_seed.json), following the
  repo's settings-in-files rule. Each run writes runs/<time>_<config>/: config.json, the git commit, the dataset
  manifest hash, metrics.jsonl, checkpoints and the exported policy folder.
- 'g1t export RUN' → the policy folder (§3.1). 'g1t eval RUN' → the App. F benchmark on the GPU box. 'g1t bench'
  keeps running sim-to-sim on g1-lab's twin, on any machine.
- A setup script, g1-training/scripts/gpu_box.sh: it clones both repos side by side (the dependency rule), runs
  'uv sync --extra train', downloads datasets to a path from .env (HF_TOKEN; **never inside the repo**) and runs
  the GPU smoke test. It works on a fresh Lambda/RunPod image or Alex's own machine.
- Artifacts come back by rsync (or a private HF model repo, **[Q]**). Policy folders that include BONES-SEED
  reference clips stay out of the public repo (§2).
- Unit tests that run on Capy/CI without a GPU: world-model and actor shapes, the loss and the GAE recursion on
  synthetic data, the survival weight, reset sampling, reward FK against MuJoCo FK on CPU, the ONNX round trip,
  and the dataset filters on a 10-clip fixture (LAFAN1-derived, not committed: generated in the test from a
  stub, or skipped).

## 5. Milestones, smallest first

Every milestone ends with a PR in rl-training (g1-lab PRs only in M4/M5), its numbers in the PR body, and
'pytest' green on CPU.

**M0 — Environment parity (no world model).** mjlab's G1 tracking task with SuperMimic's MDP changes:
Table A.1 obs with history 10, a K=10 future goal, the Table A.2 reward, App. A termination, Table A.3 DR without
pushes. Train mjlab's own PPO on one LAFAN1 clip, then export and replay it in mjlab.
*Acceptance:* a PPO-trained clip (e.g. walk1_subject1) reaches normalized return ≥ 0.8 with no termination in the
App. F protocol. The ONNX round trip agrees to 1e-5. The CPU tests pass.

**M1 — Single-clip SuperMimic.** The full loop of Alg. A.1 (collector, buffer, world model, BPTT actor, critic,
reset sampling) on the same single clip.
*Acceptance:* the clip's normalized return ≥ the M0 PPO policy's, in ≤ 1 h on one H100. The online 8-step state
error stays flat after warm-up. Removing the critic at H=16 visibly degrades training (the direction of Fig. 4b).

**M2 — Small library: LAFAN1 (40 clips, 2.45 h).** Reproduce Fig. 4.
*Acceptance:* training return 0.82 within ≤ 2 h on one H100 (paper: 1.2 h). Every one of the 40 clips is
evaluated under App. F with ≤ 2 failures. The H sweep {16, 32, 64} with and without the critic reproduces the
ordering of Fig. 4c. The world model is > 10× faster than MuJoCo Warp at 4096 envs (Fig. 5a).

**M3 — Full library: filtered BONES-SEED.** Includes the App. E filters.
*Acceptance:* 129,514 ± 1% clips after filtering. After 3 h on one H100: App. F normalized return ≥ 0.85
(paper: > 0.90, the SONIC line) and ≤ 100 failed motions (paper: 25). Failures are reported per Table A.8
group. Stretch: ≤ 25 failures, or zero after the 2-GPU 9.8 h run.

**M4 — Sim-to-sim in g1-lab's twin.** Needs the g1-lab PRs of §3 (policy loader, lowcmd in the twin, the
Evaluator's tracking score, safety checks). Policies are exported from M3 (or M2 if M3 slips).
*Acceptance:* a fixed suite of 20 clips (walks, turns, upper-body gestures, a squat, a jump; no flips, rolls or
floor work) passes 'g1t bench' on the twin at 50 Hz, with no fall in standing mode and mean body position error
≤ 0.10 m. The same clips are also scored in mjlab, and any clip that passes in mjlab but fails in the twin is
listed with its cause (gains, armature, model). The gantry-mode suite (arms and leg swing while hanging) passes
with no limit trip.

**M5 — The real robot.** In order: gantry, an upper-body clip, a standing clip in place, a walk, then dynamic
clips, one step at a time with Alex present.
*Acceptance (per step):* g1 run on the robot completes the clip with no host-side limit trip and no fall. The
twin-vs-robot trace gap is measured with 'g1t trace compare'. The robot's tracking error is ≤ 1.5× the twin's on the
same clip. Every run is recorded.

**M6 — Custom motions and interfaces (after M5).** Alex's own clips (retargeted with GMR) are scored zero-shot
by the generalist. If that falls short, they are added to the library and fine-tuned. Optional: the velocity
interface (App. B, G).
*Acceptance:* a custom clip runs on the twin under the M4 criteria. Fine-tuning takes ≤ 1 H100-h.

## 6. Risks

1. **The world-model state is undefined in the paper** (§1.3). A poor choice (world-frame yaw, no residuals, no
   normalization) can make BPTT diverge. Mitigation: M1 on one clip tests it cheaply. Fallback: ask the authors.
2. **Hyperparameter ambiguity** in "iteration", UTD, and the world-model batches (§1.5). Mitigation: measure
   throughput at M1 and calibrate the iteration count to the 3 h budget rather than to 320k.
3. **Model mismatch between mjlab's G1 and g1-lab's twin.** The twin's unitree_mujoco g1_29dof has torque
   motors and a uniform joint armature of 0.01 with damping 0.05 and frictionloss 0.2. mjlab uses per-actuator
   reflected inertia (0.0036–0.025) and position actuators. The
   policy's low PD gains make it sensitive to armature and to actuator dynamics. The M4 gap may be large. Options:
   train on the twin's MJCF, or align the twin to mjlab's model (a g1-lab decision).
4. **The paper uses no pushes and only three DR parameters** (Table A.3). Transfer was shown on four clips (§4.4).
   Robustness on our robot is unproven. Mitigation: the gantry first. Fallback: add motor-strength and latency DR
   (a departure from the paper, flagged as such).
5. **Releasing the onboard controller is a new failure mode for g1-lab**: no onboard balance, no arm_sdk safe
   return. Mitigation: §3.4, gantry, damping, L2+B.
6. **Data licence**: BONES-SEED is restricted (Academic or startup < $1M revenue), and the repo is public. Risk of an
   accidental commit of npz clips or of a policy folder with reference motions. Mitigation: .gitignore for data/
   and policies/*/motions/, plus a CI check that fails on any .npz/.csv over 100 kB.
7. **The 129,514-clip benchmark is the training set** (App. F.2). "Custom" motions that are not in the library
   may track worse. Mitigation: M6 measures zero-shot first.
8. **The Jetson's latency and jitter** at 50 Hz with DDS polling. Mitigation: measure in M5's first gantry step.
9. **GPU availability and cost**. On-demand H100s are sometimes sold out. A 4090 cannot run the paper's config.

## 7. Questions only Alex can answer

1. **GPU source**: rent on-demand (Lambda/RunPod H100, ~$150–300 to M3), buy, or use a university cluster? Who
   pays, and is there a ceiling?
2. **BONES-SEED eligibility**: is bwscampus (or Alex) an Academic User or a Qualifying Startup (< $1M revenue)
   under the licence? If neither, we train on LAFAN1 only (non-commercial, 2.45 h) and the 129k-clip results are
   out of reach.
3. **Where policies and reference clips live**: rl-training is public. A private repo or bucket for
   BONES-SEED-derived clips and checkpoints?
4. **Twin model**: should g1-lab's twin move to mjlab's G1 model (with armature) for closer sim-to-sim, or stay
   unitree_mujoco's and we train against it?
5. **Which motions matter first** for "custom policies": dance, gestures, locomotion? This picks M4's 20-clip suite
   and M6's clips.
6. **Robot safety sign-off**: may g1-lab release the onboard controller (rt/lowcmd, legs) at all, and on what
   protocol (gantry always first, spotter, which clips are banned: flips and rolls)? This changes a g1-lab
   rule ("no low-level leg control until a trained controller exists").
7. **The Jetson or a laptop** runs the policy on the robot? (The Jetson is recommended.)
8. **Contacting the authors** (Liao, Zakka) about the unpublished state definition and iteration count:
   OK to email them?
