# CLAUDE.md

rl-training is the infrastructure around **SuperMimic** for bwscampus's Unitree G1: it runs
upstream's training on a rented GPU and keeps its inputs and outputs. See README.md for the
layout and usage.

## Rules

- **The algorithm stays upstream.** supermimic and mjlab_research are HybridRobotics'
  upstream repos at pinned SHAs (`pins.json`), cloned by `infra/bootstrap.sh` into
  `/workspace/supermimic_ws/`. Never copy their code here. If we ever need a patch, fork
  then: a minimal change on the fork, `pins.json` pointed at it, and a pin bump here.
- **Run upstream as released.** Pass upstream's own flags; never monkeypatch upstream.
  Every departure from stock (the full run's actor flags) is named in README.md and m0.sh.
- **Bumping a pin reruns M0** and records the result in the PR.
- **No data or checkpoints in git.** Clips, npz/npy, checkpoints, ONNX and wandb dirs live on
  the volume and in the private `bwscampus/supermimic` HF Storage Bucket (LAFAN1 is CC BY-NC-ND,
  BONES-SEED is academic-only). `tests/test_repo.py` guards it. Use `library/lafan1/` and
  `runs/<run>/`; keep smoke data and runs local. Leave the raw BONES-SEED archive untouched.
- **Secrets only from env vars.** The pod's bucket-scoped `HF_TOKEN` comes from the Runpod
  secret `{{ RUNPOD_SECRET_HF_TOKEN }}`; only `WANDB_*` and `RUNPOD_API_KEY` are forwarded
  per command by `pod.py`. Use a separate read-only token locally. Never write a token file,
  a .netrc or a secret value to the volume or the pod config.
- **Runs live outside every repo** in `/workspace/runs/<run>/` with the three commits, the
  command and args, and nvidia-smi.
- **Never leave a pod idle.** `m0.sh all` terminates its pod; anything that stops early is
  terminated by hand. Create a network volume only in a data center that has the GPU in stock
  at that moment (`pod.py volume` refuses otherwise).
- Upstream logs to W&B: online for full runs when WANDB_API_KEY is set, offline otherwise.

## Commands

```
pip install pytest ruff numpy scipy -r infra/requirements.txt  # Python 3.12
pytest                    # CPU only: pins, curve, pod.py, m0.sh with uv and the GPU faked
ruff check . && ruff format --check . && shellcheck infra/*.sh
```

Scripts that import upstream (`prep_lafan.py`, `prep_bones.py`, `export_onnx.py`) run in supermimic's uv env:
`uv run --project /workspace/supermimic_ws/supermimic [--with onnxruntime] python infra/<script>`.
`pod.py` and `curve.py` are stdlib only. `infra/replay.sh` is the local (Mac or Linux) replay launcher:
it reads `.env` as data, never sources it, and must stay bash 3.2 compatible (macOS's /bin/bash).
