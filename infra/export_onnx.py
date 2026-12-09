"""Export a run's actor to ONNX with upstream's exporter, and check it against torch.

Runs in supermimic's uv env. Rebuilds the run's config from the train.py arguments
m0.sh recorded (RUN/args.txt), on one env with one clip (upstream's exporter bakes
the clip into the motion graph, so a whole library would not fit), loads the newest
checkpoint under RUN/logs/, and calls supermimic.runners.exporter.export_actor_as_onnx.
Writes RUN/export/policy_motion.onnx (the deploy graph: obs, time_step -> action and
the reference), RUN/export/actor.onnx (the same file) and RUN/export/parity.json (the
largest difference between onnxruntime and torch over random inputs).

Only a proprioceptive actor (--runner.actor-obs proprio) is deployable; upstream's
exporter does not cover the default rep_state actor, so such a run is skipped.

  uv run --project /workspace/supermimic_ws/supermimic --with onnxruntime python infra/export_onnx.py RUN --clip CLIP.npz
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

PARITY_TOL = 1e-5
PARITY_SAMPLES = 16


def newest_checkpoint(run: Path) -> Path:
    dirs = sorted(p.parent for p in run.glob("logs/*/*/actor.pt"))
    if not dirs:
        sys.exit(f"no actor.pt under {run}/logs/")
    return dirs[-1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--clip", required=True, help="one clip .npz baked into the motion graph")
    p.add_argument("--device", default=None)
    a = p.parse_args()

    import mjlab
    import mjlab.tasks  # noqa: F401
    import numpy as np
    import onnxruntime as ort
    import supermimic.tasks  # noqa: F401
    import torch
    import tyro
    from supermimic.runners.exporter import _MotionDeployWrapper, export_actor_as_onnx
    from supermimic.runners.supermimic_runner import build_actor, build_world_model
    from supermimic.scripts.train import TrainConfig
    from supermimic.scripts.train_utils import create_env, setup_device

    task, *train_args = (a.run / "args.txt").read_text().split("\n")
    train_args = [x for x in train_args if x]
    cfg = tyro.cli(
        TrainConfig,
        args=train_args,
        default=TrainConfig.from_task(task),
        config=mjlab.TYRO_FLAGS,
    )
    if cfg.runner.actor_obs != "proprio":
        print(f"[export] skipped: the actor sees {cfg.runner.actor_obs!r}, not proprioception")
        return

    device = setup_device(a.device)
    cfg.env.commands["motion"].motion_file = str(Path(a.clip).expanduser())
    cfg.env.commands["motion"].sampling_mode = "uniform"
    env = create_env(cfg.env, 1, device)
    wm = build_world_model(cfg.runner, env, device)
    ckpt = newest_checkpoint(a.run)
    wm.load_bundle(torch.load(ckpt / "world_model.pt", map_location=device))
    actor = build_actor(cfg.runner, wm, device)
    actor.load_state_dict(torch.load(ckpt / "actor.pt", map_location=device))
    actor.eval()

    out = a.run / "export"
    widths = wm.representation.proprio_term_widths(env.num_actions)
    files = export_actor_as_onnx(actor, env.unwrapped, str(out), a.run.name, widths)
    shutil.copyfile(out / "policy_motion.onnx", out / "actor.onnx")

    wrapper = copy.deepcopy(_MotionDeployWrapper(actor, env.unwrapped, "motion", widths)).cpu().eval()
    session = ort.InferenceSession(str(out / "actor.onnx"), providers=["CPUExecutionProvider"])
    frames = wrapper._time_step_total
    gen = torch.Generator().manual_seed(0)
    worst = 0.0
    for _ in range(PARITY_SAMPLES):
        obs = torch.randn(1, wrapper.obs_input_size, generator=gen)
        t = torch.randint(0, frames, (1, 1), generator=gen).float()
        with torch.no_grad():
            ref = [x.numpy() for x in wrapper(obs, t)]
        got = session.run(None, {"obs": obs.numpy(), "time_step": t.numpy()})
        worst = max(worst, max(float(np.abs(r - g).max()) for r, g in zip(ref, got, strict=True)))
    report = {
        "checkpoint": str(ckpt.relative_to(a.run)),
        "clip": str(a.clip),
        "files": [Path(f).name for f in files] + ["actor.onnx"],
        "max_abs_diff": worst,
        "tolerance": PARITY_TOL,
        "ok": worst <= PARITY_TOL,
    }
    (out / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"[export] {out}/actor.onnx; onnxruntime vs torch max |diff| {worst:.2e} (tolerance {PARITY_TOL:g})"
    )
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
