"""Load an M0 checkpoint and the recorded training configuration without W&B."""

from pathlib import Path


def newest_checkpoint(run: Path) -> Path:
    dirs = sorted(p.parent for p in run.glob("logs/*/*/actor.pt"))
    if not dirs:
        raise SystemExit(f"no actor.pt under {run}/logs/")
    return dirs[-1]


def load_training_config(run: Path):
    import mjlab
    import mjlab.tasks  # noqa: F401
    import supermimic.tasks  # noqa: F401
    import tyro
    from supermimic.scripts.train import TrainConfig

    task, *args = (run / "args.txt").read_text().splitlines()
    return tyro.cli(
        TrainConfig,
        args=[arg for arg in args if arg],
        default=TrainConfig.from_task(task),
        config=mjlab.TYRO_FLAGS,
    )


def load_models(cfg, env, checkpoint: Path, device: str):
    import torch
    from supermimic.runners.supermimic_runner import build_actor, build_world_model

    wm = build_world_model(cfg, env, device)
    wm.load_bundle(torch.load(checkpoint / "world_model.pt", map_location=device, weights_only=True))
    wm.dynamics.eval()
    actor = build_actor(cfg, wm, device)
    actor.load_state_dict(torch.load(checkpoint / "actor.pt", map_location=device, weights_only=True))
    actor.eval()
    return actor, wm
