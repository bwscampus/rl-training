"""Play a local SuperMimic checkpoint on one simulated G1 with the upstream viewer."""

import argparse
from pathlib import Path

from run_checkpoint import load_models, load_training_config, newest_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="local run directory with args.txt and logs/")
    p.add_argument("--motion", type=Path, required=True, help="packed motion directory or one clip .npz")
    p.add_argument("--device", default="cpu", help="CPU by default; use cuda:0 for a local NVIDIA GPU")
    p.add_argument("--port", type=int, default=8080, help="localhost port for the Viser viewer")
    args = p.parse_args()
    if not (args.run / "args.txt").is_file():
        p.error(f"no args.txt under {args.run}")
    if not (args.motion.is_dir() and (args.motion / "motion_names.json").is_file()) and not (
        args.motion.is_file() and args.motion.suffix == ".npz"
    ):
        p.error(f"{args.motion} is not a packed motion directory or clip .npz")
    checkpoint = newest_checkpoint(args.run)

    import viser
    from supermimic.scripts.train_utils import create_env, setup_device
    from supermimic.scripts.viewers import SuperMimicViserViewer, create_wm_vis_model

    cfg = load_training_config(args.run)
    motion_cfg = cfg.env.commands["motion"]
    motion_cfg.motion_file = str(args.motion.resolve())
    motion_cfg.sampling_mode = "uniform"
    device = setup_device(args.device)
    env = create_env(cfg.env, 1, device)
    try:
        actor, wm = load_models(cfg.runner, env, checkpoint, device)
        motion = env.unwrapped.command_manager.get_term("motion").motion
        server = viser.ViserServer(host="127.0.0.1", port=args.port, label="SuperMimic")
        try:
            viewer = SuperMimicViserViewer(
                env=env,
                actor=actor,
                dynamics=wm.dynamics,
                representation=wm.representation,
                wm_vis_model=create_wm_vis_model(env.unwrapped.sim.mj_model),
                num_steps_rollout=1_000_000,
                motion_names=motion.motion_names,
                sim_context=wm.sim_context,
                task_specs=actor.task_specs,
                viser_server=server,
            )
            print(f"Loaded {len(motion.motion_names)} clip(s) from {args.motion}", flush=True)
            viewer.run()
        finally:
            server.stop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
