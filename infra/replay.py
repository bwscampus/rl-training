"""Play a local SuperMimic checkpoint on one simulated G1 with the upstream viewer."""

import argparse
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from run_checkpoint import load_models, load_training_config, newest_checkpoint


@contextmanager
def bones_files(indices):
    """Hand mjlab an ordered list of local clips, including the cached velocities."""
    import numpy as np
    from motion_library import FPS, JOINTS
    from preview_bones import VERSION, reference_arrays

    cache = Path(os.environ.get("REPLAY_DATA", Path.home() / "supermimic-data")) / "bones-review" / VERSION
    try:
        clips = reference_arrays(cache, indices, online=False)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot replay cached BONES-SEED clips: {error}") from None
    with TemporaryDirectory(dir=cache) as tmp:
        paths = []
        for index, _, arrays in clips:
            path = Path(tmp) / f"BONES-SEED v1 · {index}.npz"
            np.savez(path, **arrays, joint_names=JOINTS, fps=FPS)
            paths.append(str(path))
        yield paths


def print_bones_frames(motion):
    print("Resets sample a frame in the selected clip.")
    print(
        "For a specific start: Pause > select clip > Reset Environment > Commands > Motion > Frame > Start Here > Play"
    )
    start = 0
    for name, end in zip(motion.motion_names, motion.motion_ends.tolist(), strict=True):
        print(f"  {name}: Frame {start} (range {start}-{end - 1})", flush=True)
        start = end


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="local run directory with args.txt and logs/")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--motion", type=Path, help="packed motion directory or one clip .npz")
    source.add_argument("--bones", type=int, nargs="+", help="cached BONES-SEED packed indices")
    p.add_argument("--device", default="cpu", help="CPU by default; use cuda:0 for a local NVIDIA GPU")
    p.add_argument("--port", type=int, default=8080, help="localhost port for the Viser viewer")
    args = p.parse_args()
    if not (args.run / "args.txt").is_file():
        p.error(f"no args.txt under {args.run}")
    if args.motion and not (
        (args.motion.is_dir() and (args.motion / "motion_names.json").is_file())
        or (args.motion.is_file() and args.motion.suffix == ".npz")
    ):
        p.error(f"{args.motion} is not a packed motion directory or clip .npz")
    checkpoint = newest_checkpoint(args.run)

    import viser
    from supermimic.scripts.train_utils import create_env, setup_device
    from supermimic.scripts.viewers import SuperMimicViserViewer, create_wm_vis_model

    class SelectedClipViewer(SuperMimicViserViewer):
        """Use the dropdown's own sampler on startup and after mjlab's automatic resets too."""

        def setup(self):
            super().setup()
            self.reset_environment()

        def step_and_predict(self, *, force=False):
            stepped = super().step_and_predict(force=force)
            if stepped and self.env.unwrapped.reset_buf[0]:
                with self._sim_lock:
                    self._apply_selected_clip()
            return stepped

    cfg = load_training_config(args.run)
    motion_cfg = cfg.env.commands["motion"]
    motion_cfg.sampling_mode = "uniform"
    device = setup_device(args.device)
    selection = bones_files(args.bones) if args.bones else nullcontext(str(args.motion.resolve()))
    with selection as files:
        motion_cfg.motion_file = files
        env = create_env(cfg.env, 1, device)
    try:
        actor, wm = load_models(cfg.runner, env, checkpoint, device)
        motion = env.unwrapped.command_manager.get_term("motion").motion
        server = viser.ViserServer(host="127.0.0.1", port=args.port, label="SuperMimic")
        try:
            viewer = SelectedClipViewer(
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
            print(f"Loaded {len(motion.motion_names)} clip(s) from {args.motion or args.bones}", flush=True)
            if args.bones:
                print_bones_frames(motion)
            viewer.run()
        finally:
            server.stop()
    finally:
        env.close()


if __name__ == "__main__":
    main()
