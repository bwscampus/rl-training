"""Play a local SuperMimic checkpoint on one simulated G1 with the upstream viewer."""

import argparse
import os
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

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
    print("Resets and loops start at the first frame of the selected clip.")
    print("For a specific start: Pause > select clip > Commands > Motion > Frame > Start Here > Play")
    start = 0
    for name, end in zip(motion.motion_names, motion.motion_ends.tolist(), strict=True):
        print(f"  {name}: Frame {start} (range {start}-{end - 1})", flush=True)
        start = end


TRACKING = ("anchor_pos", "anchor_ori")


def configure_replay(env_cfg):
    """Measure tracking at the usual pre-reset point without terminating the simulation."""
    from mjlab.envs.mdp.terminations import nan_detection
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg

    env_cfg.terminations.pop("time_out", None)
    for name in TRACKING:
        term = env_cfg.terminations.pop(name)
        env_cfg.metrics[name] = MetricsTermCfg(func=term.func, params=term.params)
    env_cfg.terminations.setdefault("nan_detection", TerminationTermCfg(func=nan_detection))
    env_cfg.sim.nconmax = max(env_cfg.sim.nconmax or 0, 128)
    motion = env_cfg.commands["motion"]
    motion.sampling_mode = "start"
    motion.resampling_time_range = (1e9, 1e9)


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
        """Show only the selected start, never mjlab's intermediate sampled reset pose."""

        def setup(self):
            self._sim_lock = RLock()
            self.ends = motion.motion_ends.tolist()
            super().setup()
            self.reset_environment()

        def reset_environment(self):
            """Keep Viser's scene reader out across both halves of SuperMimic's reset."""
            with self._sim_lock:
                super().reset_environment()

        def _apply_selected_clip(self):
            self.warned = set()
            start = self.ends[self._selected_clip_idx - 1] if self._selected_clip_idx else 0
            base = self.env.unwrapped
            command._scrubber_handles[0].value = start
            command.reset_to_frame(command.time_steps.new_zeros(1), start)
            base.scene.write_data_to_sim()
            base.sim.forward()
            command.update_relative_body_poses()
            base.sim.sense()
            base.observation_manager.compute(update_history=True)

        def _handle_gui_reset(self, all_envs):
            super()._handle_gui_reset(all_envs)
            self.reset_wm_visualizer()
            self._last_error = None
            self.warned = set()

        def step_and_predict(self, *, force=False):
            with self._sim_lock:
                target = command.time_steps.clone()
                stepped = super().step_and_predict(force=force)
                if not stepped:
                    return False
                base = self.env.unwrapped
                metrics = dict(base.metrics_manager.get_active_iterable_terms(0))
                for name in TRACKING:
                    if metrics[name][0] and name not in self.warned:
                        self.warned.add(name)
                        self._last_error = f"Tracking drift: {name} at {self.position(target.item())}."
                        print(self._last_error, flush=True)
                if not base.reset_buf[0]:
                    return True
                terms = base.termination_manager
                reasons = [name for name in terms.active_terms if terms.get_term(name)[0]]
                position = self.position(target.item())
                self.reset_wm_visualizer()
                if reasons != ["motion_end"]:
                    self._last_error = f"Stopped: {', '.join(reasons)} at {position}."
                    print(self._last_error, flush=True)
                    self._apply_selected_clip()
                    self.pause()
                    self._sync_ui_state()
                    return False
                result = f"drift: {', '.join(sorted(self.warned))}" if self.warned else "motion_end"
                print(f"Loop: {position} ({result}).", flush=True)
                self._last_error = f"Last loop: {result}." if self.warned else None
                self._apply_selected_clip()
                return True

        def position(self, frame):
            index = bisect_right(self.ends, frame)
            start = self.ends[index - 1] if index else 0
            clip = f"BONES-SEED v1 · {args.bones[index]}" if args.bones else f"clip {index + 1}"
            return f"{clip}, local frame {frame - start}/{self.ends[index] - start - 1}"

    cfg = load_training_config(args.run)
    configure_replay(cfg.env)
    motion_cfg = cfg.env.commands["motion"]
    device = setup_device(args.device)
    selection = bones_files(args.bones) if args.bones else nullcontext(str(args.motion.resolve()))
    with selection as files:
        motion_cfg.motion_file = files
        env = create_env(cfg.env, 1, device)
    try:
        actor, wm = load_models(cfg.runner, env, checkpoint, device)
        command = env.unwrapped.command_manager.get_term("motion")
        motion = command.motion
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
