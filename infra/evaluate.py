"""Score a local M0 proprio actor from frame zero of each packed clip in MuJoCo."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from curve import MAX_STEP_REWARD, STEP_DT
from run_checkpoint import load_models, load_training_config, newest_checkpoint


@dataclass
class Episode:
    clip: str
    start: int
    budget: int
    steps: int = 0
    reward: float = 0.0
    error: float = 0.0
    relative_error: float = 0.0
    stop: str = ""
    fall_proxy: bool = False

    def record(self, frame, reward, error, relative_error, terms, fell):
        if self.stop:
            return
        if frame != self.start + self.steps + 1:
            raise RuntimeError(f"{self.clip}: unexpected reference frame {frame}")
        if not all(map(math.isfinite, (reward, error, relative_error))):
            raise ValueError(f"{self.clip}: non-finite metric at frame {frame}")
        self.steps += 1
        self.reward += reward
        self.error += error
        self.relative_error += relative_error
        self.stop = "+".join(terms)
        self.fall_proxy = fell
        if ("motion_end" in terms) != (self.steps == self.budget):
            raise RuntimeError(f"{self.clip}: motion_end disagrees with clip length")

    def row(self, actor_sha256):
        return {
            "clip": self.clip,
            "steps": self.steps,
            "budget": self.budget,
            "stop": self.stop,
            "early": self.steps < self.budget,
            "fall_proxy": self.fall_proxy,
            "mpkpe_m": self.error / self.steps,
            "root_relative_mpkpe_m": self.relative_error / self.steps,
            "normalized_return": self.reward / (self.budget * MAX_STEP_REWARD),
            "actor_sha256": actor_sha256,
        }


def configure(cfg, motion_dir):
    from mjlab.managers.metrics_manager import MetricsTermCfg
    from mjlab.tasks.tracking.mdp.metrics import compute_mpkpe, compute_root_relative_mpkpe

    max_step = STEP_DT * sum(max(0, r.weight) for r in cfg.rewards.values())
    if not cfg.scale_rewards_by_dt or not math.isclose(max_step, MAX_STEP_REWARD):
        raise ValueError("expected M0 reward weights and time scaling")
    cfg.seed = 0
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    cfg.events["base_com"].params["ranges"] = dict.fromkeys(range(3), (0.0, 0.0))
    cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    motion = cfg.commands["motion"]
    motion.motion_file = str(motion_dir.resolve())
    motion.sampling_mode = "start"
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (0.0, 0.0)
    cfg.terminations.pop("time_out")

    def mpkpe(env):
        return compute_mpkpe(env.command_manager.get_term("motion"))

    def relative_mpkpe(env):
        return compute_root_relative_mpkpe(env.command_manager.get_term("motion"))

    def height_deficit(env):
        cmd = env.command_manager.get_term("motion")
        return cmd.anchor_pos_w[:, 2] - cmd.robot_anchor_pos_w[:, 2]

    cfg.metrics["mpkpe"] = MetricsTermCfg(func=mpkpe)
    cfg.metrics["relative_mpkpe"] = MetricsTermCfg(func=relative_mpkpe)
    cfg.metrics["height_deficit"] = MetricsTermCfg(func=height_deficit)


def fixed_start(env):
    """Assign one clip per slot; mjlab's 'start' alone draws clips with replacement."""
    import torch

    base = env.unwrapped
    env.reset()
    cmd = base.command_manager.get_term("motion")
    motion = cmd.motion
    if not math.isclose(motion.fps * base.step_dt, 1.0) or not math.isclose(base.step_dt, STEP_DT):
        raise ValueError("expected M0's 50 Hz simulation and motion library")
    episodes = []
    start = 0
    for i, (name, end) in enumerate(zip(motion.motion_names, motion.motion_ends.tolist(), strict=True)):
        cmd.reset_to_frame(torch.tensor([i], device=env.device), start)
        episodes.append(Episode(name, start, end - start - 1))
        start = end
    base.scene.write_data_to_sim()
    base.sim.forward()
    base.command_manager.compute(dt=0.0)
    base.sim.sense()
    return episodes


def evaluate(env, actor, *, compare=None):
    from supermimic.tasks.task_spec import build_actor_obs_td

    actor.set_slot_mix({"motion": 1.0})

    def policy(history, goal, episodes):
        actions = actor(build_actor_obs_td({"motion": goal}, history))
        if compare is not None:
            compare(history, goal, episodes, actions)
        return actions

    return rollout(env, actor.history_length, policy)


def rollout(env, history_length, policy):
    import torch
    from supermimic.representations import extract_actor_goal

    episodes = fixed_start(env)
    base = env.unwrapped
    cmd = base.command_manager.get_term("motion")
    terminations = base.termination_manager
    threshold = terminations.get_term_cfg("anchor_pos").params["threshold"]
    obs = env.get_observations()
    history = obs["actor"].unsqueeze(1).repeat(1, history_length, 1)
    while not all(ep.stop for ep in episodes):
        frames = cmd.time_steps.tolist()
        actions = policy(history, extract_actor_goal(obs["goal"]), episodes)
        obs, rewards, dones, _ = env.step(actions)
        history = torch.cat((history[:, 1:], obs["actor"].unsqueeze(1)), dim=1)
        for i, ep in enumerate(episodes):
            if ep.stop:
                continue
            metrics = dict(base.metrics_manager.get_active_iterable_terms(i))
            terms = []
            if dones[i]:
                terms = [t for t in terminations.active_terms if terminations.get_term(t)[i]]
            fell = metrics["height_deficit"][0] > threshold
            ep.record(
                frames[i], rewards[i].item(), metrics["mpkpe"][0], metrics["relative_mpkpe"][0], terms, fell
            )
            if ep.stop:
                print(f"{ep.clip}: {ep.stop} after {ep.steps}/{ep.budget} steps", flush=True)
    return episodes


def write_csv(output, episodes, digest):
    rows = [ep.row(digest) for ep in episodes]
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} simulated clips to {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="local run directory with args.txt and logs/")
    p.add_argument("--motion", type=Path, required=True, help="packed LAFAN1 directory")
    p.add_argument("--output", type=Path, help="new local CSV (default: RUN/evaluation.csv)")
    args = p.parse_args()
    output = args.output or args.run / "evaluation.csv"
    if output.exists() or any((d / ".git").exists() for d in output.resolve().parents):
        p.error("choose a new --output outside any git checkout")
    if not (args.run / "args.txt").is_file() or not (args.motion / "motion_names.json").is_file():
        p.error("expected a run with args.txt and a packed motion directory")
    checkpoint = newest_checkpoint(args.run)
    names = json.loads((args.motion / "motion_names.json").read_text())
    if not names or len(names) > 40 or len(set(names)) != len(names):
        p.error("expected 1 to 40 distinct clip names")
    with (checkpoint / "actor.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()

    import torch
    from supermimic.scripts.train_utils import create_env, setup_device

    cfg = load_training_config(args.run)
    if cfg.runner.actor_obs != "proprio":
        p.error("expected a proprio actor like M0 full")
    configure(cfg.env, args.motion)
    device = setup_device("cpu")
    env = create_env(cfg.env, len(names), device)
    try:
        actor, _ = load_models(cfg.runner, env, checkpoint, device)
        with torch.no_grad():
            episodes = evaluate(env, actor)
    finally:
        env.close()

    write_csv(output, episodes, digest)


if __name__ == "__main__":
    main()
