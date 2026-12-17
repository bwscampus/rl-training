"""Offline only: action parity and independent full-clip CPU rollouts of an existing export."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from evaluate import configure, evaluate, rollout, write_csv
from packed import MANIFEST, new_output, sha256, verify
from run_checkpoint import load_models, load_training_config, newest_checkpoint

TOLERANCE = 1e-5
METRICS = ("normalized_return", "mpkpe_m", "root_relative_mpkpe_m")


def pack_obs(history, goal, widths):
    import torch

    terms = [part.flatten(1) for part in history.split(widths, dim=-1)]
    return torch.cat([*terms, goal], dim=1).numpy()


def action_error(expected, actual):
    if expected.shape != actual.shape or actual.shape != (29,):
        raise ValueError("expected 29 actions")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("non-finite action")
    return float(np.max(np.abs(expected - actual)))


def summarize(output, baseline):
    paths = {"torch": output / "torch.csv", "onnx": output / "onnx.csv"}
    if baseline:
        paths["baseline"] = baseline
    summary = {}
    reference = None
    for name, path in paths.items():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        clips = [(r["clip"], int(r["budget"])) for r in rows]
        if len(rows) != 40 or len({c for c, _ in clips}) != 40 or (reference and clips != reference):
            raise ValueError("expected the same 40 clips and budgets in packed order")
        reference = clips
        (digest,) = {r["actor_sha256"] for r in rows}
        summary[name] = {
            "actor_sha256": digest,
            "completed": sum(r["stop"] == "motion_end" for r in rows),
            "fall_proxy": sum(r["fall_proxy"] == "True" for r in rows),
            "steps": sum(int(r["steps"]) for r in rows),
            **{metric: fmean(float(r[metric]) for r in rows) for metric in METRICS},
        }
    for a, b in [("onnx", "torch"), ("torch", "baseline"), ("onnx", "baseline")]:
        if b in summary:
            summary[f"{a}_minus_{b}"] = {k: summary[a][k] - summary[b][k] for k in METRICS}
    text = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n")
    print(text)


def validate(run, motion, export, output, baseline):
    import onnxruntime as ort
    import torch
    from supermimic.scripts.train_utils import create_env, setup_device

    checkpoint = newest_checkpoint(run)
    digest = sha256(checkpoint / "actor.pt")
    graph = export / "actor.onnx"
    contract = json.loads((export / "contract.json").read_text())
    if (
        contract["actor_sha256"] != digest
        or contract["onnx_sha256"] != sha256(graph)
        or contract["pack_manifest_sha256"] != sha256(MANIFEST)
    ):
        raise ValueError("checkpoint, graph or pack does not match the export")
    device = setup_device("cpu")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])

    def make_env():
        cfg = load_training_config(run)
        if cfg.runner.actor_obs != "proprio":
            raise ValueError("expected a proprio actor")
        configure(cfg.env, motion)
        return create_env(cfg.env, 40, device), cfg.runner

    def infer(history, goal):
        obs = pack_obs(history, goal, widths)
        return session.run(["actions"], {"obs": obs})[0]

    def compare(history, goal, episodes, actions):
        for i, ep in enumerate(episodes):
            phases = (0, ep.budget // 4, ep.budget // 2, 3 * ep.budget // 4, ep.budget - 1)
            if ep.stop or ep.steps not in phases:
                continue
            actual = infer(history[i : i + 1], goal[i : i + 1])[0]
            error = action_error(actions[i].numpy(), actual)
            samples.append({"clip": ep.clip, "target_frame": ep.steps + 1, "max_abs_diff": error})

    samples = []
    env, runner = make_env()
    try:
        actor, wm = load_models(runner, env, checkpoint, device)
        widths = wm.representation.proprio_term_widths(env.num_actions)
        with torch.no_grad():
            episodes = evaluate(env, actor, compare=compare)
        write_csv(output / "torch.csv", episodes, digest)
    finally:
        env.close()

    worst = max(s["max_abs_diff"] for s in samples)
    report = {
        "actor_sha256": digest,
        "onnx_sha256": sha256(graph),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "max_abs_diff": worst,
        "tolerance": TOLERANCE,
        "ok": worst <= TOLERANCE,
        "samples": samples,
    }
    (output / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Max action difference over {len(samples)} windows: {worst:.3g}", flush=True)

    def onnx_policy(history, goal, episodes):
        return torch.from_numpy(infer(history, goal))

    env, _ = make_env()
    try:
        with torch.no_grad():
            episodes = rollout(env, actor.history_length, onnx_policy)
        write_csv(output / "onnx.csv", episodes, digest)
    finally:
        env.close()
    summarize(output, baseline)
    if not report["ok"]:
        raise SystemExit("ONNX action parity failed; inspect parity.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="fixed-start M0 torch.csv")
    args = p.parse_args()
    verify(args.motion)
    new_output(args.output)
    validate(args.run, args.motion, args.export, args.output, args.baseline)


if __name__ == "__main__":
    main()
