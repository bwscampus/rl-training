"""Export the motion encoder and shared decoder only; no reference tables or evaluation."""

import argparse
import json
from pathlib import Path

from packed import MANIFEST, new_output, sha256, verify
from run_checkpoint import load_models, load_training_config, newest_checkpoint


def export(actor, wm, env, run, checkpoint, output):
    import onnx
    import torch
    from mjlab.rl.exporter_utils import get_base_metadata
    from supermimic.runners.exporter import _SingleEncoderOnnx

    widths = wm.representation.proprio_term_widths(env.num_actions)
    model = _SingleEncoderOnnx(actor, "motion", widths).eval()
    if list(widths) != [3, 3, 29, 29, 29] or actor.history_length != 10 or model.goal_dim != 640:
        raise ValueError("expected the M0 proprio history and motion goal")
    path = output / "actor.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, model.input_size),),
        str(path),
        opset_version=18,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    metadata = get_base_metadata(env.unwrapped, run.name)
    contract = {
        "obs": ["batch", model.input_size],
        "actions": ["batch", env.num_actions],
        "dtype": "float32",
        "control_hz": 50,
        "history_length": actor.history_length,
        "term_major_widths": dict(zip(metadata["observation_names"], widths, strict=True)),
        "goal_frames": list(range(0, 50, 5)),
        "goal_layout": "10 x [joint_pos, joint_vel], then 10 x pelvis_relative_rot6d",
        "pack_manifest_sha256": sha256(MANIFEST),
        "actor_sha256": sha256(checkpoint / "actor.pt"),
        "onnx_sha256": sha256(path),
        **{k: metadata[k] for k in ("joint_names", "default_joint_pos", "action_scale")},
    }
    (output / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--motion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    verify(args.motion)
    checkpoint = newest_checkpoint(args.run)
    new_output(args.output)

    from supermimic.scripts.train_utils import create_env, setup_device

    cfg = load_training_config(args.run)
    if cfg.runner.actor_obs != "proprio":
        p.error("expected a proprio actor")
    cfg.env.commands["motion"].motion_file = str(args.motion.resolve())
    cfg.env.commands["motion"].sampling_mode = "uniform"
    device = setup_device("cpu")
    env = create_env(cfg.env, 1, device)
    try:
        actor, wm = load_models(cfg.runner, env, checkpoint, device)
        export(actor, wm, env, args.run, checkpoint, args.output)
    finally:
        env.close()


if __name__ == "__main__":
    main()
