import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from curve import MAX_STEP_REWARD
from evaluate import Episode, configure, evaluate


def test_early_failure_counts_terminal_sample_and_penalizes_unplayed_frames():
    ep = Episode("first", 0, 4)
    ep.record(1, MAX_STEP_REWARD, 0.02, 0.01, [], False)
    ep.record(2, MAX_STEP_REWARD, 0.08, 0.03, ["anchor_pos", "anchor_ori"], True)
    ep.record(1, 100, 100, 100, [], False)
    row = ep.row("digest")
    assert row["steps"] == 2
    assert row["stop"] == "anchor_pos+anchor_ori"
    assert row["early"] and row["fall_proxy"]
    assert row["mpkpe_m"] == pytest.approx(0.05)
    assert row["root_relative_mpkpe_m"] == pytest.approx(0.02)
    assert row["normalized_return"] == pytest.approx(0.5)
    assert row["actor_sha256"] == "digest"


def test_last_frame_can_also_trigger_tracking_failure():
    ep = Episode("second", 10, 1)
    ep.record(11, -0.01, 0.2, 0.1, ["motion_end", "anchor_ori"], False)
    row = ep.row("digest")
    assert not row["early"] and not row["fall_proxy"]
    assert row["stop"] == "motion_end+anchor_ori"
    assert row["normalized_return"] == pytest.approx(-0.1)


def test_rejects_misaligned_or_invalid_samples():
    with pytest.raises(RuntimeError, match="reference frame"):
        Episode("second", 10, 2).record(10, 0, 0, 0, [], False)
    with pytest.raises(RuntimeError, match="motion_end"):
        Episode("first", 0, 1).record(1, 0, 0, 0, [], False)
    with pytest.raises(ValueError, match="non-finite"):
        Episode("first", 0, 1).record(1, float("nan"), 0, 0, ["motion_end"], False)


def test_existing_report_is_never_replaced(tmp_path):
    report = tmp_path / "evaluation.csv"
    report.write_text("baseline")
    script = Path(__file__).resolve().parents[1] / "infra" / "evaluate.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path), "--motion", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "--output" in result.stderr
    assert report.read_text() == "baseline"


def test_fixed_starts_and_pre_reset_metrics_in_mjlab(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "disable")
    pytest.importorskip("supermimic")
    import mujoco
    import torch
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
    from supermimic.scripts.train_utils import create_env
    from supermimic.tasks.env_cfgs import gencoord_env_cfg

    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    (tmp_path / "joint_names.json").write_text(json.dumps(joints))
    (tmp_path / "motion_names.json").write_text(json.dumps(["short", "drop"]))
    np.save(tmp_path / "motion_ends.npy", [2, 6])
    np.save(tmp_path / "fps.npy", [50])
    np.save(tmp_path / "root_pos_w.npy", [[0, 0, 0.8]] * 4 + [[0, 0, 1.3]] * 2)
    np.save(tmp_path / "root_quat_w.npy", [[1, 0, 0, 0]] * 6)
    for field in ("root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel"):
        np.save(tmp_path / f"{field}.npy", np.zeros((6, 29 if field.startswith("joint") else 3)))

    class Actor:
        history_length = 10
        previous = None

        def set_slot_mix(self, mix):
            assert mix == {"motion": 1.0}

        def __call__(self, obs):
            history = obs["history"]
            if self.previous is None:
                assert torch.equal(history, history[:, -1:].expand_as(history))
            else:
                assert torch.equal(history[1, :-1], self.previous[1, 1:])
            self.previous = history
            return torch.zeros(2, 29)

    cfg = gencoord_env_cfg()
    configure(cfg, tmp_path)
    env = create_env(cfg, 2, "cpu")
    try:
        short, drop = evaluate(env, Actor())
        assert (short.clip, short.steps, short.stop) == ("short", 1, "motion_end")
        assert not short.fall_proxy
        assert (drop.clip, drop.steps, drop.stop) == ("drop", 2, "anchor_pos")
        assert drop.fall_proxy
        assert drop.row("digest")["mpkpe_m"] > 0.2
    finally:
        env.close()
