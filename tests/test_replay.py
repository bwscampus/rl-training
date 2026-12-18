import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import replay
from replay import print_bones_frames
from run_checkpoint import newest_checkpoint

REPLAY = Path(__file__).resolve().parents[1] / "infra" / "replay.py"


def test_viewer_reapplies_dropdown_on_start_and_auto_reset_only(tmp_path, monkeypatch, capsys):
    (tmp_path / "args.txt").touch()
    (tmp_path / "motion_names.json").touch()
    monkeypatch.setattr(sys, "argv", ["replay.py", str(tmp_path), "--motion", str(tmp_path)])
    monkeypatch.setattr(replay, "newest_checkpoint", lambda _: tmp_path)
    config = MagicMock()
    tracking = {name: MagicMock() for name in ("anchor_pos", "anchor_ori")}
    config.env.terminations = {"time_out": 1, "motion_end": 2, "safety": 3, **tracking}
    config.env.metrics = {}
    config.env.sim.nconmax = 35
    monkeypatch.setattr(replay, "load_training_config", lambda _: config)
    monkeypatch.setattr(replay, "load_models", lambda *_: (MagicMock(), MagicMock()))
    events = []
    train = MagicMock()
    base = train.create_env.return_value.unwrapped
    command = base.command_manager.get_term.return_value
    command.motion.motion_ends = np.array([5, 56, 80])
    command.motion.motion_names = ["one", "two", "three"]
    terms = base.termination_manager
    terms.active_terms = ["motion_end", "nan_detection", "safety"]
    active = {"motion_end"}
    terms.get_term.side_effect = lambda key: [key in active]
    flags = {"anchor_pos": [0], "anchor_ori": [0]}
    base.metrics_manager.get_active_iterable_terms.return_value = flags.items()

    def reset_to_frame(ids, frame):
        assert ids is command.time_steps.new_zeros.return_value
        assert command._scrubber_handles[0].value == frame
        events.append(("select", frame))

    command.reset_to_frame.side_effect = reset_to_frame

    class Upstream:
        def __init__(self, env, **kwargs):
            self.env = env
            self._selected_clip_idx = 0

        def setup(self):
            events.append("setup")

        def reset_environment(self):
            with self._sim_lock:
                events.append("reset")
                self._apply_selected_clip()

        def reset_wm_visualizer(self):
            events.append("clear")

        def _handle_gui_reset(self, all_envs):
            events.append(("scrub", all_envs))

        def pause(self):
            events.append("pause")

        def _sync_ui_state(self):
            events.append("sync")

        def step_and_predict(self, *, force):
            return force

        def run(self):
            self.setup()
            self._selected_clip_idx = 1
            self.reset_environment()
            base.reset_buf = [False]
            assert self.step_and_predict(force=True)
            base.reset_buf = [True]
            command.time_steps.clone.return_value.item.return_value = 55
            assert self.step_and_predict(force=True)
            assert self._last_error is None
            assert not self.step_and_predict()
            base.reset_buf = [False]
            flags["anchor_pos"] = [1]
            command.time_steps.clone.return_value.item.return_value = 12
            assert self.step_and_predict(force=True)
            assert "anchor_pos" in self._last_error and "local frame 7/50" in self._last_error
            assert self.step_and_predict(force=True)
            flags["anchor_ori"] = [1]
            assert self.step_and_predict(force=True)
            assert "anchor_ori" in self._last_error
            base.reset_buf = [True]
            command.time_steps.clone.return_value.item.return_value = 55
            assert self.step_and_predict(force=True)
            assert "Last loop: drift" in self._last_error
            self._handle_gui_reset(True)
            assert self._last_error is None
            flags.update(anchor_pos=[0], anchor_ori=[0])
            active.add("nan_detection")
            assert not self.step_and_predict(force=True)
            assert "Stopped" in self._last_error and "nan_detection" in self._last_error

    nan_detection = MagicMock()
    monkeypatch.setitem(
        sys.modules, "mjlab.envs.mdp.terminations", SimpleNamespace(nan_detection=nan_detection)
    )
    monkeypatch.setitem(
        sys.modules, "mjlab.managers.metrics_manager", SimpleNamespace(MetricsTermCfg=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules, "mjlab.managers.termination_manager", SimpleNamespace(TerminationTermCfg=SimpleNamespace)
    )
    monkeypatch.setitem(sys.modules, "viser", MagicMock())
    monkeypatch.setitem(sys.modules, "supermimic.scripts.train_utils", train)
    monkeypatch.setitem(sys.modules, "supermimic.scripts.viewers", MagicMock(SuperMimicViserViewer=Upstream))
    replay.main()
    assert events == [
        "setup",
        "reset",
        ("select", 0),
        "reset",
        ("select", 5),
        "clear",
        ("select", 5),
        "clear",
        ("select", 5),
        ("scrub", True),
        "clear",
        "clear",
        ("select", 5),
        "pause",
        "sync",
    ]
    output = capsys.readouterr().out
    assert output.count("Tracking drift: anchor_pos") == 1
    assert "drift: anchor_ori, anchor_pos" in output
    assert command.update_relative_body_poses.call_count == 5
    assert base.sim.forward.call_count == base.sim.sense.call_count == 5
    assert config.env.terminations == {
        "motion_end": 2,
        "safety": 3,
        "nan_detection": SimpleNamespace(func=nan_detection),
    }
    for name, term in tracking.items():
        assert config.env.metrics[name].func is term.func
        assert config.env.metrics[name].params is term.params
    assert config.env.commands["motion"].sampling_mode == "start"
    assert config.env.commands["motion"].resampling_time_range == (1e9, 1e9)
    assert config.env.sim.nconmax >= 128


def test_replay_reports_global_scrubber_offsets_in_loader_order(capsys):
    motion = SimpleNamespace(motion_names=["second", "first", "third"], motion_ends=np.array([5, 56, 80]))
    print_bones_frames(motion)
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "  second: Frame 0 (range 0-4)",
        "  first: Frame 5 (range 5-55)",
        "  third: Frame 56 (range 56-79)",
    ]


def test_cached_bones_launcher_selects_controller_and_clips(tmp_path):
    python = tmp_path / "supermimic/.venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/sh\n[ -z "$HF_TOKEN" ] || exit 9\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    env = dict(
        os.environ,
        SUPERMIMIC_WS=str(tmp_path),
        REPLAY_DATA=str(tmp_path),
        REPLAY_PORT="8123",
        HF_TOKEN="fake",
    )
    for run, expected in [
        ("lafan1-20261214-2.00h-h100-sxm", tmp_path / "m0-full-20261214-1907"),
        ("another-run", tmp_path / "another-run"),
        (tmp_path / "my run", tmp_path / "my run"),
    ]:
        args = subprocess.check_output(
            [REPLAY.with_name("replay-bones.sh"), run, "143", "17"], text=True, env=env
        ).splitlines()
        assert args[0] == f"Simulation: {expected} | BONES-SEED v1 IDs: 143 17"
        assert args[1:] == ["-B", str(REPLAY), str(expected), "--port", "8123", "--bones", "143", "17"]


def test_replay_reports_missing_run_before_importing_simulator(tmp_path):
    r = subprocess.run(
        [sys.executable, str(REPLAY), str(tmp_path), "--motion", "missing.npz"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 2
    assert "no args.txt" in r.stderr


def test_replay_rejects_unpacked_motion_directory(tmp_path):
    (tmp_path / "args.txt").touch()
    r = subprocess.run(
        [sys.executable, str(REPLAY), str(tmp_path), "--motion", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 2
    assert "not a packed motion directory or clip .npz" in r.stderr


def test_newest_checkpoint_ignores_dirs_without_an_actor(tmp_path):
    logs = tmp_path / "logs" / "task"
    for day in ("01", "02", "03"):
        path = logs / f"2026-12-{day}_12-00-00"
        path.mkdir(parents=True)
        if day != "03":
            (path / "actor.pt").touch()
    assert newest_checkpoint(tmp_path) == logs / "2026-12-02_12-00-00"
