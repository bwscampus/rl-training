import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import replay
from replay import print_bones_frames
from run_checkpoint import newest_checkpoint

REPLAY = Path(__file__).resolve().parents[1] / "infra" / "replay.py"


def test_viewer_reapplies_dropdown_on_start_and_auto_reset_only(tmp_path, monkeypatch):
    (tmp_path / "args.txt").touch()
    (tmp_path / "motion_names.json").touch()
    monkeypatch.setattr(sys, "argv", ["replay.py", str(tmp_path), "--motion", str(tmp_path)])
    monkeypatch.setattr(replay, "newest_checkpoint", lambda _: tmp_path)
    monkeypatch.setattr(replay, "load_training_config", MagicMock())
    monkeypatch.setattr(replay, "load_models", lambda *_: (MagicMock(), MagicMock()))
    events = []

    class Upstream:
        def __init__(self, env, **kwargs):
            self.env = env
            self._sim_lock = nullcontext()

        def setup(self):
            events.append("setup")

        def reset_environment(self):
            events.append("reset")

        def _apply_selected_clip(self):
            events.append("select")

        def step_and_predict(self, *, force):
            return force

        def run(self):
            self.setup()
            self.env.unwrapped.reset_buf = [False]
            assert self.step_and_predict(force=True)
            self.env.unwrapped.reset_buf = [True]
            assert self.step_and_predict(force=True)
            assert not self.step_and_predict()
            assert self.step_and_predict(force=True)

    monkeypatch.setitem(sys.modules, "viser", MagicMock())
    monkeypatch.setitem(sys.modules, "supermimic.scripts.train_utils", MagicMock())
    monkeypatch.setitem(sys.modules, "supermimic.scripts.viewers", MagicMock(SuperMimicViserViewer=Upstream))
    replay.main()
    assert events == ["setup", "reset", "select", "select"]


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
