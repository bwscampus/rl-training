import subprocess
import sys
from pathlib import Path

from run_checkpoint import newest_checkpoint

REPLAY = Path(__file__).resolve().parents[1] / "infra" / "replay.py"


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
