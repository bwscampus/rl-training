import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import packed
import pytest
import train_packed
from validate_actor import action_error, pack_obs, summarize


def test_pack_is_exact_and_byte_checked(tmp_path, monkeypatch):
    files = packed.manifest()
    assert len(files) == 10
    assert {Path(name).suffix for name in files} == {".json", ".npy"}
    for name in files:
        (tmp_path / name).write_bytes(b"test")
    with pytest.raises(ValueError, match="not the M0"):
        packed.verify(tmp_path)
    monkeypatch.setattr(packed, "manifest", lambda: dict.fromkeys(files, hashlib.sha256(b"test").hexdigest()))
    packed.verify(tmp_path)
    (tmp_path / "old.npz").touch()
    with pytest.raises(ValueError, match="exactly"):
        packed.verify(tmp_path)


def checkpoint(path, payload):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("data.pkl", payload)


def test_mid_save_interrupt_preserves_last_complete_pair(tmp_path):
    directory = tmp_path / "logs" / train_packed.TASK / "timestamp"
    directory.mkdir(parents=True)
    world, actor = directory / "world_model.pt", directory / "actor.pt"
    checkpoint(world, "old")
    checkpoint(actor, "old")
    previous = train_packed.snapshot(tmp_path, None)
    archive = tmp_path / "checkpoint.tar"
    first = archive.read_bytes()
    assert previous
    checkpoint(world, "new")
    os.utime(world, (previous[1] / 1e9 + 1,) * 2)
    assert train_packed.snapshot(tmp_path, previous) == previous
    actor.write_bytes(b"partial")
    os.utime(actor, (previous[1] / 1e9 + 2,) * 2)
    assert train_packed.snapshot(tmp_path, previous) == previous
    assert archive.read_bytes() == first
    checkpoint(actor, "new")
    os.utime(actor, (previous[1] / 1e9 + 3,) * 2)
    assert train_packed.snapshot(tmp_path, previous) != previous
    with tarfile.open(archive) as tar:
        assert tar.getnames() == [str(p.relative_to(tmp_path)) for p in (world, actor)]
        assert all(b"new" in tar.extractfile(member).read() for member in tar)


def test_staged_bootstrap_uses_only_public_pins_and_local_input(tmp_path):
    root = tmp_path / "rl-training"
    tools = tmp_path / "tools"
    infra = Path(train_packed.__file__).parent
    python = tmp_path / "supermimic_ws/supermimic/.venv/bin/python"
    python.parent.mkdir(parents=True)
    tools.mkdir()
    (root / "infra").mkdir(parents=True)
    (root / "rl-training.sha").write_text("a" * 40)
    shutil.copyfile(infra.parent / "pins.json", root / "pins.json")
    (root / "infra/packed.py").write_text(
        "import sys\nassert sys.argv[1].endswith('/motions/lafan1/packed')\n"
    )
    for tool in ("git", "uv", "dpkg", "nvidia-smi", python):
        path = tools / tool
        path.write_text('#!/bin/sh\necho "$0 $*" >> "$WS/calls"\n')
        path.chmod(0o755)
    subprocess.run(
        ["bash", str(infra / "bootstrap.sh"), "--staged"],
        env={
            "WS": str(tmp_path),
            "HOME": str(tmp_path),
            "RUNPOD_POD_ID": "test",
            "PATH": f"{tools}:{os.environ['PATH']}",
        },
        check=True,
    )
    calls = (tmp_path / "calls").read_text()
    assert "uv sync --locked" in calls and "bwscampus" not in calls
    for name in ("supermimic", "mjlab_research"):
        pin = json.loads((root / "pins.json").read_text())[name]
        assert pin["url"] in calls and pin["sha"] in calls


def test_staged_worker_is_bounded_local_only_and_never_evaluates(tmp_path, monkeypatch):
    root = tmp_path / "rl-training"
    (root / "infra").mkdir(parents=True)
    monkeypatch.setattr(train_packed, "ROOT", root)
    shutil.copyfile(Path(train_packed.__file__).with_name("curve.py"), root / "infra/curve.py")
    (root / "rl-training.sha").write_text("a" * 40)
    (root / "pins.json").write_text(
        json.dumps(dict.fromkeys(["supermimic", "mjlab_research"], {"sha": "b" * 40}))
    )
    monkeypatch.setattr(train_packed, "verify", lambda pack: None)
    scripts = tmp_path / "tools"
    scripts.mkdir()
    nvidia = (
        'test "$#" = 0 || test "$*" = "--query-gpu=name --format=csv,noheader" || exit 1\n'
        "echo NVIDIA H100 80GB HBM3"
    )
    for name, text in {"git": "echo " + "b" * 40, "nvidia-smi": nvidia}.items():
        tool = scripts / name
        tool.write_text("#!/bin/sh\n" + text)
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{scripts}:{os.environ['PATH']}")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("HF_TOKEN", "fake")
    sm = tmp_path / "supermimic_ws/supermimic"
    (sm / ".venv/bin").mkdir(parents=True)
    (sm / ".venv/bin/python").symlink_to(sys.executable)
    fake = sm / "src/supermimic/scripts/train.py"
    fake.parent.mkdir(parents=True)
    fake.write_text(
        """import os, sys, time, zipfile
from pathlib import Path
assert os.environ['WANDB_MODE'] == 'disabled' and 'HF_TOKEN' not in os.environ
assert sys.argv[1:] == Path('args.txt').read_text().splitlines()
path = Path('logs', sys.argv[1], 'timestamp')
path.mkdir(parents=True)
for name in ['world_model.pt', 'actor.pt']:
    with zipfile.ZipFile(path / name, 'w') as z:
        z.writestr('data.pkl', 'fake')
print('Learning iteration 1/32000\\nMean reward: 40\\nMean episode length: 500\\nTime elapsed: 00:00:01')
time.sleep(60)
"""
    )
    run = tmp_path / "runs/lafan1-test"
    train_packed.train(tmp_path, run.name, 1)
    assert (run / "gpu.txt").read_text().strip() == "NVIDIA H100 80GB HBM3"
    assert (run / "exit_code").read_text().strip() == "124"
    assert (run / "checkpoint.tar").is_file() and (run / "curve.csv").is_file()
    assert set(p.suffix for p in run.rglob("*")) <= {
        "",
        ".sha",
        ".txt",
        ".tar",
        ".pt",
        ".csv",
        ".log",
        ".sha256",
    }
    assert (run / "args.txt").read_text().splitlines() == [
        train_packed.TASK,
        "--motion-file",
        str(tmp_path / "motions/lafan1/packed"),
        "--runner.actor-obs",
        "proprio",
        "--runner.history-length",
        "10",
        "--runner.max-iterations",
        "320000",
        "--env.seed",
        "0",
    ]
    with pytest.raises(FileExistsError):
        train_packed.train(tmp_path, run.name, 1)


@pytest.mark.parametrize("name,seconds", [("../m0", 60), ("lafan1-test", 3301), ("lafan1-test", 0)])
def test_budget_and_name_checked_before_start(name, seconds):
    r = subprocess.run([sys.executable, train_packed.__file__, name, "--seconds", str(seconds)])
    assert r.returncode == 2


def test_term_major_history_and_goal_not_interleaved():
    torch = pytest.importorskip("torch")
    history = torch.arange(12).reshape(2, 2, 3)
    goal = torch.tensor([[12], [13]])
    assert pack_obs(history, goal, [2, 1]).tolist() == [
        [0, 1, 3, 4, 2, 5, 12],
        [6, 7, 9, 10, 8, 11, 13],
    ]


def test_parity_checks_every_action_and_rejects_nan():
    assert action_error(np.zeros(29), np.eye(29)[-1]) == 1.0
    for bad in (np.zeros(28), np.full(29, np.nan)):
        with pytest.raises(ValueError):
            action_error(np.zeros(29), bad)


def test_comparison_refuses_mismatched_baseline(tmp_path):
    text = "clip,budget,actor_sha256,stop,fall_proxy,steps,normalized_return,mpkpe_m,root_relative_mpkpe_m\n"
    text += "".join(f"clip{i},5,abc,motion_end,False,5,0.9,1,0.1\n" for i in range(40))
    for key in ("torch", "onnx"):
        (tmp_path / f"{key}.csv").write_text(text)
    baseline = tmp_path / "ref.csv"
    baseline.write_text(text.replace(",0.9,", ",0.8,"))
    summarize(tmp_path, baseline)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["onnx_minus_baseline"]["normalized_return"] == pytest.approx(0.1)
    assert summary["torch"]["completed"] == 40
    baseline.write_text(text.replace("clip1,", "other,"))
    with pytest.raises(ValueError, match="same 40"):
        summarize(tmp_path, baseline)
