"""m0.sh with uv, git checkouts and the GPU faked: what it records and how it exits."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_UV = """#!/usr/bin/env bash
case "$*" in
  *train.py*) echo "WANDB_MODE=$WANDB_MODE" > "$FAKE/wandb_mode"; echo "$*" > "$FAKE/train_args"
              cat "$FAKE/train.log" 2>/dev/null; exit "${FAKE_TRAIN_RC:-0}" ;;
  *export_onnx.py*) echo "$*" > "$FAKE/export_args"; echo "[export] fake"; exit "${FAKE_EXPORT_RC:-0}" ;;
esac
"""

FAKE_FAIL = """#!/usr/bin/env bash
echo "$0 $*" >> "$FAKE/failed_calls"
exit 22
"""


@pytest.fixture
def ws(tmp_path):
    for repo in ("supermimic_ws/supermimic", "supermimic_ws/mjlab_research"):
        d = tmp_path / repo
        d.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(d),
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "x",
            ],
            check=True,
        )
    fake = tmp_path / "fake"
    (fake / "bin").mkdir(parents=True)
    for name, body in (("uv", FAKE_UV), ("rclone", FAKE_FAIL), ("curl", FAKE_FAIL)):
        exe = fake / "bin" / name
        exe.write_text(body)
        exe.chmod(0o755)
    return tmp_path


def m0(ws, mode, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "R2_", "RUNPOD_"))}
    e.update(WS=str(ws), RL=str(ROOT), FAKE=str(ws / "fake"), PATH=f"{ws}/fake/bin:{e['PATH']}", **env)
    return subprocess.run(
        ["bash", str(ROOT / "infra" / "m0.sh"), mode], env=e, capture_output=True, text=True, timeout=60
    )


def run_dir(ws):
    (d,) = (ws / "runs").iterdir()
    return d


def test_a_run_records_its_commits_command_and_curve_outside_the_repos(ws):
    r = m0(ws, "full")
    assert r.returncode == 0, r.stderr
    d = run_dir(ws)
    assert d.name.startswith("m0-full-")
    for f in (
        "supermimic.sha",
        "mjlab_research.sha",
        "rl-training.sha",
        "command.txt",
        "args.txt",
        "nvidia-smi.txt",
        "train.log",
        "curve.txt",
        "exit_code",
        "export_exit_code",
    ):
        assert (d / f).exists(), f
    args = (ws / "fake" / "train_args").read_text()
    assert "--runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations 320000" in args
    assert f"--motion-file {ws}/motions/lafan1/packed" in args
    assert "run1_subject5.npz" in (ws / "fake" / "export_args").read_text()


def test_wandb_is_offline_without_a_key_and_online_with_one(ws):
    m0(ws, "smoke")
    assert (ws / "fake" / "wandb_mode").read_text().strip() == "WANDB_MODE=offline"
    m0(ws, "smoke", WANDB_API_KEY="k")
    assert (ws / "fake" / "wandb_mode").read_text().strip() == "WANDB_MODE=online"


def test_the_smoke_run_is_stock_apart_from_the_local_clip(ws):
    m0(ws, "smoke")
    args = (ws / "fake" / "train_args").read_text()
    assert args.split("train.py ")[1].split() == [
        "SuperMimic-GenCoord-G1",
        "--motion-file",
        f"{ws}/motions/lafan1_run1_subject5/packed",
    ]


@pytest.mark.parametrize("rc,ok", [(0, True), (124, True), (1, False)])
def test_only_success_or_the_time_limit_passes(ws, rc, ok):
    r = m0(ws, "smoke", FAKE_TRAIN_RC=str(rc))
    assert (r.returncode == 0) == ok
    assert (run_dir(ws) / "exit_code").read_text().strip() == str(rc)
    assert (run_dir(ws) / "export_exit_code").exists() == ok


def test_a_failed_export_fails_the_run(ws):
    r = m0(ws, "full", FAKE_EXPORT_RC="1")
    assert r.returncode != 0
    assert (run_dir(ws) / "export_exit_code").read_text().strip() == "1"


def test_a_failed_final_r2_push_fails_the_run(ws):
    r2 = dict(R2_ACCOUNT_ID="a", R2_ACCESS_KEY_ID="k", R2_SECRET_ACCESS_KEY="s", R2_BUCKET="b")
    r = m0(ws, "smoke", **r2)
    assert r.returncode != 0
    assert "final R2 push failed" in r.stdout


def test_a_failed_termination_is_not_reported_as_success(ws):
    r = m0(ws, "all", RUNPOD_API_KEY="k", RUNPOD_POD_ID="pod1")
    assert r.returncode == 3
    assert "TERMINATION FAILED" in r.stderr
    assert "curl" in (ws / "fake" / "failed_calls").read_text()
