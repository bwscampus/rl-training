"""Run pinned train.py on a staged LAFAN1 pack. No provisioning, publishing or teardown."""

import argparse
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

from packed import MANIFEST, RUN_ID, verify

ROOT = Path(__file__).resolve().parents[1]
TASK = "SuperMimic-GenCoord-G1"


def snapshot(run, previous):
    """Upstream rewrites world then actor in place. Publish only a stable, complete pair."""
    actor = next(run.glob(f"logs/{TASK}/*/actor.pt"), None)
    if actor is None:
        return previous
    files = (actor.with_name("world_model.pt"), actor)

    def times():
        return tuple(p.stat().st_mtime_ns for p in files)

    current = times()
    if current[0] > current[1] or current == previous:
        return previous
    stage = run / ".checkpoint.tmp"
    try:
        with tarfile.open(stage, "w") as tar:
            for path in files:
                data = io.BytesIO(path.read_bytes())
                with zipfile.ZipFile(data) as z:
                    if not z.namelist() or z.testzip() is not None:
                        return previous
                member = tarfile.TarInfo(path.relative_to(run).as_posix())
                member.size = data.seek(0, io.SEEK_END)
                data.seek(0)
                tar.addfile(member, data)
    except (zipfile.BadZipFile, EOFError):
        return previous
    if times() != current:
        return previous
    stage.replace(run / "checkpoint.tar")
    return current


def supervise(proc, run, seconds):
    deadline = time.monotonic() + seconds
    saved = None
    try:
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                return proc.wait(timeout=min(3, remaining)), saved
            except subprocess.TimeoutExpired:
                if time.monotonic() < deadline:
                    saved = snapshot(run, saved)
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=20)
            return 124, saved
        except subprocess.TimeoutExpired:
            return 137, saved
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def train(ws, run_id, seconds):
    pack = ws / "motions/lafan1/packed"
    verify(pack)
    repos = ws / "supermimic_ws"
    sm = repos / "supermimic"
    revision = (ROOT / "rl-training.sha").read_text().strip()
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise SystemExit("expected staged rl-training.sha")
    commits = {"rl-training": revision}
    pins = json.loads((ROOT / "pins.json").read_text())
    for name in ("supermimic", "mjlab_research"):
        sha = subprocess.check_output(["git", "-C", repos / name, "rev-parse", "HEAD"], text=True).strip()
        if sha != pins[name]["sha"]:
            raise SystemExit(f"wrong {name} pin")
        commits[name] = sha

    run = ws / "runs" / run_id
    run.mkdir(parents=True)
    for name, sha in commits.items():
        (run / f"{name}.sha").write_text(sha + "\n")
    shutil.copyfile(MANIFEST, run / MANIFEST.name)
    with (run / "nvidia-smi.txt").open("w") as f:
        subprocess.run(["nvidia-smi"], check=True, stdout=f, timeout=10)
    with (run / "gpu.txt").open("w") as f:
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], check=True, stdout=f, timeout=10
        )
    args = [
        TASK,
        "--motion-file",
        str(pack),
        "--runner.actor-obs",
        "proprio",
        "--runner.history-length",
        "10",
        "--runner.max-iterations",
        "320000",
        "--env.seed",
        "0",
    ]
    command = [str(sm / ".venv/bin/python"), str(sm / "src/supermimic/scripts/train.py"), *args]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "WANDB_", "RUNPOD_"))}
    env.update(WANDB_MODE="disabled", WANDB_BASE_URL="http://127.0.0.1:1", PYTHONUNBUFFERED="1")
    (run / "args.txt").write_text("\n".join(args) + "\n")
    (run / "command.txt").write_text(
        f"limit={seconds}s (SIGINT; SIGKILL after 20s)\n"
        "WANDB_MODE=disabled WANDB_BASE_URL=http://127.0.0.1:1 " + shlex.join(command) + "\n"
    )
    (run / "started").write_text(time.strftime("%FT%TZ\n", time.gmtime()))
    with (run / "train.log").open("w") as log:
        with subprocess.Popen(
            command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        ) as proc:
            status, saved = supervise(proc, run, seconds)
    (run / "finished").write_text(time.strftime("%FT%TZ\n", time.gmtime()))
    (run / "exit_code").write_text(f"{status}\n")
    saved = snapshot(run, saved)
    with (run / "curve.txt").open("w") as out:
        subprocess.run([sys.executable, ROOT / "infra/curve.py", run], check=True, stdout=out)
    if status not in (0, 124) or saved is None:
        raise SystemExit(f"train exit {status}, complete checkpoint: {saved is not None}")
    print(f"{run}: train exit {status} (124 = time limit); retrieve checkpoint.tar and logs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument(
        "--seconds", type=int, required=True, help="trainer limit, 1..3300; reserve teardown separately"
    )
    a = p.parse_args()
    if not RUN_ID.fullmatch(a.run_id) or not 1 <= a.seconds <= 3300:
        p.error("expected lafan1-<unique-id> and 1..3300 seconds")
    train(Path(os.environ.get("WS", "/workspace")).resolve(), a.run_id, a.seconds)


if __name__ == "__main__":
    main()
