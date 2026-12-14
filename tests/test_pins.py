import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pins_name_the_upstream_repos_at_full_commits():
    pins = json.loads((ROOT / "pins.json").read_text())
    for name in ("supermimic", "mjlab_research"):
        assert pins[name]["url"] == f"https://github.com/HybridRobotics/{name}.git"
        assert re.fullmatch(r"[0-9a-f]{40}", pins[name]["sha"])


def test_bootstrap_reads_the_same_pins_without_python():
    pins = json.loads((ROOT / "pins.json").read_text())
    script = ROOT / "infra" / "bootstrap.sh"
    pin_fn = re.search(r"^pin\(\) \{.*?^\}", script.read_text(), re.S | re.M).group(0)
    for name in ("supermimic", "mjlab_research"):
        for field in ("url", "sha"):
            out = subprocess.run(
                ["bash", "-c", f"RL={ROOT}; {pin_fn}; pin {name} {field}"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            assert out == pins[name][field]


def _git(*args, cwd=None):
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def _bootstrap_checkout(url, ref, dest):
    script = (ROOT / "infra" / "bootstrap.sh").read_text()
    fn = re.search(r"^checkout\(\) \{.*?^\}", script, re.S | re.M).group(0)
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; {fn}; checkout "$1" "$2" "$3"', "_", url, ref, str(dest)],
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
        capture_output=True,
        text=True,
        check=True,
    )


def test_bootstrap_repoints_a_checkout_cloned_from_the_old_fork(tmp_path):
    work = tmp_path / "work"
    _git("init", "-q", "-b", "main", str(work))
    _git("commit", "-q", "--allow-empty", "-m", "pinned", cwd=work)
    pinned = _git("rev-parse", "HEAD", cwd=work)
    _git("commit", "-q", "--allow-empty", "-m", "newer", cwd=work)
    upstream = tmp_path / "upstream.git"
    fork = tmp_path / "fork.git"
    _git("clone", "-q", "--bare", str(work), str(upstream))
    _git("clone", "-q", "--bare", str(work), str(fork))
    _git("branch", "fork-only", "main", cwd=fork)

    dest = tmp_path / "volume" / "supermimic"
    _git("clone", "-q", str(fork), str(dest))
    assert _git("rev-parse", "--verify", "-q", "origin/fork-only", cwd=dest)

    for _ in range(2):
        _bootstrap_checkout(str(upstream), pinned, dest)
        assert _git("remote", "get-url", "origin", cwd=dest) == str(upstream)
        assert _git("rev-parse", "HEAD", cwd=dest) == pinned
        assert "origin/fork-only" not in _git("branch", "-r", cwd=dest)


def test_bootstrap_clones_a_missing_checkout_at_the_pin(tmp_path):
    work = tmp_path / "work"
    _git("init", "-q", "-b", "main", str(work))
    _git("commit", "-q", "--allow-empty", "-m", "pinned", cwd=work)
    pinned = _git("rev-parse", "HEAD", cwd=work)
    _git("commit", "-q", "--allow-empty", "-m", "newer", cwd=work)
    dest = tmp_path / "volume" / "mjlab_research"
    _bootstrap_checkout(str(work), pinned, dest)
    assert _git("remote", "get-url", "origin", cwd=dest) == str(work)
    assert _git("rev-parse", "HEAD", cwd=dest) == pinned
