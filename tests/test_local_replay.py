"""infra/replay.sh with git, uv, rclone and curl faked: .env handling, errors, pulls and reruns."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "pins.json").read_text())
SECRET = "fake-secret-value-7f3a"

FAKE_GIT = """#!/usr/bin/env bash
echo "git $*" >> "$FAKE/calls"
if [ "$1" = clone ]; then d=${*: -1}; mkdir -p "$d/.git"; echo none > "$d/.git/FAKE_HEAD"; exit 0; fi
[ "$1" = -C ] || exit 0
dir=$2; shift 2
case "$1" in
  rev-parse) cat "$dir/.git/FAKE_HEAD" ;;
  status) [ -n "${FAKE_DIRTY:-}" ] && echo " M src/x.py"; exit 0 ;;
  cat-file) exit 1 ;;
  checkout) echo "$4" > "$dir/.git/FAKE_HEAD" ;;
esac
"""

FAKE_UV = """#!/usr/bin/env bash
if [[ "$7" == */cache_replay.py ]]; then exec "$FAKE_PYTHON" -B "${@:7}"; fi
echo "uv $*" >> "$FAKE/calls"
if [ "$1" = run ]; then
  test -f "$7/args.txt" && test -e "$9" || exit 8
  sleep "${FAKE_UV_RUN_S:-0}"
fi
env | grep -c '^R2_' > "$FAKE/uv_r2_vars" || true
"""

FAKE_RCLONE = """#!/usr/bin/env bash
echo "rclone $*" >> "$FAKE/calls"
[ "$RCLONE_CONFIG_R2_SECRET_ACCESS_KEY" = "$FAKE_SECRET" ] || exit 9
src=$7; dst=$8
[ ! -e "$dst" ] || exit 10
version=${FAKE_VERSION:-first}
case "$src" in
  */runs/*) mkdir -p "$dst/logs/task/2026-12-14_19-11-12"; d="$dst/logs/task/2026-12-14_19-11-12"
             echo "$version" > "$dst/args.txt"
             echo "$version" > "$d/actor.pt"
             if [ "$FAKE_FAIL" != checkpoint ]; then echo "$version" > "$d/world_model.pt"; fi ;;
  */packed) mkdir -p "$dst"
            echo "[\\"$version\\"]" > "$dst/motion_names.json"
            echo '["hip"]' > "$dst/joint_names.json"
            for f in fps motion_ends joint_pos joint_vel root_pos_w root_quat_w root_ang_vel_w root_lin_vel_w; do
              echo "$version" > "$dst/$f.npy"
            done
            case "$FAKE_FAIL" in
              rclone) exit 2 ;;
              motion) rm "$dst/joint_vel.npy" ;;
              empty) echo '[]' > "$dst/motion_names.json" ;;
            esac ;;
esac
"""

FAKE_CURL = """#!/usr/bin/env bash
n=$(( $(cat "$FAKE/curls" 2>/dev/null || echo 0) + 1 )); echo $n > "$FAKE/curls"
[ -n "${FAKE_UP_AFTER:-}" ] && [ "$n" -gt "$FAKE_UP_AFTER" ] && exit 0
exit "${FAKE_CURL_RC:-7}"
"""

FAKE_MAC = {
    "uname": '#!/usr/bin/env bash\n[ "$1" = -m ] && echo "${FAKE_ARCH:-arm64}" || echo Darwin\n',
    "sw_vers": '#!/usr/bin/env bash\necho "${FAKE_MACOS:-15.2}"\n',
    "xcode-select": "#!/usr/bin/env bash\necho /Library/Developer/CommandLineTools\n",
    "open": '#!/usr/bin/env bash\necho "open $*" >> "$FAKE/calls"\n',
}


@pytest.fixture
def home(tmp_path):
    fake = tmp_path / "fake"
    (fake / "bin").mkdir(parents=True)
    for name, body in (("git", FAKE_GIT), ("uv", FAKE_UV), ("rclone", FAKE_RCLONE), ("curl", FAKE_CURL)):
        exe = fake / "bin" / name
        exe.write_text(body)
        exe.chmod(0o755)
    return tmp_path


def as_mac(home):
    for name, body in FAKE_MAC.items():
        exe = home / "fake" / "bin" / name
        exe.write_text(body)
        exe.chmod(0o755)


def replay(home, *args, env_file="", **env):
    (home / ".env").write_text(env_file)
    e = {k: v for k, v in os.environ.items() if not k.startswith(("R2_", "REPLAY_", "SUPERMIMIC_", "UV_"))}
    e.update(
        HOME=str(home),
        FAKE=str(home / "fake"),
        FAKE_SECRET=SECRET,
        FAKE_PYTHON=sys.executable,
        PATH=f"{home}/fake/bin:{e['PATH']}",
        REPLAY_ENV_FILE=str(home / ".env"),
        REPLAY_OPEN_BROWSER="0",
    )
    e.update(env)
    return subprocess.run(
        ["bash", str(ROOT / "infra" / "replay.sh"), *args], env=e, capture_output=True, text=True, timeout=60
    )


def calls(home):
    f = home / "fake" / "calls"
    return f.read_text().splitlines() if f.exists() else []


R2 = f"R2_ACCOUNT_ID=acct\nR2_BUCKET=bws-supermimic\nR2_ACCESS_KEY_ID=key-id\nR2_SECRET_ACCESS_KEY={SECRET}\n"
RUN = "m0-full-20261214-1907"
PACK = "lafan1-packed"


def test_first_run_pins_syncs_pulls_and_launches_then_a_rerun_reuses_pins_and_refreshes_data(home):
    r = replay(home, env_file=R2)
    assert r.returncode == 0, r.stderr
    log = calls(home)
    for name in ("supermimic", "mjlab_research"):
        assert f"git clone --quiet {PINS[name]['url']} {home}/supermimic_ws/{name}" in log
        assert (home / "supermimic_ws" / name / ".git" / "FAKE_HEAD").read_text().strip() == PINS[name]["sha"]
    pulls = [c for c in log if c.startswith("rclone copy")]
    assert len(pulls) == 2
    assert "r2:bws-supermimic/supermimic/runs/m0-full-20261214-1907" in pulls[0]
    assert "--include /args.txt" in pulls[0] and "world_model.pt" in pulls[0]
    assert "r2:bws-supermimic/supermimic/motions/lafan1/packed " in pulls[1]
    assert "--include /*.npy --include /*.json" in pulls[1]
    (launch,) = [c for c in log if c.startswith("uv run")]
    data = home / "supermimic-data"
    stage = Path(pulls[0].split()[8]).parent
    assert stage.parent == data and not stage.exists()
    assert f"{stage}/{RUN} --motion {stage}/{PACK}" in launch
    assert launch.endswith("--device cpu --port 8080")
    assert (home / "fake" / "uv_r2_vars").read_text().strip() == "0"

    local_actor = data / RUN / "logs" / "task" / "2099" / "actor.pt"
    local_actor.parent.mkdir()
    local_actor.write_text("local only")
    extra = data / PACK / "notes.txt"
    extra.write_text("keep")
    (home / "fake" / "calls").unlink()
    r = replay(home, env_file=R2, FAKE_VERSION="fresh")
    assert r.returncode == 0, r.stderr
    log = calls(home)
    assert not [c for c in log if c.startswith(("git clone", "git -C")) and "rev-parse" not in c]
    pulls = [c for c in log if c.startswith("rclone copy")]
    assert len(pulls) == 2
    stage2 = Path(pulls[0].split()[8]).parent
    assert stage2 != stage and not stage2.exists()
    assert any(f"{stage2}/{RUN} --motion {stage2}/{PACK}" in c for c in log if c.startswith("uv run"))
    assert (data / RUN / "args.txt").read_text().strip() == "fresh"
    assert (data / PACK / "joint_pos.npy").read_text().strip() == "fresh"
    assert local_actor.read_text() == "local only" and extra.read_text() == "keep"


@pytest.mark.parametrize("failure", ["checkpoint", "motion", "empty", "rclone"])
def test_failed_refresh_does_not_launch_or_replace_either_cache(home, failure):
    assert replay(home, env_file=R2).returncode == 0
    data = home / "supermimic-data"
    before = {p: p.read_bytes() for p in data.rglob("*") if p.is_file()}
    (home / "fake" / "calls").unlink()
    r = replay(home, env_file=R2, FAKE_VERSION="fresh", FAKE_FAIL=failure)
    assert r.returncode != 0 and "R2" in r.stderr
    assert not any(c.startswith("uv run") for c in calls(home))
    assert not list(data.glob(".replay.*"))
    assert {p: p.read_bytes() for p in data.rglob("*") if p.is_file()} == before


def test_cache_write_error_rolls_back_and_cannot_follow_a_symlink(home):
    assert replay(home, env_file=R2).returncode == 0
    data = home / "supermimic-data"
    (data / PACK).rename(home / "personal")
    (data / PACK).symlink_to(home / "personal")
    r = replay(home, env_file=R2, FAKE_VERSION="fresh")
    assert r.returncode != 0 and "symlink" in r.stderr
    assert (data / RUN / "args.txt").read_text().strip() == "first"
    assert (home / "personal" / "joint_pos.npy").read_text().strip() == "first"


def test_check_is_read_only_and_cached_defaults_still_require_r2(home):
    r = replay(home, "check", env_file=R2)
    assert r.returncode == 0 and r.stdout.count("refresh from R2") == 2
    assert calls(home) == [] and not (home / "fake" / "curls").exists()
    data = home / "supermimic-data"
    assert not data.exists()
    assert replay(home, env_file=R2).returncode == 0
    (home / "fake" / "calls").unlink()
    for args in [(), ("check",)]:
        r = replay(home, *args)
        assert r.returncode == 1 and "set both REPLAY_RUN_DIR and REPLAY_MOTION" in r.stderr
        assert not any(c.startswith(("rclone", "uv")) for c in calls(home))
    r = replay(home, REPLAY_RUN_DIR=str(data / RUN), REPLAY_MOTION=str(data / PACK))
    assert r.returncode == 0 and not any(c.startswith("rclone") for c in calls(home))


@pytest.mark.parametrize("setting", ["REPLAY_RUN_DIR", "REPLAY_MOTION"])
def test_explicit_paths_never_pull_even_when_missing_or_equal_to_defaults(home, setting):
    path = home / "supermimic-data" / (RUN if setting == "REPLAY_RUN_DIR" else PACK)
    local = {setting: str(path)}
    r = replay(home, env_file=R2, **local)
    assert r.returncode == 1 and setting in r.stderr
    assert calls(home) == [] and not path.exists()
    assert replay(home, env_file=R2).returncode == 0
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}
    (home / "fake" / "calls").unlink()
    r = replay(home, env_file=R2, REPLAY_RUN="another-run", FAKE_VERSION="fresh", **local)
    assert r.returncode == 0, r.stderr
    (pull,) = [c for c in calls(home) if c.startswith("rclone copy")]
    assert ("motions/lafan1/packed" if setting == "REPLAY_RUN_DIR" else "runs/another-run") in pull
    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before


def test_secrets_are_never_printed_or_written(home):
    r = replay(home, env_file=R2)
    assert r.returncode == 0, r.stderr
    assert SECRET not in r.stdout + r.stderr
    leaked = [
        p
        for p in home.rglob("*")
        if p.is_file() and p.name != ".env" and SECRET in p.read_text(errors="ignore")
    ]
    assert leaked == []
    assert not list(home.rglob("rclone.conf")) and not list(home.rglob(".netrc"))


def test_env_file_is_parsed_not_executed(home):
    marker = home / "pwned"
    env_file = (
        f'# comment\nREPLAY_PORT=8099  # trailing\nexport REPLAY_DEVICE="cpu"\n'
        f"REPLAY_DATA=~/my data\nR2_BUCKET=$(touch {marker})\nBOGUS=1\n"
    )
    r = replay(home, "check", env_file=env_file)
    assert not marker.exists()
    assert "unknown key BOGUS ignored" in r.stdout
    assert f"{home}/my data/m0-full-20261214-1907" in r.stdout
    r = replay(home, env_file="this line is wrong\n")
    assert r.returncode == 1 and "line 1 is not KEY=VALUE" in r.stderr and "wrong" not in r.stderr


def test_environment_wins_over_env_file(home):
    r = replay(home, env_file=R2 + "REPLAY_PORT=8099\n", REPLAY_PORT="8123")
    assert r.returncode == 0, r.stderr
    assert [c for c in calls(home) if c.startswith("uv run")][0].endswith("--port 8123")


def test_missing_files_without_r2_fail_before_any_download_or_install(home):
    r = replay(home, env_file="R2_BUCKET=bws-supermimic\n")
    assert r.returncode == 1
    assert "set R2_ACCOUNT_ID R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY in" in r.stderr
    assert "no checkpoint at" in r.stdout and "no motions at" in r.stdout
    assert calls(home) == []


def test_local_files_need_no_r2(home):
    run = home / "elsewhere" / "run"
    (run / "logs" / "t" / "d").mkdir(parents=True)
    (run / "args.txt").touch()
    (run / "logs" / "t" / "d" / "actor.pt").touch()
    (run / "logs" / "t" / "d" / "world_model.pt").touch()
    clip = home / "elsewhere" / "walk.npz"
    clip.touch()
    r = replay(home, env_file=f"REPLAY_RUN_DIR={run}\nREPLAY_MOTION={clip}\n")
    assert r.returncode == 0, r.stderr
    assert not [c for c in calls(home) if c.startswith("rclone")]
    assert f"{run} --motion {clip}" in [c for c in calls(home) if c.startswith("uv run")][0]


def test_a_busy_port_and_bad_settings_are_named(home):
    r = replay(home, env_file=R2, FAKE_CURL_RC="0")
    assert r.returncode == 1 and "port 8080 is in use" in r.stderr
    r = replay(home, env_file=R2 + "REPLAY_DEVICE=mps\n")
    assert r.returncode == 1 and "REPLAY_DEVICE must be cpu or cuda:N" in r.stderr


def test_a_checkout_with_local_changes_is_left_alone(home):
    d = home / "supermimic_ws" / "mjlab_research" / ".git"
    d.mkdir(parents=True)
    (d / "FAKE_HEAD").write_text("other\n")
    r = replay(home, env_file=R2, FAKE_DIRTY="1")
    assert r.returncode == 1 and "has local changes" in r.stderr
    assert (d / "FAKE_HEAD").read_text() == "other\n"


def test_a_mac_opens_the_browser_once_the_viewer_answers(home):
    as_mac(home)
    r = replay(home, env_file=R2, REPLAY_OPEN_BROWSER="1", FAKE_UP_AFTER="2", FAKE_UV_RUN_S="4")
    assert r.returncode == 0, r.stderr
    assert "open http://127.0.0.1:8080" in calls(home)


@pytest.mark.parametrize(
    ("arch", "macos", "message"),
    [("x86_64", "15.2", "Apple Silicon (arm64) only"), ("arm64", "13.6", "needs macOS 14 or newer")],
)
def test_macs_the_pinned_wheels_do_not_cover_are_refused_up_front(home, arch, macos, message):
    as_mac(home)
    r = replay(home, "check", env_file=R2, FAKE_ARCH=arch, FAKE_MACOS=macos)
    assert r.returncode == 1 and message in r.stderr
    r = replay(home, env_file=R2, FAKE_ARCH=arch, FAKE_MACOS=macos)
    assert r.returncode == 1 and calls(home) == []


def test_a_mac_replays_on_cpu_only(home):
    as_mac(home)
    r = replay(home, env_file=R2 + "REPLAY_DEVICE=cuda:0\n")
    assert r.returncode == 1 and "macOS replays on cpu only" in r.stderr


def test_env_example_holds_only_known_keys_and_no_secret_values(home):
    example = (ROOT / ".env.example").read_text()
    r = replay(home, "check", env_file=example)
    assert "unknown key" not in r.stdout
    values = dict(line.split("=", 1) for line in example.splitlines() if line and not line.startswith("#"))
    assert values["R2_ACCESS_KEY_ID"] == values["R2_SECRET_ACCESS_KEY"] == values["R2_ACCOUNT_ID"] == ""


def test_an_interrupted_checkpoint_pull_is_pulled_again(home):
    d = home / "supermimic-data" / "m0-full-20261214-1907" / "logs" / "task" / "2026-12-14_19-11-12"
    d.mkdir(parents=True)
    (d.parents[2] / "args.txt").touch()
    (d / "actor.pt").touch()
    r = replay(home, "check", env_file=R2)
    assert "todo  checkpoint" in r.stdout
    r = replay(home, env_file=R2)
    assert r.returncode == 0, r.stderr
    assert any("supermimic/runs/m0-full-20261214-1907" in c for c in calls(home) if c.startswith("rclone"))
    assert (d / "world_model.pt").exists()
