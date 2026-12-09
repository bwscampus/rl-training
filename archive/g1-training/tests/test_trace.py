from types import SimpleNamespace

import numpy as np
import pytest

from g1.core.config import NUM_JOINTS
from g1.envs.trace import Trace
from g1t.cli import main
from g1t.trace import compare, load, show


def sim_env(**settings):
    """A headless in-process twin (g1-lab's SimEnv), settings over ``g1.cli.run_settings``."""
    from g1.cli import run_settings
    from g1.envs import SimEnv
    return SimEnv(run_settings(**settings))


@pytest.mark.twin
def test_trace_records_and_compares_two_runs_of_a_chain(tmp_path, capsys):
    from g1.cli import run
    from g1.tools import Chain
    from g1.tools.routines import RoutineTool
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        assert run(Chain(RoutineTool(routine="tpose")), sim_env(trace=str(tmp_path / name / "trace.npz"))) is True
    a, b = load(tmp_path / "a"), load(tmp_path / "b" / "trace.npz")              # a run directory or the file
    assert str(a["env"]) == "sim" and len(a["t"]) == len(b["t"]) and a["q"].shape == (len(a["t"]), 29)
    assert np.isfinite(a["base_true"]).all() and np.isnan(a["q_cmd"][:, 0]).all()     # legs: never commanded
    text = compare(a, b)
    assert "left_shoulder_roll" in text and "left_knee" not in text and "warning" not in text
    line = next(l for l in text.splitlines() if l.startswith("left_shoulder_roll"))
    assert float(line.split()[-1]) == 0.0                                            # the twin repeats exactly
    capsys.readouterr()
    assert main(["trace", "show", str(tmp_path / "a")]) == 0
    assert "tracking RMS" in capsys.readouterr().out


def recorded(path, sag):
    """A trace.npz of 50 ticks holding joint 15 (left_shoulder_pitch) at 0.5 rad, measured ``sag`` below it."""
    tr = Trace(path, "sim")
    q_cmd = np.zeros(NUM_JOINTS)
    q_cmd[15] = 0.5
    for k in range(50):
        action = SimpleNamespace(joints=(15,), q=q_cmd, weight=1.0, kp=60.0, kd=1.5, base=None)
        q = np.zeros(NUM_JOINTS)
        q[15] = 0.5 - sag
        tr.add(k * 0.02, action, q, None, None, None, None)
    return tr.save()


def test_compare_and_show_read_what_g1_lab_records(tmp_path, capsys):
    recorded(tmp_path / "b" / "trace.npz", 0.1)
    a, b = load(recorded(tmp_path / "a" / "trace.npz", 0.0)), load(tmp_path / "b")     # the file or a run directory
    text = compare(a, b)
    line = next(l for l in text.splitlines() if l.startswith("left_shoulder_pitch"))
    assert float(line.split()[-1]) == pytest.approx(0.1) and "warning" not in text
    assert "left_knee" not in text                                                   # never commanded
    assert "tracking RMS 0.1000" in show(b)
    capsys.readouterr()
    assert main(["trace", "compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert "A-B RMS" in capsys.readouterr().out
