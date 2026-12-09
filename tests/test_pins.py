import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pins_name_the_bwscampus_forks_at_full_commits():
    pins = json.loads((ROOT / "pins.json").read_text())
    for name in ("supermimic", "mjlab_research"):
        assert pins[name]["url"] == f"https://github.com/bwscampus/{name}.git"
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
