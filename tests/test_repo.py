import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = (".npz", ".npy", ".csv", ".pt", ".pth", ".onnx", ".ckpt", ".pkl", ".bvh", ".fbx")
MAX_BYTES = 1_000_000


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / p for p in out.splitlines()]


def test_no_motion_data_or_checkpoints_are_in_git():
    """LAFAN1 (CC BY-NC-ND) and BONES-SEED (academic licence) stay on the volume and in private storage."""
    assert [p for p in tracked() if p.suffix in DATA] == []
    assert [p for p in tracked() if p.exists() and p.stat().st_size > MAX_BYTES] == []


def test_shell_scripts_parse():
    for script in (ROOT / "infra").glob("*.sh"):
        subprocess.run(["bash", "-n", str(script)], check=True)
