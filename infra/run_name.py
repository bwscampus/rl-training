"""Name a completed single-GPU LAFAN1 run from its trainer records, offline."""

import argparse
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

LEGACY = dict(line.split() for line in Path(__file__).with_name("legacy-runs.txt").read_text().splitlines())
GPU_NAMES = {
    "NVIDIA H100 80GB HBM3": "h100-sxm",
    "NVIDIA H100 SXM": "h100-sxm",
    "NVIDIA H100 PCIe": "h100-pcie",
    "NVIDIA H100 NVL": "h100-nvl",
    "NVIDIA H200": "h200",
    "NVIDIA H200 NVL": "h200-nvl",
}


def run_name(run):
    def record(name):
        path = run / name
        if not path.is_file() or path.is_symlink():
            raise SystemExit(f"Missing or linked trainer record: {name}")
        return path.read_text().strip()

    gpu = GPU_NAMES.get(record("gpu.txt"))
    if not gpu:
        raise SystemExit("Expected one recognized GPU in gpu.txt (nvidia-smi --query-gpu=name)")
    try:
        start, end = (datetime.strptime(record(k), "%Y-%m-%dT%H:%M:%SZ") for k in ("started", "finished"))
    except ValueError:
        raise SystemExit("Expected UTC trainer timestamps (YYYY-MM-DDTHH:MM:SSZ)") from None
    seconds = int((end - start).total_seconds())
    if seconds <= 0:
        raise SystemExit("Trainer finish must follow start")
    hours = (Decimal(seconds) / 3600).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"lafan1-{start:%Y%m%d}-{hours}h-{gpu}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    directory = parser.parse_args().run
    print(LEGACY.get(directory.name) or run_name(directory))
