"""Download Unitree's G1 retarget of LAFAN1 and convert it with mjlab's own csv_to_npz.

Writes OUT/npz/<clip>.npz (one per clip) and OUT/packed/ (all clips, mjlab's
pack_motions format, which train.py's --motion-file takes). Clips already
converted are skipped, so a rerun on a populated volume only fills gaps.

  uv run --project /workspace/supermimic_ws/supermimic python infra/prep_lafan.py --out /workspace/motions/lafan1 [--clips run1_subject5]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch

REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
# csv_to_npz always writes here before its (disabled) wandb upload.
CSV_TO_NPZ_OUT = Path("/tmp/motion.npz")


def clip_names() -> list[str]:
    with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}") as r:
        files = [s["rfilename"] for s in json.load(r)["siblings"]]
    return sorted(Path(f).stem for f in files if f.startswith("g1/") and f.endswith(".csv"))


def download(name: str, csv_dir: Path) -> Path:
    path = csv_dir / f"{name}.csv"
    if not path.exists():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/g1/{name}.csv"
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clips", nargs="*", help="clip names (default: all 40)")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    # csv_to_npz links a wandb artifact, which offline mode refuses.
    os.environ["WANDB_MODE"] = "disabled"

    from mjlab.scripts import csv_to_npz, pack_motions

    names = a.clips or clip_names()
    csv_dir, npz_dir = a.out / "csv", a.out / "npz"
    csv_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        out = npz_dir / f"{name}.npz"
        if out.exists():
            continue
        print(f"[prep] {name}")
        csv_to_npz.main(input_file=str(download(name, csv_dir)), output_name=name, device=a.device)
        shutil.move(CSV_TO_NPZ_OUT, out)

    packed = a.out / "packed"
    pack_motions.main(str(npz_dir / "*.npz"), str(packed))
    fps = float(np.load(packed / "fps.npy")[0])
    frames = int(np.load(packed / "motion_ends.npy")[-1])
    print(f"[prep] {len(names)} clips, {frames} frames, {frames / fps / 3600:.2f} h")


if __name__ == "__main__":
    main()
