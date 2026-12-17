"""Prepare a local BONES-SEED G1 pilot set in the pinned SuperMimic environment."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

INPUT_FPS = 120
OUTPUT_FPS = 50
PILOT_MAX_CLIPS = 50
MAX_CSV_BYTES = 16 * 1024**2
MAX_SCAN_BYTES = 256 * 1024**2
MAX_MEMBERS = 4096
ROOT_POSITION = tuple(f"root_translate{axis}" for axis in "XYZ")
ROOT_ROTATION = tuple(f"root_rotate{axis}" for axis in "XYZ")
NAME_EXAMPLES = re.compile(r"\b(?:stairs?|ladder|box|chair|sit|climb|jump off 50\s*cm|look over fence)\b")
MOTION_ARRAYS = {
    "root_pos_w": "motion_base_poss",
    "root_quat_w": "motion_base_rots",
    "root_lin_vel_w": "motion_base_lin_vels",
    "root_ang_vel_w": "motion_base_ang_vels",
    "joint_pos": "motion_dof_poss",
    "joint_vel": "motion_dof_vels",
}


def read_csv(path: Path, joints: list[str]) -> np.ndarray:
    joint_columns = tuple(f"{name}_dof" for name in joints)
    expected = ("Frame", *ROOT_POSITION, *ROOT_ROTATION, *joint_columns)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if len(header) != len(expected) or set(header) != set(expected):
            raise ValueError(f"{path}: expected Frame, six root columns and the 29 named G1 joints")
        order = [header.index(name) for name in expected]
        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                if len(row) != len(header):
                    raise ValueError
                rows.append([float(row[i]) for i in order])
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: expected a complete numeric frame") from exc

    if len(rows) < 1 + math.ceil(2 * INPUT_FPS / OUTPUT_FPS):
        raise ValueError(f"{path}: need at least three resampled frames for mjlab's velocity calculation")
    data = np.asarray(rows)
    frames = data[:, 0]
    if not np.isfinite(data).all() or not np.all(frames == frames[0] + np.arange(len(frames))):
        raise ValueError(f"{path}: expected finite values and consecutive frame indices")
    if not np.equal(frames, np.floor(frames)).all():
        raise ValueError(f"{path}: expected integer frame indices")
    return np.column_stack(
        (
            data[:, 1:4] / 100,
            Rotation.from_euler("xyz", data[:, 4:7], degrees=True).as_quat(),
            np.deg2rad(data[:, 7:]),
        )
    )


def name_excluded(name: str) -> bool:
    return NAME_EXAMPLES.search(re.sub(r"[\W_]+", " ", name.lower())) is not None


def height_rejection(z: np.ndarray) -> str | None:
    if np.any(z < -0.12) or np.mean(z < -0.08) > 0.8:
        return "ground_penetration"
    high = np.r_[False, z > 0.20, False]
    edges = np.flatnonzero(high[1:] != high[:-1])
    if np.any(edges[1::2] - edges[::2] >= math.ceil(0.6 * OUTPUT_FPS)):
        return "elevated_support"
    return None


class PilotStream:
    def __init__(self, stream: gzip.GzipFile):
        self.stream = stream

    def read(self, size: int) -> bytes:
        remaining = MAX_SCAN_BYTES - self.stream.tell()
        if remaining <= 0:
            raise ValueError("pilot archive scan exceeds byte limit")
        return self.stream.read(min(size, remaining))


def stage_sample(source: Path, destination: Path, limit: int) -> None:
    if not 1 <= limit <= PILOT_MAX_CLIPS:
        raise ValueError(f"archive limit must be between 1 and {PILOT_MAX_CLIPS}")
    count = 0
    with (
        gzip.open(sys.stdin.buffer if source == Path("-") else source, "rb") as stream,
        tarfile.open(fileobj=PilotStream(stream), mode="r|") as archive,
    ):
        for index, member in enumerate(archive, start=1):
            if index > MAX_MEMBERS:
                raise ValueError("pilot archive scan exceeds member limit")
            path = Path(member.name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in member.name
                or not member.name.isprintable()
            ):
                raise ValueError("unsafe archive path")
            if member.isdir():
                continue
            if not member.isfile() or member.issparse() or member.size < 0:
                raise ValueError("expected regular archive files only")
            if len(path.parts) != 4 or path.parts[:2] != ("g1", "csv") or path.suffix != ".csv":
                continue
            if member.size > MAX_CSV_BYTES:
                raise ValueError("pilot CSV exceeds byte limit")
            target = destination / path.parent.name / path.name
            target.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
            if count == limit:
                return
    raise ValueError(f"expected {limit} g1/csv/<date>/*.csv archive members, found {count}")


def prepare(source: Path, output: Path, *, limit: int | None = None) -> dict:
    output = output.resolve()
    if output.exists() or any((p / ".git").exists() for p in output.parents):
        raise ValueError("output must be a new directory outside any git checkout")
    if limit is None:
        if source.is_file() or source == Path("-"):
            raise ValueError("archive input requires --limit")
        return _prepare_directory(source.resolve(), output)
    if source.is_dir():
        raise ValueError("--limit is only for a G1 .tar.gz archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as sample:
        stage_sample(source, Path(sample), limit)
        return _prepare_directory(Path(sample), output)


def _prepare_directory(source: Path, output: Path) -> dict:
    files = sorted(source.glob("*/*.csv"))
    if not files:
        raise ValueError("expected G1 CSVs under SOURCE/<date>/*.csv")
    if len(files) > PILOT_MAX_CLIPS:
        raise ValueError(f"pilot expects at most {PILOT_MAX_CLIPS} CSVs")

    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
    from mjlab.scripts.csv_to_npz import MotionLoader
    from mjlab.scripts.pack_motions import main as pack_motions

    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    data = mujoco.MjData(model)
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    if model.nq != 36 or len(joints) != 29 or model.joint(0).type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("expected the pinned floating-base G1 with 29 joints")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "prepared"
        root.mkdir(mode=0o700)
        npz_dir = root / "npz"
        npz_dir.mkdir()
        normalized = Path(staging) / "normalized.csv"
        accepted, rejected = [], {}
        for path in files:
            rel = path.relative_to(source).as_posix()
            if name_excluded(path.stem):
                rejected[rel] = "name"
                continue
            np.savetxt(normalized, read_csv(path, joints), delimiter=",")
            motion = MotionLoader(str(normalized), joints, INPUT_FPS, OUTPUT_FPS, "cpu")
            arrays = {key: getattr(motion, field).numpy() for key, field in MOTION_ARRAYS.items()}
            if not all(np.isfinite(array).all() for array in arrays.values()):
                raise ValueError(f"{rel}: non-finite resampled motion")
            qpos = np.column_stack((arrays["root_pos_w"], arrays["root_quat_w"], arrays["joint_pos"]))
            z = np.empty(len(qpos))
            for i, q in enumerate(qpos):
                data.qpos[:] = q
                mujoco.mj_kinematics(model, data)
                z[i] = data.xpos[1:, 2].min()
            if reason := height_rejection(z):
                rejected[rel] = reason
                continue
            clip_id = f"{path.parent.name}__{path.stem}"
            artifact = npz_dir / f"{clip_id}.npz"
            if artifact.exists():
                raise ValueError(f"duplicate packed clip id: {clip_id}")
            np.savez(artifact, fps=[OUTPUT_FPS], joint_names=joints, **arrays)
            accepted.append(
                {
                    "source": rel,
                    "clip": clip_id,
                    "frames": len(qpos),
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        reasons = Counter(rejected.values())
        if not accepted:
            raise ValueError(f"no clips passed the pilot filters: {dict(reasons)}")
        accepted.sort(key=lambda clip: clip["clip"])
        pack_motions([str(npz_dir / f"{clip['clip']}.npz") for clip in accepted], str(root / "packed"))
        manifest = {
            "schema_version": 1,
            "dataset": "BONES-SEED",
            "attribution": "Motion Data by Bones Studio",
            "filter_profile": "pilot: appendix-e name examples and body-height checks only",
            "input_fps": INPUT_FPS,
            "fps": OUTPUT_FPS,
            "counts": {
                "input": len(files),
                "after_name_filter": len(files) - reasons["name"],
                "after_height_filter": len(accepted),
            },
            "rejection_counts": dict(reasons),
            "accepted": accepted,
            "rejected": rejected,
        }
        payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        (root / "manifest.json").write_bytes(payload)
        (root / "manifest.sha256").write_text(f"{hashlib.sha256(payload).hexdigest()}  manifest.json\n")
        root.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="pilot g1/csv directory, local g1.tar.gz, or - for stdin")
    parser.add_argument("output", type=Path, help="new private directory outside any git checkout")
    parser.add_argument("--limit", type=int, help="required for archives: first N input CSVs (1–50)")
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "disable")
    manifest = prepare(args.source, args.output, limit=args.limit)
    print(json.dumps({**manifest["counts"], "rejection_counts": manifest["rejection_counts"]}))


if __name__ == "__main__":
    main()
