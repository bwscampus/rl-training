"""Verify a self-contained, packed-only G1 library without importing a simulator."""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import packed
import prep_bones

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE.parent / "pins.json").read_text())
MJLAB = PINS["mjlab_research"]["sha"]
GMR = "25f56db79ac411258b377b6d4ccba0c8ff3372ac"
POSE = "mediapipe-0.10.32+av-16.1.0+gmr-unitree_g1"
STAGED = "staged-g1-csv"
FPS = prep_bones.OUTPUT_FPS
SIDES = ("left", "right")
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARMS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
JOINTS = (
    [f"{side}_{joint}_joint" for side in SIDES for joint in LEGS]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [f"{side}_{joint}_joint" for side in SIDES for joint in ARMS]
)
WIDTHS = {
    "root_pos_w": 3,
    "root_quat_w": 4,
    "root_lin_vel_w": 3,
    "root_ang_vel_w": 3,
    "joint_pos": 29,
    "joint_vel": 29,
}
FILES = {
    "fps.npy",
    "motion_ends.npy",
    "joint_names.json",
    "motion_names.json",
    *(f"{key}.npy" for key in WIDTHS),
}
SOURCES = {
    "lafan1": ("lvhaidong/LAFAN1_Retargeting_Dataset/g1", "m, XYZW, rad; pinned joint order", 40),
    "bones-seed": ("bones-studio/seed/g1.tar.gz", "cm, extrinsic xyz degrees, named joint degrees", 50),
    "phone": ("fixed camera, in-place only", "hip-relative m; camera -Z,X,-Y to world XYZ; GMR WXYZ, rad", 1),
}
SHA = re.compile("[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_pin(module, revision):
    checkout = Path(module.__file__).resolve().parent
    git = ["git", "--no-optional-locks", "-C", str(checkout)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    require(
        head == revision and not subprocess.check_output([*git, "status", "--porcelain"]),
        f"expected clean upstream checkout at {revision}",
    )


def contract(source, backend=None):
    dataset, coordinates, _ = SOURCES[source]
    info = {
        "schema_version": 1,
        "source": source,
        "dataset": dataset,
        "input_coordinates": coordinates,
        "output_coordinates": "world Z-up, m, WXYZ, rad, velocities per second",
        "fps": FPS,
        "mjlab": MJLAB,
        "supermimic": PINS["supermimic"]["sha"],
    }
    if source == "bones-seed":
        info.update(
            attribution="Motion Data by Bones Studio",
            input_fps=prep_bones.INPUT_FPS,
            filters="pilot: appendix-e name examples and body-height checks only",
        )
    elif source == "lafan1":
        info.update(input_fps=30)
    elif backend == STAGED:
        info.update(
            dataset="pre-retargeted phone clip",
            pose_backend=STAGED,
            input_fps=30,
            input_coordinates=SOURCES["lafan1"][1],
        )
    else:
        info.update(gmr=GMR, pose_backend=POSE, root="in-place; GMR per-frame ground offset")
    return info


def counts(clips):
    reasons = Counter(c["reason"] for c in clips if "reason" in c)
    return {
        "input": len(clips),
        "accepted": len(clips) - sum(reasons.values()),
        "rejected": sum(reasons.values()),
        "reasons": dict(reasons),
        "frames": sum(c.get("frames", 0) for c in clips),
    }


def check_tree(root, names, directories=frozenset({"packed"})):
    require(
        not root.is_symlink() and root.is_dir() and {p.name for p in root.iterdir()} == names,
        "unexpected library contents",
    )
    for name in names - directories:
        item = root / name
        require(
            not item.is_symlink() and item.is_file() and item.stat().st_nlink == 1,
            "expected regular library files",
        )


def check_clips(info):
    source, clips = info["source"], info["clips"]
    require(0 < len(clips) <= SOURCES[source][2] and counts(clips) == info["counts"], "invalid counts")
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}", info["source_version"]), "bad source version")
    backend = info.get("pose_backend")
    fixed = contract(source, backend)
    fields = {"source_version", "clips", "counts", "converter_sha256", "packed_sha256"}
    require(all(info.get(k) == v for k, v in fixed.items()), "invalid motion contract")
    if source == "phone":
        if backend == STAGED:
            fields.update({"video_sha256", "retarget_revision"})
            require(
                SHA.fullmatch(info["video_sha256"])
                and re.fullmatch("[0-9a-f]{40}", info["retarget_revision"]),
                "expected staged video and converter identity",
            )
        else:
            fields.update({"input_fps", "model_sha256"})
            require(
                1 <= info["input_fps"] <= 120 and SHA.fullmatch(info["model_sha256"]),
                "invalid phone metadata",
            )
    require(info.keys() == fixed.keys() | fields, "unexpected manifest fields")
    seen, names, lengths = set(), [], []
    for clip in clips:
        path = Path(clip["source"])
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and "\\" not in str(path)
            and path.as_posix() == clip["source"]
            and path not in seen
            and len(path.parts) == (2 if source == "bones-seed" else 1)
            and (path.name == "phone" if source == "phone" else path.suffix == ".csv")
            and SHA.fullmatch(clip["sha256"]),
            "invalid input identity",
        )
        seen.add(path)
        if "reason" in clip:
            require(
                source == "bones-seed"
                and clip["reason"] in {"name", "ground_penetration", "elevated_support"}
                and set(clip) == {"source", "sha256", "reason"},
                "invalid rejection",
            )
            continue
        name = f"{path.parent.name}__{path.stem}" if source == "bones-seed" else path.stem
        require(
            set(clip) == {"source", "sha256", "clip", "frames"}
            and clip["clip"] == name
            and type(clip["frames"]) is int
            and clip["frames"] >= 3,
            "invalid clip",
        )
        names.append(name)
        lengths.append(clip["frames"])
    require(names and sorted(set(names)) == names, "invalid clip order")
    return names, lengths


def verify(root):
    check_tree(root, {"packed", "manifest.json", "manifest.sha256"})
    directory = root / "packed"
    check_tree(directory, FILES)
    manifest = root / "manifest.json"
    require(
        (root / "manifest.sha256").read_text() == f"{packed.sha256(manifest)}  manifest.json\n",
        "manifest checksum mismatch",
    )
    info = json.loads(manifest.read_bytes())
    names, lengths = check_clips(info)
    require(
        info["converter_sha256"].keys() == converter_files(info.get("pose_backend"))
        and all(SHA.fullmatch(h) for h in info["converter_sha256"].values()),
        "invalid converter identity",
    )
    require(
        info["packed_sha256"] == {name: packed.sha256(directory / name) for name in FILES},
        "packed checksum mismatch",
    )
    require(json.loads((directory / "joint_names.json").read_bytes()) == JOINTS, "joint order mismatch")
    require(json.loads((directory / "motion_names.json").read_bytes()) == names, "clip order mismatch")
    ends = np.load(directory / "motion_ends.npy", allow_pickle=False)
    require(ends.dtype == np.int64 and np.array_equal(ends, np.cumsum(lengths)), "invalid clip boundaries")
    require(np.array_equal(np.load(directory / "fps.npy", allow_pickle=False), [FPS]), "expected 50 Hz")
    for field, width in WIDTHS.items():
        data = np.load(directory / f"{field}.npy", mmap_mode="r", allow_pickle=False)
        require(
            data.shape == (sum(lengths), width) and data.dtype == np.float32 and np.isfinite(data).all(),
            f"invalid {field}",
        )
        if field == "root_quat_w":
            require(np.allclose(np.linalg.norm(data, axis=1), 1, atol=1e-3), "non-unit rotation")
    return info


def converter_files(backend):
    files = {"motion_library.py", "preprocess.py", "prep_bones.py"}
    if backend == POSE:
        files.add("phone_pose.py")
    return files


def seal(root, source, version, clips, *, backend=None, **metadata):
    info = {
        **contract(source, backend),
        **metadata,
        "source_version": version,
        "clips": clips,
        "counts": counts(clips),
        "converter_sha256": {name: packed.sha256(HERE / name) for name in converter_files(backend)},
        "packed_sha256": {name: packed.sha256(root / "packed" / name) for name in FILES},
    }
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n")
    (root / "manifest.sha256").write_text(f"{packed.sha256(manifest)}  manifest.json\n")
    return verify(root)


def compare_m0(root, reference):
    packed.verify(reference)
    directory = root / "packed"
    for name in FILES - {f"{field}.npy" for field in WIDTHS}:
        require(packed.sha256(directory / name) == packed.sha256(reference / name), f"M0 mismatch: {name}")
    errors = {}
    for field in WIDTHS:
        a, b = (np.load(d / f"{field}.npy", mmap_mode="r") for d in (directory, reference))
        require(a.shape == b.shape, f"M0 shape mismatch: {field}")
        errors[field] = float(np.max(np.abs(a - b)))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument(
        "--m0", type=Path, help="compare against the separately staged pinned M0 packed directory"
    )
    args = parser.parse_args()
    info = verify(args.library)
    print(json.dumps(info["counts"]))
    if args.m0:
        require(info["source"] == "lafan1", "only LAFAN1 can be compared to M0")
        errors = compare_m0(args.library, args.m0)
        print(json.dumps({"max_abs_difference": errors}))
        require(not any(errors.values()), "not numerically identical to M0; inspect CPU/GPU differences")
