"""One private, CPU-only build from staged inputs. No network or publishing."""

import argparse
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import packed
import prep_bones
from motion_library import FPS, HERE, JOINTS, MJLAB, POSE, SHA, SOURCES, STAGED, check_pin, require, seal


def regular(path, limit):
    require(
        not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
        "expected nonempty bounded staged file",
    )
    return packed.sha256(path)


def bones(source, limit, scratch, root):
    require(not source.is_symlink() and source.is_file(), "expected staged gzip archive")
    sample = scratch / "sample"
    sample.mkdir()
    prep_bones.stage_sample(source, sample, limit)
    pilot = scratch / "pilot"
    report = prep_bones.prepare(sample, pilot)
    (pilot / "packed").rename(root / "packed")
    clips = [
        {"source": c["source"], "sha256": c["source_sha256"], "clip": c["clip"], "frames": c["frames"]}
        for c in report["accepted"]
    ]
    clips.extend(
        {"source": name, "sha256": packed.sha256(sample / name), "reason": reason}
        for name, reason in report["rejected"].items()
    )
    require(len(clips) == limit, "sample size mismatch")
    return clips


def convert(rows, fps, scratch, name):
    require(
        rows.ndim == 2
        and rows.shape[1] == 36
        and (len(rows) - 1) * FPS / fps >= 2
        and np.isfinite(rows).all(),
        "expected complete finite G1 frames",
    )
    require(np.allclose(np.linalg.norm(rows[:, 3:7], axis=1), 1, atol=1e-3), "non-unit input quaternion")
    from mjlab.scripts.csv_to_npz import MotionLoader

    csv = scratch / "normalized.csv"
    np.savetxt(csv, rows, delimiter=",")
    motion = MotionLoader(str(csv), JOINTS, fps, FPS, "cpu")
    arrays = {key: getattr(motion, field).numpy() for key, field in prep_bones.MOTION_ARRAYS.items()}
    np.savez(scratch / f"{name}.npz", fps=[FPS], joint_names=JOINTS, **arrays)
    return motion.output_frames


def staged_csv(path, scratch, name):
    digest = regular(path, prep_bones.MAX_CSV_BYTES)
    rows = np.loadtxt(path, delimiter=",", comments=None, ndmin=2)
    require(packed.sha256(path) == digest, "CSV changed during read")
    frames = convert(rows, 30, scratch, name)
    return {"source": path.name, "clip": name, "sha256": digest, "frames": frames}


def lafan(source, scratch):
    require(source.is_dir() and not source.is_symlink(), "expected staged g1 directory")
    paths = sorted(source.glob("*.csv"), key=lambda p: p.stem)
    require(1 <= len(paths) <= SOURCES["lafan1"][2], "expected 1–40 G1 CSVs")
    return [staged_csv(path, scratch, path.stem) for path in paths]


def phone(source, scratch, config):
    if config["POSE_BACKEND"] == STAGED:
        clip = staged_csv(source, scratch, "phone")
        clip["source"] = "phone"
        return [clip], {
            "backend": STAGED,
            "video_sha256": config["VIDEO_SHA256"],
            "retarget_revision": config["RETARGET_REVISION"],
        }
    require(config["POSE_BACKEND"] == POSE, "unsupported pose backend")
    model = Path(config["POSE_MODEL"]).expanduser()
    model_hash = regular(model, 64 << 20)
    require(
        SHA.fullmatch(config["MODEL_SHA256"]) and model_hash == config["MODEL_SHA256"],
        "pose model checksum mismatch",
    )
    digest = regular(source, 256 << 20)
    output = scratch / "pose.npz"
    subprocess.run(
        [
            str(Path(config["POSE_PYTHON"]).expanduser()),
            "-B",
            str(HERE / "phone_pose.py"),
            str(source),
            str(model),
            str(output),
        ],
        check=True,
    )
    require(packed.sha256(source) == digest and packed.sha256(model) == model_hash, "phone input changed")
    with np.load(output, allow_pickle=False) as pose:
        fps = float(pose["fps"].item())
        require(1 <= fps <= 120 and len(pose["rows"]) <= 600, "invalid pose duration")
        frames = convert(pose["rows"], fps, scratch, "phone")
    return [{"source": "phone", "clip": "phone", "sha256": digest, "frames": frames}], {
        "backend": POSE,
        "input_fps": fps,
        "model_sha256": model_hash,
    }


def build(config, scratch, root):
    import mjlab
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
    from mjlab.scripts import pack_motions

    check_pin(mjlab, MJLAB)
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    require(
        model.nq == 36 and [model.joint(i).name for i in range(1, model.njnt)] == JOINTS,
        "mjlab G1 joint order changed",
    )
    source = Path(config["INPUT"]).expanduser()
    kind = config["SOURCE"]
    root.mkdir(mode=0o700)
    extra = {}
    if kind == "bones-seed":
        clips = bones(source, int(config["LIMIT"]), scratch, root)
    else:
        require(not config.get("LIMIT"), "limit is only for archives")
        if kind == "phone":
            clips, extra = phone(source, scratch, config)
        else:
            require(kind == "lafan1", "unknown source")
            clips = lafan(source, scratch)
        pack_motions.main([str(scratch / f"{c['clip']}.npz") for c in clips], str(root / "packed"))
    return seal(root, kind, config["SOURCE_VERSION"], clips, **extra)


SETTINGS = {
    "SOURCE",
    "SOURCE_VERSION",
    "INPUT",
    "OUTPUT",
    "OUTPUT_PREFIX",
    "LIMIT",
    "WORKERS",
    "TIMEOUT_SECONDS",
    "SCRATCH_GIB",
    "POSE_BACKEND",
    "POSE_PYTHON",
    "POSE_MODEL",
    "MODEL_SHA256",
    "VIDEO_SHA256",
    "RETARGET_REVISION",
    "CPU_FLAVOR",
    "VCPUS",
    "RAM_GIB",
}


def settings(path):
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.strip().partition("=")
            if key.startswith("MOTION_"):
                values[key] = value.strip()
    env = values | os.environ
    return {key: env["MOTION_" + key] for key in SETTINGS if "MOTION_" + key in env}


def size(directory):
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass
    return total


def worker(config):
    require(
        config.get("SOURCE") in SOURCES and config.get("SOURCE_VERSION") and config.get("INPUT"),
        "set MOTION_SOURCE, MOTION_SOURCE_VERSION and MOTION_INPUT",
    )
    require(
        not config.get("OUTPUT_PREFIX") or config["OUTPUT_PREFIX"] == f"library/{config['SOURCE']}",
        "unexpected library prefix",
    )
    if config["SOURCE"] == "bones-seed":
        require(
            config.get("LIMIT") and 1 <= int(config["LIMIT"]) <= prep_bones.PILOT_MAX_CLIPS,
            "set MOTION_LIMIT to 1..50 for the archive pilot",
        )
    else:
        require(not config.get("LIMIT"), "limit is only for archives")
    if config["SOURCE"] == "phone":
        backend = config.get("POSE_BACKEND")
        require(backend in (STAGED, POSE), "choose a supported phone backend")
        required = (
            ("VIDEO_SHA256", "RETARGET_REVISION")
            if backend == STAGED
            else ("POSE_PYTHON", "POSE_MODEL", "MODEL_SHA256")
        )
        require(all(config.get(key) for key in required), "incomplete phone configuration")
    require(
        all(config.get(key) for key in ("OUTPUT", "WORKERS", "SCRATCH_GIB", "TIMEOUT_SECONDS")),
        "set MOTION_OUTPUT, MOTION_WORKERS, MOTION_SCRATCH_GIB, and MOTION_TIMEOUT_SECONDS",
    )
    payload = json.dumps(config).encode()
    require(len(payload) <= 4096, "oversized worker configuration")
    timeout = int(config["TIMEOUT_SECONDS"])
    budget = int(config["SCRATCH_GIB"]) << 30
    require(0 < timeout <= 3600 and budget > 0 and int(config["WORKERS"]) == 1, "invalid pilot bounds")
    job = Path(config["OUTPUT"]).expanduser()
    require(
        not job.is_symlink()
        and not job.exists()
        and not any((p / ".git").exists() for p in job.resolve().parents),
        "choose a fresh job directory outside Git",
    )
    job.mkdir(mode=0o700, parents=True)
    job = job.resolve()
    started = time.monotonic()
    metrics = {
        "status": "failed",
        "source": config["SOURCE"],
        "scratch_sampled_peak_bytes": 0,
        "requested": {
            k: config[k]
            for k in ("CPU_FLAVOR", "VCPUS", "RAM_GIB", "WORKERS", "TIMEOUT_SECONDS", "SCRATCH_GIB")
            if config.get(k)
        },
    }
    try:
        require(shutil.disk_usage(job).free >= budget, "insufficient scratch")
        if config.get("VCPUS"):
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            require(0 < int(config["VCPUS"]) <= cpus, "insufficient visible CPUs")
        if config.get("RAM_GIB"):
            memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            require(0 < int(config["RAM_GIB"]) << 30 <= memory, "insufficient visible RAM")
        with TemporaryDirectory(dir=job) as tmp:
            env = {
                "HOME": os.environ["HOME"],
                "PATH": os.environ["PATH"],
                "TMPDIR": tmp,
                "CUDA_VISIBLE_DEVICES": "",
                "MUJOCO_GL": "disable",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "WANDB_MODE": "disabled",
            }
            with (
                (job / "worker.log").open("xb") as log,
                subprocess.Popen(
                    [sys.executable, "-B", __file__, "--child", tmp],
                    env=env,
                    start_new_session=True,
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ) as child,
            ):
                try:
                    child.stdin.write(payload)
                    child.stdin.close()
                    while True:
                        elapsed = time.monotonic() - started
                        used = size(job)
                        metrics["scratch_sampled_peak_bytes"] = max(
                            metrics["scratch_sampled_peak_bytes"], used
                        )
                        require(used <= budget, "scratch budget exceeded")
                        if elapsed >= timeout:
                            raise TimeoutError("worker timeout")
                        if child.poll() is not None:
                            break
                        time.sleep(0.1)
                finally:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                require(child.returncode == 0, "conversion failed; inspect private worker.log")
            root = Path(tmp) / "library"
            metrics["counts"] = json.loads((root / "manifest.json").read_bytes())["counts"]
            root.rename(job / "library")
            metrics["status"] = "verified"
    finally:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        metrics.update(
            wall_seconds=time.monotonic() - started,
            cpu_seconds=usage.ru_utime + usage.ru_stime,
            peak_child_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        )
        (job / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--env-file", type=Path, default=HERE / ".env")
    args = parser.parse_args()
    if args.child:
        build(json.load(sys.stdin), args.child, args.child / "library")
    else:
        signal.signal(signal.SIGTERM, interrupted)
        print(json.dumps(worker(settings(args.env_file))))
