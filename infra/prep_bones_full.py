"""Offline full BONES-SEED G1 build. Only the final library/ is publishable."""

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import resource
import shutil
import sqlite3
import tarfile
import time
from contextlib import ExitStack, closing, redirect_stdout
from pathlib import Path

import bones_library as library
import numpy as np
import packed
import prep_bones
from motion_library import FPS, JOINTS, MJLAB, WIDTHS, check_pin, require

BATCH = 128
MAX_MEMBERS = 300_000
MAX_EXPANDED = 160 << 30


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def worker():
    import mjlab
    import mujoco
    import scipy
    import torch
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
    from mjlab.scripts.csv_to_npz import MotionLoader

    check_pin(mjlab, MJLAB)
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    require(
        model.nq == 36
        and model.joint(0).type[0] == mujoco.mjtJoint.mjJNT_FREE
        and [model.joint(i).name for i in range(1, model.njnt)] == JOINTS,
        "expected the pinned floating-base G1 joint order",
    )
    data = mujoco.MjData(model)

    def convert(path, expected):
        try:
            rows = prep_bones.read_csv(path, JOINTS)
        except (ValueError, csv.Error):
            return "invalid_csv", None
        if len(rows) != expected:
            return "catalog_frame_mismatch", None
        np.savetxt(path, rows, delimiter=",")
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            motion = MotionLoader(str(path), JOINTS, prep_bones.INPUT_FPS, FPS, "cpu")
        arrays = {k: getattr(motion, attr).numpy() for k, attr in prep_bones.MOTION_ARRAYS.items()}
        if reason := library.check_arrays(arrays, library.frames(expected)):
            return reason, None
        poses = np.column_stack((arrays["root_pos_w"], arrays["root_quat_w"], arrays["joint_pos"]))
        heights = np.empty(len(poses))
        for i, q in enumerate(poses):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            heights[i] = data.xpos[1:, 2].min()
        require(np.isfinite(heights).all(), "invalid forward kinematics")
        return prep_bones.height_rejection(heights), arrays

    versions = {m.__name__: str(m.__version__) for m in (mujoco, torch, np, scipy)}
    return convert, versions


def members(source):
    with gzip.open(source, "rb") as stream, tarfile.open(fileobj=stream, mode="r:") as archive:
        for i, member in enumerate(archive, 1):
            archive.members.clear()
            require(i <= MAX_MEMBERS and archive.offset <= MAX_EXPANDED, "archive exceeds scan bounds")
            name = member.name.removeprefix("./")
            require(
                name
                and not name.startswith("/")
                and "\\" not in name
                and name.isprintable()
                and ".." not in name.split("/")
                and member.size >= 0,
                "unsafe archive path",
            )
            if member.isdir():
                continue
            require(member.isfile() and not member.issparse(), "expected regular archive files")
            require(member.size <= prep_bones.MAX_CSV_BYTES, f"oversize archive file: {name}")
            with archive.extractfile(member) as f:
                yield name, f.read()
        require(
            stream.tell() == archive.offset + 512 and stream.read(512) == bytes(512),
            "missing end-of-archive blocks",
        )
        while tail := stream.read(1 << 20):
            require(stream.tell() <= MAX_EXPANDED and not tail.strip(b"\0"), "unexpected archive tail")


def checkpoint(db, info, resume):
    db.execute("PRAGMA cache_size = -32768")
    db.execute("PRAGMA synchronous = FULL")
    if not resume:
        db.execute("CREATE TABLE job (id INTEGER PRIMARY KEY, provenance TEXT)")
        db.execute("CREATE TABLE clips (id INTEGER PRIMARY KEY, entry TEXT, checksum TEXT, payload BLOB)")
        db.execute("INSERT INTO job VALUES (1, ?)", (encode(info),))
    require(
        db.execute("SELECT provenance FROM job").fetchall() == [(encode(info),)], "resume identity mismatch"
    )
    db.commit()


def scan(db, job, source, expected, convert, selected=None):
    start = time.monotonic()
    previous = db.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
    count = errors = converted = service_ns = 0
    temp = job / "current.csv"
    with (job / "discrepancies.jsonl").open("w") as report:

        def discrepancy(name, reason):
            nonlocal errors
            errors += 1
            print(encode({"source": name, "reason": reason}), file=report)

        seen = set()
        for name, content in members(source):
            if name in seen:
                discrepancy(name, "duplicate_member")
                continue
            seen.add(name)
            if name not in expected:
                discrepancy(name, "not_in_catalog")
                continue
            if selected is not None and name not in selected:
                expected.pop(name)
                continue
            count += 1
            row = {
                **expected.pop(name),
                "source": name,
                "clip": library.identity(name),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            if count <= previous:
                record, checksum = db.execute(
                    "SELECT entry, checksum FROM clips WHERE id=?", (count,)
                ).fetchone()
                require(hashlib.sha256(record.encode()).hexdigest() == checksum, "corrupt checkpoint")
                saved = json.loads(record)
                require(all(saved[k] == v for k, v in row.items()), "resume input mismatch")
                reason = saved["reason"]
            else:
                before, cpu = time.monotonic_ns(), time.process_time_ns()
                temp.write_bytes(content)
                try:
                    reason, arrays = convert(temp, row["source_frames"])
                finally:
                    temp.unlink()
                finish = time.monotonic_ns()
                payload = b""
                if arrays is not None:
                    if prep_bones.name_excluded(Path(name).stem):
                        reason = "name"
                    if selected is None or reason is None:
                        payload = b"".join(arrays[k].tobytes() for k in WIDTHS)
                        row["payload_sha256"] = library.payload_hash(arrays)
                    converted += library.frames(row["source_frames"])
                if selected is not None:
                    row.update(
                        conversion_ns=finish - before,
                        cpu_ns=time.process_time_ns() - cpu,
                        serialization_ns=time.monotonic_ns() - finish,
                    )
                record = encode({**row, "reason": reason})
                db.execute(
                    "INSERT INTO clips VALUES (?,?,?,?)",
                    (count, record, hashlib.sha256(record.encode()).hexdigest(), payload),
                )
                service_ns += time.monotonic_ns() - before
            if reason == "catalog_frame_mismatch":
                discrepancy(name, reason)
            if count % BATCH == 0:
                db.commit()
                print(
                    encode(
                        {
                            "scanned": count,
                            "resumed": min(previous, count),
                            "new_frames": converted,
                            "elapsed_s": time.monotonic() - start,
                            "peak_rss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            "free_bytes": shutil.disk_usage(job).free,
                        }
                    ),
                    flush=True,
                )
        for name in sorted(expected):
            discrepancy(name, "missing_from_archive")
    db.commit()
    require(not errors and count >= previous, "unreconciled archive; see discrepancies.jsonl")
    print(
        encode(
            {
                "scan_and_conversion_s": time.monotonic() - start,
                "service_s": service_ns / 1e9,
                "archive_files": len(seen),
                "inputs": count,
                "new_frames": converted,
            }
        ),
        flush=True,
    )


def assemble(db, root, info):
    benchmark = "benchmark" in info
    counts = library.summaries()
    indexes = {p: ([], []) for p in library.PACKS}
    with (root / library.INVENTORY).open("w") as inventory:
        for entry, checksum in db.execute("SELECT entry, checksum FROM clips ORDER BY id"):
            require(hashlib.sha256(entry.encode()).hexdigest() == checksum, "corrupt checkpoint")
            row = json.loads(entry)
            if offset := library.account(counts, row, benchmark):
                names, ends = indexes[offset["pack"]]
                names.append(row["clip"])
                ends.append(offset["end"])
            print(encode({**row, **offset}), file=inventory)
    require(counts["packed"]["clips"], "no eligible clips; inspect private inventory")
    with ExitStack() as stack:
        writers = {}
        for pack, (names, ends) in indexes.items():
            if not names:
                continue
            directory = root / pack
            directory.mkdir()
            (directory / "joint_names.json").write_text(encode(JOINTS))
            (directory / "motion_names.json").write_text(encode(names))
            np.save(directory / "motion_ends.npy", np.array(ends, dtype=np.int64))
            np.save(directory / "fps.npy", [float(FPS)])
            for key, width in WIDTHS.items():
                f = stack.enter_context((directory / f"{key}.npy").open("wb"))
                header = {
                    "descr": np.dtype(np.float32).str,
                    "fortran_order": False,
                    "shape": (ends[-1], width),
                }
                np.lib.format.write_array_header_1_0(f, header)
                writers[pack, key] = f
        inventory = stack.enter_context((root / library.INVENTORY).open())
        for line, (payload,) in zip(
            inventory, db.execute("SELECT payload FROM clips ORDER BY id"), strict=True
        ):
            row = json.loads(line)
            if "pack" not in row:
                require(not payload, "invalid motion has payload")
                continue
            require(
                hashlib.sha256(payload).hexdigest() == row["payload_sha256"], "corrupt checkpoint payload"
            )
            data = memoryview(payload)
            for key, width in WIDTHS.items():
                size = (row["end"] - row["start"]) * width * 4
                writers[row["pack"], key].write(data[:size])
                data = data[size:]
            require(not data, "unexpected checkpoint bytes")
    hashes = {name: packed.sha256(root / name) for name in library.objects(counts, benchmark)}
    manifest = root / "manifest.json"
    manifest.write_text(encode({**info, "counts": counts, "sha256": hashes}) + "\n")
    (root / "manifest.sha256").write_text(f"{packed.sha256(manifest)}  manifest.json\n")


def build(source, metadata, job, *, resume=False, benchmark=False):
    start = time.monotonic()
    require(
        not job.is_symlink()
        and not any((p / ".git").exists() for p in [job.resolve(), *job.resolve().parents]),
        "expected private job outside Git",
    )
    require(
        source.is_file()
        and not source.is_symlink()
        and source.stat().st_size == library.ARCHIVE_BYTES
        and packed.sha256(source) == library.ARCHIVE_SHA,
        "archive identity mismatch",
    )
    digest, expected = library.catalog(metadata)
    convert, versions = worker()
    info = {**library.provenance(digest), "runtime": versions}
    selected = None
    if benchmark:
        selected, info["benchmark"] = library.sample(expected)
        upper = sum(library.frames(expected[p]["source_frames"]) for p in selected) * sum(WIDTHS.values()) * 4
        require(upper <= library.SAMPLE_LIMIT, "benchmark payload estimate too large")
    print(encode({"preflight_s": time.monotonic() - start, "catalog": len(expected)}), flush=True)
    if not resume:
        job.mkdir(mode=0o700)
    state = job / "checkpoint.sqlite"
    if resume:
        require(state.is_file() and not state.is_symlink(), "missing resume checkpoint")
        require(
            not source.resolve().is_relative_to(job.resolve())
            and not metadata.resolve().is_relative_to(job.resolve()),
            "inputs must be outside job",
        )
    release = job / "library"
    require(not (job / "lock").is_symlink(), "unsafe lock")
    with (job / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not release.exists() and not release.is_symlink(), "release already exists")
        allowed = {"lock", state.name, state.name + "-journal", "current.csv", "discrepancies.jsonl"}
        require(
            all(
                not p.is_symlink()
                and (
                    (p.name == "assembling" and p.is_dir())
                    or (p.name in allowed and p.is_file() and p.stat().st_nlink == 1)
                )
                for p in job.iterdir()
            ),
            "unexpected files or links in job",
        )
        with closing(sqlite3.connect(state)) as db:
            checkpoint(db, info, resume)
            scan(db, job, source, expected, convert, selected)
            start = time.monotonic()
            require(packed.sha256(source) == library.ARCHIVE_SHA, "archive changed during scan")
            reread = time.monotonic()
            stage = job / "assembling"
            if stage.exists():
                shutil.rmtree(stage)
            stage.mkdir()
            assemble(db, stage, info)
        assembled = time.monotonic()
        verified = library.verify(stage, metadata, benchmark=benchmark)
        print(
            encode(
                {
                    "archive_reread_s": reread - start,
                    "assembly_s": assembled - reread,
                    "verification_s": time.monotonic() - assembled,
                    "peak_rss_native": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "checkpoint_bytes": state.stat().st_size,
                    "release_bytes": sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()),
                }
            ),
            flush=True,
        )
        stage.rename(release)
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--benchmark", action="store_true", help="only 2,048 stratified inputs; not publishable"
    )
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(MUJOCO_GL="disable", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    print(
        encode(
            build(args.archive, args.catalog, args.job, resume=args.resume, benchmark=args.benchmark)[
                "counts"
            ]
        )
    )
