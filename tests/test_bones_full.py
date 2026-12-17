import csv
import hashlib
import json
import sqlite3
import tarfile
from types import SimpleNamespace

import bones_library as library
import numpy as np
import packed
import prep_bones_full as full
import publish_library
import pytest
from motion_library import JOINTS, WIDTHS

from tests.test_prep_bones import write_archive
from tests.test_preprocess import remote as remote


def synthetic(n, height=77):
    header = [
        "Frame",
        *full.prep_bones.ROOT_POSITION,
        *full.prep_bones.ROOT_ROTATION,
        *(f"{joint}_dof" for joint in reversed(JOINTS)),
    ]
    lines = [",".join(header)]
    for i in range(n):
        lines.append(",".join(map(str, [i, i, 0, height, *([0] * 31), i / 2])))
    return ("\n".join(lines) + "\n").encode()


CLIPS = [
    ("run", 121, synthetic(121)),
    ("chair", 73, synthetic(73)),
    ("bad", 19, b"x"),
    ("high", 121, synthetic(121, 135)),
    ("run_mirror", 12, synthetic(12)),
]


def archive(monkeypatch, path, entries):
    write_archive(path, [("g1/csv/", tarfile.DIRTYPE), *entries])
    monkeypatch.setattr(library, "ARCHIVE_BYTES", path.stat().st_size)
    monkeypatch.setattr(library, "ARCHIVE_SHA", packed.sha256(path))


def inputs(monkeypatch, tmp_path, clips=CLIPS):
    meta = tmp_path / "metadata.csv"
    source = tmp_path / "g1.tar.gz"
    with meta.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["move_g1_path", "move_duration_frames", "is_mirror", "category"])
        for name, n, _ in reversed(clips):
            writer.writerow([f"g1/csv/day/{name}.csv", f"{n}.0", name.endswith("_mirror"), "sport"])
    size = meta.stat().st_size
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{packed.sha256(meta)}\nsize {size}\n".encode()
    oid = hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest()
    monkeypatch.setattr(library, "CATALOG_BYTES", size)
    monkeypatch.setattr(library, "CATALOG_POINTER", oid)
    monkeypatch.setattr(library, "TOTALS", (len(clips), 1, sum(n for _, n, _ in clips)))
    entries = [(f"g1/csv/day/{name}.csv", b) for name, _, b in clips]
    archive(monkeypatch, source, entries)
    return source, meta, tmp_path / "job"


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    def fake(path, length):
        if path.stat().st_size == 1:
            return "invalid_csv", None
        n = library.frames(length)
        arrays = {k: np.zeros((n, w), dtype=np.float32) for k, w in WIDTHS.items()}
        arrays["root_quat_w"][:, 0] = 1
        arrays["joint_pos"][:, 0] = np.arange(n)
        return ("elevated_support" if b",135," in path.read_bytes() else None), arrays

    monkeypatch.setattr(
        full, "worker", lambda: (fake, dict.fromkeys(["mujoco", "torch", "numpy", "scipy"], "test"))
    )
    monkeypatch.setattr(full, "BATCH", 2)
    return inputs(monkeypatch, tmp_path)


def test_full_packs_and_publication(fixture, remote):
    _, meta, job = fixture
    info = full.build(*fixture)
    root = job / "library"
    assert info["counts"] == {
        "input": 5,
        "packed": {"clips": 2, "frames": 56},
        "excluded": {"clips": 2, "frames": 82},
        "invalid": 1,
        "reasons": {"name": 1, "invalid_csv": 1, "elevated_support": 1},
    }
    records = [json.loads(line) for line in (root / library.INVENTORY).read_text().splitlines()]
    assert records[-1]["mirror"] and records[-1]["start"] == 51
    assert records[-1]["end"] == 56 and records[-1]["catalog_row"] == 1
    assert not list(job.rglob("*.npz")) and not list(job.rglob("*.csv"))
    assert library.verify(root, meta) == info
    api, tree = remote
    prefix = publish_library.destination(root, "bones-seed")
    version = prefix.split("/")[-1]
    assert publish_library.transfer(api, root, version, catalog=meta, publish=True) == prefix
    assert list(tree)[-1] == prefix + "/manifest.sha256"
    assert len(tree) == 23 and all(name.startswith("library/bones-seed/v-") for name in tree)
    assert publish_library.transfer(api, root, version, catalog=meta) == prefix
    with pytest.raises(ValueError, match="conflict"):
        publish_library.transfer(api, root, version, catalog=meta, publish=True)
    assert api.batch_bucket_files.call_count == 2
    with pytest.raises(ValueError, match="already exists"):
        full.build(*fixture, resume=True)


def test_restart_over_50_and_no_exclusions(fixture, tmp_path, monkeypatch):
    clips = [(f"n{i}", 12, synthetic(12)) for i in range(54)] + [CLIPS[-1]]
    args = inputs(monkeypatch, tmp_path, clips)
    calls = []
    fake, versions = full.worker()

    def interrupt(path, length):
        calls.append(length)
        if len(calls) == 6:
            raise KeyboardInterrupt
        return fake(path, length)

    monkeypatch.setattr(full, "worker", lambda: (interrupt, versions))
    with pytest.raises(KeyboardInterrupt):
        full.build(*args)
    assert not (args[2] / "library").exists()
    info = full.build(*args, resume=True)
    assert len(calls) == 6 + len(clips) - 4
    assert info["counts"]["packed"]["clips"] == 55
    assert not (args[2] / "library/excluded").exists()
    assert info == full.build(*args[:2], tmp_path / "fresh")


@pytest.mark.parametrize("problem", ["payload", "provenance", "entry"])
def test_bad_checkpoint(fixture, monkeypatch, problem):
    _, _, job = fixture
    with monkeypatch.context() as m:
        m.setattr(full, "assemble", lambda *a: pytest.fail("stop"))
        with pytest.raises(pytest.fail.Exception):
            full.build(*fixture)
    with sqlite3.connect(job / "checkpoint.sqlite") as db:
        if problem == "provenance":
            db.execute("UPDATE job SET provenance='{}'")
        else:
            db.execute(f"UPDATE clips SET {problem}='broken' WHERE id=1")
    with pytest.raises((ValueError, TypeError), match="checkpoint|identity|encoded"):
        full.build(*fixture, resume=True)
    assert not (job / "library").exists()


def test_reconciliation_reports_all(fixture, monkeypatch):
    source, _, job = fixture
    run = ("g1/csv/day/run.csv", synthetic(121))
    archive(monkeypatch, source, [run, run, ("g1/csv/day/unknown.csv", b"x")])
    with pytest.raises(ValueError, match="unreconciled"):
        full.build(*fixture)
    report = (job / "discrepancies.jsonl").read_text()
    assert report.count("missing_from_archive") == 4
    assert report.count("duplicate_member") == report.count("not_in_catalog") == 1
    assert not (job / "library").exists()


def test_frame_mismatch_and_linked_resume(fixture, monkeypatch):
    _, _, job = fixture
    _, versions = full.worker()
    monkeypatch.setattr(full, "worker", lambda: (lambda *args: ("catalog_frame_mismatch", None), versions))
    with pytest.raises(ValueError, match="unreconciled"):
        full.build(*fixture)
    assert (job / "discrepancies.jsonl").read_text().count("catalog_frame_mismatch") == len(CLIPS)
    (job / "current.csv").symlink_to(fixture[1])
    with pytest.raises(ValueError, match="links in job"):
        full.build(*fixture, resume=True)
    library.catalog(fixture[1])


def test_benchmark_full_scan_strata_and_host_check(tmp_path, monkeypatch, fixture):
    clips = [
        (f"{'chair' if i % 7 == 0 else 'run'}_{i}", 12 + i % 5, synthetic(12 + i % 5)) for i in range(2080)
    ]
    args = inputs(monkeypatch, tmp_path, [*clips, CLIPS[-1]])
    monkeypatch.setattr(full, "BATCH", 128)
    _, catalog = library.catalog(args[1])
    chosen, profile = library.sample(catalog)
    assert (chosen, profile) == library.sample(dict(reversed(catalog.items())))
    assert len(chosen) == 2048 and sum(s[-2] for s in profile["strata"]) == 2081
    info = full.build(*args, benchmark=True)
    root = args[2] / "library"
    assert info["counts"]["input"] == 2048 and info["counts"]["excluded"]["clips"] > 0
    assert {p.name for p in root.iterdir()} == {
        "packed",
        "inventory.jsonl",
        "manifest.json",
        "manifest.sha256",
    }
    assert library.verify(root, None, benchmark=True) == info
    assert library.verify(root, args[1], benchmark=True) == info
    assert {
        json.loads(line)["source"] for line in (root / library.INVENTORY).read_text().splitlines()
    } == chosen
    with pytest.raises(ValueError, match="provenance"):
        publish_library.inspect_library(root, args[1])
    with pytest.raises(ValueError):
        publish_library.inspect_library(root, None)
    monkeypatch.setattr(library, "SAMPLE_LIMIT", 10)
    with pytest.raises(ValueError, match="exceeds return limit"):
        library.verify(root, None, benchmark=True)


def test_sample_uses_date_duration_and_mirror():
    rows = {
        f"g1/csv/d{day}/clip{i}.csv": {"source_frames": i // 2 + 6, "mirror": bool(i % 2)}
        for day in range(4)
        for i in range(1024)
    }
    chosen, profile = library.sample(rows)
    assert len(chosen) == 2048 and len(profile["strata"]) == 32
    assert all(s[-2:] == [128, 64] for s in profile["strata"])


@pytest.mark.parametrize("problem", ["link", "escape", "archive", "metadata", "oversize", "trailing"])
def test_unsafe_inputs(fixture, monkeypatch, problem):
    source, meta, job = fixture
    if problem == "archive":
        source.write_bytes(bytes(source.stat().st_size))
    elif problem == "metadata":
        meta.write_bytes(bytes(meta.stat().st_size))
    elif problem == "oversize":
        monkeypatch.setattr(full.prep_bones, "MAX_CSV_BYTES", 10)
    elif problem == "trailing":
        with full.gzip.open(source, "ab") as f:
            f.write(b"hidden")
        monkeypatch.setattr(library, "ARCHIVE_BYTES", source.stat().st_size)
        monkeypatch.setattr(library, "ARCHIVE_SHA", packed.sha256(source))
    else:
        entry = ("g1/../x.csv", b"x") if problem == "escape" else ("g1/csv/day/link.csv", tarfile.SYMTYPE)
        archive(monkeypatch, source, [entry])
    with pytest.raises(ValueError, match="identity|pointer|oversize|tail|unsafe|regular"):
        full.build(*fixture)
    assert not (job / "library").exists()


@pytest.mark.parametrize(
    "problem", ["ends", "fps", "joint_order", "nan", "quaternion", "offset", "exclusion", "sha"]
)
def test_bad_release_even_when_rehashed(fixture, problem):
    _, meta, job = fixture
    info = full.build(*fixture)
    root = job / "library"
    pack = root / "packed"
    if problem == "ends":
        np.save(pack / "motion_ends.npy", [52, 56])
    elif problem == "fps":
        np.save(pack / "fps.npy", [120.0])
    elif problem == "joint_order":
        (pack / "joint_names.json").write_text(json.dumps(JOINTS[::-1]))
    elif problem in ("nan", "quaternion", "sha"):
        path = root / "excluded/root_quat_w.npy"
        a = np.load(path)
        a[0, 0] = {"nan": np.nan, "quaternion": 0, "sha": -1}[problem]
        np.save(path, a)
    else:
        path = root / library.INVENTORY
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if problem == "offset":
            rows[0]["end"] = 52
        else:
            rows[1]["pack"] = "packed"
        path.write_text("".join(full.encode(row) + "\n" for row in rows))
    info["sha256"] = {k: packed.sha256(root / k) for k in info["sha256"]}
    manifest = root / "manifest.json"
    manifest.write_text(full.encode(info))
    (root / "manifest.sha256").write_text(f"{packed.sha256(manifest)}  manifest.json\n")
    with pytest.raises(ValueError):
        library.verify(root, meta)


def test_pinned_reader(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "disable")
    pytest.importorskip("mjlab")
    from mjlab.tasks.tracking.mdp import MotionLoader

    args = inputs(monkeypatch, tmp_path)
    info = full.build(*args)
    assert info["counts"]["invalid"] == 1
    for pack, names in (
        ("packed", ["day__run", "day__run_mirror"]),
        ("excluded", ["day__chair", "day__high"]),
    ):
        directory = args[2] / "library" / pack
        motion = MotionLoader(str(directory), SimpleNamespace(joint_names=JOINTS))
        assert motion.motion_names == names and motion.fps == 50
        assert motion.time_step_total == info["counts"][pack]["frames"]
        for key in WIDTHS:
            np.testing.assert_array_equal(getattr(motion, key).numpy(), np.load(directory / f"{key}.npy"))
        if pack == "packed":
            assert motion.motion_ends.tolist() == [51, 56]
            assert motion.root_pos_w[50, 0].item() == pytest.approx(1.2)
            assert motion.joint_pos[50, 0].item() == pytest.approx(np.pi / 3)
            assert motion.joint_pos[51, 0].item() == 0
