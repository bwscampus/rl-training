import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import prep_bones
import pytest
from prep_bones import height_rejection, name_excluded, prepare, read_csv, stage_sample


def write_clip(path, joints, *, z_cm=76, frames=121, first=0, stride=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        *(f"{joint}_dof" for joint in reversed(joints)),
        "root_rotateZ",
        "root_rotateX",
        "root_rotateY",
        "root_translateZ",
        "root_translateX",
        "root_translateY",
        "Frame",
    ]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(frames):
            writer.writerow(
                [0] * (len(joints) - 1) + [i / 2, 90, 90, 0, z_cm, i / 2, -15, first + stride * i]
            )


def test_named_csv_columns_and_coordinate_conventions(tmp_path):
    path = tmp_path / "synthetic.csv"
    joints = [f"joint_{i}" for i in range(29)]
    write_clip(path, joints, first=1)
    motion = read_csv(path, joints)
    assert motion.shape == (121, 36)
    assert motion[-1, :3] == pytest.approx([0.6, -0.15, 0.76])
    assert motion[-1, 3:7] == pytest.approx([0.5, 0.5, 0.5, 0.5])
    assert motion[-1, 7:] == pytest.approx([np.pi / 3, *([0] * 28)])


@pytest.mark.parametrize(("frames", "first", "stride"), [(5, 0, 1), (6, 0, 2), (6, 0.5, 1)])
def test_bad_frame_indices_or_short_clips(tmp_path, frames, first, stride):
    path = tmp_path / "synthetic.csv"
    joints = [f"joint_{i}" for i in range(29)]
    write_clip(path, joints, frames=frames, first=first, stride=stride)
    with pytest.raises(ValueError, match="frame"):
        read_csv(path, joints)


def test_name_examples_match_words_and_separators():
    assert name_excluded("actor_LOOK-OVER_fence_trial")
    assert name_excluded("jump_off_50_cm")
    assert name_excluded("stairs_up")
    assert not name_excluded("transition_boxing")


def test_height_filters_use_strict_thresholds_and_contiguous_samples():
    assert height_rejection(np.r_[[0.21] * 30, 0]) == "elevated_support"
    assert height_rejection(np.r_[[0.21] * 29, 0, 0.21]) is None
    assert height_rejection(np.full(32, 0.20)) is None
    assert height_rejection(np.r_[[-0.09] * 81, np.zeros(19)]) == "ground_penetration"
    assert height_rejection(np.r_[[-0.09] * 80, np.zeros(20)]) is None
    assert height_rejection(np.array([-0.12001, 0])) == "ground_penetration"
    assert height_rejection(np.array([-0.12, 0])) is None


def test_artifacts_are_refused_inside_checkout(tmp_path):
    (tmp_path / ".git").touch()
    with pytest.raises(ValueError, match="outside any git checkout"):
        prepare(tmp_path / "source", tmp_path / "outputs" / "pilot")


def test_pilot_refuses_full_dataset(tmp_path):
    date = tmp_path / "source" / "date"
    date.mkdir(parents=True)
    for i in range(51):
        (date / f"{i}.csv").touch()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="at most 50"):
        prepare(date.parent, out)
    assert not out.exists()


def write_archive(path, entries):
    with tarfile.open(path, "w:gz") as archive:
        for name, content in entries:
            member = tarfile.TarInfo(name)
            if content in (tarfile.DIRTYPE, tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE):
                member.type = content
                archive.addfile(member)
            else:
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))


def test_sample_stops_at_limit_in_archive_order(tmp_path, monkeypatch):
    archive = tmp_path / "g1.tar.gz"
    write_archive(
        archive,
        [
            ("g1/csv/", tarfile.DIRTYPE),
            ("other/01/x.csv", b"ignore"),
            ("./g1/csv/02/last.csv", b"first"),
            ("g1/csv/01/next.csv", b"second"),
            ("g1/csv/00/first.csv", b"not selected"),
            ("../unsafe", b"not visited"),
        ],
    )
    sample = tmp_path / "sample"
    sample.mkdir()
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(archive.read_bytes())))
    stage_sample(Path("-"), sample, 2)
    assert {p.relative_to(sample).as_posix(): p.read_bytes() for p in sample.rglob("*.csv")} == {
        "02/last.csv": b"first",
        "01/next.csv": b"second",
    }


@pytest.mark.parametrize("limit", [None, 0, 51])
def test_archive_requires_explicit_bounded_limit(tmp_path, limit):
    archive = tmp_path / "g1.tar.gz"
    archive.touch()
    with pytest.raises(ValueError, match="limit"):
        prepare(archive, tmp_path / "out", limit=limit)


@pytest.mark.parametrize(
    ("name", "content", "error"),
    [
        ("g1/csv/../escape.csv", b"unsafe", "unsafe archive path"),
        ("/g1/csv/day/a.csv", b"unsafe", "unsafe archive path"),
        ("g1/csv/day/a.csv", tarfile.SYMTYPE, "regular"),
        ("g1/csv/day/a.csv", tarfile.LNKTYPE, "regular"),
        ("g1/csv/day/a.csv", tarfile.FIFOTYPE, "regular"),
        ("g1/csv/day/a.csv", b"too big", "CSV exceeds"),
        ("unrelated.txt", b"ignored", "found 1"),
    ],
)
def test_unsafe_or_incomplete_archive_leaves_no_sample(tmp_path, monkeypatch, name, content, error):
    monkeypatch.setattr(prep_bones, "MAX_CSV_BYTES", 6)
    archive = tmp_path / "g1.tar.gz"
    write_archive(archive, [("g1/csv/day/first.csv", b"first"), (name, content)])
    with pytest.raises(ValueError, match=error):
        prepare(archive, tmp_path / "out", limit=2)
    assert list(tmp_path.iterdir()) == [archive]


def test_duplicate_archive_paths_do_not_overwrite(tmp_path):
    archive = tmp_path / "g1.tar.gz"
    write_archive(archive, [("g1/csv/day/a.csv", b"first"), ("./g1/csv/day/a.csv", b"again")])
    with pytest.raises(FileExistsError):
        prepare(archive, tmp_path / "out", limit=2)
    assert list(tmp_path.iterdir()) == [archive]


@pytest.mark.parametrize(("setting", "bound"), [("MAX_SCAN_BYTES", 1024), ("MAX_MEMBERS", 1)])
def test_archive_scan_is_bounded_even_before_first_match(tmp_path, monkeypatch, setting, bound):
    monkeypatch.setattr(prep_bones, setting, bound)
    archive = tmp_path / "g1.tar.gz"
    write_archive(archive, [("unrelated", b"ignored"), ("g1/csv/day/a.csv", b"first")])
    with pytest.raises(ValueError, match="archive scan exceeds"):
        prepare(archive, tmp_path / "out", limit=1)
    assert list(tmp_path.iterdir()) == [archive]


def test_local_pilot_packs_only_accepted_clips(tmp_path, monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "disable")
    pytest.importorskip("mjlab")
    import mujoco
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    source = tmp_path / "source"
    for date in ("01", "02"):
        path = source / date / "synthetic.csv"
        path.parent.mkdir(parents=True)
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["Frame"]
                + [f"root_{term}{axis}" for term in ("translate", "rotate") for axis in "XYZ"]
                + [f"{joint}_dof" for joint in joints]
            )
            writer.writerows([[i, 0, 0, 77, 0, 0, 0, *([0] * 29)] for i in range(121)])
    write_clip(source / "03" / "chair.csv", joints)
    write_clip(source / "03" / "synthetic.csv", joints, z_cm=-40)

    out = tmp_path / "out"
    manifest = prepare(source, out)
    assert manifest["counts"] == {"input": 4, "after_name_filter": 3, "after_height_filter": 2}
    assert manifest["rejected"] == {"03/chair.csv": "name", "03/synthetic.csv": "ground_penetration"}
    assert manifest["rejection_counts"] == {"name": 1, "ground_penetration": 1}
    assert json.loads((out / "packed" / "motion_names.json").read_text()) == [
        "01__synthetic",
        "02__synthetic",
    ]
    assert np.load(out / "packed" / "motion_ends.npy").tolist() == [51, 102]
    assert np.load(out / "packed" / "fps.npy").tolist() == [50]
    payload = (out / "manifest.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert (out / "manifest.sha256").read_text() == f"{digest}  manifest.json\n"
    prepare(source, tmp_path / "again")
    assert payload == (tmp_path / "again" / "manifest.json").read_bytes()
    archive = tmp_path / "g1.tar.gz"
    entries = [(f"g1/csv/{p.relative_to(source)}", p.read_bytes()) for p in source.glob("*/*.csv")]
    write_archive(archive, [*entries, ("g1/csv/04/unused.csv", b"malformed")])
    prepare(archive, tmp_path / "archive", limit=4)
    assert payload == (tmp_path / "archive" / "manifest.json").read_bytes()
    assert np.load(tmp_path / "archive" / "packed" / "fps.npy").tolist() == [50]
