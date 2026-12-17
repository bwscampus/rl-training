import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import motion_library as library
import numpy as np
import packed
import preprocess
import publish_library
import pytest
from hf_xet import hash_files
from huggingface_hub import BucketFile, BucketFolder

from tests.test_prep_bones import write_archive


def rows():
    data = np.zeros((31, 36))
    data[:, 2] = 0.77
    data[:, 6] = 1
    data[:, 7] = np.linspace(0, 1, len(data))
    return data


@pytest.fixture
def sample(tmp_path):
    root = tmp_path / "library"
    directory = root / "packed"
    directory.mkdir(parents=True)
    (directory / "joint_names.json").write_text(json.dumps(library.JOINTS))
    (directory / "motion_names.json").write_text('["clip"]')
    np.save(directory / "fps.npy", [50.0])
    np.save(directory / "motion_ends.npy", [51])
    for field, width in library.WIDTHS.items():
        data = np.zeros((51, width), dtype=np.float32)
        if field == "root_quat_w":
            data[:, 0] = 1
        np.save(directory / f"{field}.npy", data)
    clips = [{"source": "clip.csv", "sha256": "a" * 64, "clip": "clip", "frames": 51}]
    library.seal(root, "lafan1", "fixture", clips)
    return root


def resign(root, info):
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(info))
    (root / "manifest.sha256").write_text(f"{packed.sha256(manifest)}  manifest.json\n")


@pytest.mark.parametrize("key", ["fps", "input_fps", "mjlab", "counts", "source_version", "converter_sha256"])
def test_manifest_semantics(sample, key):
    info = library.verify(sample)
    info[key] = {"counts": {}, "converter_sha256": {}, "source_version": "../x"}.get(key, 42)
    resign(sample, info)
    with pytest.raises(ValueError):
        library.verify(sample)


@pytest.mark.parametrize("name", ["manifest.json", "packed/joint_pos.npy", "packed/joint_names.json"])
def test_checksum_covers_all_data(sample, name):
    with (sample / name).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="checksum"):
        library.verify(sample)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("fps.npy", [30]),
        ("motion_ends.npy", [50]),
        ("joint_names.json", library.JOINTS[::-1]),
        ("motion_names.json", ["other"]),
        ("joint_vel.npy", np.zeros((51, 28), dtype=np.float32)),
        ("root_quat_w.npy", np.zeros((51, 4), dtype=np.float32)),
        ("root_pos_w.npy", np.full((51, 3), np.inf, dtype=np.float32)),
        ("joint_pos.npy", np.full((51, 29), np.nan, dtype=np.float32)),
    ],
)
def test_reshashed_bad_pack(sample, name, bad):
    info = library.verify(sample)
    path = sample / "packed" / name
    if path.suffix == ".npy":
        np.save(path, bad)
    else:
        path.write_text(json.dumps(bad))
    info["packed_sha256"][name] = packed.sha256(path)
    resign(sample, info)
    with pytest.raises(ValueError):
        library.verify(sample)


def test_m0_must_be_pinned(sample, monkeypatch):
    directory = sample / "packed"
    with pytest.raises(ValueError, match="not the M0"):
        library.compare_m0(sample, directory)
    monkeypatch.setattr(packed, "manifest", lambda: library.verify(sample)["packed_sha256"])
    assert set(library.compare_m0(sample, directory).values()) == {0}


@pytest.mark.parametrize("data", [rows()[:2], rows()[:, :-1], rows() * np.nan, rows() * 2])
def test_bad_staged_lafan(tmp_path, data):
    np.savetxt(tmp_path / "a.csv", data, delimiter=",")
    with pytest.raises(ValueError):
        preprocess.lafan(tmp_path, tmp_path)


def test_staged_lafan_is_sorted_and_local(tmp_path, monkeypatch):
    for name in ("z", "a"):
        np.savetxt(tmp_path / f"{name}.csv", rows(), delimiter=",")
    convert = Mock(return_value=51)
    monkeypatch.setattr(preprocess, "convert", convert)
    clips = preprocess.lafan(tmp_path, tmp_path)
    assert [c["clip"] for c in clips] == ["a", "z"]
    assert [c.args[1] for c in convert.call_args_list] == [30, 30]
    assert clips[0]["sha256"] == packed.sha256(tmp_path / "a.csv")
    (tmp_path / "symlink.csv").symlink_to(tmp_path / "z.csv")
    with pytest.raises(ValueError, match="bounded"):
        preprocess.lafan(tmp_path, tmp_path)


def test_settings_are_data_and_whitelisted(tmp_path, monkeypatch):
    path = tmp_path / "settings"
    path.write_text("MOTION_INPUT=$(false)\nMOTION_SOURCE=phone\nHF_TOKEN=excluded\nMOTION_SECRET=excluded\n")
    monkeypatch.setenv("MOTION_SOURCE", "lafan1")
    cfg = preprocess.settings(path)
    assert cfg["INPUT"] == "$(false)" and cfg["SOURCE"] == "lafan1"
    assert "excluded" not in cfg.values()


def config(tmp_path):
    return {
        "SOURCE": "lafan1",
        "SOURCE_VERSION": "fixture",
        "INPUT": str(tmp_path / "input"),
        "OUTPUT": str(tmp_path / "job"),
        "WORKERS": "1",
        "SCRATCH_GIB": "1",
        "TIMEOUT_SECONDS": "60",
    }


def test_worker_bounds_no_reuse_or_secrets(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    with pytest.raises(ValueError, match="bounds"):
        preprocess.worker(cfg | {"WORKERS": "2"})
    monkeypatch.setenv("HF_TOKEN", "excluded")
    monkeypatch.setenv("RUNPOD_API_KEY", "excluded")
    monkeypatch.setattr(preprocess, "__file__", str(tmp_path / "child.py"))
    (tmp_path / "child.py").write_text(
        "import os,sys,time\nsys.stdin.read()\nprint('excluded' in os.environ.values(),flush=True)\ntime.sleep(30)"
    )
    with pytest.raises(TimeoutError):
        preprocess.worker(cfg | {"TIMEOUT_SECONDS": "1"})
    job = Path(cfg["OUTPUT"])
    assert (job / "worker.log").read_text().strip() == "False"
    assert json.loads((job / "metrics.json").read_text())["status"] == "failed"
    assert not (job / "library").exists()
    with pytest.raises(ValueError, match="fresh"):
        preprocess.worker(cfg)


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    tree = {}
    api = Mock()
    api.bucket_info.return_value = SimpleNamespace(id="bwscampus/supermimic", private=True)

    def upload(bucket, *, add):
        assert bucket == "bwscampus/supermimic"
        for path, name in add:
            assert name not in tree
            tree[name] = BucketFile(
                type="file", path=name, size=path.stat().st_size, xetHash=hash_files([str(path)])[0].hash
            )

    api.batch_bucket_files.side_effect = upload
    api.list_bucket_tree.side_effect = lambda *a, **kw: list(tree.values())
    api.get_bucket_paths_info.side_effect = lambda bucket, paths: [tree[p] for p in paths if p in tree]
    return api, tree


def test_publish_private_verified_marker_last(sample, remote):
    api, tree = remote
    prefix = publish_library.destination(sample, "lafan1")
    version = prefix.split("/")[-1]
    assert publish_library.transfer(api, sample, version, publish=True) == prefix
    assert set(tree) == {f"{prefix}/{name}" for name in publish_library.OBJECTS}
    assert list(tree)[-1] == prefix + "/manifest.sha256"
    publish_library.transfer(api, sample, version)
    with pytest.raises(ValueError, match="conflict"):
        publish_library.transfer(api, sample, version, publish=True)
    next(iter(tree.values())).xet_hash = "bad"
    with pytest.raises(ValueError, match="conflict"):
        publish_library.transfer(api, sample, version)
    assert api.batch_bucket_files.call_count == 2


@pytest.mark.parametrize("failure", ["extra", "symlink", "public", "directory", "bad-version", "incomplete"])
def test_publish_fails_closed(sample, remote, failure):
    api, tree = remote
    prefix = publish_library.destination(sample, "lafan1")
    version = prefix.split("/")[-1]
    if failure == "extra":
        (sample / "raw.mov").touch()
    elif failure == "symlink":
        path = sample / "packed/fps.npy"
        target = sample.parent / "target"
        path.rename(target)
        path.symlink_to(target)
    elif failure == "public":
        api.bucket_info.return_value.private = False
    elif failure == "directory":
        tree[prefix] = BucketFolder(type="directory", path=prefix)
    elif failure == "bad-version":
        version = "../packed"
    else:
        api.batch_bucket_files.side_effect = None
    with pytest.raises(ValueError):
        publish_library.transfer(api, sample, version, publish=True)
    assert api.batch_bucket_files.call_count == int(failure == "incomplete")


@pytest.mark.parametrize("source", ["bones-seed", "lafan1", "phone", "staged-phone"])
def test_pinned_build_and_viewer_loader(tmp_path, monkeypatch, source):
    monkeypatch.setenv("MUJOCO_GL", "disable")
    pytest.importorskip("mjlab")
    from mjlab.tasks.tracking.mdp import MotionLoader

    cfg = config(tmp_path) | {"SOURCE": source}
    path = Path(cfg["INPUT"])
    if source == "bones-seed":
        cfg["LIMIT"] = "2"
        csv = tmp_path / "g1.csv"
        header = [
            "Frame",
            *preprocess.prep_bones.ROOT_POSITION,
            *preprocess.prep_bones.ROOT_ROTATION,
            *(f"{name}_dof" for name in library.JOINTS),
        ]
        standing = np.zeros((121, len(header)))
        standing[:, 0] = np.arange(121)
        standing[:, 3] = 77
        np.savetxt(csv, standing, header=",".join(header), delimiter=",", comments="")
        write_archive(
            path,
            [
                ("g1/csv/day/a.csv", csv.read_bytes()),
                ("g1/csv/day/chair.csv", b"excluded"),
                ("g1/csv/day/trailing.csv", b"not sampled"),
            ],
        )
    elif source == "staged-phone":
        np.savetxt(path, rows(), delimiter=",")
        cfg.update(
            SOURCE="phone", POSE_BACKEND=library.STAGED, VIDEO_SHA256="a" * 64, RETARGET_REVISION="b" * 40
        )
    elif source == "phone":
        path.write_bytes(b"fake")
        cfg.update(
            POSE_BACKEND=library.POSE,
            POSE_MODEL=str(path),
            MODEL_SHA256=packed.sha256(path),
            POSE_PYTHON=sys.executable,
        )

        def fake(cmd, **kwargs):
            np.savez(cmd[-1], rows=rows(), fps=30)

        real = preprocess.subprocess.run
        monkeypatch.setattr(
            preprocess.subprocess,
            "run",
            lambda cmd, **kw: fake(cmd, **kw) if cmd[0] == sys.executable else real(cmd, **kw),
        )
    else:
        path.mkdir()
        for i in range(40):
            np.savetxt(path / f"synthetic_{i:02}.csv", rows(), delimiter=",")
    root = tmp_path / "library"
    info = preprocess.build(cfg, tmp_path, root)
    assert info == library.verify(root)
    if source == "staged-phone":
        assert info["pose_backend"] == library.STAGED and info["input_fps"] == 30
        assert info["clips"][0]["sha256"] == packed.sha256(path)
        assert "model_sha256" not in info and "gmr" not in info
    assert not list(root.rglob("*.npz"))
    loaded = MotionLoader(str(root / "packed"), SimpleNamespace(joint_names=library.JOINTS))
    count = 40 if source == "lafan1" else 1
    assert loaded.fps == 50 and loaded.time_step_total == 51 * count
    assert len(loaded.motion_names) == count
    if source == "bones-seed":
        assert info["counts"]["reasons"] == {"name": 1}
        assert loaded.motion_names == ["day__a"]
    else:
        assert np.allclose(loaded.joint_pos[:51, 0].numpy(), np.linspace(0, 1, 51))
        assert np.allclose(loaded.root_quat_w[:, 0].numpy(), 1)
