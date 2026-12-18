import csv
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import preview_bones as preview
import pytest
from replay import bones_files

from tests.test_bones_full import fixture as fixture
from tests.test_bones_full import full


@pytest.fixture
def saved_release(request, monkeypatch):
    inputs = request.getfixturevalue("fixture")
    full.build(*inputs)
    root = inputs[2] / "library"
    monkeypatch.setattr(preview, "SEAL", hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest())
    return root


@pytest.fixture
def release(saved_release, monkeypatch):
    root = saved_release

    def read(name, limit, offset=None, total=None):
        data = (root / name).read_bytes()
        if offset is None:
            assert name in ("manifest.json", "inventory.jsonl") and len(data) <= limit
            return data
        assert name.startswith("packed/") and total == len(data)
        return data[offset : offset + limit]

    monkeypatch.setattr(preview, "download", Mock(side_effect=read))
    return root


def test_real_pack_layout_and_offline_reuse(release, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    a, b = preview.references(cache, [1, 0], True)
    assert a[:2] == (1, "day__run_mirror") and b[:2] == (0, "day__run")
    assert a[2].shape == (5, 36) and b[2].shape == (51, 36)
    np.testing.assert_array_equal(a[2][:, 7], np.arange(5))
    np.testing.assert_array_equal(a[2][:, 3], 1)
    assert (cache / "1.bin").stat().st_size == 5 * 284
    assert preview.download.call_count == 2 + 6 + 12
    preview.download.assert_any_call("packed/joint_pos.npy", 5 * 116, 128 + 51 * 116, 128 + 56 * 116)
    monkeypatch.setattr(preview, "download", Mock(side_effect=AssertionError))
    for online in (False, True):
        np.testing.assert_array_equal(preview.references(cache, [1], online)[0][2], a[2])
    with pytest.raises(ValueError, match="invalid packed"):
        preview.references(cache, [2], False)
    with pytest.raises(ValueError, match="missing"):
        preview.references(tmp_path / "absent", [0], False)
    (cache / "1.bin").write_bytes(bytes(5 * 284))
    with pytest.raises(ValueError, match="checksum"):
        preview.references(cache, [1], True)


def test_replay_hands_off_all_six_arrays_in_requested_order(release, tmp_path, monkeypatch):
    monkeypatch.setenv("REPLAY_DATA", str(tmp_path))
    cache = tmp_path / "bones-review" / preview.VERSION
    preview.references(cache, [0, 1], True)
    monkeypatch.setattr(preview, "download", Mock(side_effect=AssertionError))
    before = set(cache.iterdir())
    with bones_files([1, 0]) as paths:
        assert [Path(p).stem for p in paths] == ["BONES-SEED v1 · 1", "BONES-SEED v1 · 0"]
        for path, frames in zip(paths, (slice(51, 56), slice(0, 51)), strict=True):
            with np.load(path) as clip:
                assert clip["joint_names"].tolist() == preview.JOINTS and clip["fps"].item() == 50
                for key in preview.WIDTHS:
                    np.testing.assert_array_equal(
                        clip[key], np.load(release / "packed" / f"{key}.npy")[frames]
                    )
    assert set(cache.iterdir()) == before
    (cache / "0.bin").write_bytes(b"bad")
    with pytest.raises(SystemExit, match="checksum"), bones_files([0]):
        pytest.fail("must not open replay with a corrupt cache")


def test_both_trees_match_saved_indices_ranges_and_poses(saved_release, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    release = saved_release
    monkeypatch.setattr(preview, "token", lambda: "test")
    requests = []

    def connect(host, timeout):
        assert host == "huggingface.co"
        conn = Mock()

        def serve():
            _, path = conn.request.call_args.args
            name = path.removeprefix(preview.PREFIX + "/")
            blob = (release / name).read_bytes()
            headers = conn.request.call_args.kwargs["headers"]
            if "Range" not in headers:
                assert name in ("manifest.json", "inventory.jsonl")
                return response(200, blob)
            span = headers["Range"].removeprefix("bytes=")
            lo, hi = map(int, span.split("-"))
            requests.append((name, lo, hi))
            return response(206, blob[lo : hi + 1], **{"Content-Range": f"bytes {span}/{len(blob)}"})

        conn.getresponse = serve
        return conn

    monkeypatch.setattr(preview, "HTTPSConnection", connect)
    monkeypatch.setitem(preview.EXAMPLES, 0, (49, 50, "packed only"))
    inventory = [json.loads(line) for line in (release / preview.INVENTORY).read_text().splitlines()]
    for pack in ("packed", "excluded"):
        rows = [r for r in inventory if r.get("pack") == pack]
        root = release / pack
        names = json.loads((root / "motion_names.json").read_text())
        ends = np.load(root / "motion_ends.npy")
        poses = np.column_stack(
            [np.load(root / f"{k}.npy") for k in ("root_pos_w", "root_quat_w", "joint_pos")]
        )
        requests.clear()
        clips = preview.references(cache, [1, 0], True, pack)
        assert [i for i, _, _ in clips] == [1, 0]
        for i, name, qpos in clips:
            start, end = (ends[i - 1] if i else 0), ends[i]
            assert name == names[i] == rows[i]["clip"]
            assert (start, end) == (rows[i]["start"], rows[i]["end"])
            np.testing.assert_array_equal(qpos, poses[start:end])
            for k, w in preview.WIDTHS.items():
                assert (f"{pack}/{k}.npy", 128 + start * 4 * w, 127 + end * 4 * w) in requests
        assert len(requests) == 18
    assert preview.cue("excluded", 0) == (0, 0, "start")
    assert (cache / "0.bin").read_bytes() != (cache / "excluded-0.bin").read_bytes()
    monkeypatch.setattr(preview, "download", Mock(side_effect=AssertionError))
    assert preview.references(cache, [0], False)[0][1] == "day__run"
    assert preview.references(cache, [0], True, "excluded")[0][1] == "day__chair"
    with pytest.raises(ValueError, match="invalid excluded"):
        preview.references(cache, [2], False, "excluded")
    (cache / "excluded-0.bin").write_bytes((cache / "0.bin").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        preview.references(cache, [0], False, "excluded")


def test_offline_review_keeps_original_reasons_and_never_overwrites(release, tmp_path, monkeypatch):
    cache = tmp_path / "bones-review" / preview.VERSION
    preview.references(cache, [0], True)
    monkeypatch.setattr(preview, "download", Mock(side_effect=AssertionError))
    monkeypatch.setenv("REPLAY_DATA", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["preview_bones.py", "list-excluded"])
    preview.main()
    path = cache / "excluded-review.csv"
    assert path.stat().st_mode & 0o777 == 0o600
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["excluded_index"], r["clip"], r["reason"], r["matched_terms"]) for r in rows] == [
        ("0", "day__chair", "name", "chair"),
        ("1", "day__high", "elevated_support", ""),
    ]
    assert len({r["review_id"] for r in rows}) == 2
    assert sum(int(r["frames"]) for r in rows) == 82
    assert all(not r["decision"] and not r["notes"] and r["release"] == preview.VERSION for r in rows)
    path.write_text("manual decisions")
    with pytest.raises(ValueError, match="keeping existing review"):
        preview.main()
    assert path.read_text() == "manual decisions"
    for value in ("=1+1", " +sum(1)", "\t-42", "\n@account"):
        assert preview.csv_text(value).startswith("'")


def test_cli_requires_explicit_excluded_indices_and_keeps_play_offline(monkeypatch):
    refs, play = Mock(), Mock()
    monkeypatch.setattr(preview, "references", refs)
    monkeypatch.setattr(preview, "play", play)
    for args in ("fetch --excluded", "play --excluded", "list-excluded 1", "list-excluded --excluded"):
        monkeypatch.setattr(sys, "argv", ["preview_bones.py", *args.split()])
        with pytest.raises(SystemExit):
            preview.main()
    refs.assert_not_called()
    for action in ("fetch", "play"):
        monkeypatch.setattr(sys, "argv", ["preview_bones.py", action, "--excluded", "1844", "0"])
        preview.main()
        assert refs.call_args.args[1:] == ([1844, 0], action == "fetch", "excluded")
    play.assert_called_once_with(refs.return_value, "excluded")


@pytest.mark.parametrize("name", ["manifest.json", "inventory.jsonl", "packed/joint_vel.npy"])
def test_bad_seal_inventory_or_even_unused_velocities_stop_publication(release, tmp_path, name):
    path = release / name
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="checksum"):
        preview.references(cache, [1], True)
    assert not (cache / "1.bin").exists()


def response(code, body=b"", **headers):
    return SimpleNamespace(status=code, read=Mock(return_value=body), getheader=headers.get)


def test_range_and_auth_on_first_hop_only(monkeypatch):
    origin = Mock()
    origin.getresponse.return_value = response(302, Location="https://cdn.hf.co/data?signature=example")
    cdn = Mock()
    cdn.getresponse.return_value = response(206, b"ab", **{"Content-Range": "bytes 5-6/100"})
    monkeypatch.setattr(preview, "HTTPSConnection", Mock(side_effect=[origin, cdn]))
    monkeypatch.setenv("HF_TOKEN", "test-only")
    assert preview.download("packed/joint_pos.npy", 2, 5, 100) == b"ab"
    assert origin.request.call_args.kwargs["headers"]["Authorization"] == "Bearer test-only"
    cdn.request.assert_called_once_with(
        "GET", "/data?signature=example", headers={"Accept-Encoding": "identity", "Range": "bytes=5-6"}
    )


@pytest.mark.parametrize(
    "reply",
    [
        response(200),
        response(206, **{"Content-Range": "bytes 5-6/101"}),
        response(206, **{"Content-Range": "bytes 5-6/100", "Content-Length": "5"}),
        response(302, Location="https://hf.co.example.org/signed"),
        response(302, Location="http://cdn.hf.co/signed"),
    ],
)
def test_no_whole_file_or_invalid_redirect_body(monkeypatch, reply):
    conn = Mock()
    conn.getresponse.return_value = reply
    monkeypatch.setattr(preview, "HTTPSConnection", Mock(return_value=conn))
    monkeypatch.setenv("HF_TOKEN", "test-only")
    with pytest.raises(SystemExit, match="transfer refused"):
        preview.download("packed/joint_pos.npy", 2, 5, 100)
    reply.read.assert_not_called()
    conn.close.assert_called_once()


@pytest.mark.parametrize("pack", ["packed", "excluded"])
def test_native_controls_and_world_pose_without_a_window(monkeypatch, pack):
    mj = pytest.importorskip("mujoco")
    viewer = pytest.importorskip("mujoco.viewer")
    glfw = pytest.importorskip("glfw")
    xml = (
        preview.Path.home() / "supermimic_ws/mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
    )
    if not xml.exists():
        pytest.skip("requires the pinned local G1")
    a = np.zeros((300, 36), dtype=np.float32)
    a[:, 0] = np.arange(300)
    a[:, 2:4] = [0.87, 1]
    b = a.copy()
    b[:, 1] = -3
    calls = []
    keys = iter([glfw.KEY_RIGHT, glfw.KEY_UP, glfw.KEY_N, glfw.KEY_HOME, glfw.KEY_P, glfw.KEY_SPACE, None])

    def launch(model, data, key_callback, **kwargs):
        assert model.geom("floor").pos[2] == 0
        v = SimpleNamespace(
            cam=mj.MjvCamera(), lock=nullcontext, is_running=lambda: len(calls) < 7, set_texts=Mock()
        )

        def sync():
            calls.append(data.qpos.copy())
            key_callback(next(keys))

        v.sync = sync
        return nullcontext(v)

    monkeypatch.setattr(viewer, "launch_passive", launch)
    monkeypatch.setattr(preview.time, "sleep", lambda _: None)
    preview.play([(1844, "a", a), (1857, "b", b)], pack)
    if pack == "packed":
        np.testing.assert_array_equal(calls, [a[264], a[265], a[290], b[239], b[0], a[264], a[264]])
    else:
        np.testing.assert_array_equal(calls, [a[0], a[1], a[26], b[0], b[0], a[0], a[0]])
