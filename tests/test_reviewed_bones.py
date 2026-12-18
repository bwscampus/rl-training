import gzip
import hashlib
import json
import shutil

import numpy as np
import packed
import pytest
import reviewed_bones as review

from tests.test_bones_full import CLIPS, full, inputs, synthetic
from tests.test_bones_full import fixture as fixture


def test_current_manual_decisions():
    policy = json.loads(review.LEDGER.read_bytes())
    assert policy["release"] == review.preview.VERSION
    assert sorted(d["index"] for d in policy["overrides"]) == [39948, 40072, 127487, 127660, 127749, 129557]
    for d in policy["overrides"]:
        assert d["pack"] == "packed" and d["decision"] == "keep excluded"
        assert d["eligible_for_next_training"] is False
        assert d["review_id"] == f"P-{review.preview.SEAL[:12]}-{d['index']}"


@pytest.fixture
def staged(fixture, tmp_path, monkeypatch):
    clips = CLIPS + [("second", 25, synthetic(25)), ("third", 17, synthetic(17))]
    args = inputs(monkeypatch, tmp_path, clips)
    full.build(*args)
    source = args[2] / "library"
    cache = tmp_path / "cache"
    cache.mkdir()
    shutil.copyfile(source / "manifest.json", cache / "manifest.json")
    inventory = (source / "inventory.jsonl").read_bytes()
    (cache / "inventory.jsonl.gz").write_bytes(gzip.compress(inventory))
    seal = packed.sha256(cache / "manifest.json")
    monkeypatch.setattr(review.preview, "SEAL", seal)
    monkeypatch.setattr(review.preview, "VERSION", f"v-test-{seal}")
    rows = review.preview.inventory_rows(cache, "packed", False)[0]
    decisions = [
        {
            "pack": "packed",
            "index": i,
            "review_id": f"P-{seal[:12]}-{i}",
            "inventory_row_sha256": hashlib.sha256(review.encode(rows[i])).hexdigest(),
            "decision": "keep excluded",
            "eligible_for_next_training": False,
        }
        for i in (0, 2)
    ]
    ledger = tmp_path / "policy.json"
    ledger.write_bytes(review.encode({"release": review.preview.VERSION, "overrides": decisions}))
    monkeypatch.setattr(review, "LEDGER", ledger)
    data = review.encode(review.selection(cache)) + b"\n"
    monkeypatch.setattr(review, "SELECTION_SHA256", hashlib.sha256(data).hexdigest())
    output = tmp_path / "reviewed"
    review.select(cache, output)
    return cache, source, output


def test_reviewed_pack(staged):
    cache, source, output = staged
    original = source / "packed"
    before = {p: packed.sha256(p) for p in source.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit):
        review.select(cache, output)
    with pytest.raises(ValueError):
        review.select(cache, source / "excluded" / "output")
    with pytest.raises(ValueError):
        review.verified_pack(output)
    with pytest.raises(ValueError):
        review.verified_pack(source)
    view = json.loads((output / "selection.json").read_bytes())
    assert [row[:-1] for row in view["entries"]] == [[1, 51, 56, 5], [3, 67, 74, 12]]
    assert view["reviewed"] == {"clips": 2, "frames": 12}
    assert b"day__" not in (output / "selection.json").read_bytes()
    review.build(output, source)
    result = review.verified_pack(output)
    assert result == (output / "packed").resolve()
    assert json.loads((result / "motion_names.json").read_bytes()) == ["day__run_mirror", "day__third"]
    np.testing.assert_array_equal(np.load(result / "motion_ends.npy"), [5, 12])
    for key in review.WIDTHS:
        a = np.load(original / f"{key}.npy")
        np.testing.assert_array_equal(np.load(result / f"{key}.npy"), np.vstack([a[51:56], a[67:74]]))
    with pytest.raises(ValueError):
        review.build(output, source)
    assert before == {p: packed.sha256(p) for p in source.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["duplicate", "wrong hash", "stale", "altered index", "source"])
def test_build_fails_closed(staged, problem):
    cache, source, output = staged
    policy = json.loads(review.LEDGER.read_bytes())
    if problem == "duplicate":
        policy["overrides"].append(policy["overrides"][0])
    elif problem == "wrong hash":
        policy["overrides"][0]["inventory_row_sha256"] = "0" * 64
    elif problem == "stale":
        policy["overrides"].pop()
    elif problem == "altered index":
        path = output / "selection.json"
        view = json.loads(path.read_bytes())
        view["entries"][0][0] = 0
        path.write_bytes(review.encode(view) + b"\n")
    else:
        with (source / "packed/joint_pos.npy").open("ab") as f:
            f.write(b"x")
    review.LEDGER.write_bytes(review.encode(policy))
    if problem in ("duplicate", "wrong hash", "stale"):
        with pytest.raises(ValueError):
            review.select(cache, output.with_name("other"))
    with pytest.raises(ValueError):
        review.build(output, source)
    assert list(output.iterdir()) == [output / "selection.json"]


@pytest.mark.parametrize("problem", ["names", "ends", "payload", "trailing", "raw"])
def test_never_return_wrong_loader_path(staged, problem):
    _, source, output = staged
    directory = output / "packed"
    if problem == "raw":
        shutil.copytree(source / "packed", directory)
    else:
        review.build(output, source)
        if problem == "names":
            (directory / "motion_names.json").write_text('["other", "wrong"]')
        elif problem == "ends":
            np.save(directory / "motion_ends.npy", [4, 12])
        elif problem == "payload":
            with (directory / "joint_pos.npy").open("r+b") as f:
                f.seek(-4, 2)
                f.write(b"xxxx")
        else:
            with (directory / "joint_pos.npy").open("ab") as f:
                f.write(b"x")
    with pytest.raises(ValueError):
        review.verified_pack(output)
