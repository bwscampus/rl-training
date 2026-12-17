"""Exercise the HF client contract with synthetic trees, never a live bucket."""

import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import create_autospec

import bucket
import packed
import pytest
from huggingface_hub import BucketFile, BucketFolder, HfApi

BUCKET = "bwscampus/supermimic"
RUN = "runs/m0-full-20261214-1907"
PACK = "library/lafan1/packed"
TOKEN = "fake-hf-token"
NAME = "lafan1-20261218-0.80h-h100-sxm"


def entry(path):
    return BucketFile(type="file", path=path, size=3, xetHash="a" * 64)


@pytest.fixture
def api(monkeypatch):
    client = create_autospec(HfApi, instance=True)
    client.bucket_info.return_value = SimpleNamespace(id=BUCKET, private=True)

    def connect(*, endpoint, token):
        assert endpoint == "https://huggingface.co" and token == TOKEN
        return client

    monkeypatch.setattr(bucket, "HfApi", connect)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return client


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["bucket.py", *map(str, args)])
    bucket.main()


def download(bucket_id, files, *, raise_on_missing_files):
    assert bucket_id == BUCKET and raise_on_missing_files
    for item, path in files:
        assert isinstance(item, BucketFile)
        path.write_bytes(b"abc")


def test_nested_checkpoint_filters_and_exact_boundaries(api, monkeypatch, tmp_path):
    names = ["args.txt", "logs/task A/date (1)/actor.pt", "logs/task A/date (1)/world_model.pt"]
    api.list_bucket_tree.return_value = [
        BucketFolder(type="directory", path=f"{RUN}/logs"),
        *(entry(f"{RUN}/{name}") for name in names),
        entry(f"{RUN}-other/args.txt"),
        entry(f"{RUN}/logs/task/a/deeper/actor.pt"),
        entry(f"{RUN}/train.log"),
        entry(f"{RUN}/export/actor.onnx"),
    ]
    api.download_bucket_files.side_effect = download
    run(monkeypatch, "pull", RUN, tmp_path, "--include", "/args.txt", "--include", "/logs/*/*/*.pt")
    api.bucket_info.assert_called_once_with(BUCKET)
    api.list_bucket_tree.assert_called_once_with(BUCKET, prefix=RUN, recursive=True)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == names


@pytest.mark.parametrize("failure", ["exception", "short", "missing"])
def test_partial_pack_does_not_publish_files_or_clobber_cache(api, monkeypatch, tmp_path, failure):
    def partial(bucket_id, files, **kwargs):
        files[0][1].write_bytes(b"abc")
        if failure == "exception":
            raise RuntimeError(TOKEN)
        files[1][1].write_bytes(b"a")

    (tmp_path / "fps.npy").write_bytes(b"existing")
    api.list_bucket_tree.return_value = [entry(f"{PACK}/fps.npy"), entry(f"{PACK}/motion_names.json")]
    if failure == "missing":
        api.list_bucket_tree.return_value.pop()
    api.download_bucket_files.side_effect = partial
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, "pull", PACK, tmp_path, "--include", "/motion_names.json", "--include", "/fps.npy")
    assert TOKEN not in str(error.value)
    assert list(tmp_path.iterdir()) == [tmp_path / "fps.npy"]
    assert (tmp_path / "fps.npy").read_bytes() == b"existing"
    if failure == "missing":
        api.download_bucket_files.assert_not_called()


def test_pull_rejects_escape_and_symlinks(api, monkeypatch, tmp_path):
    dest = tmp_path / "local"
    dest.mkdir()
    (dest / "logs").symlink_to(tmp_path)
    for name in ("../outside", "/outside", "logs/outside"):
        api.list_bucket_tree.return_value = [entry(f"{RUN}/{name}")]
        with pytest.raises(SystemExit):
            run(monkeypatch, "pull", RUN, dest)
    api.download_bucket_files.assert_not_called()


def test_upload_keeps_nested_paths_skips_links_and_does_not_mix_in_evaluations(api, monkeypatch, tmp_path):
    source = tmp_path / RUN
    names = ["args.txt", "curve.csv", "logs/task/date/actor.pt", "export/model file.onnx"]
    for name in [*names, "evaluation.csv", ".env"]:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (source / "latest").symlink_to(source / "logs", target_is_directory=True)
    (source / "link").symlink_to(source / ".env")
    run(monkeypatch, "push", source, RUN)
    api.batch_bucket_files.assert_called_once()
    args, kwargs = api.batch_bucket_files.call_args
    assert args == (BUCKET,) and set(kwargs) == {"add"}
    assert set(kwargs["add"]) == {(source / name, f"{RUN}/{name}") for name in names}


def test_full_pack_includes_the_smoke_clip_but_not_the_smoke_dataset(api, monkeypatch, tmp_path):
    names = ["run1_subject5", *(f"clip{i}" for i in range(39))]
    for folder in ("csv", "npz", "packed"):
        (tmp_path / folder).mkdir()
    (tmp_path / "csv/run1_subject5.csv").touch()
    (tmp_path / "npz/run1_subject5.npz").touch()
    manifest = tmp_path / "packed/motion_names.json"
    manifest.write_text(json.dumps(names[:1]))
    with pytest.raises(SystemExit):
        run(monkeypatch, "push", tmp_path, "library/lafan1")
    api.batch_bucket_files.assert_not_called()
    manifest.write_text(json.dumps(names))
    run(monkeypatch, "push", tmp_path, "library/lafan1")
    assert {key for _, key in api.batch_bucket_files.call_args.kwargs["add"]} == {
        "library/lafan1/csv/run1_subject5.csv",
        "library/lafan1/npz/run1_subject5.npz",
        "library/lafan1/packed/motion_names.json",
    }


@pytest.mark.parametrize(
    "prefix", ["runs/m0-smoke-date", "library/lafan1_run1_subject5", "library/bones-seed", "evaluations"]
)
def test_no_smoke_raw_or_evaluation_publication(api, monkeypatch, tmp_path, prefix):
    source = tmp_path / prefix
    source.mkdir(parents=True)
    (source / "private").touch()
    with pytest.raises(SystemExit):
        run(monkeypatch, "push", source, prefix)
    api.batch_bucket_files.assert_not_called()


def test_public_wrong_or_unauthenticated_bucket_refused_before_transfer(api, monkeypatch, tmp_path):
    api.bucket_info.return_value.private = False
    with pytest.raises(SystemExit, match="private"):
        run(monkeypatch, "pull", PACK, tmp_path)
    api.bucket_info.return_value = SimpleNamespace(id="another/bucket", private=True)
    with pytest.raises(SystemExit, match="private"):
        run(monkeypatch, "ls")
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        run(monkeypatch, "ls")
    assert api.bucket_info.call_count == 2
    api.list_bucket_tree.assert_not_called()


def test_failed_batch_is_not_reported_as_success_or_echoed(api, tmp_path, monkeypatch, capsys):
    source = tmp_path / RUN
    source.mkdir(parents=True)
    (source / "args.txt").touch()
    api.batch_bucket_files.side_effect = RuntimeError(TOKEN)
    with pytest.raises(SystemExit, match="push failed") as error:
        run(monkeypatch, "push", source, RUN)
    assert TOKEN not in str(error.value) + "".join(capsys.readouterr())


def test_listing_does_not_download_raw_data(api, tmp_path, monkeypatch, capsys):
    api.list_bucket_tree.return_value = [entry("library/bones-seed/g1.tar.gz"), entry("evaluations/.keep")]
    run(monkeypatch, "ls")
    api.list_bucket_tree.assert_called_once_with(BUCKET, prefix=None, recursive=True)
    assert capsys.readouterr().out == "3 library/bones-seed/g1.tar.gz\n3 evaluations/.keep\n"
    with pytest.raises(SystemExit):
        run(monkeypatch, "pull", "library", tmp_path)
    api.download_bucket_files.assert_not_called()


def test_packed_pull_only_the_ten_exact_names(api, monkeypatch, tmp_path):
    names = set(packed.manifest())
    monkeypatch.setattr(packed, "manifest", lambda: dict.fromkeys(names, hashlib.sha256(b"abc").hexdigest()))
    dest = tmp_path / "pack"
    api.list_bucket_tree.return_value = [
        entry(f"{PACK}/{name}") for name in names | {"leftover.npz", "a.csv", "other.npy"}
    ]
    api.download_bucket_files.side_effect = download
    run(monkeypatch, "packed-pull", dest)
    api.list_bucket_tree.assert_called_once_with(BUCKET, prefix=PACK, recursive=True)
    assert {p.name for p in dest.iterdir()} == names
    assert {f.path for f, _ in api.download_bucket_files.call_args.args[1]} == {f"{PACK}/{n}" for n in names}
    with pytest.raises(SystemExit):
        run(monkeypatch, "packed-pull", dest)


@pytest.fixture
def worker(tmp_path):
    source = tmp_path / "lafan1-test"
    logs = source / "logs/SuperMimic-GenCoord-G1/2026-12-14_19-11-12"
    logs.mkdir(parents=True)
    for name in ("actor.pt", "world_model.pt", "extra.pt"):
        (logs / name).write_bytes(b"abc")
    for name in (
        "args.txt",
        "rl-training.sha",
        "mjlab_research.sha",
        "supermimic.sha",
        "curve.csv",
        "train.log",
        "checkpoint.tar",
        "command.txt",
        "parity.json",
        "torch.csv",
        ".env",
    ):
        (source / name).write_text("test")
    (source / "started").write_text("2026-12-18T23:30:00Z\n")
    (source / "finished").write_text("2026-12-19T00:18:10Z\n")
    (source / "gpu.txt").write_text("NVIDIA H100 80GB HBM3\n")
    (source / "exit_code").write_text("124")
    (source / "lafan1.sha256").write_bytes(packed.MANIFEST.read_bytes())
    return source


def test_run_without_evaluation_or_export_is_publishable_but_not_overwritten(api, monkeypatch, worker):
    api.list_bucket_tree.return_value = []
    run(monkeypatch, "packed-push", worker)
    first, marker = api.batch_bucket_files.call_args_list
    uploaded = {name for _, name in first.kwargs["add"]}
    assert [name for _, name in marker.kwargs["add"]] == [f"runs/{NAME}/run.json"]
    assert all(name.startswith(f"runs/{NAME}/") for name in uploaded)
    assert {n.split("/")[-1] for n in uploaded} == {
        "actor.pt",
        "world_model.pt",
        "args.txt",
        "started",
        "finished",
        "gpu.txt",
        "exit_code",
        "curve.csv",
        "rl-training.sha",
        "supermimic.sha",
        "mjlab_research.sha",
        "lafan1.sha256",
    }
    api.list_bucket_tree.return_value = [BucketFolder(type="directory", path=f"runs/{NAME}")]
    with pytest.raises(SystemExit, match="replace"):
        run(monkeypatch, "packed-push", worker)
    with pytest.raises(SystemExit, match="packed-push"):
        run(monkeypatch, "push", worker, "runs/lafan1-test")
    assert api.batch_bucket_files.call_count == 2


def test_run_export_and_evaluation_are_published_separately(api, monkeypatch, worker, tmp_path):
    check = tmp_path / "check"
    check.mkdir()
    export = worker / "export"
    export.mkdir()
    (export / "actor.onnx").write_bytes(b"abc")
    digest = packed.sha256(export / "actor.onnx")
    metadata = json.dumps({"actor_sha256": digest, "onnx_sha256": digest})
    (export / "contract.json").write_text(metadata)
    (check / "parity.json").write_text(metadata)
    for name in ("torch.csv", "onnx.csv", "summary.json", ".env", "train.log", "actor.pt"):
        (check / name).write_text("test")
    api.list_bucket_tree.return_value = []
    run(monkeypatch, "packed-push", worker)
    first, marker = api.batch_bucket_files.call_args_list
    uploads = first.kwargs["add"]
    assert (export / "actor.onnx", f"runs/{NAME}/export/actor.onnx") in uploads
    assert all(name.startswith(f"runs/{NAME}/") for _, name in uploads)
    published = json.loads(marker.kwargs["add"][0][0])
    assert published == {"name": NAME, "id": worker.name, **json.loads(metadata)}

    def download_identity(bucket_id, files, *, raise_on_missing_files):
        assert bucket_id == BUCKET and raise_on_missing_files
        ((key, path),) = files
        assert key == f"runs/{NAME}/run.json"
        path.write_text(json.dumps(published))

    api.download_bucket_files.side_effect = download_identity
    run(monkeypatch, "evaluation-push", worker, check)
    assert {name for _, name in api.batch_bucket_files.call_args.kwargs["add"]} == {
        f"evaluations/{NAME}/{name}" for name in ("torch.csv", "onnx.csv", "summary.json", "parity.json")
    }
    api.list_bucket_tree.return_value = [BucketFolder(type="directory", path=f"evaluations/{NAME}/")]
    with pytest.raises(SystemExit, match="replace"):
        run(monkeypatch, "evaluation-push", worker, check)
    api.list_bucket_tree.return_value = []
    for field in ("id", "actor_sha256", "onnx_sha256", "name"):
        original = published[field]
        published[field] = "different"
        with pytest.raises(SystemExit, match="published run"):
            run(monkeypatch, "evaluation-push", worker, check)
        published[field] = original
    (check / "parity.json").write_text(metadata.replace(digest, "different"))
    with pytest.raises(SystemExit, match="does not match"):
        run(monkeypatch, "evaluation-push", worker, check)
    (worker / "args.txt").unlink()
    (worker / "args.txt").symlink_to(worker / ".env")
    with pytest.raises(SystemExit, match="linked"):
        run(monkeypatch, "packed-push", worker)
    assert api.batch_bucket_files.call_count == 3


def test_m0_uses_the_same_final_namespace_and_cannot_overwrite(api, monkeypatch, worker):
    full = worker.rename(worker.with_name("m0-full-20261218-233000-8123"))
    (full / "export_exit_code").write_text("0")
    api.list_bucket_tree.return_value = []
    run(monkeypatch, "m0-push", full)
    assert all(dest.startswith(f"runs/{NAME}/") for _, dest in api.batch_bucket_files.call_args.kwargs["add"])
    api.list_bucket_tree.return_value = [BucketFolder(type="directory", path=f"runs/{NAME}/")]
    with pytest.raises(SystemExit, match="replace"):
        run(monkeypatch, "m0-push", full)
    (full / "exit_code").write_text("1")
    with pytest.raises(SystemExit, match="successful"):
        run(monkeypatch, "m0-push", full)
    api.batch_bucket_files.assert_called_once()


def test_reserved_alias_cannot_shadow_a_legacy_run(api, monkeypatch, worker):
    (worker / "started").write_text("2026-12-17T01:30:00Z")
    (worker / "finished").write_text("2026-12-17T02:18:10Z")
    api.list_bucket_tree.return_value = []
    with pytest.raises(SystemExit, match="legacy alias"):
        run(monkeypatch, "packed-push", worker)
    api.batch_bucket_files.assert_not_called()


def test_existing_evaluation_reserves_its_run_name(api, monkeypatch, worker):
    api.list_bucket_tree.return_value = [BucketFolder(type="directory", path=f"evaluations/{NAME}")]
    with pytest.raises(SystemExit, match="replace"):
        run(monkeypatch, "packed-push", worker)
    api.batch_bucket_files.assert_not_called()


def test_failed_batch_never_marks_the_run_as_ready_for_evaluation(api, monkeypatch, worker):
    api.list_bucket_tree.return_value = []
    api.batch_bucket_files.side_effect = RuntimeError("partial")
    with pytest.raises(SystemExit, match="packed-push failed"):
        run(monkeypatch, "packed-push", worker)
    api.batch_bucket_files.assert_called_once()
    assert all(not key.endswith("/run.json") for _, key in api.batch_bucket_files.call_args.kwargs["add"])
