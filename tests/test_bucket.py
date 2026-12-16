"""Exercise the HF client contract with synthetic trees, never a live bucket."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import create_autospec

import bucket
import pytest
from huggingface_hub import BucketFile, BucketFolder, HfApi

BUCKET = "bwscampus/supermimic"
RUN = "runs/m0-full-20261214-1907"
PACK = "library/lafan1/packed"
TOKEN = "fake-hf-token"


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
