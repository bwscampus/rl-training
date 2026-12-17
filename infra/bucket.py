"""Copy directories to and from the private SuperMimic HF Storage Bucket."""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from huggingface_hub import BucketFile, HfApi

BUCKET = "bwscampus/supermimic"
LAFAN = "library/lafan1"


def key(value: str) -> str:
    if "\\" in value or any(part in ("", ".", "..") for part in value.split("/")):
        raise SystemExit("Expected a relative bucket path without empty, . or .. components")
    return value


def files(api, prefix):
    for item in api.list_bucket_tree(BUCKET, prefix=prefix or None, recursive=True):
        if isinstance(item, BucketFile) and (not prefix or item.path.startswith(prefix + "/")):
            yield item


def pull(api, prefix, dest, includes):
    if not (prefix.startswith("runs/") or prefix == LAFAN or prefix.startswith(LAFAN + "/")):
        raise SystemExit("Pull a run or a LAFAN1 directory, not the whole library")
    selected = {}
    missing = set(includes)
    for item in files(api, prefix):
        name = key(item.path.removeprefix(prefix + "/"))
        matches = {pat for pat in includes if PurePosixPath("/" + name).match("/" + pat.lstrip("/"))}
        if includes and not matches:
            continue
        missing -= matches
        selected[name] = item
    if not selected or missing:
        raise SystemExit(f"No files or missing required matches under {prefix}: {sorted(missing)}")

    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        downloads = []
        for name, item in selected.items():
            target = dest / name
            if target.parent.resolve() != dest.resolve() / Path(name).parent or target.is_symlink():
                raise SystemExit("Refusing to download through a symlink")
            stage = Path(tmp) / name
            stage.parent.mkdir(parents=True, exist_ok=True)
            downloads.append((item, stage))
        api.download_bucket_files(BUCKET, downloads, raise_on_missing_files=True)
        if any(path.stat().st_size != item.size for item, path in downloads):
            raise SystemExit(f"Incomplete download under {prefix}")
        # Publish cache markers only after the entire transfer succeeded.
        for name in sorted(selected, key=lambda n: n in ("args.txt", "motion_names.json")):
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (Path(tmp) / name).replace(target)


def require_unused(api, prefix):
    from run_name import LEGACY

    parent, name = prefix.split("/")
    if name in LEGACY.values() or any(
        item.path.rstrip("/") == prefix
        for item in api.list_bucket_tree(BUCKET, prefix=parent, recursive=False)
    ):
        raise SystemExit(f"Refusing to replace {prefix} or a legacy alias")


def require_new_run(api, name):
    require_unused(api, f"runs/{name}")
    require_unused(api, f"evaluations/{name}")


def push(api, source, prefix, *, final=False):
    from run_name import LEGACY, run_name

    if prefix.startswith("runs/lafan1-"):
        raise SystemExit("Use packed-push for a staged run")
    run = prefix.startswith("runs/") and prefix.count("/") == 1 and source.name == prefix.split("/")[1]
    if not (run or prefix == LAFAN) or source.is_symlink():
        raise SystemExit("Push a named run to runs/<same-name> or the full library to library/lafan1")
    if final:
        if not run or not re.fullmatch(r"m0-full-[0-9]{8}-[0-9]{6}-[0-9]+", source.name):
            raise SystemExit("Expected a new m0-full run")
        trained = (source / "exit_code").read_text().strip() in ("0", "124")
        if not trained or (source / "export_exit_code").read_text().strip() != "0":
            raise SystemExit("Expected successful M0 training and export")
        name = run_name(source)
        require_new_run(api, name)
        prefix = f"runs/{name}"
    elif run and source.name in LEGACY:
        require_unused(api, prefix)
    if prefix == LAFAN:
        names = json.loads((source / "packed/motion_names.json").read_text())
        if (
            not isinstance(names, list)
            or len(names) != 40
            or len(set(names)) != 40
            or "run1_subject5" not in names
        ):
            raise SystemExit("Expected the full 40-clip LAFAN1 pack")
    uploads = []
    for directory, _, filenames in source.walk(on_error=raise_error):
        for filename in filenames:
            path = directory / filename
            rel = path.relative_to(source)
            if path.is_symlink() or not path.is_file() or any(p.startswith(".") for p in rel.parts):
                continue
            if prefix == LAFAN and (
                len(rel.parts) != 2
                or not (
                    rel.match("csv/*.csv")
                    or rel.match("npz/*.npz")
                    or rel.match("packed/*.npy")
                    or rel.as_posix() in ("packed/motion_names.json", "packed/joint_names.json")
                )
            ):
                continue
            if run and rel.as_posix() == "evaluation.csv":
                continue
            remote = f"{prefix}/{key(rel.as_posix())}"
            if "smoke" in remote.lower() or "lafan1_run1_subject5" in remote.lower():
                raise SystemExit("Smoke data and runs stay local")
            uploads.append((path, remote))
    if not uploads:
        raise SystemExit("Nothing to upload")
    api.batch_bucket_files(BUCKET, add=uploads)
    if final:
        print(f"Uploaded {len(uploads)} files to {BUCKET}/{prefix}")


def packed_pull(api, dest):
    from packed import manifest, new_output, verify

    new_output(dest)
    pull(api, f"{LAFAN}/packed", dest, list(manifest()))
    verify(dest)


def packed_push(api, run, evaluation):
    from packed import MANIFEST, RUN_ID, sha256
    from run_name import LEGACY, run_name

    if run.is_symlink() or run.name in LEGACY or "smoke" in run.name:
        raise SystemExit("Expected a new lafan1-<unique-id> run")
    name = run_name(run)
    if not RUN_ID.fullmatch(run.name) and run.name != name:
        raise SystemExit("Expected a new lafan1-<unique-id> run")
    source = evaluation if evaluation is not None else run
    prefix = f"{'evaluations' if evaluation is not None else 'runs'}/{name}"
    if source.is_symlink():
        raise SystemExit("Expected a local directory")

    def regular(root, rel):
        path = root / rel
        if path.resolve() != root.resolve() / rel or not path.is_file() or not path.stat().st_size:
            raise SystemExit(f"Missing, empty or linked file: {rel}")
        return path

    (actor,) = run.glob("logs/SuperMimic-GenCoord-G1/*/actor.pt")
    if not re.fullmatch(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", actor.parent.name):
        raise SystemExit("Expected one upstream checkpoint directory")
    actor_rel = actor.relative_to(run).as_posix()
    digest = sha256(regular(run, actor_rel))
    identity = {"name": name, "id": run.name, "actor_sha256": digest}
    if evaluation is None:
        names = [
            actor_rel,
            actor_rel.removesuffix("actor.pt") + "world_model.pt",
            "args.txt",
            "supermimic.sha",
            "mjlab_research.sha",
            "rl-training.sha",
            "started",
            "finished",
            "gpu.txt",
            "exit_code",
            "curve.csv",
            MANIFEST.name,
        ]
        if regular(run, MANIFEST.name).read_bytes() != MANIFEST.read_bytes():
            raise SystemExit("Wrong training pack")
        if regular(run, "exit_code").read_text().strip() not in ("0", "124"):
            raise SystemExit("Expected successful training or a time limit")
        if (run / "export").exists():
            contract = json.loads(regular(run, "export/contract.json").read_text())
            if contract["actor_sha256"] != digest or contract["onnx_sha256"] != sha256(
                regular(run, "export/actor.onnx")
            ):
                raise SystemExit("Export does not match the run")
            names.extend(["export/actor.onnx", "export/contract.json"])
            identity["onnx_sha256"] = contract["onnx_sha256"]
    else:
        names = ["torch.csv", "onnx.csv", "parity.json", "summary.json"]
        report = json.loads(regular(evaluation, "parity.json").read_text())
        if report["actor_sha256"] != digest or report["onnx_sha256"] != sha256(
            regular(run, "export/actor.onnx")
        ):
            raise SystemExit("Evaluation does not match the run")
    uploads = [(regular(source, rel), f"{prefix}/{rel}") for rel in names]
    if evaluation is None:
        require_new_run(api, name)
        api.batch_bucket_files(BUCKET, add=uploads)
        api.batch_bucket_files(BUCKET, add=[(json.dumps(identity).encode(), f"{prefix}/run.json")])
        print(f"Uploaded {len(uploads) + 1} files to {BUCKET}/{prefix}")
    else:
        require_unused(api, prefix)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            api.download_bucket_files(BUCKET, [(f"runs/{name}/run.json", path)], raise_on_missing_files=True)
            published = json.loads(path.read_text())
        if (
            published["name"] != name
            or published["actor_sha256"] != digest
            or published.get("onnx_sha256", report["onnx_sha256"]) != report["onnx_sha256"]
            or run.name not in (published["id"], name)
        ):
            raise SystemExit("Evaluation does not match the published run")
        api.batch_bucket_files(BUCKET, add=uploads)
        print(f"Uploaded {len(uploads)} files to {BUCKET}/{prefix}")


def raise_error(error):
    raise error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ls = sub.add_parser("ls")
    ls.add_argument("prefix", nargs="?", default=None, type=key)
    get = sub.add_parser("pull")
    get.add_argument("prefix", type=key)
    get.add_argument("dest", type=Path)
    get.add_argument("--include", action="append", default=[], help="required glob rooted at the prefix")
    put = sub.add_parser("push")
    put.add_argument("source", type=Path)
    put.add_argument("prefix", type=key)
    sub.add_parser("packed-pull").add_argument("dest", type=Path)
    sub.add_parser("packed-push").add_argument("run", type=Path)
    sub.add_parser("m0-push").add_argument("run", type=Path)
    evaluation = sub.add_parser("evaluation-push")
    evaluation.add_argument("run", type=Path)
    evaluation.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("Set HF_TOKEN for the private SuperMimic bucket")
    try:
        api = HfApi(endpoint="https://huggingface.co", token=token)
        info = api.bucket_info(BUCKET)
        if info.id != BUCKET or info.private is not True:
            raise SystemExit(f"Refusing transfer: expected private bucket {BUCKET}")
        if args.command == "ls":
            for item in files(api, args.prefix):
                print(item.size, item.path)
        elif args.command == "pull":
            pull(api, args.prefix, args.dest, args.include)
        elif args.command == "packed-pull":
            packed_pull(api, args.dest)
        elif args.command in ("packed-push", "evaluation-push"):
            packed_push(api, args.run, getattr(args, "evaluation", None))
        elif args.command == "m0-push":
            push(api, args.run, f"runs/{args.run.name}", final=True)
        else:
            push(api, args.source, args.prefix)
    except Exception as exc:
        sys.exit(f"{args.command} failed for {BUCKET} ({type(exc).__name__}); check paths, access and disk")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    logging.disable(logging.CRITICAL)
    main()
