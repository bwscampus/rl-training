"""Host only: plan, publish once, or verify a private versioned library."""

import argparse
import fcntl
import logging
import os
import re
import shutil
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import packed
from motion_library import FILES, require, verify

MARKER = "manifest.sha256"
OBJECTS = ["manifest.json", *sorted(f"packed/{name}" for name in FILES), MARKER]


def destination(root, source, version=None):
    digest = packed.sha256(root / "manifest.json")
    if version is None:
        version = f"v-{uuid.uuid4().hex}-{digest}"
    require(re.fullmatch(r"v-[0-9a-f]{32}-" + digest, version), "version does not match the plan")
    return f"library/{source}/{version}"


def inspect_library(root, catalog):
    if catalog is None:
        return verify(root)["source"], OBJECTS
    import bones_library

    info = bones_library.verify(root, catalog)
    return info["source"], ["manifest.json", *bones_library.objects(info["counts"]), MARKER]


def transfer(api, root, version, *, publish=False, catalog=None):
    from bucket import BUCKET, BucketFile
    from hf_xet import hash_files

    source, objects = inspect_library(root, catalog)
    prefix = destination(root, source, version)
    with (root / MARKER).open("rb") as lock, TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Path(tmp)
        folders = {Path(name).parent.name for name in objects if "/" in name}
        for folder in folders:
            (stage / folder).mkdir()
        for name in objects:
            shutil.copyfile(root / name, stage / name, follow_symlinks=False)
        require(
            inspect_library(stage, catalog) == (source, objects)
            and destination(stage, source, version) == prefix,
            "library changed during staging",
        )
        batch = [(stage / name, f"{prefix}/{name}") for name in objects]
        hashes = hash_files([str(path) for path, _ in batch])
        expected = {key: (path.stat().st_size, h.hash) for (path, key), h in zip(batch, hashes, strict=True)}
        info = api.bucket_info(BUCKET)
        require(info.id == BUCKET and info.private is True, "expected private organization bucket")

        def check(wanted):
            actual = {}
            for item in api.list_bucket_tree(BUCKET, prefix=prefix, recursive=True):
                if isinstance(item, BucketFile):
                    actual[item.path] = item.size, item.xet_hash
                else:
                    require(
                        item.path.rstrip("/") in {f"{prefix}/{p}" for p in folders},
                        "unexpected remote folder",
                    )
            require(actual == wanted, "incomplete or conflicting upload")

        if publish:
            existing = api.list_bucket_tree(BUCKET, prefix=prefix.rsplit("/", 1)[0], recursive=False)
            require(
                not any(
                    item.path.rstrip("/") == prefix or item.path.startswith(prefix + "/") for item in existing
                ),
                "conflicting version already exists",
            )
            require(
                not list(api.get_bucket_paths_info(BUCKET, list(expected))), "conflicting version objects"
            )
            api.batch_bucket_files(BUCKET, add=batch[:-1])
            check({k: v for k, v in expected.items() if k != batch[-1][1]})
            api.batch_bucket_files(BUCKET, add=batch[-1:])
        check(expected)
    return prefix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "publish", "verify"))
    parser.add_argument("library", type=Path)
    parser.add_argument(
        "--catalog", type=Path, help="pinned v004 CSV, required for a full BONES-SEED release"
    )
    parser.add_argument("--version", help="last component of the approved plan")
    args = parser.parse_args()
    if args.action == "plan":
        print(destination(args.library, inspect_library(args.library, args.catalog)[0]))
        return
    if not args.version or not os.environ.get("HF_TOKEN"):
        parser.error("set HF_TOKEN in the host environment and pass --version")
    logging.disable(logging.CRITICAL)
    os.environ.update(HF_XET_LOG_DEST=os.devnull, HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DEBUG="0")
    try:
        from bucket import HfApi

        api = HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"])
        print(
            "verified",
            transfer(api, args.library, args.version, publish=args.action == "publish", catalog=args.catalog),
        )
    except Exception:
        raise SystemExit(
            "Transfer unconfirmed. Do not retry writes; check the private version read-only."
        ) from None


if __name__ == "__main__":
    os.umask(0o077)
    main()
