"""Make the offline reviewed BONES-SEED index, then build or verify its dense pack on staging."""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import packed
import preview_bones as preview
from bones_library import check_pack
from motion_library import FILES, FPS, HERE, JOINTS, WIDTHS, check_tree, require

LEDGER = HERE / "bones-review-overrides.json"
SELECTION_SHA256 = "29f9ab21e80bafc4956c41555b83f554b8fbfd76e40c6bc138b411c7f1c55868"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def selection(cache):
    rows, stats = preview.inventory_rows(cache, "packed", False)
    manifest = json.loads(preview.cached(cache / "manifest.json", preview.SEAL, 64 << 10, None))
    ledger = LEDGER.read_bytes()
    policy = json.loads(ledger)
    require(policy["release"] == preview.VERSION, "wrong override release")
    for decision in policy["overrides"]:
        i = decision["index"]
        require(
            type(i) is int
            and i in rows
            and decision["pack"] == "packed"
            and decision["review_id"] == f"P-{preview.SEAL[:12]}-{i}"
            and decision["decision"] == "keep excluded"
            and decision["eligible_for_next_training"] is False
            and decision["inventory_row_sha256"] == hashlib.sha256(encode(rows[i])).hexdigest(),
            "invalid or duplicate packed override",
        )
        del rows[i]
    entries = []
    end = 0
    for i, row in rows.items():
        end += row["end"] - row["start"]
        entries.append([i, row["start"], row["end"], end, row["payload_sha256"]])
    return {
        "release": preview.VERSION,
        "ledger_sha256": hashlib.sha256(ledger).hexdigest(),
        "source": stats,
        "source_sha256": {name: manifest["sha256"][f"packed/{name}"] for name in FILES},
        "fps": FPS,
        "reviewed": {"clips": len(entries), "frames": end},
        "names_sha256": hashlib.sha256(encode([r["clip"] for r in rows.values()])).hexdigest(),
        "columns": ["packed_index", "source_start", "source_end", "reviewed_end", "payload_sha256"],
        "entries": entries,
    }


def checked(data):
    require(hashlib.sha256(data).hexdigest() == SELECTION_SHA256, "wrong reviewed selection")
    view = json.loads(data)
    require(
        view["release"] == preview.VERSION and view["ledger_sha256"] == packed.sha256(LEDGER),
        "selection does not match current release and ledger",
    )
    return view


def select(cache, output):
    data = encode(selection(cache)) + b"\n"
    view = checked(data)
    require(
        not any((p / "manifest.json").exists() for p in output.resolve().parents),
        "select outside the release and review cache",
    )
    packed.new_output(output)
    (output / "selection.json").write_bytes(data)
    print(json.dumps(view["reviewed"]), SELECTION_SHA256)


def verify_arrays(directory, view):
    with ExitStack() as stack:
        names, ends, streams = check_pack(stack, directory, view["reviewed"])
        require(hashlib.sha256(encode(names)).hexdigest() == view["names_sha256"], "wrong clip order")
        for actual, (_, start, stop, end, expected) in zip(ends, view["entries"], strict=True):
            require(actual == end, "wrong reviewed offsets")
            digest = hashlib.sha256()
            for key, width in WIDTHS.items():
                digest.update(streams[key].read((stop - start) * width * 4))
            require(digest.hexdigest() == expected, "wrong reviewed payload")
        require(not any(f.read(1) for f in streams.values()), "trailing trajectory bytes")


def verified_pack(root):
    check_tree(root, {"selection.json", "packed"})
    view = checked((root / "selection.json").read_bytes())
    verify_arrays(root / "packed", view)
    return (root / "packed").resolve()


def build(root, source):
    check_tree(root, {"selection.json"})
    view = checked((root / "selection.json").read_bytes())
    require(not root.resolve().is_relative_to(source.resolve()), "build outside the source release")
    require(not any((p / ".git").exists() for p in root.resolve().parents), "build outside Git only")
    with TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        directory = Path(tmp) / "packed"
        directory.mkdir()
        names, ends, streams = check_pack(stack, source / "packed", view["source"])
        for name, digest in view["source_sha256"].items():
            require(packed.sha256(source / "packed" / name) == digest, "wrong source pack")
        selected = []
        offsets = []
        for i, start, stop, end, _ in view["entries"]:
            require((ends[i - 1] if i else 0) == start and ends[i] == stop, "wrong source offsets")
            selected.append(names[i])
            offsets.append(end)
        (directory / "motion_names.json").write_bytes(encode(selected))
        (directory / "joint_names.json").write_bytes(encode(JOINTS))
        np.save(directory / "fps.npy", [float(FPS)])
        np.save(directory / "motion_ends.npy", np.array(offsets, dtype=np.int64))
        for key, width in WIDTHS.items():
            src = streams[key]
            base = src.tell()
            with (directory / f"{key}.npy").open("wb") as out:
                header = {"descr": "<f4", "fortran_order": False, "shape": (offsets[-1], width)}
                np.lib.format.write_array_header_1_0(out, header)
                for _, start, stop, _, _ in view["entries"]:
                    src.seek(base + start * width * 4)
                    out.write(src.read((stop - start) * width * 4))
        verify_arrays(directory, view)
        directory.rename(root / "packed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True, dest="action")
    create = commands.add_parser("select")
    create.add_argument("output", type=Path)
    create.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("REPLAY_DATA", Path.home() / "supermimic-data"))
        / "bones-review"
        / preview.VERSION,
    )
    stage = commands.add_parser("build")
    stage.add_argument("root", type=Path)
    stage.add_argument("source", type=Path, help="pinned release root containing packed/")
    commands.add_parser("verify").add_argument("root", type=Path)
    args = p.parse_args()
    if args.action == "select":
        select(args.cache, args.output)
    elif args.action == "build":
        build(args.root, args.source)
    else:
        print(verified_pack(args.root))


if __name__ == "__main__":
    os.umask(0o077)
    main()
