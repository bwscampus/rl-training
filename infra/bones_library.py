"""Full BONES-SEED release contract and streaming, simulator-free verifier."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path

import numpy as np
import packed
import prep_bones
from motion_library import FILES, FPS, HERE, JOINTS, SHA, WIDTHS, check_tree, contract, require

REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
ARCHIVE_BYTES = 23_499_973_647
ARCHIVE_SHA = "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a"
CATALOG_BYTES = 146_411_608
CATALOG_POINTER = "653c9904238434074e9c44794093e6b84e7675b3"
TOTALS = (142_220, 71_088, 124_554_605)
INVALID = {"invalid_csv", "nonfinite_output", "invalid_rotation"}
EXCLUSIONS = {"name", "ground_penetration", "elevated_support"}
PACKS = ("packed", "excluded")
INVENTORY = "inventory.jsonl"
SAMPLE = 2048
SEED = "bones-seed-cost-v1"
SAMPLE_LIMIT = 1_000_000_000


def identity(path):
    parts = path.split("/")
    require(
        len(parts) == 4
        and parts[:2] == ["g1", "csv"]
        and parts[2] not in ("", ".", "..")
        and Path(parts[3]).suffix == ".csv"
        and "\\" not in path
        and path.isprintable(),
        "invalid G1 catalog path",
    )
    return f"{parts[2]}__{parts[3][:-4]}"


def check_pointer(digest):
    require(SHA.fullmatch(digest), "bad catalog digest")
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {CATALOG_BYTES}\n".encode()
    )
    blob = f"blob {len(pointer)}\0".encode() + pointer
    require(hashlib.sha1(blob).hexdigest() == CATALOG_POINTER, "catalog LFS pointer mismatch")


def catalog(path):
    require(
        not path.is_symlink() and path.is_file() and path.stat().st_size == CATALOG_BYTES,
        "expected the pinned metadata/seed_metadata_v004.csv",
    )
    digest = packed.sha256(path)
    check_pointer(digest)
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream, strict=True), 1):
            source = row["move_g1_path"].removeprefix("./")
            if source.startswith("csv/"):
                source = "g1/" + source
            elif source.count("/") == 1:
                source = "g1/csv/" + source
            identity(source)
            length = Decimal(row["move_duration_frames"])
            mirror = row["is_mirror"].lower()
            require(source not in rows and length == int(length) > 0, "duplicate ID or invalid frame count")
            require(mirror in {"true", "false", "0", "1", "0.0", "1.0"}, "invalid mirror flag")
            rows[source] = {
                "catalog_row": number,
                "source_frames": int(length),
                "mirror": mirror in {"true", "1", "1.0"},
                "category": row["category"],
            }
    totals = (
        len(rows),
        sum(r["mirror"] for r in rows.values()),
        sum(r["source_frames"] for r in rows.values()),
    )
    require(len({identity(source) for source in rows}) == len(rows), "duplicate packed clip ID")
    require(totals == TOTALS and packed.sha256(path) == digest, "catalog totals or identity changed")
    return digest, rows


def provenance(digest):
    scripts = ("prep_bones_full.py", "bones_library.py", "motion_library.py", "prep_bones.py", "packed.py")
    return {
        **contract("bones-seed"),
        "schema_version": 2,
        "source_version": REVISION,
        "archive_sha256": ARCHIVE_SHA,
        "archive_bytes": ARCHIVE_BYTES,
        "catalog": "metadata/seed_metadata_v004.csv",
        "catalog_sha256": digest,
        "filters": "appendix-e-partial-v1: name examples and body heights; no floating-feet gate",
        "converter_sha256": {name: packed.sha256(HERE / name) for name in scripts},
    }


def frames(length):
    return (length - 1) * FPS // prep_bones.INPUT_FPS + 1


def stratum(path, row, cuts):
    return (path.split("/")[2], bisect_right(cuts, row["source_frames"]), row["mirror"])


def sample(rows):
    lengths = sorted(row["source_frames"] for row in rows.values())
    n = len(rows)
    require(n >= SAMPLE, "too few catalog rows for benchmark")
    cuts = [lengths[i * n // 4] for i in (1, 2, 3)]
    groups = defaultdict(list)
    for path, row in rows.items():
        groups[stratum(path, row, cuts)].append(path)

    def rank(key):
        return hashlib.sha256(f"{SEED}:{key}".encode()).digest()

    quotas = {k: SAMPLE * len(g) // n for k, g in groups.items()}
    order = sorted(groups, key=lambda k: (-(SAMPLE * len(groups[k]) % n), rank(k)))
    for k in order[: SAMPLE - sum(quotas.values())]:
        quotas[k] += 1
    selected = {p for k, g in groups.items() for p in sorted(g, key=rank)[: quotas[k]]}
    require(len(selected) == SAMPLE, "wrong benchmark allocation")
    strata = [[*k, len(groups[k]), quotas[k]] for k in sorted(groups)]
    return selected, {"seed": SEED, "cuts": cuts, "strata": strata}


def check_arrays(arrays, length):
    for key, width in WIDTHS.items():
        a = arrays[key]
        require(a.shape == (length, width) and a.dtype == np.float32, f"invalid {key} shape or dtype")
        if not np.isfinite(a).all():
            return "nonfinite_output"
    if not np.allclose(np.linalg.norm(arrays["root_quat_w"], axis=1), 1, atol=1e-3):
        return "invalid_rotation"
    return None


def payload_hash(arrays):
    digest = hashlib.sha256()
    for key in WIDTHS:
        digest.update(np.ascontiguousarray(arrays[key]))
    return digest.hexdigest()


def summaries():
    return {"input": 0, "invalid": 0, "reasons": Counter(), **{p: {"clips": 0, "frames": 0} for p in PACKS}}


def account(totals, row, benchmark=False):
    totals["input"] += 1
    reason = row["reason"]
    if reason:
        totals["reasons"][reason] += 1
    if reason in INVALID:
        totals["invalid"] += 1
        return {}
    require(reason is None or reason in EXCLUSIONS, "unknown filter")
    pack = "excluded" if reason else "packed"
    stats = totals[pack]
    start = stats["frames"]
    stats["clips"] += 1
    stats["frames"] += frames(row["source_frames"])
    if benchmark and reason:
        return {}
    return {"pack": pack, "start": start, "end": stats["frames"]}


def objects(counts, benchmark=False):
    return [
        INVENTORY,
        *(f"{p}/{name}" for p in directories(counts, benchmark) for name in sorted(FILES)),
    ]


def directories(counts, benchmark):
    return [p for p in PACKS if counts[p]["clips"] and (not benchmark or p == "packed")]


def read_index(path, dtype, count):
    with path.open("rb") as f:
        require(np.lib.format.read_magic(f) == (1, 0), "bad index NPY version")
        shape, _, actual = np.lib.format.read_array_header_1_0(f)
        require(shape == (count,) and actual == dtype, "invalid index header")
        result = np.frombuffer(f.read(count * actual.itemsize), dtype=actual)
        require(len(result) == count and not f.read(1), "bad index size")
        return result


def check_pack(stack, directory, stats):
    check_tree(directory, FILES)
    require(json.loads((directory / "joint_names.json").read_bytes()) == JOINTS, "joint order mismatch")
    names = json.loads((directory / "motion_names.json").read_bytes())
    require(0 < stats["clips"] <= TOTALS[0], "bad clip count")
    ends = read_index(directory / "motion_ends.npy", np.int64, stats["clips"])
    fps = read_index(directory / "fps.npy", np.float64, 1)
    require(np.array_equal(fps, [FPS]), "expected 50 Hz")
    require(
        isinstance(names, list)
        and len(names) == stats["clips"]
        and ends.shape == (len(names),)
        and ends.dtype == np.int64,
        "bad pack index",
    )
    streams = {}
    for key, width in WIDTHS.items():
        f = stack.enter_context((directory / f"{key}.npy").open("rb"))
        require(np.lib.format.read_magic(f) == (1, 0), "bad NPY version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        require(shape == (stats["frames"], width) and not fortran and dtype == np.float32, "bad NPY layout")
        streams[key] = f
    return names, ends, streams


def verify(root, metadata, *, benchmark=False):
    manifest = root / "manifest.json"
    require(
        (root / "manifest.sha256").read_text() == f"{packed.sha256(manifest)}  manifest.json\n",
        "manifest checksum mismatch",
    )
    info = json.loads(manifest.read_bytes())
    counts = info["counts"]
    if metadata is not None:
        digest, expected = catalog(metadata)
    else:
        require(benchmark, "full verification requires the catalog")
        digest, expected = info["catalog_sha256"], None
        check_pointer(digest)
    fixed = provenance(digest)
    if benchmark:
        if expected is not None:
            selected, profile = sample(expected)
            expected = {name: expected[name] for name in selected}
        else:
            profile = info["benchmark"]
        fixed["benchmark"] = profile
        strata = {(day, band, mirror): size for day, band, mirror, population, size in profile["strata"]}
        require(
            profile["seed"] == SEED
            and counts["input"] == SAMPLE
            and sum(strata.values()) == SAMPLE
            and sum(s[-2] for s in profile["strata"]) == TOTALS[0],
            "wrong benchmark population",
        )
        seen = set()
        require(
            sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) <= SAMPLE_LIMIT,
            "benchmark exceeds return limit",
        )
    require(
        info.keys() == fixed.keys() | {"runtime", "counts", "sha256"}
        and all(info[k] == value for k, value in fixed.items())
        and info["runtime"].keys() == {"mujoco", "torch", "numpy", "scipy"}
        and all(isinstance(v, str) and v for v in info["runtime"].values()),
        "full release provenance mismatch",
    )
    require(counts["packed"]["clips"] > 0, "empty training pack")
    packs = set(directories(counts, benchmark))
    check_tree(root, packs | {"manifest.json", "manifest.sha256", INVENTORY}, packs)
    totals = summaries()
    with ExitStack() as stack:
        readers = {p: check_pack(stack, root / p, counts[p]) for p in packs}
        inventory = stack.enter_context((root / INVENTORY).open())
        for line in inventory:
            row = json.loads(line)
            source = row["source"]
            if expected is not None:
                require(source in expected, "unexpected or duplicate input")
                base = expected.pop(source)
            else:
                base = {key: row[key] for key in ("category", "catalog_row", "mirror", "source_frames")}
            base.update(source=source, clip=identity(source))
            if benchmark:
                require(
                    source not in seen
                    and 0 < row["source_frames"] <= prep_bones.MAX_CSV_BYTES // 36
                    and type(row["mirror"]) is bool
                    and 1 <= row["catalog_row"] <= TOTALS[0],
                    "invalid benchmark row",
                )
                seen.add(source)
                strata[stratum(source, row, profile["cuts"])] -= 1
                for key in ("conversion_ns", "cpu_ns", "serialization_ns"):
                    require(type(row[key]) is int and row[key] >= 0, "invalid measurement")
                    base[key] = row[key]
            require(all(row[k] == v for k, v in base.items()) and SHA.fullmatch(row["sha256"]), "bad source")
            offset = account(totals, row, benchmark)
            fields = base.keys() | {"sha256", "reason"}
            if row["reason"] not in INVALID:
                require(
                    prep_bones.name_excluded(Path(source).stem) == (row["reason"] == "name"), "name filter"
                )
            if not offset:
                require(row.keys() == fields, "invalid row has output")
                continue
            require(row.keys() == fields | offset.keys() | {"payload_sha256"}, "invalid inventory fields")
            require(all(row[k] == v for k, v in offset.items()), "wrong pack or offsets")
            pack = row["pack"]
            names, ends, streams = readers[pack]
            i = totals[pack]["clips"] - 1
            require(names[i] == row["clip"] and ends[i] == row["end"], "clip index mismatch")
            length = row["end"] - row["start"]
            require(length >= 3, "short clip")
            arrays = {
                k: np.frombuffer(streams[k].read(length * w * 4), dtype=np.float32).reshape(length, w)
                for k, w in WIDTHS.items()
            }
            require(not check_arrays(arrays, length), "invalid trajectory")
            require(payload_hash(arrays) == row["payload_sha256"], "clip checksum mismatch")
        require(not expected and counts == totals, "incomplete inventory or count mismatch")
        if benchmark:
            require(not any(strata.values()), "benchmark strata mismatch")
        for _, _, streams in readers.values():
            require(not any(f.read(1) for f in streams.values()), "trailing trajectory bytes")
    require(
        info["sha256"] == {n: packed.sha256(root / n) for n in objects(counts, benchmark)},
        "file checksum mismatch",
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("catalog", type=Path, nargs="?")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.library, args.catalog, benchmark=args.benchmark)["counts"]))
