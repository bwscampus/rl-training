"""List excluded BONES-SEED references, fetch a small selection, or play offline in MuJoCo."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shlex
import time
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from queue import SimpleQueue
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import numpy as np
from bones_library import INVENTORY, PACKS, account, check_arrays, summaries
from motion_library import FPS, HERE, JOINTS, WIDTHS, require
from prep_bones import NAME_EXAMPLES

SEAL = "7b986a7dcd71e42b9d9b7e8cbaa44f2e8378c3e59a1617cd1c30e4d2f7987e83"
VERSION = f"v-d81ad7a45d524467ba8ef51ec81bd780-{SEAL}"
PREFIX = f"/buckets/bwscampus/supermimic/resolve/library/bones-seed/{VERSION}"
XML_SHA = "d6026290f4264198a0e8064f94bca7f20f7d3c72e9f6b48c019531360a9a8395"
EXAMPLES = {
    1844: (264, 288, "possible hover"),
    1857: (239, 263, "possible hover"),
    127487: (665, 665, "deep foot"),
    11053: (0, 830, "inverted, unresolved"),
    143: (75, 99, "jump-like"),
    17: (17, 342, "floor work"),
    113930: (108, 108, "deep non-foot"),
}
MAX_INVENTORY = 128 << 20
MAX_PAYLOAD = 16 << 20
FRAME_BYTES = sum(WIDTHS.values()) * 4


def token():
    value = os.environ.get("HF_TOKEN")
    path = Path(os.environ.get("REPLAY_ENV_FILE", HERE.parent / ".env"))
    if not value and path.is_file():
        for line in path.read_text().splitlines():
            if line.strip().removeprefix("export ").startswith("HF_TOKEN="):
                fields = shlex.split(line.split("=", 1)[1], comments=True)
                value = fields[0] if len(fields) == 1 else None
                break
    require(value, "cache miss: set a read-only HF_TOKEN on the host")
    return value


def download(name, limit, offset=None, total=None):
    credential = token()
    try:
        return request(name, limit, offset, total, credential)
    except (HTTPException, OSError, ValueError):
        raise SystemExit(
            f"HF transfer refused for {name}; check access, size and byte-range support"
        ) from None


def request(name, limit, offset, total, credential):
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        span = f"{offset}-{offset + limit - 1}"
        headers["Range"] = f"bytes={span}"
    host, path = "huggingface.co", f"{PREFIX}/{name}"
    for hop in range(2):
        conn = HTTPSConnection(host, timeout=60)
        try:
            auth = {} if hop else {"Authorization": f"Bearer {credential}"}
            conn.request("GET", path, headers={**headers, **auth})
            response = conn.getresponse()
            if not hop and response.status in (302, 307):
                url = urlsplit(response.getheader("Location", ""))
                require(
                    url.scheme == "https"
                    and url.hostname
                    and url.hostname.endswith(".hf.co")
                    and url.port in (None, 443)
                    and not url.username,
                    "unexpected bucket redirect",
                )
                host, path = url.hostname, url.path + "?" + url.query
                continue
            require(response.getheader("Content-Encoding", "identity") == "identity", "encoded response")
            if offset is None:
                require(response.status == 200, "metadata request failed")
            else:
                require(
                    response.status == 206 and response.getheader("Content-Range") == f"bytes {span}/{total}",
                    "refusing missing or incorrect byte range",
                )
            require(int(response.getheader("Content-Length", "0")) <= limit, "oversized response")
            data = response.read(limit + 1)
            require(len(data) <= limit and (offset is None or len(data) == limit), "invalid response size")
            return data
        finally:
            conn.close()


def cached(path, digest, size, fetch, *, compress=False):
    require(not path.is_symlink(), "unexpected cache symlink")
    if path.exists():
        with (gzip.open if compress else open)(path, "rb") as stream:
            data = stream.read(size + 1)
    else:
        require(fetch is not None, f"missing {path.name}; run fetch first")
        data = fetch()
    require(len(data) <= size and hashlib.sha256(data).hexdigest() == digest, f"bad checksum: {path.name}")
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
            tmp.write(gzip.compress(data, compresslevel=1) if compress else data)
            tmp.close()
            Path(tmp.name).replace(path)
    return data


def read_payload(row, frames, checked):
    parts = []
    for key, width in WIDTHS.items():
        stride = width * 4
        name = f"{row['pack']}/{key}.npy"
        total = 128 + stride * frames
        if name not in checked:
            header = io.BytesIO(download(name, 128, 0, total))
            require(np.lib.format.read_magic(header) == (1, 0), "bad NPY version")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(header)
            require(
                header.tell() == 128 and shape == (frames, width) and not fortran and dtype == "<f4",
                "unexpected NPY layout",
            )
            checked.add(name)
        length = (row["end"] - row["start"]) * stride
        parts.append(download(name, length, 128 + stride * row["start"], total))
    return b"".join(parts)


def inventory_rows(cache, pack, online, indices=None):
    require(pack in PACKS, "unknown pack")
    require(
        not any((p / ".git").exists() for p in (cache.resolve(), *cache.resolve().parents)),
        "cache outside Git only",
    )
    if online:
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = cached(
        cache / "manifest.json",
        SEAL,
        64 << 10,
        (lambda: download("manifest.json", 64 << 10)) if online else None,
    )
    info = json.loads(manifest)
    stats = info["counts"][pack]
    require(info["fps"] == FPS, "unexpected FPS")
    if indices is not None:
        require(all(0 <= i < stats["clips"] for i in indices), f"invalid {pack} index")
    inventory = cached(
        cache / "inventory.jsonl.gz",
        info["sha256"][INVENTORY],
        MAX_INVENTORY,
        (lambda: download(INVENTORY, MAX_INVENTORY)) if online else None,
        compress=True,
    )
    rows = {}
    counts = summaries()
    for line in io.BytesIO(inventory):
        row = json.loads(line)
        offset = account(counts, row)
        if offset:
            require(all(row[k] == v for k, v in offset.items()), "inventory offset mismatch")
            index = counts[pack]["clips"] - 1
            if row["pack"] == pack and (indices is None or index in indices):
                rows[index] = row
    require(counts == info["counts"], "inventory count mismatch")
    return rows, stats


def csv_text(value):
    value = " ".join(value.split())
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def list_excluded(cache):
    rows, stats = inventory_rows(cache, "excluded", False)
    path = cache / "excluded-review.csv"
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=cache) as tmp:
        writer = csv.writer(tmp)
        writer.writerow(
            [
                "excluded_index",
                "review_id",
                "reason",
                "matched_terms",
                "mirror",
                "frames",
                "seconds",
                "decision",
                "notes",
                "description",
                "category",
                "clip",
                "release",
            ]
        )
        for i, row in rows.items():
            stem = Path(row["source"]).stem
            terms = NAME_EXAMPLES.findall(re.sub(r"[\W_]+", " ", stem.lower()))
            require(bool(terms) == (row["reason"] == "name"), "name filter mismatch")
            frames = row["end"] - row["start"]
            writer.writerow(
                [
                    i,
                    f"E-{SEAL[:12]}-{i:04d}",
                    row["reason"],
                    "; ".join(dict.fromkeys(terms)),
                    row["mirror"],
                    frames,
                    f"{frames / FPS:.2f}",
                    "",
                    "",
                    csv_text(stem.replace("_", " ")),
                    csv_text(row["category"]),
                    csv_text(row["clip"]),
                    VERSION,
                ]
            )
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            raise ValueError(f"keeping existing review: {path}") from None
    print(f"{len(rows)} excluded clips, {stats['frames']} frames: {path}")


def cue(pack, index):
    return EXAMPLES[index] if pack == "packed" and index in EXAMPLES else (0, 0, "start")


def reference_arrays(cache, indices, online, pack="packed"):
    require(0 < len(indices) <= 16 and len(set(indices)) == len(indices), "select 1-16 distinct indices")
    rows, stats = inventory_rows(cache, pack, online, indices)
    sizes = {i: (r["end"] - r["start"]) * FRAME_BYTES for i, r in rows.items()}
    require(sum(sizes.values()) <= MAX_PAYLOAD, "select fewer frames (16 MiB maximum)")
    clips = []
    checked = set()
    for i in indices:
        row = rows[i]
        data = cached(
            cache / (f"{i}.bin" if pack == "packed" else f"excluded-{i}.bin"),
            row["payload_sha256"],
            sizes[i],
            (lambda r=row: read_payload(r, stats["frames"], checked)) if online else None,
        )
        n = row["end"] - row["start"]
        arrays = {}
        stream = io.BytesIO(data)
        for key, width in WIDTHS.items():
            arrays[key] = np.frombuffer(stream.read(n * width * 4), "<f4").reshape(n, width)
        require(not check_arrays(arrays, n), "invalid pose")
        clips.append((i, row["clip"], arrays))
    return clips


def references(cache, indices, online, pack="packed"):
    clips = []
    for i, name, arrays in reference_arrays(cache, indices, online, pack):
        qpos = np.column_stack([arrays[k] for k in ("root_pos_w", "root_quat_w", "joint_pos")])
        n = len(qpos)
        start, end, label = cue(pack, i)
        require(0 <= start <= end < n, "cue outside clip")
        print(f"{pack} {i}: {n} frames, {n * FRAME_BYTES} bytes, {label} {start}-{end}", flush=True)
        clips.append((i, name, qpos))
    return clips


def model(mj):
    ws = Path(os.environ.get("SUPERMIMIC_WS", Path.home() / "supermimic_ws"))
    xml = ws / "mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
    require(hashlib.sha256(xml.read_bytes()).hexdigest() == XML_SHA, "expected pinned G1 XML")
    spec = mj.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.1])
    m = spec.compile()
    require(m.nq == 36 and [m.joint(i).name for i in range(1, m.njnt)] == JOINTS, "wrong joint order")
    return m


def play(clips, pack="packed"):
    import glfw
    import mujoco as mj
    import mujoco.viewer

    m = model(mj)
    d = mj.MjData(m)
    keys = SimpleQueue()
    steps = {glfw.KEY_LEFT: -1, glfw.KEY_RIGHT: 1, glfw.KEY_DOWN: -25, glfw.KEY_UP: 25}
    pos = 0
    running = False
    keys.put(glfw.KEY_R)
    with mujoco.viewer.launch_passive(
        m, d, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as v:
        with v.lock():
            v.cam.distance, v.cam.elevation = 2.6, -12
            v.cam.lookat[2] = 0.65
        while v.is_running():
            now = time.monotonic()
            while not keys.empty():
                key = keys.get()
                if key in (glfw.KEY_N, glfw.KEY_P, glfw.KEY_R):
                    pos = (pos + (key == glfw.KEY_N) - (key == glfw.KEY_P)) % len(clips)
                    index, name, poses = clips[pos]
                    start, end, label = cue(pack, index)
                    frame, running = start, False
                    print(f"{pack} {index}: {name}", flush=True)
                elif key == glfw.KEY_SPACE:
                    running = not running
                    anchor = now - frame / FPS
                elif key in steps or key == glfw.KEY_HOME:
                    frame = 0 if key == glfw.KEY_HOME else max(0, min(frame + steps[key], len(poses) - 1))
                    running = False
            if running:
                frame = round((now - anchor) * FPS) % len(poses)
            with v.lock():
                d.qpos[:] = poses[frame]
                d.time = frame / FPS
                mj.mj_forward(m, d)
                v.cam.lookat[:2] = d.qpos[:2]
            text = (
                f"Reference {pack} {index} | {label} {start}-{end}\n"
                f"{'Playing' if running else 'Paused'} | {frame}/{len(poses) - 1} | {d.time:.2f} s\n"
                "P/N clip   Space play   Arrows +/-1 or 25   R cue   Home start"
            )
            v.set_texts((mj.mjtFont.mjFONT_NORMAL, None, text, ""))
            v.sync()
            time.sleep(0.01 if running else 0.03)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("fetch", "play", "list-excluded"))
    parser.add_argument("--excluded", action="store_true", help="fetch/play from the excluded tree")
    parser.add_argument(
        "indices",
        nargs="*",
        type=int,
        help="zero-based indices in the selected tree; packed defaults to examples",
    )
    args = parser.parse_intermixed_args()
    cache = Path(os.environ.get("REPLAY_DATA", Path.home() / "supermimic-data")) / "bones-review" / VERSION
    if args.action != "fetch":
        os.environ.pop("HF_TOKEN", None)
    if args.action == "list-excluded":
        if args.indices or args.excluded:
            parser.error("list-excluded takes no indices or flags")
        return list_excluded(cache)
    if args.excluded and not args.indices:
        parser.error("--excluded requires explicit indices")
    pack = "excluded" if args.excluded else "packed"
    clips = references(cache, args.indices or list(EXAMPLES), args.action == "fetch", pack)
    if args.action == "play":
        play(clips, pack)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (OSError, ValueError, EOFError) as error:
        raise SystemExit(str(error)) from None
