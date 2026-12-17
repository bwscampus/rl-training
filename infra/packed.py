"""Verify the private M0 LAFAN1 pack byte-for-byte, including clip and joint order."""

import hashlib
import re
import sys
from pathlib import Path

MANIFEST = Path(__file__).with_name("lafan1.sha256")
RUN_ID = re.compile("lafan1-[a-z0-9][a-z0-9-]{0,70}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest():
    files = {}
    for line in MANIFEST.read_text().splitlines():
        digest, name = line.split()
        files[name] = digest
    return files


def verify(directory):
    files = manifest()
    if directory.is_symlink() or {p.name for p in directory.iterdir()} != files.keys():
        raise ValueError(f"{directory}: expected exactly the ten M0 packed files")
    for name, digest in files.items():
        path = directory / name
        if path.is_symlink() or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"{path}: not the M0 pack")


def new_output(path):
    if path.exists() or any((d / ".git").exists() for d in path.resolve().parents):
        raise SystemExit("choose a new --output directory outside any git checkout")
    path.mkdir(parents=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
