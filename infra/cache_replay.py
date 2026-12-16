"""Publish a complete HF refresh without mixing local files into the viewer's staging directory."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from run_checkpoint import newest_checkpoint

PACK_ARRAYS = (
    "fps.npy",
    "motion_ends.npy",
    "joint_pos.npy",
    "joint_vel.npy",
    "root_pos_w.npy",
    "root_quat_w.npy",
    "root_lin_vel_w.npy",
    "root_ang_vel_w.npy",
)


def replay_files(stage: Path, run: str, pack: str) -> list[Path]:
    files = []
    if run:
        checkpoint = newest_checkpoint(stage / run)
        files.extend([stage / run / "args.txt", checkpoint / "actor.pt", checkpoint / "world_model.pt"])
    if pack:
        files.extend(stage / pack / name for name in (*PACK_ARRAYS, "motion_names.json", "joint_names.json"))
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise SystemExit(f"incomplete HF refresh: missing or empty {file.relative_to(stage)}")
        if file.suffix == ".json":
            names = json.loads(file.read_text())
            if not isinstance(names, list) or not names:
                raise SystemExit(f"invalid HF motion pack: {file.name}")
    return files


def publish(stage: Path, files: list[Path]) -> None:
    """Hard-link this launch's files into the cache, rolling back replacements on error."""
    with TemporaryDirectory(dir=stage) as tmp, ExitStack() as rollback:
        incoming = Path(tmp) / "incoming"
        for i, file in enumerate(files):
            dest = stage.parent / file.relative_to(stage)
            parent = stage.parent
            for part in file.relative_to(stage).parts[:-1]:
                parent /= part
                if parent.is_symlink():
                    raise SystemExit(f"refusing to write through cache symlink: {parent}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            incoming.hardlink_to(file)
            if dest.is_symlink():
                raise SystemExit(f"refusing to replace cache symlink: {dest}")
            if dest.exists():
                backup = Path(tmp) / str(i)
                backup.hardlink_to(dest)
                rollback.callback(backup.replace, dest)
            else:
                rollback.callback(dest.unlink, missing_ok=True)
            incoming.replace(dest)
        rollback.pop_all()


if __name__ == "__main__":
    staging = Path(sys.argv[1])
    publish(staging, replay_files(staging, sys.argv[2], sys.argv[3]))
