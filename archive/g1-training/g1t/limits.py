"""Every tunable limit of g1-training, from one file: ``configs/limits.json`` (g1-training's own).

The same shape as g1-lab's ``configs/limits.json`` (``g1.core.limits``): each entry has a
``value``, a ``unit``, a ``source`` (one of g1-lab's ``limits.SOURCES``) and a ``note``. The
robot's and the twin's limits stay in g1-lab; this file holds what only training and evaluation
read. Code reads a value with ``limits.get("name")``. A missing or misspelt name fails at
import, naming it: a limit is never silently defaulted.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from g1.core.limits import SOURCES

ROOT = Path(__file__).resolve().parents[1]          # g1-training/
PATH = ROOT / "configs" / "limits.json"

# Every name the code reads. The file must define exactly these.
NAMES = ("bench_run_mb", "bench_parallel_max")


def load(path: Path | str | None = None) -> dict[str, dict]:
    p = Path(path) if path else PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"limits file not found: {p}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"limits file {p}: {e}") from None
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("limits"), dict):
        raise ValueError(f"limits file {p}: needs version 1 and a limits object")
    limits = data["limits"]
    missing = [n for n in NAMES if n not in limits]
    unknown = [n for n in limits if n not in NAMES]
    if missing:
        raise ValueError(f"limits file {p}: missing {missing}")
    if unknown:
        raise ValueError(f"limits file {p}: unknown {unknown} (a typo? the code reads {len(NAMES)} names, see limits.NAMES)")
    for name, entry in limits.items():
        if not isinstance(entry, dict):
            raise ValueError(f"limits file {p}: {name} must be an object")
        v = entry.get("value")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"limits file {p}: {name}.value must be a number, got {v!r}")
        if v <= 0:
            raise ValueError(f"limits file {p}: {name}.value must be positive")
        if entry.get("source") not in SOURCES:
            raise ValueError(f"limits file {p}: {name}.source must be one of {SOURCES}")
        for key in ("unit", "note"):
            if not isinstance(entry.get(key), str) or not entry[key].strip():
                raise ValueError(f"limits file {p}: {name} needs a {key}")
    return limits


LIMITS: dict[str, dict] = load()


def get(name: str) -> Any:
    """The value of one limit."""
    return LIMITS[name]["value"]
