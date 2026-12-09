"""``g1t``: training and evaluation for the G1, run against g1-lab's twin and robot code."""
from __future__ import annotations

import argparse
import importlib
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Command:
    """One ``g1t`` command: its usage lines, one line of help, and its entry point (``module:function``,
    imported only when the command runs)."""
    usage: tuple[str, ...]
    help: str
    entry: str

    def __call__(self, argv: list[str]) -> int:
        module, function = self.entry.split(":")
        return getattr(importlib.import_module(module), function)(argv)


COMMANDS: dict[str, Command] = {
    "bench": Command(("g1t bench SUITE",),
                     "a suite of g1-lab's tasks on its twin, headless, repeated, scored by the twin; one table "
                     "(suites/)", "g1t.bench:main"),
    "trace": Command(("g1t trace compare RUN_A RUN_B | show RUN",),
                     "how far the twin is from the robot on the same task or routine", "g1t.trace:main"),
}


def usage() -> str:
    if not COMMANDS:
        return "commands: none yet"
    width = max(len(line) for c in COMMANDS.values() for line in c.usage) + 3
    lines = []
    for c in COMMANDS.values():
        lines += [f"    {line:<{width}}# {c.help if i == 0 else ''}".rstrip(" #") for i, line in enumerate(c.usage)]
    return "commands:\n" + "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="g1t", description=__doc__, epilog=usage(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS) or None, nargs="?")
    p.add_argument("args", nargs=argparse.REMAINDER)
    if not argv or argv[0] in ("-h", "--help"):
        p.print_help()
        return 0
    if argv[0] not in COMMANDS:
        p.error(f"unknown command {argv[0]!r}; choose from {', '.join(COMMANDS) or 'none yet'}")
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
