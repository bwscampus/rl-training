# CLAUDE.md

g1-training is training and evaluation for the Unitree G1 (29-DoF). It learns what g1-lab runs
(routines today; trained policies once their format is defined) and measures it on g1-lab's twin.

## The dependency rule

g1-training imports g1-lab (`import g1`); g1-lab never imports g1-training. g1-lab is installed
**editable from a checkout**, never as a wheel: it resolves configs/, tasks/, routines/ and assets/
from its repo root (`g1.core.limits.ROOT`), and a wheel ships none of them.
Robot and twin code, the run loop (`g1.cli.run_once`), limits for the robot and the twin, and the
`Trace` recorder stay in g1-lab. What lives here is what only training and evaluation need.
Never copy g1-lab code here: import it, or move it to g1-lab first.

## Commands

```
git clone https://github.com/bwscampus/g1-lab ../g1-lab   # next to rl-training
pip install -e ../g1-lab              # first: g1-lab from its checkout
pip install -e "g1-training[dev]"   # from the repo root
g1t --help                          # the commands, one table (g1t/cli.py: COMMANDS)
pytest                              # from g1-training/
```

A command is one entry in `g1t/cli.py:COMMANDS` (usage lines, one line of help, `module:function`).
