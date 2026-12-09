"""The training-return curve of a run, from train.py's console log.

The paper's normalized return is the undiscounted episode reward over the full
episode divided by the largest value it can take (paper section 4). Upstream logs
the mean undiscounted sum ("Mean reward") of the last 100 finished episodes; the
largest sum is max_step_reward (step_dt times the positive reward weights, as in
WorldModelEnv) times the episode's step budget. Episodes cut at a clip's last
frame have a smaller budget, so dividing by the full budget makes this a slight
underestimate of the paper's number.

  python3 infra/curve.py RUN_DIR       # prints a table, writes RUN_DIR/curve.csv
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

# mjlab's G1 tracking task: 50 Hz control, 10 s episodes, positive weights
# 0.5 + 0.5 + 1 + 1 + 1 + 1 (tracking_env_cfg.py).
STEP_DT = 0.02
EPISODE_STEPS = 500
MAX_STEP_REWARD = STEP_DT * 5.0
MAX_RETURN = MAX_STEP_REWARD * EPISODE_STEPS
TARGET = 0.82

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIELDS = {
    "it": re.compile(r"Learning iteration (\d+)/"),
    "mean_reward": re.compile(r"Mean reward:\s+(-?[\d.]+)"),
    "mean_len": re.compile(r"Mean episode length:\s+([\d.]+)"),
    "wm_loss": re.compile(r"Loss/state:\s+(-?[\d.eE+-]+)"),
    "elapsed": re.compile(r"Time elapsed:\s+(\d+):(\d+):(\d+)"),
}


def parse(log: str) -> list[dict]:
    rows, total_s = [], 0.0
    for block in ANSI.sub("", log).split("#" * 80):
        m = FIELDS["it"].search(block)
        r = FIELDS["mean_reward"].search(block)
        e = FIELDS["elapsed"].search(block)
        if not (m and r and e):
            continue
        h, mi, s = map(int, e.groups())
        total_s = h * 3600 + mi * 60 + s
        row = {
            "log_it": int(m.group(1)),
            "hours": round(total_s / 3600, 4),
            "mean_reward": float(r.group(1)),
            "mean_len": float(FIELDS["mean_len"].search(block).group(1)),
            "return": round(float(r.group(1)) / MAX_RETURN, 4),
        }
        wm = FIELDS["wm_loss"].search(block)
        row["wm_loss"] = float(wm.group(1)) if wm else None
        row["per_step"] = round(row["mean_reward"] / (MAX_STEP_REWARD * row["mean_len"]), 4)
        rows.append(row)
    return rows


def main() -> None:
    run = Path(sys.argv[1])
    rows = parse((run / "train.log").read_text(errors="replace"))
    if not rows:
        print("no logged iterations")
        return
    with open(run / "curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hit = next((r for r in rows if r["return"] >= TARGET), None)
    best = max(rows, key=lambda r: r["return"])
    step = max(1, len(rows) // 24)
    print(f"{'hours':>7} {'return':>7} {'per_step':>8} {'mean_len':>8} {'wm_loss':>8}")
    for r in rows[::step] + [rows[-1]]:
        print(
            f"{r['hours']:7.3f} {r['return']:7.3f} {r['per_step']:8.3f} {r['mean_len']:8.1f} {r['wm_loss'] if r['wm_loss'] is not None else float('nan'):8.4f}"
        )
    print(
        f"best return {best['return']:.3f} at {best['hours']:.2f} h; last {rows[-1]['return']:.3f} at {rows[-1]['hours']:.2f} h"
    )
    print(f"return >= {TARGET}: " + (f"at {hit['hours']:.2f} h" if hit else "not reached"))


if __name__ == "__main__":
    main()
