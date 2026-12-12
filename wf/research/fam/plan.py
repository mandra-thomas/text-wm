"""FAM: the main job's planned runs, in order (notes/research/FAM_design.md, section 11). One source for the job
script and the analysis.

Order, by priority, so that a job cut by its time budget loses only the least important runs:
  1. seeds 3 to 8 (the seeds with the exposure-matched control): per seed, LR1 P, LR1 PR, LR9 P, LR9 PR, LR1 S, LR9 S,
     LR1 PRm, LR9 PRm, at the selected learning rate;
  2. the learning-rate robustness subset: P and PR in both worlds for seeds 3 to 5, at the second rate (only if the
     calibration gate named one);
  3. seeds 9 and 10: P, PR and S in both worlds, at the selected rate.

    python -m wf.research.fam.plan CALIB_GATE.json      # prints "<set> <gen> <arm> <seed> <lr>" lines
"""
from __future__ import annotations

import json
import sys

from wf.research.fam import config as CFG

MAIN_ORDER = (("LR1", "P"), ("LR1", "PR"), ("LR9", "P"), ("LR9", "PR"), ("LR1", "S"), ("LR9", "S"))


def planned_runs(cal: dict | None) -> list:
    """[(set, gen, arm, seed, lr)], set 'main' or 'alt'. Empty if the calibration gate did not pass."""
    if not cal or cal.get("pass") is not True or cal.get("lr") is None:
        return []
    lr, alt = cal["lr"], cal.get("alt_lr")
    first = [s for s in CFG.MAIN_SEEDS if s in CFG.PRM_SEEDS]
    rest = [s for s in CFG.MAIN_SEEDS if s not in CFG.PRM_SEEDS]
    out = []
    for s in first:
        out += [("main", g, a, s, lr) for g, a in MAIN_ORDER]
        out += [("main", g, "PRm", s, lr) for g in CFG.GENS]
    if alt is not None:
        out += [("alt", g, a, s, alt) for s in CFG.ALT_SEEDS for g in CFG.GENS for a in CFG.ALT_ARMS]
    for s in rest:
        out += [("main", g, a, s, lr) for g, a in MAIN_ORDER]
    return out


def main():
    cal = json.load(open(sys.argv[1]))
    for st, g, a, s, lr in planned_runs(cal):
        print(st, g, a, s, lr)


if __name__ == "__main__":
    main()
