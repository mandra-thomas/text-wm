"""FAM: the main job's planned runs, in order (notes/research/FAM_design.md, section 11). One source for the job
script and the analysis.

Order, by priority, so that a job cut by its time budget loses only the least important runs (revised after review
finding 6, so that the robustness subset never depends on a thin throughput margin):
  1. seeds 3 to 5 (with the exposure-matched control): per seed, LR1 P, LR1 PR, LR9 P, LR9 PR, LR1 S, LR9 S,
     LR1 PRm, LR9 PRm, at the selected learning rate;
  2. the learning-rate robustness subset: P and PR in both worlds for seeds 3 to 5, at the second rate (only if the
     calibration gate named one);
  3. seeds 6 to 8, as in 1;
  4. seeds 9 and 10: P, PR and S in both worlds, at the selected rate.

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
    def seed_runs(s):
        r = [("main", g, a, s, lr) for g, a in MAIN_ORDER]
        return r + ([("main", g, "PRm", s, lr) for g in CFG.GENS] if s in CFG.PRM_SEEDS else [])
    out = []
    for s in CFG.MAIN_SEEDS:
        if s <= max(CFG.ALT_SEEDS):
            out += seed_runs(s)
    if alt is not None:
        out += [("alt", g, a, s, alt) for s in CFG.ALT_SEEDS for g in CFG.GENS for a in CFG.ALT_ARMS]
    for s in CFG.MAIN_SEEDS:
        if s > max(CFG.ALT_SEEDS):
            out += seed_runs(s)
    return out


def main():
    cal = json.load(open(sys.argv[1]))
    for st, g, a, s, lr in planned_runs(cal):
        print(st, g, a, s, lr)


if __name__ == "__main__":
    main()
