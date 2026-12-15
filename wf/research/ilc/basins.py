"""Two basins in the house: the condition in expected counts, and the exact population map (PB-ILC, step 3).

Threshold planner, same-information collector, each round trained on its own data plus a prior of A pseudo-counts at
p0. A cell with success probability p is above the planner's threshold tau after a round in which it got n takes
(expected successes n p) exactly when n > A c, with c = (tau - p0) / (p - tau). So a cell has two self-consistent
states exactly when n_lo < A c < n_hi, n_lo and n_hi being its expected takes per round when the planner's predictor
is the low and the high one. Both are proportional to the number of episodes, so only N / A matters.
"""
from __future__ import annotations

import numpy as np

from wf.research.ilc import popkey as PK
from wf.research.ilc.closed_form import logit

STARTS = (-3.0, -1.5, 0.0, 1.5)


def path_points() -> list:
    """Histories of the threshold planner on a correct predictor without exploration, ending with the goal seen for
    the first time in the box just opened: boxes 1..b opened in order, the other object reported in one of them or
    nowhere. (task, history, take of the goal from box b)."""
    out = []
    for task in (0, 1):
        for b in range(1, 6):
            for j in range(0, b + 1):                  # box in which the other object is reported; 0: none
                h = tuple((("look", i), frozenset(([task] if i == b else []) + ([1 - task] if i == j else [])))
                          for i in range(1, b + 1))
                out.append({"task": task, "hist": h, "query": ("take", task, b), "exact": 0.8})
    return out


def path_readout(gen: str = "LR1", eps: float = 0.05) -> tuple[list, PK.Lattice]:
    """The points expected to receive at least one such take per 1,000 episodes when the predictor is exact."""
    pts = path_points()
    lat = PK.Lattice(gen, [(c["task"], c["hist"]) for c in pts])
    C, _ = lat.counts(lat.rows(lat.shifted(0.0), "threshold", eps), 1000.0)
    keep = []
    for c in pts:
        i, k = lat.locate(c["task"], c["hist"])
        c["exact"] = float(lat.p[i][c["query"][2] - 1])
        c["lam1000"] = float(C[k, c["query"][2] - 1])
        if c["lam1000"] >= 1:
            keep.append(c)
    return keep, lat


def predict(lat: PK.Lattice, cells: list, ratio: float, eps: float = 0.05, shift: float = -3.0, rounds: int = 12,
            tau: float = 0.5) -> dict:
    """Exact population loop at N / A = ratio from the four starts: late mean error, per-cell counts and states."""
    ij = [(*lat.locate(c["task"], c["hist"]), c["query"][2] - 1) for c in cells]
    I, K, B = (np.array(v) for v in zip(*ij))
    p = np.array([c["exact"] for c in cells])
    p0 = 1 / (1 + np.exp(-(logit(p) + shift)))
    c = (tau - p0) / (p - tau)
    out = {"ratio": ratio, "late": {}, "above": {}, "counts": {}}
    for st in STARTS:
        o = PK.population_loop(lat, "threshold", eps, ratio, 0.0, 1.0, start=st, prior_shift=shift, rounds=rounds,
                               tau=tau)
        q = np.array([v[I, B] for v in o["q"][1:]])
        out["late"][st] = float((logit(q[-4:]) - logit(p)).mean())
        out["above"][st] = int((q[-1] >= tau).sum())
        out["counts"][st] = o["counts"][-1][K, B]
    lo, hi = out["counts"][-3.0], out["counts"][0.0]
    out["cells"] = len(cells)
    out["two_state_cells"] = int(((lo < c) & (hi > c)).sum())
    out["only_low"] = int((hi <= c).sum())
    out["only_high"] = int((lo >= c).sum())
    out["n_lo"], out["n_hi"], out["critical"] = lo, hi, c
    return out
