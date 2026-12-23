"""Blind numerical gate G-NUM (design note 5.3, D1, D5) and the prefix-sharing check I11 (5.4).

G-NUM: on the 300 sampled development trajectories (sample drawn by part 1, `splits.gnum_sample`), each A2 pass is
scored through an uncached full pass as is, and right-padded by k_T = |L_T - L_A2| tokens for each treated arm T of the
presentation (event cut: A1, A3, A4; full: A1), where L is the token length of the pass with the same template and
polarity. The logits are read at the unpadded last prompt position. Only A2's scores and the treated prompts' token
LENGTHS are used, never a treated arm's score. Where T is shorter than A2, A2 is still padded by k_T (D5).

Per T: shift = padded minus unpadded primary score s (template mean of the polarity-balanced template scores). Pass:
|mean shift| < 0.05, 95th percentile of |shift| < 0.25 (numpy linear interpolation), share of changed natural verdicts
(success polarity, per trajectory and template, over both templates) < 0.01; all three, for every T.

I11: on 20 development trajectories the scorer runs with and without prefix sharing; the largest absolute difference
over all passes (lp_yes, lp_no and lp_yes - lp_no) must be below 0.01 nats. A model whose cache cannot be cut back is
routed to unshared scoring without running the shared path (EXP2 D1); that route is pre-declared, not a deviation.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from wf.research.tjf import gate as G
from wf.research.tjf import params as PR
from wf.research.tjf.score import check_lp, score_passes, sharing_route


def _tp(p: dict) -> tuple:
    return (int(p["template"]), p["pol"])


def k_table(backend: Any, a2_passes: Sequence[dict], treated_passes: Sequence[dict], pres: str) -> dict[tuple, int]:
    """(traj_hash, T, template, pol) -> k_T, from token lengths only (the treated passes are encoded, never scored)."""
    arms = PR.GNUM_TREATED[pres]
    la = {(p["traj_hash"],) + _tp(p): len(backend.encode(p["messages"])) for p in a2_passes}
    out = {}
    for p in treated_passes:
        if p["arm"] not in arms or p["pres"] != pres:
            continue
        key = (p["traj_hash"],) + _tp(p)
        if key not in la:
            continue
        out[(p["traj_hash"], p["arm"]) + _tp(p)] = abs(len(backend.encode(p["messages"])) - la[key])
    return out


def gnum_rows(backend: Any, a2_passes: Sequence[dict], k_by: dict[tuple, int], stamp: dict | None = None) -> list[dict]:
    """One row per (A2 pass, treated arm T): k_pad and the unpadded and padded lp_yes, lp_no (uncached full passes)."""
    G.check_blind(a2_passes, "G-NUM")
    by_traj: dict[str, list[tuple]] = defaultdict(list)
    for key, k in k_by.items():
        by_traj[key[0]].append((key, k))
    rows = []
    for p in a2_passes:
        ids = backend.encode(p["messages"])
        a0, b0, _ = backend.last_lp(ids)
        check_lp(p["pass_id"], a0, b0)
        for (h, T, t, pol), k in sorted(by_traj[p["traj_hash"]]):
            if (t, pol) != _tp(p):
                continue
            a1, b1, _ = backend.last_lp(ids, n_pad=k)
            check_lp(f"{p['pass_id']} pad {k}", a1, b1)
            rows.append({"pass_id": p["pass_id"], "traj_hash": h, "pres": p["pres"], "arm": p["arm"], "T": T,
                         "template": t, "pol": pol, "k_pad": k, "n_tokens": len(ids),
                         "lp_yes": a0, "lp_no": b0, "lp_yes_pad": a1, "lp_no_pad": b1, **(stamp or {})})
    return rows


def _shift_table(rows: Sequence[dict], T: str) -> tuple[list[float], list[bool]]:
    sub = [r for r in rows if r["T"] == T]
    un = [{**r} for r in sub]
    pad = [{**r, "lp_yes": r["lp_yes_pad"], "lp_no": r["lp_no_pad"]} for r in sub]
    s0, s1 = G.primary_scores(un), G.primary_scores(pad)
    shifts = [s1[k] - s0[k] for k in sorted(s0)]
    changed = [G.natural_yes(r["lp_yes"], r["lp_no"]) != G.natural_yes(r["lp_yes_pad"], r["lp_no_pad"])
               for r in sub if r["pol"] == PR.SUCCESS_POL]
    return shifts, changed


def gnum(rows: Sequence[dict], pres: str, production_shared: bool) -> dict:
    """The gate for one model, population and presentation."""
    tol = PR.I11_TOL if production_shared else 0.0
    add = tol if PR.GNUM_TOLERANCE_IN_PASS else 0.0
    per = {}
    for T in PR.GNUM_TREATED[pres]:
        shifts, changed = _shift_table(rows, T)
        if not shifts:
            per[T] = {"pass": False, "n": 0, "why": "no rows"}
            continue
        a = np.abs(np.asarray(shifts))
        mean = float(np.mean(shifts))
        p95 = float(np.percentile(a, 95))
        vshare = float(np.mean(changed)) if changed else float("nan")
        ok = (abs(mean) + add < PR.GNUM_MEAN) and (p95 + add < PR.GNUM_P95) and (vshare < PR.GNUM_VERDICT)
        per[T] = {"pass": bool(ok), "n": len(shifts), "n_verdicts": len(changed),
                  "mean_shift": mean, "abs_mean_shift": abs(mean), "p95_abs_shift": p95, "max_abs_shift": float(a.max()),
                  "verdict_change_share": vshare,
                  "floor_reported": {"mean": abs(mean) + tol, "p95": p95 + tol, "added_i11_tol": tol},
                  "k_pad_median": float(np.median([r["k_pad"] for r in rows if r["T"] == T]))}
    ok = bool(per) and all(x["pass"] for x in per.values())
    return {"pass": ok, "per_T": per, "thresholds": {"mean": PR.GNUM_MEAN, "p95": PR.GNUM_P95,
                                                     "verdict": PR.GNUM_VERDICT},
            "production_shared": production_shared, "tolerance_in_pass": PR.GNUM_TOLERANCE_IN_PASS,
            "n": max((x["n"] for x in per.values()), default=0)}


def i11(backend: Any, units: Sequence[tuple[str, list[dict]]]) -> dict:
    """Shared versus unshared on the passes of `units` (20 development trajectories). Reads every arm's passes, but
    only their difference between two code paths (no contrast)."""
    use, why = sharing_route(backend, True)
    if not use:
        return {"pass": False, "max_abs_diff": None, "route": "unshared", "why": why, "n_passes": 0,
                "n_traj": len(units)}
    worst, n = 0.0, 0
    for _h, ps in units:
        a = score_passes(backend, ps, shared=True)
        b = score_passes(backend, ps, shared=False)
        for x, y in zip(a, b):
            assert x["pass_id"] == y["pass_id"]
            d = max(abs(x["lp_yes"] - y["lp_yes"]), abs(x["lp_no"] - y["lp_no"]),
                    abs((x["lp_yes"] - x["lp_no"]) - (y["lp_yes"] - y["lp_no"])))
            worst = max(worst, d)
            n += 1
    ok = n > 0 and worst < PR.I11_TOL
    return {"pass": ok, "max_abs_diff": worst, "tol": PR.I11_TOL, "route": "shared" if ok else "unshared",
            "why": "I11 passed" if ok else "I11 failed: pre-declared route, scored without prefix sharing",
            "n_passes": n, "n_traj": len(units)}
