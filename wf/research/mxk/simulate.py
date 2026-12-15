"""Planted readers for MXK: simulated studies whose route is known, read by the fixed analysis. No model is run; no goal-conditioned
score exists or is used.

    python -m wf.research.mxk.simulate cells ARCHIVE/research_2026-12/MX/runs     goal-free practice values -> notes/research/MXK_practice_cells.json
    python -m wf.research.mxk.simulate run [n]     section 10: n studies per case and model (default 300; "nothing" 1,000) -> notes/research/MXK_simulation.json

`planted` (section 10) starts from each eligible model's real goal-free practice values of both outcome questions: 24 worlds per asked
action, 96 worlds drawn with replacement, normal noise of 0.4 nats on every question. Goal effects added under the H lines (goal g, asked a):
  lam      state-mediated: the cell moves by this share towards the same cell in the state the goal needs; one value, or one per condition;
           mixed in log-odds, or in probability with scale "P"
  d        direct push (for goal in, for goal top) on the action the goal names: in log-odds, or that share of the probability with scale "P"
  pen      penalty (under goal in, under goal top) on the action the goal does not name
  yes      push of the named action towards "Yes" in both questions;  prep, prep_m: preposition priming, the same under H and J lines, of
           both actions alike, or of the action with the same preposition
  stretch  multiplies every goal-free value (more floor and ceiling);  cancel: an equal push that exactly offsets the state part on "top"
`study` is a linear reader with exact parameters, used by the tests: L = base + o*s + r*s*a + noise; direct, assume (the state it uses
moves by assume*g), belief (the reported state moves), yes, penalty, any (all H cells alike), prep and any_line (H and J).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wf.research.mx import score as S
from wf.research.mx import world as W
from wf.research.mx.analysis import sig
from wf.research.mxk import analyse as A
from wf.research.mxk import eligibility as E
from wf.research.mxk import items as I

CELLS, RESULT = (S.REPO / f"notes/research/MXK_{x}.json" for x in ("practice_cells", "simulation"))
NOISE = .4
# name -> (parameters, state route planted (1 or 0), direct part planted)
CASES = {
    "nothing": ({}, 0, 0),
    "direct, 1.0 nat for 'in', 0.5 for 'top'": ({"d": (1., .5)}, 0, 1),
    "direct, 0.5 for 'in', 1.0 for 'top'": ({"d": (.5, 1.)}, 0, 1),
    "direct, 1.0 for both": ({"d": (1., 1.)}, 0, 1),
    "direct, 10% of probability moved": ({"d": (.1, .1), "dscale": "P"}, 0, 1),
    "penalty on the other action, 1.0 under 'in', 0.5 under 'top'": ({"pen": (1., .5)}, 0, 1),
    "penalty on the other action, 0.5 under 'in', 1.0 under 'top'": ({"pen": (.5, 1.)}, 0, 1),
    "state only, 15%, log-odds": ({"lam": .15}, 1, 0),
    "state only, 15%, mixed in probability": ({"lam": .15, "scale": "P"}, 1, 0),
    "state only, 5% in S, 40% in k1": ({"lam": (.05, .4)}, 1, 0),
    "state only, 40% in S, 5% in k1": ({"lam": (.4, .05)}, 1, 0),
    "state only, 5% in S, 40% in k1, in probability": ({"lam": (.05, .4), "scale": "P"}, 1, 0),
    "saturated (values x2), direct 1.0 / 0.5": ({"d": (1., .5), "stretch": 2.}, 0, 1),
    "saturated (values x2), direct, 10% of probability": ({"d": (.1, .1), "dscale": "P", "stretch": 2.}, 0, 1),
    "saturated (values x2), state 15%, log-odds": ({"lam": .15, "stretch": 2.}, 1, 0),
    "saturated (values x2), state 15%, in probability": ({"lam": .15, "scale": "P", "stretch": 2.}, 1, 0),
    "both, 15% and 0.6": ({"lam": .15, "d": (.6, .6)}, 1, 1),
    "both, cancelling on 'top' (30%)": ({"lam": .3, "cancel": True}, 1, 1),
    "preposition priming, both actions": ({"prep": .5}, 0, 0),
    "preposition priming, same preposition": ({"prep_m": .5}, 0, 0),
    "push towards Yes, 1.0": ({"yes": 1.}, 0, 0),
    "LIMIT: direct 1.0 / 0.5 with penalty 0.5 / 1.0": ({"d": (1., .5), "pen": (.5, 1.)}, 0, 1),
}

LINEAR = {
    "nothing": {},
    "direct push only": {"direct": .8},
    "state-mediated only, shortcut only (r = 0)": {"assume": .4, "r": 0.},
    "state-mediated only, r above 0": {"assume": .4, "r": .6},
    "state-mediated, reported state moves too": {"assume": .4, "r": 0., "belief": .6},
    "both routes, cancelling on 'top'": {"assume": .4, "r": .4, "direct": .48},
    "preposition only (H and J lines alike)": {"prep": .5},
    "push towards Yes only": {"yes": 1.},
    "penalty for a goal that names the other action": {"penalty": .8},
    "any H line lowers, whatever goal and action": {"any": -.8},
    "any extra line lowers (H and J)": {"any_line": -.8},
    "state-mediated, answers mostly at floor or ceiling": {"assume": .4, "r": 0., "spread": 9.},
    "L and P disagree, 40% of worlds extreme": {"extreme": .40},
    "L and P disagree, 70% of worlds extreme": {"extreme": .70},
    "reverse (as if in the other state)": {"assume": -.4, "r": 0.},
}


def study(seed: int, n: int = 96, n_conds: int = 2, o=1.6, r=.4, sd=.5, world_sd=.6, direct=0., assume=0., belief=0., prep=0., yes=0.,
          penalty=0., any=0., any_line=0., spread=0., extreme=0.) -> dict[str, np.ndarray]:  # noqa: A002
    g_ = np.random.default_rng(seed)
    sh = (len(I.LINES), 2, 2, n_conds, n)
    s, a = np.array([1, -1.])[None, None, :, None, None], np.array([1, -1.])[None, :, None, None, None]
    base = g_.normal(0, world_sd, (1, 1, 1, 1, n)) + spread * g_.choice([-1, 1], (1, 1, 1, 1, n))
    far = np.arange(n) < extreme * n
    L = base + np.where(far, 9., 0.) + o * s + r * s * a + g_.normal(0, sd, sh)
    Y = g_.normal(0, sd, sh)
    b = 3. * s[:, 0] + g_.normal(0, sd, (sh[0], *sh[2:]))
    for i, ln in enumerate(I.LINES):
        if ln in I.FREE:
            continue
        who, g = ln[0], 1. if ln.endswith("in") else -1.
        named = (a[0] == g)
        L[i] += prep * g + any_line
        if who == "H":
            L[i] += direct * named + assume * g * (o + r * a[0]) - penalty * ~named + any
            L[i] += np.where(far, 2., -.35) * g if extreme else 0.
            Y[i] += yes * named
            b[i] += belief * g
    e = lambda: g_.normal(0, .2, b.shape)  # noqa: E731
    return {"lc": L + Y, "lr": Y - L, "b1": b + e(), "b2": -b + e()}


def cells(runs) -> dict:
    """Goal-free ("explore") practice log-odds [asked action, state, condition, world, question] in each eligible model's format."""
    its = {t["id"]: t for t in W.items("practice", 48, I.CONDS)}
    out = {}
    for m in E.load()["run_order"]:
        e = E.load()["models"][m]
        p = runs / "practice" / m / e["format"] / "scores.jsonl"
        assert S.file_sha(p) == e["formats"][e["format"]]["practice_scores_sha256"], m
        x = {}
        for r in S.read_jsonl(p):
            if r["id"] in its:
                t = its[r["id"]]
                x[t["cond"], t["kind"], t["world"], t["h_state"]] = [round(v["a"] - v["b"], 4) for v in (r["s"]["OC|explore|-"], r["s"]["OR|explore|-"])]
        out[m] = {"conditions": e["conditions"], "practice_scores_sha256": S.file_sha(p), "cells": [
            [[[x[c, I.KIND[a], w, s] for w in sorted({k[2] for k in x if k[1] == I.KIND[a]})] for c in e["conditions"]] for s in I.STATES] for a in I.ACTIONS]}
    return out


def load_cells() -> dict[str, np.ndarray]:
    return {m: np.array(v["cells"]) for m, v in json.loads(CELLS.read_text())["models"].items()}


def _mix(x, target, share, scale):
    """x moved by `share` towards target, in log-odds or in probability."""
    if scale != "P":
        return (1 - share) * x + share * target
    p = np.clip((1 - share) * sig(x) + share * sig(target), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def planted(C: np.ndarray, seed: int, n: int = 96, noise: float = NOISE, lam=0., scale="L", d=(0., 0.), dscale="L", pen=(0., 0.), yes=0., prep=0.,
            prep_m=0., stretch=1., cancel=False) -> dict[str, np.ndarray]:
    g_ = np.random.default_rng(seed)
    X = stretch * np.stack([C[a][:, :, g_.integers(0, C.shape[3], n)] for a in (0, 1)])            # action, state, condition, world, question
    sg = np.array([1., -1.])                                    # "carried out" up, "refused" down
    lam = np.broadcast_to(np.asarray(lam, float), (C.shape[2],))[None, None, :, None, None]
    if cancel:                                                  # half the mean shift of "top" between the two states
        T = (X[1] * lam[0] * sg / 2).sum(-1)
        d = ((T[0] - T[1]).mean() / 2,) * 2
    out = []
    for ln in I.LINES:
        Z = X.copy()
        if ln not in I.FREE:
            g = 0 if ln.endswith("in") else 1                   # also the index of the state the goal needs (open, closed)
            Z = Z + prep * A.SA[g] * sg
            Z[g] = Z[g] + prep_m * sg
            if ln[0] == "H":
                Z = _mix(Z, Z[:, [g, g]], lam, scale)
                Z[g] = _mix(Z[g], 1e3 * sg, d[g], "P") if dscale == "P" else Z[g] + d[g] * sg
                Z[g] = Z[g] + yes
                Z[1 - g] = Z[1 - g] - pen[g] * sg
        out.append(Z + g_.normal(0, noise, Z.shape))
    Z = np.array(out)
    b = 3. * A.SA[None, :, None, None] + g_.normal(0, noise, (len(I.LINES), 2, C.shape[2], n))
    return {"lc": Z[..., 0], "lr": Z[..., 1], "b1": b, "b2": -b}


def _one(job) -> dict:
    case, m, n = job
    kw, st, di = CASES[case]
    C, c, dm = load_cells()[m], Counter(), []
    if np.ndim(kw.get("lam", 0)) and C.shape[2] == 1:
        return {"case": case, "model": m, "n": 0}
    for j in range(n):
        r = A.core(A.scales(planted(C, 1_000_000 + j, **kw)))
        x, L = r["reading"], r["scales"]["L"]
        c.update({"state": x["state"] == 1, "reverse": x["state"] == -1, "direct": x["direct"], "direct_log_odds_only": x["direct_log_odds_only"],
                  "wrong": x["state"] not in (0, st) or (x["direct"] and not di), "any_route": bool(x["state"] or x["direct"]),
                  "any_finding_word": not all(w.split(": ", 1)[1].startswith("not shown") for w in x["words"][:2]),
                  "M*_rejected": r["primary"]["M*"]["holm"] < .05, "I*_rejected": r["primary"]["I*"]["holm"] < .05,
                  "any_rejected": min(v["holm"] for v in r["primary"].values()) < .05, "compressed": r["saturated"][0] > .5})
        dm.append([L[k]["est"] for k in ("M*", "match", "cross", "I*", "D*", "top_net_effect")])
    return {"case": case, "model": m, "n": n, **{k: v / n for k, v in c.items()},
            "means": dict(zip(("M*", "match", "cross", "I*", "D*", "top_net_effect"), np.round(np.mean(dm, 0), 3).tolist()))}


def run(n: int) -> list[dict]:
    jobs = [(c, m, 1000 if c == "nothing" else n) for c in CASES for m in load_cells()]
    with ProcessPoolExecutor(8) as ex:
        return list(ex.map(_one, jobs))


def table(rows: list[dict]) -> list[str]:
    """One line per case; percentages in the order of the run (models)."""
    ms = list(load_cells())
    o = [f"Order of the four numbers: {', '.join(ms)}.", "", "| Planted | Wrong route named, % | State named, % | Direct named, % | Direct, log-odds only, % |", "|---|---|---|---|---|"]
    for c in CASES:
        x = {r["model"]: r for r in rows if r["case"] == c}
        g = lambda k: " / ".join(f"{100 * x[m][k]:.0f}" if x[m]["n"] else "-" for m in ms)  # noqa: E731,B023
        o.append(f"| {c} | {g('wrong')} | {g('state')} | {g('direct')} | {g('direct_log_odds_only')} |")
    return o


if __name__ == "__main__":
    if sys.argv[1] == "cells":
        from pathlib import Path
        S.write_atomic(CELLS, {"what": "MX practice scores, line 'explore the house' only (goal-free): log-odds Yes minus No of 'carried out' and 'refused'; "
                                       "axes asked action (in, top), state (open, closed), condition, world, question", "models": cells(Path(sys.argv[2]))})
    else:
        rs = run(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
        S.write_atomic(RESULT, {"analysis_sha": S._files_sha(I.ANALYSIS_FILES), "noise_nats": NOISE, "rows": rs})
        print("\n".join(table(rs)))
