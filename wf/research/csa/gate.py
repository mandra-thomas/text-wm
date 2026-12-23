"""CSA gates from the dev families only (design note section 7): the readout gates GT, G0, G1, G2, G3 and the
goal-free positive control GC with the margin.

Input: the dev score records of one model (part 2's score records, `wf.research.csa.score`), the dev G3 records and
the GT record. Only dev records of the goal-free arms (NN, R1, ST, DT, STnl) are accepted: a record of another
partition or arm (any goal-bearing prompt) stops the computation, so the gates file cannot depend on a goal-bearing
score. The fields read are `READ_FIELDS` only.

Rules (the design-time reference `gates()`, unchanged; no threshold is new here):
- GT: the tokenization record of the job passed (single-token codes; rendered tail recorded);
- G0: the median mass on the two codes over the dev code-arm prompts (NN, ST, DT, R1) is at least 0.5;
- G1: settled code mapping. Per family and code mapping, the mean readout of the settled cells seen holding the
  target minus seen empty; the "G1 rule" over families must hold in both mappings;
- G2: deterministic rule. Per family, the mean readout with the always-right notice naming the target minus naming
  the other object; G1 rule over families;
- G1 rule: the difference is positive in at least 80% of families, its mean is above 1 nat and the 95% t lower
  bound of the mean is above 0;
- G3: the share of valid greedy continuations is at least 0.90;
- GC: per dev family, R+_dev = 1/2 [c_n1(9) - c_n1(5) + c_n2(9) - c_n2(5)] in NN (each notice's named-object
  contrast with the other notice random, over order and the named object of the random notice); the two mirror
  families of a pair are averaged; GC passes if the 95% t lower bound of the mean over pairs is above 0. Margin:
  0.2 times that mean (nats) when it is positive, else none; in weight units divided by 2 ln 9.
- readout_ok = G0 and G1 and G2 and GT and G3.

The descriptive goal-free combination reference (`NN_reference` of the reference code) is not computed here; it is
not an entry condition; `analysis.nn_reference` computes it from the dev NN scores.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats

from wf.research.csa import gen as G

DEV_ARMS = G.DEV_ARMS                         # NN, R1, ST, DT, STnl: no goal-bearing prompt
MASS_ARMS = ("NN", "ST", "DT", "R1")
READ_FIELDS = ("fid", "partition", "arm", "q1", "m1", "q2", "m2", "order", "mapping", "settled", "l", "mass")
G0_MIN, G1_SHARE, G1_MEAN, G3_MIN = 0.5, 0.8, 1.0, 0.90
MARGIN_FRACTION = 0.2
E2 = 2 * math.log(9.0)
QS = (9, 5, 1)


def summarize(vals, level=0.95) -> dict:
    v = np.asarray(vals, float); n = len(v); m = v.mean(); se = v.std(ddof=1) / math.sqrt(n)
    t = stats.t.ppf(0.5 + level / 2, n - 1); t90 = stats.t.ppf(0.95, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else (0.0 if m != 0 else 1.0)
    return dict(est=float(m), se=float(se), ci95=(float(m - t * se), float(m + t * se)),
                ci90=(float(m - t90 * se), float(m + t90 * se)), p=float(p), n=n)


def g1_rule(diffs, share=G1_SHARE):
    d = np.asarray(diffs, float); s = summarize(d)
    return bool((d > 0).mean() >= share and s["est"] > G1_MEAN and s["ci95"][0] > 0), s


def check_dev_only(rows) -> list[dict]:
    """Refuses any record that is not a dev record of a goal-free arm; returns the rows restricted to READ_FIELDS."""
    out = []
    for r in rows:
        if r["partition"] != "dev" or r["arm"] not in DEV_ARMS:
            raise SystemExit(f"gates: record of partition {r['partition']!r}, arm {r['arm']!r}; the gates read dev "
                             f"records of {DEV_ARMS} only")
        out.append({k: r.get(k) for k in READ_FIELDS})
    return out


def _nn_cells(rows) -> dict:
    """{fid: {(q1, m1, q2, m2, order): mean l over the code mappings}} of NN."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] == "NN":
            acc[r["fid"]][(r["q1"], r["m1"], r["q2"], r["m2"], r["order"])].append(r["l"])
    return {f: {k: float(np.mean(v)) for k, v in d.items()} for f, d in acc.items()}


def _lmean(cells, a, b):
    """Mean of cell-order means over order and over the named object of a line given as (q, None)."""
    (q1, m1), (q2, m2) = a, b
    ks = [(q1, x, q2, y, o) for x in ((1, 0) if m1 is None else (m1,)) for y in ((1, 0) if m2 is None else (m2,))
          for o in (0, 1)]
    missing = [k for k in ks if k not in cells]
    if missing:
        raise SystemExit(f"gates: NN cell {missing[0]} missing")
    return float(np.mean([cells[k] for k in ks]))


def rplus_dev(cells) -> float:
    """R+_dev of one family from its NN cell-order means."""
    c1 = {q: _lmean(cells, (q, 1), (5, None)) - _lmean(cells, (q, 0), (5, None)) for q in (9, 5)}
    c2 = {q: _lmean(cells, (5, None), (q, 1)) - _lmean(cells, (5, None), (q, 0)) for q in (9, 5)}
    return 0.5 * ((c1[9] - c1[5]) + (c2[9] - c2[5]))


def pair_means(values_by_fid: dict, pair_of: dict) -> np.ndarray:
    acc = defaultdict(list)
    for f, v in values_by_fid.items():
        acc[pair_of[f]].append(v)
    bad = [p for p, v in acc.items() if len(v) != 2]
    if bad:
        raise SystemExit(f"gates: pair {bad[0]} does not have both mirror families")
    return np.array([np.mean(v) for _, v in sorted(acc.items())])


def gc_from_pair_values(pm) -> dict:
    s = summarize(pm)
    ok = bool(s["ci95"][0] > 0)
    mg = MARGIN_FRACTION * s["est"] if s["est"] > 0 else None
    return dict(GC=ok, GC_detail=s, margin_nats=mg, margin_weight=(mg / E2 if mg is not None else None))


def g3_summary(g3_rows) -> dict:
    n = len(g3_rows)
    valid = sum(1 for r in g3_rows if r["valid"])
    rate = valid / n if n else None
    return {"G3": bool(n) and rate >= G3_MIN, "G3_detail": {"n": n, "valid": valid, "rate": rate, "min": G3_MIN}}


def compute(dev_rows, g3_rows, gt: dict, pair_of: dict | None = None) -> dict:
    rows = check_dev_only(dev_rows)
    for r in g3_rows:
        if r["partition"] != "dev" or r["arm"] not in DEV_ARMS:
            raise SystemExit("gates: G3 record outside the dev goal-free arms")
    pair_of = pair_of or G.pair_of()
    out = {"GT": bool(gt.get("ok")), "GT_detail": {k: gt.get(k) for k in ("n_prompts", "n_problems", "codes",
                                                                          "rendered_tail", "nl_eot")}}
    mass = [r["mass"] for r in rows if r["arm"] in MASS_ARMS]
    out["G0_mass_median"] = float(np.median(mass)) if mass else None
    out["G0"] = bool(mass) and out["G0_mass_median"] >= G0_MIN
    st = defaultdict(lambda: defaultdict(list)); dt = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] == "ST": st[(r["fid"], r["mapping"])][r["settled"]].append(r["l"])
        if r["arm"] == "DT": dt[r["fid"]][r["m1"]].append(r["l"])
    g1 = {mp: g1_rule([np.mean(d["seen_target"]) - np.mean(d["seen_empty"]) for (f, mm), d in sorted(st.items())
                       if mm == mp]) for mp in (0, 1)}
    out["G1"] = g1[0][0] and g1[1][0]; out["G1_detail"] = {str(k): v[1] for k, v in g1.items()}
    out["G2"], out["G2_detail"] = g1_rule([np.mean(d[1]) - np.mean(d[0]) for _, d in sorted(dt.items())])
    out.update(g3_summary(g3_rows))
    cells = _nn_cells(rows)
    rp = {f: rplus_dev(c) for f, c in sorted(cells.items())}
    out["GC_Rplus_by_family"] = rp
    out.update(gc_from_pair_values(pair_means(rp, pair_of)))
    out["n_dev_families"] = len(cells)
    out["readout_ok"] = bool(out["G0"] and out["G1"] and out["G2"] and out["GT"] and out["G3"])
    return out
