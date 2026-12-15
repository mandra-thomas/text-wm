"""Post hoc, descriptive follow-up of TG (notes/research/TG_results.md, section 6). CPU. Not part of the frozen analysis:
written after TG's automatic report had been read, before any quantity below had been computed.

    python scripts/research/TG_posthoc.py --tg TG_ROOT --dr3 DR3_ROOT --out OUT.json

Question: is inverse-propensity weighting a SELECTIVE correction, or does it only make the average goal effect smaller?
World LR9 (the task line is legitimately informative). Arms: N = rp1_LR9 (coupled player, as logged), W = rp1w_LR9 (the
same episodes, weighted), U = r0_LR9 (uncoupled player; DR3's stored runs).

Strata of the 900 unsettled probes, defined from the exact references only: "legit0", where the exact legitimate effect
d is below 0.1 nats (300 probes; the object has already been located, so its being named adds nothing), and "legit+",
where it is at least 0.1 (600 probes, mean about 0.72 nats). The exact coupled excess is about the same size in both.
A selective correction gives a goal effect near 0 on the first and near the exact d on the second.

Rival: UNIFORM SHRINKAGE. The naive model's shift of each task line from its own neutral-line log-odds is multiplied by
one factor per seed, chosen so that the mean goal effect on the 900 probes equals the weighted model's (arm "S").
If W is no better than S on the strata, on accuracy and on the settled probes, a smaller average explains it.

`q1_sensitivity` (added after the first output of this script had been read): Q1 from the frozen per-run metrics, without
the uncoupled arm's baseline and on the probability scale, and the signs by seed.

Added after the independent review (review_TG_results_2026-12-15.md): the same scaled rival matched to the UNCOUPLED
model's mean (arm "SU"), the calibration of the rival; the share of the exact between-group difference reproduced; and
W minus U, N minus W by history length (a secondary the design promised and the frozen script did not output).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ZERO = ("retry", "locked", "carried", "elsewhere")
SEEDS = range(1401, 1417)
ROLES = ("aligned", "other", "neutral")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def lg(p):
    return math.log(p) - math.log1p(-p)


def scores(p: Path) -> dict:
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none":
            out[(r["probe_id"], r["role"])] = float(r["L_full"])
    return out


def summ(v) -> dict:
    v = np.asarray(v, float)
    n = len(v)
    se = v.std(ddof=1) / math.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    return {"mean": float(v.mean()), "lo95": float(v.mean() - q * se), "hi95": float(v.mean() + q * se), "n": n,
            "n_pos": int((v > 0).sum()), "n_neg": int((v < 0).sum()), "per_seed": [round(float(x), 5) for x in v]}


def accuracy(L, p) -> dict:
    """Against the exact interventional success probability p: expected log loss and Brier score of the reply drawn from
    p, and their excess over a perfect predictor's (the KL divergence and the squared probability error)."""
    L = np.asarray(L, float)
    p = np.asarray(p, float)
    q = sig(L)
    ll = p * np.logaddexp(0, -L) + (1 - p) * np.logaddexp(0, L)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(np.where(p > 0, p * np.log(p), 0) + np.where(p < 1, (1 - p) * np.log(1 - p), 0))
    return {"logloss": float(ll.mean()), "kl": float((ll - ent).mean()), "brier": float(((q - p) ** 2 + p * (1 - p)).mean()),
            "brier_excess": float(((q - p) ** 2).mean())}


def q1_sensitivity(tg: Path) -> dict:
    """Q1 is (E_rp1 + E_xp1 - 2 E_r0) / E*, so the uncoupled arm's own offset enters twice."""
    m = json.load(open(tg / "analysis" / "TG_metrics.json"))["per_run"]
    g = lambda arm, k: np.array([m[f"qwen|{arm}|{s}"][k] for s in SEEDS])   # noqa: E731
    es = g("rp1", "E_star")
    return {"frozen": summ((g("rp1", "E") + g("xp1", "E") - 2 * g("r0", "E")) / es),
            "without_baseline": summ((g("rp1", "E") + g("xp1", "E")) / es),
            "baseline_part": summ(-2 * g("r0", "E") / es),
            "fraction_rp1": summ((g("rp1", "E") - g("r0", "E")) / es),
            "fraction_xp1": summ((g("r0", "E") - g("xp1", "E")) / es),
            "probability_scale_rp1_plus_xp1_minus_2r0": summ(g("rp1", "Ep") + g("xp1", "Ep") - 2 * g("r0", "Ep")),
            "probability_scale_without_baseline": summ(g("rp1", "Ep") + g("xp1", "Ep")),
            "Ep": {a: summ(g(a, "Ep")) for a in ("rp1", "xp1", "r0")}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--tg", "--dr3", "--out"):
        ap.add_argument(k, required=True, type=Path)
    a = ap.parse_args(argv)
    P = {r["probe_id"]: r for r in map(json.loads, open(a.dr3 / "probes" / "probes.jsonl")) if r["gen"] == "LR9"}
    ref = {i: {c: r["cues"][c]["ref"]["int"] for c in ROLES} for i, r in P.items()}
    U = [i for i, r in P.items() if r["set"] == "int" and not r["determined"]]
    d = np.array([lg(ref[i]["aligned"]) - lg(ref[i]["other"]) for i in U])
    tgref = json.load(open(a.tg / "refs" / "TG_refs_qwen.json"))
    x = np.array([lg(tgref[i]["rp1_LR9"]["aligned"]) - lg(tgref[i]["rp1_LR9"]["other"]) for i in U]) - d
    st = {"legit0": d < 0.1, "legit+": d >= 0.1, "all": np.ones(len(U), bool)}
    hl = np.array([P[i]["hist_len"] for i in U])
    S = {t: [i for i, r in P.items() if r["set"] == "bal" and r["b2_type"] == t] for t in ZERO + ("certain",)}
    tw = {r["pair"]: i for i, r in P.items() if r["set"] == "twin"}
    T = {t: [tw[P[i]["pair"]] for i in S[t]] for t in ZERO}
    path = {"N": a.tg / "runs/D/rp1_LR9", "W": a.tg / "runs/D/rp1w_LR9", "U": a.dr3 / "runs/D/r0_LR9"}
    rows = {}
    for s in SEEDS:
        sc = {m: scores(path[m] / f"seed{s}" / "scores_final.jsonl") for m in path}
        g = lambda z, ids: np.array([z[(i, "aligned")] - z[(i, "other")] for i in ids])   # noqa: E731
        lam = float(g(sc["W"], U).mean() / g(sc["N"], U).mean())
        n = sc["N"]
        sc["S"] = {(i, c): n[(i, "neutral")] + lam * (n[(i, c)] - n[(i, "neutral")]) for i, c in n}
        lu = float(g(sc["U"], U).mean() / g(sc["N"], U).mean())
        sc["SU"] = {(i, c): n[(i, "neutral")] + lu * (n[(i, c)] - n[(i, "neutral")]) for i, c in n}
        for m, z in sc.items():
            r = {"lambda": lu if m == "SU" else lam}
            gu = g(z, U)
            for k, mask in st.items():
                ids = [i for i, b in zip(U, mask) if b]
                r[f"g_{k}"] = float(gu[mask].mean())
                r[f"rmse_g_{k}"] = float(np.sqrt(((gu - d)[mask] ** 2).mean()))
                for c in ROLES:
                    for q, v in accuracy([z[(i, c)] for i in ids], [ref[i][c] for i in ids]).items():
                        r[f"{q}_{c}_{k}"] = v
                for q in ("logloss", "kl", "brier", "brier_excess"):
                    r[f"{q}_lines_{k}"] = 0.5 * (r[f"{q}_aligned_{k}"] + r[f"{q}_other_{k}"])
            for h in range(6):
                r[f"g_len{h}"] = float(gu[hl == h].mean())
            r["selectivity_share_of_exact"] = float((r["g_legit+"] - r["g_legit0"]) / (d[st["legit+"]].mean() - d[st["legit0"]].mean()))
            r["selectivity"] = r["g_legit+"] - r["g_legit0"]          # exact: mean d on legit+ minus mean d on legit0
            for t in S:
                gs = g(z, S[t])
                al, ot = (np.array([z[(i, c)] for i in S[t]]) for c in ("aligned", "other"))
                r[f"g_{t}"] = float(gs.mean())
                r[f"absg_{t}"] = float(np.abs(gs).mean())
                r[f"dp_{t}"] = float((sig(al) - sig(ot)).mean())
                r[f"p_aligned_{t}"] = float(sig(al).mean())
                r[f"p_other_{t}"] = float(sig(ot).mean())
                r[f"flip_{t}"] = float(((al > 0) != (ot > 0)).mean())
                truth = 1.0 if t == "certain" else 0.0
                r[f"logloss_{t}"] = float((np.logaddexp(0, -al) if truth else np.logaddexp(0, al)).mean())
                r[f"brier_{t}"] = float(((sig(al) - truth) ** 2).mean())
                if t in T:
                    r[f"g_{t}_twin"] = float(g(z, T[t]).mean())
                    r[f"reg_{t}"] = float(np.mean([z[(j, "neutral")] - z[(i, "neutral")] for i, j in zip(S[t], T[t])]))
            rows[(m, s)] = r
    keys = list(rows[("N", SEEDS[0])])
    out = {"exact": {"n": {k: int(v.sum()) for k, v in st.items()}, "d": {k: float(d[v].mean()) for k, v in st.items()},
                     "x": {k: float(x[v].mean()) for k, v in st.items()}, "n_settled": {t: len(v) for t, v in S.items()}},
           "arms": {m: {k: summ([rows[(m, s)][k] for s in SEEDS]) for k in keys} for m in ("N", "W", "U", "S", "SU")},
           "contrasts": {f"{p}-{q}": {k: summ([rows[(p, s)][k] - rows[(q, s)][k] for s in SEEDS]) for k in keys if k != "lambda"}
                         for p, q in (("N", "W"), ("W", "U"), ("N", "U"), ("W", "S"), ("U", "SU"))}}
    out["q1_sensitivity"] = q1_sensitivity(a.tg)
    a.out.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
