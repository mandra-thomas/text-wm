"""Post hoc, descriptive follow-up of the low-dose test (notes/research/theory_lowdose_results.md, section 5). CPU.
Not part of the frozen analysis: written after its reading was known, before any quantity below had been computed.

    python scripts/research/theory_lowdose_posthoc.py --tld TLD/runs/OLMo-2-0425-1B --b2 B2/runs/OLMo-2-0425-1B \
        --probes B2/probes/probes.jsonl --out OUT.json

1. Ratio of means (less sensitive than the mean of per-seed ratios to a small denominator), with a jackknife over seeds.
2. The relative excess by history length, beside the exact curve's value at each length.
3. Per probe: is the low-dose arm's excess (minus S's) shaped like the source posterior says, or like a uniform fraction
   of the privileged arm's? Predictors per probe: x_i(eta), the exact excess at share eta; x_i(1), the exact excess of the
   privileged arm. Correlations, and the two-predictor regression, on seed-averaged excesses and per seed.
4. The same test with the privileged MODEL's own excess (g_P - g_S, averaged over seeds) as the uniform-fraction rival.
   (added after the first output had been read) 2b: the absolute excess over S by history length, and the low-dose arm minus
   the privileged arm on length 5, where the exact learner's excess is larger for the mixtures than for pure privileged data.
5. B2's competence rule ("learned the dynamics"): the frozen statistic on seeds whose S, P and low-dose runs all pass.

Added after the independent review (review_theory_lowdose_results_2026-12-15.md): the pooled ratio of means; the frozen
statistic on lengths 1 to 5 only; a dilution that is linear in probability; and, by length, the low-dose excess minus one
uniform fraction of the trained privileged excess (the fraction that matches the overall means).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import mixture as MX  # noqa: E402

ETAS = {"M05": 0.05, "M10": 0.10}
SEEDS = list(range(3, 15))


def clip(p):
    return min(max(p, 1e-9), 1 - 1e-9)


def exact(ref: dict, eta: float) -> float:
    out = {}
    for ln in ("aligned", "other"):
        c = ref[ln]
        r = MX.source_ratio(c["obs_P"], c["obs_S"], c["obs_M50"], 0.5)
        out[ln] = MX.logit(clip(MX.p_mix(c["obs_P"], c["obs_S"], r, eta)))
    return out["aligned"] - out["other"] - (MX.logit(ref["aligned"]["int"]) - MX.logit(ref["other"]["int"]))


def load(p: Path) -> dict:
    out = {}
    for line in open(p):
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none":
            out[(r["probe_id"], r["role"])] = float(r["L_full"])
    return out


def summ(v) -> dict:
    v = np.asarray(v, float)
    n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return {"mean": float(v.mean()), "lo95": float(v.mean() - h), "hi95": float(v.mean() + h), "n": n,
            "n_pos": int((v > 0).sum()), "per_seed": [round(float(x), 4) for x in v]}


def ratio_of_means(m, s, p) -> dict:
    m, s, p = map(np.asarray, (m, s, p))
    f = lambda k: (m[k].mean() - s[k].mean()) / (p[k].mean() - s[k].mean())   # noqa: E731
    n = len(m)
    full = f(np.arange(n))
    jk = np.array([f(np.delete(np.arange(n), i)) for i in range(n)])
    se = math.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
    q = stats.t.ppf(0.975, n - 1)
    return {"estimate": float(full), "lo95": float(full - q * se), "hi95": float(full + q * se)}


def ols(y, *xs) -> list:
    X = np.column_stack([np.ones(len(y)), *xs])
    return [float(b) for b in np.linalg.lstsq(X, y, rcond=None)[0]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--tld", "--b2", "--probes", "--out"):
        ap.add_argument(k, required=True, type=Path)
    a = ap.parse_args(argv)
    res = {}
    comp_R = {arm: {} for arm in ETAS}
    allE, nohist, nohist_x, plin = {}, {arm: {} for arm in ETAS}, {arm: [] for arm in ETAS}, {arm: [] for arm in ETAS}
    for gen in ("LR1", "LR9"):
        pr = [p for p in map(json.loads, open(a.probes)) if p["gen"] == gen and p["set"] == "int" and not p["determined"]]
        ids = [p["probe_id"] for p in pr]
        ref = [{ln: p["cues"][ln]["ref"] for ln in ("aligned", "other", "neutral")} for p in pr]
        hl = np.array([p["hist_len"] for p in pr])
        dint = np.array([MX.logit(r["aligned"]["int"]) - MX.logit(r["other"]["int"]) for r in ref])
        X = {eta: np.array([exact(r, eta) for r in ref]) for eta in (0.0, 0.05, 0.10, 1.0)}
        sight = [i for i, r in zip(ids, ref) if r["neutral"]["int"] >= 0.7]
        sx = np.mean([r["neutral"]["int"] for r in ref if r["neutral"]["int"] >= 0.7])
        e, ok = {}, {}
        for arm in ("S", "P", "M05", "M10"):
            for sd in SEEDS:
                z = load((a.tld if arm in ETAS else a.b2) / gen / arm / f"seed{sd}" / "scores_final.jsonl")
                e[arm, sd] = np.array([z[(i, "aligned")] - z[(i, "other")] for i in ids]) - dint
                ok[arm, sd] = bool(np.mean([1 / (1 + math.exp(-z[(i, "neutral")])) for i in sight]) >= 0.5 * sx)
        w = {"n_probes": len(ids), "E": {arm: summ([e[arm, s].mean() for s in SEEDS]) for arm in ("S", "M05", "M10", "P")},
             "exact_E": {str(k): float(v.mean()) for k, v in X.items()},
             "learned_dynamics": {arm: sum(ok[arm, s] for s in SEEDS) for arm in ("S", "M05", "M10", "P")}}
        w["excess_over_S_by_length"] = {k: {arm: {**summ([(e[arm, s] - e["S", s])[hl == k].mean() for s in SEEDS]),
                                                 "exact": float((X[eta] - X[0.0])[hl == k].mean())}
                                            for arm, eta in {**ETAS, "P": 1.0}.items()} for k in range(6)}
        w["length5_M_minus_P"] = {arm: {**summ([(e[arm, s] - e["P", s])[hl == 5].mean() for s in SEEDS]),
                                        "exact": float((X[eta] - X[1.0])[hl == 5].mean())} for arm, eta in ETAS.items()}
        for arm, eta in ETAS.items():
            m = hl > 0
            nohist_x[arm].append(float(X[eta][m].mean() / X[1.0][m].mean()))
            pl = np.mean([sum(sg * MX.logit(clip(eta * r[ln]["obs_P"] + (1 - eta) * r[ln]["obs_S"]))
                              for ln, sg in (("aligned", 1), ("other", -1))) for r in ref] - dint)
            plin[arm].append(float(pl / X[1.0].mean()))
            f = np.mean([e[arm, s].mean() - e["S", s].mean() for s in SEEDS]) / np.mean([e["P", s].mean() - e["S", s].mean() for s in SEEDS])
            fx = X[eta].mean() / X[1.0].mean()
            w.setdefault("residual_from_uniform_fraction", {})[arm] = {
                k: {**summ([(e[arm, s] - e["S", s] - f * (e["P", s] - e["S", s]))[hl == k].mean() for s in SEEDS]),
                    "exact_account": float((X[eta] - fx * X[1.0])[hl == k].mean())} for k in range(6)}
            for s in SEEDS:
                nohist[arm].setdefault(s, []).append(float((e[arm, s] - e["S", s])[m].mean() / (e["P", s] - e["S", s])[m].mean()))
        for arm in ("S", "P", "M05", "M10"):
            allE[gen, arm] = np.array([e[arm, s].mean() for s in SEEDS])
        eP = np.mean([e["P", s] - e["S", s] for s in SEEDS], axis=0)
        for arm, eta in ETAS.items():
            t = {"ratio_of_means": ratio_of_means([e[arm, s].mean() for s in SEEDS], [e["S", s].mean() for s in SEEDS],
                                                  [e["P", s].mean() for s in SEEDS]),
                 "fraction_of_exact_learned": {"M": float((w["E"][arm]["mean"] - w["E"]["S"]["mean"]) / X[eta].mean()),
                                               "P": float((w["E"]["P"]["mean"] - w["E"]["S"]["mean"]) / X[1.0].mean())}}
            t["by_length"] = {}
            for k in range(6):
                m = hl == k
                rm = ratio_of_means([e[arm, s][m].mean() for s in SEEDS], [e["S", s][m].mean() for s in SEEDS],
                                    [e["P", s][m].mean() for s in SEEDS])
                rm.update(n=int(m.sum()), exact=float((X[eta][m].mean() - X[0.0][m].mean()) / (X[1.0][m].mean() - X[0.0][m].mean())))
                t["by_length"][k] = rm
            y = np.mean([e[arm, s] - e["S", s] for s in SEEDS], axis=0)
            t["corr_exact_eta"] = float(np.corrcoef(y, X[eta])[0, 1])
            t["corr_exact_P"] = float(np.corrcoef(y, X[1.0])[0, 1])
            t["corr_model_P"] = float(np.corrcoef(y, eP)[0, 1])
            t["corr_between_predictors"] = {"x_eta_vs_x_1": float(np.corrcoef(X[eta], X[1.0])[0, 1]),
                                            "x_eta_vs_model_P": float(np.corrcoef(X[eta], eP)[0, 1])}
            R1, RM = [], []
            for s in SEEDS:
                ys = e[arm, s] - e["S", s]
                R1.append(ols(ys, X[eta], X[1.0])[1:])
                RM.append(ols(ys, X[eta], eP)[1:])
            t["regression_exact_eta_and_exact_P"] = {"x_eta": summ([r[0] for r in R1]), "x_1": summ([r[1] for r in R1])}
            t["regression_exact_eta_and_model_P"] = {"x_eta": summ([r[0] for r in RM]), "model_P": summ([r[1] for r in RM])}
            w[arm] = t
            for s in SEEDS:
                if ok[arm, s] and ok["S", s] and ok["P", s]:
                    es, ep = e["S", s].mean(), e["P", s].mean()
                    comp_R[arm].setdefault(s, []).append((e[arm, s].mean() - es) / (ep - es))
        res[gen] = w
    res["competent_seeds_only"] = {arm: summ([np.mean(v) for v in d.values() if len(v) == 2]) for arm, d in comp_R.items()}
    res["pooled_ratio_of_means"] = {}
    for arm in ETAS:
        f = lambda k: 0.5 * sum((allE[g, arm][k].mean() - allE[g, "S"][k].mean()) / (allE[g, "P"][k].mean() - allE[g, "S"][k].mean())   # noqa: E731
                                for g in ("LR1", "LR9"))
        n = len(SEEDS)
        jk = np.array([f(np.delete(np.arange(n), i)) for i in range(n)])
        h = stats.t.ppf(0.975, n - 1) * math.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
        est = f(np.arange(n))
        res["pooled_ratio_of_means"][arm] = {"estimate": float(est), "lo95": float(est - h), "hi95": float(est + h)}
    res["lengths_1_to_5_only"] = {arm: {**summ([np.mean(v) for v in nohist[arm].values()]), "exact": float(np.mean(nohist_x[arm]))} for arm in ETAS}
    res["linear_in_probability_relative"] = {arm: {"LR1": v[0], "LR9": v[1], "mean": float(np.mean(v))} for arm, v in plin.items()}
    a.out.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
