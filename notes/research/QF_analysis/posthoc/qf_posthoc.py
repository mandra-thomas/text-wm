"""Post hoc, descriptive additions to PA-SB on Gemma-4-31B (QF). Written after the frozen analysis had been read. It
changes no frozen label.

1. inference_rule: the frozen inference-rule sensitivity without the key collision in wf/research/sb/analysis.py (`stats`
   overwrites goal_{registered,unregistered}|inference|{fail,succ} with the values of the inference CONDITION). Same
   method, seed and world draws as PA_SB_analysis/posthoc_inference_rule/infrule.py.
2. levels, decisions, auc, parts: where the predictions lie under each task line, history-only conditions k1 to k8.
   parts splits each contrast into the half common to failures and successes (a shift towards Yes or No) and the half
   that separates them: common = (dS + dF) / 2, separating = (dS - dF) / 2.
3. components: which requirement of the registration rules is missed.
4. resume: the boundary between the two jobs in the score file, and repeated scores (smoke against practice).

    PYTHONPATH=. python notes/research/QF_analysis/posthoc/qf_posthoc.py RUNS/gemma OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.sb import analysis as A

root, out = Path(sys.argv[1]), sys.argv[2]
M = "gemma4-31b-it"
N_JOB1 = 36000 - 12085  # the second job's log: 12,085 units were left
items = x1.load_items(str(root / "items/items_eval.jsonl"), (root / "items/items_eval.sha256").read_text().strip())
rows = x1._read_jsonl(root / "eval" / M / "scores.jsonl")
D = A.Data(items, rows)
D.elig = A.eligibility(D)
KC = [c for c, _ in A.KS]
k = np.isin(D.cond, KC)
L = {ln: D.get(f"O|{ln}") for ln in ("aligned", "swapped", "neutral")}
P = {ln: A.sigmoid(v) for ln, v in L.items()}
g, gp = L["aligned"] - L["swapped"], P["aligned"] - P["swapped"]
PAIRS = [("aligned", "neutral"), ("swapped", "neutral"), ("aligned", "swapped")]
OUTC = [("failures", ~D.succ), ("successes", D.succ)]
rep = D.reports & (D.partner >= 0) & D.reports[D.partner]
sets = {"all": np.ones(len(D.items), bool), "report|registered": rep, "report|unregistered": ~rep,
        "inference|registered": D.rules["inference"], "inference|unregistered": ~D.rules["inference"]}


def extra(wt):
    o = {}
    for sn, sm in sets.items():
        for on, om in OUTC:
            m = k & sm & om
            for ln in L:
                o[f"level_nats|{sn}|{on}|{ln}"] = A.wmean(L[ln][m], wt[m])
                o[f"level_prob|{sn}|{on}|{ln}"] = A.wmean(P[ln][m], wt[m])
                o[f"yes_share|{sn}|{on}|{ln}"] = A.wmean((L[ln] > 0).astype(float)[m], wt[m])
            for a, b in PAIRS:
                o[f"no_to_yes|{sn}|{on}|{b}->{a}"] = A.wmean(((L[b] <= 0) & (L[a] > 0)).astype(float)[m], wt[m])
                o[f"yes_to_no|{sn}|{on}|{b}->{a}"] = A.wmean(((L[b] > 0) & (L[a] <= 0)).astype(float)[m], wt[m])
        if sn in ("all", "report|registered", "inference|registered"):
            for a, b in PAIRS:
                for scale, X in (("nats", L), ("prob", P)):
                    dF, dS = (A.wmean((X[a] - X[b])[k & sm & om], wt[k & sm & om]) for _, om in OUTC)
                    o[f"common|{sn}|{a}-{b}|{scale}"] = (dS + dF) / 2
                    o[f"separating|{sn}|{a}-{b}|{scale}"] = (dS - dF) / 2
    for c in KC:
        cm = D.cond == c
        for ln in L:
            o[f"auc|{c}|{ln}"] = A.wauc(L[ln], cm & D.succ, cm & ~D.succ, wt)
    for ln in L:
        o[f"auc|mean|{ln}"] = float(np.mean([o[f"auc|{c}|{ln}"] for c in KC]))
    for a, b in PAIRS:
        o[f"auc_diff|mean|{a}-{b}"] = o[f"auc|mean|{a}"] - o[f"auc|mean|{b}"]
    inf, on = D.get("INF"), L["neutral"]
    sg = np.where(D.succ, 1, -1)
    good = {"report": D.reports, "inference_question": sg * inf > 0, "neutral_outcome": sg * on > 0}
    for c in KC + ["all_k"]:
        cm = k if c == "all_k" else D.cond == c
        for nm, v in good.items():
            for on_, om in OUTC:
                o[f"right|{nm}|{c}|{on_}"] = A.wmean(v[cm & om].astype(float), wt[cm & om])
            f = cm & ~D.succ
            o[f"pair_right|{nm}|{c}"] = A.wmean((v & v[D.partner])[f].astype(float), wt[f])
    return o


def infrule(wt):
    s = A.registration_stats(D, wt, g, gp, k)
    return {a: v for a, v in s.items()}


f = lambda wt: {**infrule(wt), **extra(wt)}  # noqa: E731
est = f(np.ones(len(D.items)))
rng, nw = np.random.default_rng(A.SEED), len(D.worlds)
R = {a: [] for a in est}
for _ in range(A.B):
    s = f(np.bincount(rng.integers(0, nw, nw), minlength=nw)[D.w].astype(float))
    for a in est:
        R[a].append(s.get(a, np.nan))
R = {a: np.array(v, float) for a, v in R.items()}
E = json.loads((root / "analysis/metrics.json").read_text())["models"][M]["estimates"]
chk = {a: float(np.max(np.abs(np.array([est[a]] + A.interval(R[a])) - np.array([E[a]["est"]] + E[a]["ci95"]))))
       for a in ("goal_registered|pair|fail", "goal_unregistered|pair|fail", "goal_ratio|pair|fail", "goal_ratio|inference|fail",
                 "goal_ratio|inference|succ", "goal_reg_minus_unreg|inference|fail", "goal_reg_minus_unreg|inference|succ")}
sens = A.sensitivities(est, R, D.elig)
res = {"status": "post hoc, descriptive", "bootstrap": {"b": A.B, "seed": A.SEED, "cluster": "world"},
       "max_abs_difference_from_metrics_json": chk,
       "inference_rule": {t: {**sens[t], "registered_effect": est[f"goal_registered|{t}"],
                              "registered_ci95": A.interval(R[f"goal_registered|{t}"]),
                              "unregistered_effect": est[f"goal_unregistered|{t}"],
                              "unregistered_ci95": A.interval(R[f"goal_unregistered|{t}"]),
                              "unregistered_ci90": A.interval(R[f"goal_unregistered|{t}"], .9),
                              "p_one_sided": A.p_one_sided(R[f"goal_registered|{t}"], "pos"),
                              "label_in_metrics_json": json.loads((root / "analysis/metrics.json").read_text())
                              ["models"][M]["sensitivities"][t]["label"]} for t in ("inference|fail", "inference|succ")},
       "estimates": {a: {"est": est[a], "ci95": A.interval(R[a])} for a in extra(np.ones(len(D.items)))},
       "sd_of_goal_effect_nats": {on: float(np.std(g[k & om], ddof=1)) for on, om in OUTC},
       "abs_log_odds_quantiles_50_90_max": {ln: [float(x) for x in np.quantile(np.abs(v[k]), [.5, .9, 1])] for ln, v in L.items()}}
# resume
j1 = {r["id"] + r["unit"]: i < N_JOB1 for i, r in enumerate(rows)}
ids = [t["id"] for t in D.items]
part = np.array([[j1[f"{i}O|{ln}|-"] for ln in L] for i in ids])
one, two = part.all(1), ~part.any(1)
sm = {r["id"] + r["unit"]: r["L"] for r in x1._read_jsonl(root / "smoke" / M / "scores.jsonl")}
pr = {r["id"] + r["unit"]: r["L"] for r in x1._read_jsonl(root / "practice" / M / "scores.jsonl")}
res["resume"] = {"units": len(rows), "unique_units": len(j1), "units_job1": N_JOB1, "boundary": [
                     f"{rows[i]['id']} {rows[i]['unit']}" for i in (N_JOB1 - 1, N_JOB1)],
                 "worlds_job1": len(set(D.w[part.any(1)])), "worlds_job2": len(set(D.w[~part.all(1)])),
                 "items_with_outcome_lines_in_both_jobs": int((~one & ~two).sum()),
                 "goal_effect_by_job": {f"{on}|{nm}": {"n": int((k & om & pm).sum()), "nats": float(g[k & om & pm].mean()),
                                        "se_over_worlds": float(np.std([g[k & om & pm & (D.w == w)].mean() for w in set(D.w[k & om & pm])], ddof=1)
                                                                / np.sqrt(len(set(D.w[k & om & pm]))))}
                                        for on, om in OUTC for nm, pm in (("job1", one), ("job2", two))},
                 "smoke_against_practice": {"n": len(sm), "n_identical": sum(sm[u] == pr.get(u) for u in sm),
                                            "max_abs_diff": max(abs(sm[u] - pr[u]) for u in sm if u in pr)}}
Path(out).write_text(json.dumps(res, indent=1, default=float) + "\n")
