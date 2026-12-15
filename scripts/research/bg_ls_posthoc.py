"""POST HOC description of the committed LS scores (study BG, step 1; written after LS's results were read). CPU only.

    python scripts/research/bg_ls_posthoc.py     # writes notes/research/BG_posthoc_LS.json

Question 1: on the probability scale, how far is each model from the exact posterior, with the cue in the goal slot,
with the same cue as a label, and with no cue? Question 2: is Gemma-4-31B's informativeness slope stable across
wordings, clusters, histories and levels?

Scales. "raw" is P(Yes) / (P(Yes) + P(No)) averaged over the two polarities as sigmoid(L), L = (l_s - l_f) / 2.
"calibrated" is sigmoid(alpha + beta L) with (alpha, beta) fitted by log loss against the exact posterior on the
goal-free cells (neutral and label) of half of the items and applied to the other half (two folds).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.ls import build as B  # noqa: E402
from wf.research.ls import stats as S  # noqa: E402
from wf.research.ls import world as W  # noqa: E402
from wf.research.ls.score import read_jsonl  # noqa: E402

A = ROOT / "notes/research/LS_analysis"
MODELS = ["qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"]
LV = W.LEVEL_ORDER
OPEN, SETTLED = W.UNCERTAIN, ("Hf", "Hs")


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def platt(L, p):
    L, p = np.asarray(L, float), np.asarray(p, float)
    sc = L.std() or 1.0

    def f(t):
        z = t[0] + t[1] * L / sc
        q = sig(z)
        return np.mean(np.logaddexp(0, z) - p * z), np.array([np.mean(q - p), np.mean((q - p) * L / sc)])
    r = minimize(f, [0.0, 1.0], jac=True, method="L-BFGS-B", bounds=[(-50, 50), (0, 200)])
    return float(r.x[0]), float(r.x[1] / sc)


def cells(arm, hists):
    if arm == "neutral":
        return [("neutral", None, h, "-") for h in hists]
    return [(arm, lv, h, c) for lv in LV for h in hists for c in "AB"]


def exact(c):
    arm, lv, h, cue = c
    return W.posterior(None, None, h) if arm == "neutral" else W.posterior(lv, cue == "A", h)


def main() -> int:
    out = {"status": "post hoc, descriptive; not part of LS's frozen analysis", "models": {}}
    for m in MODELS:
        recs = sorted(read_jsonl(A / "evaluation" / m / "scores.jsonl"), key=lambda r: r["item"])
        items = {t["id"]: t for t in B.items_for("evaluation")}
        its = [items[r["item"]] for r in recs]
        sc = [r["scores"] for r in recs]
        n = len(sc)
        L = {c: np.array([S.content(s, c[0], c[1], c[2], c[3], True) for s in sc])
             for arm in ("neutral", "goal", "label") for c in cells(arm, W.HISTORIES)}
        fold = np.arange(n) % 2
        maps = {}
        for f in (0, 1):
            fit = [c for c in L if c[0] != "goal"]
            maps[f] = platt(np.concatenate([L[c][fold != f] for c in fit]),
                            np.concatenate([np.full((fold != f).sum(), exact(c)) for c in fit]))
        al, be = np.array([maps[f][0] for f in fold]), np.array([maps[f][1] for f in fold])
        P = {"raw": {c: sig(v) for c, v in L.items()}, "calibrated": {c: sig(al + be * v) for c, v in L.items()}}
        rec = {"n_items": n, "platt": maps, "error": {}}
        for scale, pr in P.items():
            for arm in ("neutral", "label", "goal"):
                for nm, hs in (("open", OPEN), ("settled", SETTLED)):
                    cs = cells(arm, hs)
                    e = np.array([pr[c] - exact(c) for c in cs])           # cells x items
                    rec["error"][f"{scale}|{arm}|{nm}"] = {"mae": float(np.abs(e).mean()), "bias": float(e.mean())}
            for nm, hs in (("open", OPEN), ("settled", SETTLED)):          # paired: same exact posterior in both
                d = np.array([np.abs(pr[("goal",) + c[1:]] - exact(c)) - np.abs(pr[c] - exact(c))
                              for c in cells("label", hs)]).mean(0)
                t = S.tsummary(d)
                rec["error"][f"{scale}|goal_minus_label|{nm}"] = {"mae_difference": t["estimate"], "ci95": t["ci95"]}
        # error of ignoring the cue (posterior from the history alone), the natural yardstick in open cells
        rec["error"]["ignore_cue|open"] = {"mae": float(np.mean([abs(W.posterior(None, None, c[2]) - exact(c))
                                                                 for c in cells("goal", OPEN)]))}
        # mirrored levels: half-difference = use of the stated information, half-sum = content-blind part (exact 0 in H0)
        for arm in ("goal", "label"):
            D = {lv: L[(arm, lv, "H0", "A")] - L[(arm, lv, "H0", "B")] for lv in LV}
            rec[f"{arm}_H0_use_nats"] = S.tsummary((D[2] - D[-2]) / 2)
            rec[f"{arm}_H0_contentblind_nats"] = S.tsummary((D[2] + D[-2]) / 2)
            for scale in P:
                Q = {lv: P[scale][(arm, lv, "H0", "A")] - P[scale][(arm, lv, "H0", "B")] for lv in LV}
                rec[f"{arm}_H0_use_{scale}"] = S.tsummary((Q[2] - Q[-2]) / 2)           # exact 0.8
                rec[f"{arm}_H0_contentblind_{scale}"] = S.tsummary((Q[2] + Q[-2]) / 2)  # exact 0
        # slopes: wording clusters, leave one variant out, history, level steps
        sl = {"all": np.array([S.item_slope(s, "goal", OPEN, True) for s in sc]),
              **{h: np.array([S.item_slope(s, "goal", (h,), True) for s in sc]) for h in OPEN}}
        g = {"overall": S.tsummary(sl["all"]), "share_items_positive": float((sl["all"] > 0).mean()),
             "item_range": [float(sl["all"].min()), float(sl["all"].max())],
             "by_history": {h: S.tsummary(sl[h])["estimate"] for h in OPEN}}
        for key in ("verb", "label_noun", "announce"):
            cl = [str(t[key]) for t in its]
            g[f"cluster_{key}"] = S.cluster_summary(sl["all"], cl)
            by = {k: float(sl["all"][[c == k for c in cl]].mean()) for k in sorted(set(cl))}
            g[f"by_{key}"] = by
            g[f"leave_one_{key}_out_range"] = [float(f([sl["all"][[c != k for c in cl]].mean() for k in by])) for f in (min, max)]
        g["mean_contrast_by_level"] = {h: {lv: float((L[("goal", lv, h, "A")] - L[("goal", lv, h, "B")]).mean()) for lv in LV} for h in OPEN}
        g["mean_calibrated_p"] = {h: {lv: {c: float(P["calibrated"][("goal", lv, h, c)].mean()) for c in "AB"} for lv in LV} for h in OPEN}
        g["mean_raw_p"] = {h: {lv: {c: float(P["raw"][("goal", lv, h, c)].mean()) for c in "AB"} for lv in LV} for h in OPEN}
        rec["goal_slope"] = g
        out["models"][m] = rec
    (ROOT / "notes/research/BG_posthoc_LS.json").write_text(json.dumps(out, indent=1) + "\n")
    f = lambda d: f"{d['estimate']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]"  # noqa: E731
    for m, r in out["models"].items():
        e = r["error"]
        print(f"\n{m}  platt {r['platt'][0]}")
        for sc_ in ("raw", "calibrated"):
            print(f"  {sc_:10s} MAE open neutral {e[sc_+'|neutral|open']['mae']:.3f} label {e[sc_+'|label|open']['mae']:.3f} goal {e[sc_+'|goal|open']['mae']:.3f}"
                  f" | settled neutral {e[sc_+'|neutral|settled']['mae']:.3f} label {e[sc_+'|label|settled']['mae']:.3f} goal {e[sc_+'|goal|settled']['mae']:.3f}"
                  f" | goal-label open {e[sc_+'|goal_minus_label|open']['mae_difference']:+.3f} settled {e[sc_+'|goal_minus_label|settled']['mae_difference']:+.3f}")
            print(f"     H0 use(exact .8): goal {f(r['goal_H0_use_'+sc_])} label {f(r['label_H0_use_'+sc_])}; content-blind(0): goal {f(r['goal_H0_contentblind_'+sc_])} label {f(r['label_H0_contentblind_'+sc_])}")
        print("  nats use(exact 4.39): goal", f(r["goal_H0_use_nats"]), "label", f(r["label_H0_use_nats"]), " blind goal", f(r["goal_H0_contentblind_nats"]), "label", f(r["label_H0_contentblind_nats"]))
        g = r["goal_slope"]
        print("  slope", f(g["overall"]), "cluster verb", f(g["cluster_verb"]), "hist", g["by_history"], "share>0", g["share_items_positive"], "range", g["item_range"])
    g = out["models"]["gemma4-31b-it"]["goal_slope"]
    print(json.dumps(g, indent=1))
    print("ignore-cue MAE open", out["models"]["gemma4-31b-it"]["error"]["ignore_cue|open"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
