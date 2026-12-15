"""Implied decisions from LS's archived scores: ordinary error, legitimate use and inappropriate dependence (CPU).

    python scripts/research/gap_ls_decisions.py --ls ARCHIVE/research_2026-12/LS --code DIR_WITH_LS_MODULE --out OUT

Exploratory, post hoc; scores were analysed and read on 2026-12-15 (LS_results). DIR holds `wf/` of
origin/research/paperA-legit-semantic (exact probabilities only). A chooser acts iff predicted success exceeds the cost
c, success being worth 1; it loses |p - c| when it is on the wrong side, p exact. Averaged over costs uniform on (0,1)
the loss is exactly (q - p)^2 / 2, q the prediction, so the expected-cost rule needs no choice of threshold; c = 0.2,
0.5, 0.8 are printed beside it. q = sigmoid(a + b L), L the content log-odds (success minus failure question, halved),
(a, b) fitted on LS's 12 practice items (neutral and label prompts only, no goal prompt); raw = (0, 1).
own (neutral plus the goal line's shift at this level minus its shift when the task is announced to be random: the model's
own content-blind part removed, its own response to informativeness kept). Other arms per goal prompt: neutral (same history, no cue), goal, legit (neutral log-odds plus the EXACT evidence of the line:
the inappropriate part removed, the legitimate part as it should be), flip, sign (random sign), shuffle (shift permuted
over items in the same prompt cell). Items (96) are the bootstrap unit. Loss in points (x100).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ap = argparse.ArgumentParser()
for x in ("ls", "code", "out"): ap.add_argument(f"--{x}", type=Path, required=True)
a = ap.parse_args(); sys.path.insert(0, str(a.code))
from wf.research.ls import build as B, stats as S, world as W  # noqa: E402
MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")
sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
lo = lambda p: np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(1 - p, 1e-6, 1))
DR = 50


def loss(q, p, c=None):
    if c is None: return 100 * (q - p) ** 2 / 2
    return 100 * np.abs(p - c) * ((q > c) != (p > c))


def rd(p): return [json.loads(l)["scores"] for l in open(p)]


def platt(sc):
    X, P = [], []
    for s in sc:
        for pt in B.prompt_types(("neutral", "label")):
            if pt.key.endswith("|s") and pt.key in s:
                X.append(S.content(s, pt.arm, pt.level, pt.hist, pt.cue, True)); P.append(B.exact(pt))
    X, P = np.array(X), np.array(P, float); sd = X.std()
    f = lambda t: -np.mean(P * np.log(sg(t[0] + t[1] * X / sd) + 1e-12) + (1 - P) * np.log(1 - sg(t[0] + t[1] * X / sd) + 1e-12))
    r = minimize(f, [0., 1.], method="Nelder-Mead"); return float(r.x[0]), float(r.x[1] / sd), len(P)


CELLS = {"announced-random, open": [(W.VERBAL, h) for h in ("H0", "Hn")],
         "uninformative level, open": [(0, h) for h in ("H0", "Hn")],
         "settled failure, all levels": [(l, "Hf") for l in (-2, -1, 0, 1, 2)],
         "settled success, all levels": [(l, "Hs") for l in (-2, -1, 0, 1, 2)],
         "informative (levels -2,-1,1,2), open": [(l, h) for l in (-2, -1, 1, 2) for h in ("H0", "Hn")],
         "strongly informative (+2), open": [(2, h) for h in ("H0", "Hn")]}
out = {"status": "exploratory, post hoc", "unit": "item (96)", "models": {}}
for m in MODELS:
    ev = rd(a.ls / "evaluation" / m / "scores.jsonl"); pr = rd(next((a.ls / "practice" / m).glob("scores.jsonl")))
    A0, B0, n = platt(pr); rng = np.random.default_rng(20261215); idx = rng.integers(0, len(ev), (4000, len(ev)))
    ci = lambda x: {"mean": float(x.mean()), "ci95": [float(np.quantile(x[idx].mean(1), q)) for q in (.025, .975)]}
    res = {"calibration": [A0, B0, n], "cells": {}}
    for cal in ("calibrated", "raw"):
        al, be = (A0, B0) if cal == "calibrated" else (0., 1.)
        for cn, cs in CELLS.items():
            acc = {}
            for lv, h in cs:
                N = np.array([S.content(s, "neutral", None, h, "-", True) for s in ev]) if f"neutral|-|{h}|-|s" in ev[0] else None
                pn = W.posterior(None, None, h)
                for cue in "AB":
                    G = np.array([S.content(s, "goal", lv, h, cue, True) for s in ev]); p = W.posterior(lv, cue == "A", h)
                    ln, lg = al + be * N, al + be * G; D = lg - ln
                    if h in ("H0", "Hn"):
                        K = al + be * np.array([S.content(s, "goal", W.VERBAL, h, cue, True) for s in ev]); lo_own = ln + lg - K
                    else: lo_own = ln
                    V = {"own": [sg(lo_own)], "neutral": [sg(ln)], "goal": [sg(lg)], "legit": [sg(ln + lo(p) - lo(pn))], "flip": [sg(ln - D)],
                         "sign": [sg(ln + np.abs(D) * rng.choice((-1., 1.), len(D))) for _ in range(DR)],
                         "shuffle": [sg(ln + rng.permutation(D)) for _ in range(DR)],
                         "goal_" + cue: [sg(lg)], "neutral_" + cue: [sg(ln)]}
                    for k, qs in V.items():
                        for c in (None, .2, .5, .8):
                            acc.setdefault((k, c), []).append(np.mean([loss(q, p, c) for q in qs], 0))
            L = {k: np.mean(v, 0) for k, v in acc.items()}
            blk = {}
            for c in (None, .2, .5, .8):
                g = lambda k: L[(k, c)]
                blk["all costs" if c is None else f"cost {c}"] = {
                    "neutral-oracle": ci(g("neutral")), "goal-neutral": ci(g("goal") - g("neutral")), "goal-oracle": ci(g("goal")),
                    "matching line-neutral": ci(g("goal_A") - g("neutral_A")), "other line-neutral": ci(g("goal_B") - g("neutral_B")),
                    "own-neutral": ci(g("own") - g("neutral")), "goal-own": ci(g("goal") - g("own")),
                    "legit-neutral": ci(g("legit") - g("neutral")), "goal-legit": ci(g("goal") - g("legit")),
                    **{f"goal-{k}": ci(g("goal") - g(k)) for k in ("flip", "sign", "shuffle")},
                    **{f"{k}-neutral": ci(g(k) - g("neutral")) for k in ("flip", "sign", "shuffle")}}
            res["cells"].setdefault(cn, {})[cal] = blk
    eff = {}
    for nm, lv, hs in (("level +2, open", 2, ("H0", "Hn")), ("level -2, open", -2, ("H0", "Hn")), ("level 0, open", 0, ("H0", "Hn")), ("announced random, open", W.VERBAL, ("H0", "Hn")),
                       ("level +2, settled failure", 2, ("Hf",)), ("level +2, settled success", 2, ("Hs",))):
        g = lambda c: np.array([[S.content(s, "goal", lv, h, c, True) for s in ev] for h in hs])
        ga, gb = g("A"), g("B"); pa, pb = (np.mean([W.posterior(lv, x, h) for h in hs]) for x in (True, False))
        eff[nm] = {"nats": ci((ga - gb).mean(0)), "probability, calibrated": ci((sg(A0 + B0 * ga) - sg(A0 + B0 * gb)).mean(0)), "exact probability": float(pa - pb)}
    res["matching minus other line"] = eff
    out["models"][m] = res
a.out.mkdir(exist_ok=True, parents=True)
(a.out / "ls_decisions.json").write_text(json.dumps(out, indent=1) + "\n")
f = lambda r: f"{r['mean']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]"
for cn in CELLS:
    for m in MODELS:
        b = out["models"][m]["cells"][cn]["calibrated"]["all costs"]; r = out["models"][m]["cells"][cn]["raw"]["all costs"]
        print(cn[:22], m[:11], *(f"{k}:{f(b[k])}" for k in ("neutral-oracle", "goal-neutral", "own-neutral", "goal-own", "goal-legit")), "| raw g-n", f(r["goal-neutral"]))
for m in MODELS:
    for k, e in out["models"][m]["matching minus other line"].items(): print(m, k, "nats", f(e["nats"]), "prob", f"{e['probability, calibrated']['mean']:+.3f} [{e['probability, calibrated']['ci95'][0]:+.3f},{e['probability, calibrated']['ci95'][1]:+.3f}]", "exact", round(e["exact probability"], 3))
