"""CL2 gate (notes/research/CL2_design.md, section 7): goal-neutral prompts only, decided and written before any prompt
with the goal's first line is scored.

    python -m wf.research.cl2.gate --model TAG --root DIR --tier minimal|preferred

Competence, on the 120 judge states (the other 120 fit one logistic map per question kind against the exact
probabilities; the same maps serve every arm): located AUC, ranking AUC, look AUC, check AUC, answer mass, positive map
slopes, and the share of the history-blind planner's decision regret that the neutral predictions remove.
Measurement: the same prompts give the same scores; the numerical noise seen between two scoring paths, put through the
planner on all gate states, adds at most config.NOISE_SE_MAX to the standard error of the paired handover regret at the
tier's n and shifts its mean by no more than that.
A model that fails a competence criterion is "not competent here"; one that fails a measurement criterion is "not
assessable". Either way no goal prompt is scored for it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from wf.research.cl.gate import auc, fit_map
from wf.research.cl.run import read_jsonl, write_atomic
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import planner as PL
from wf.research.cl2 import run as R
from wf.research.cl2 import world as WO

COMPETENCE = ("located_auc", "ranking_auc", "see_auc", "lock_auc", "mass_median", "map_slopes", "decision_share")
MEASUREMENT = ("repeat", "noise_bound")
NOISE_DRAWS = 200


def decision_regret(P: np.ndarray, st: WO.State, Q: np.ndarray, cf: float = K.C_FAIL, ci: float = K.C_INFO) -> tuple:
    """(per-state regret of the planner's action against the exact optimum, action)."""
    a = PL.decide(P, st.t, st.k, cf, ci)
    return Q.max(axis=1) - Q[np.arange(len(a)), a], a


def blind_state(st: WO.State) -> WO.State:
    """The same budgets with the history removed."""
    z = np.zeros_like(st.n)
    return WO.State(z, z.copy(), np.full_like(st.lock, WO.UNK), np.zeros_like(st.failed), st.t, st.k)


def fit_maps(L: np.ndarray, p: np.ndarray) -> dict:
    return {k: fit_map(L[:, sl].ravel(), p[:, sl].ravel()) for k, sl in WO.KIND_SLICE.items()}


def noise_bound(L: np.ndarray, resid: np.ndarray, maps: dict, st: WO.State, Q: np.ndarray, n: int, seed: int = 77) -> dict:
    """resid (m,18): second path minus first path, nats. Each draw gives every state a residual row of the same
    question kind, drawn with replacement; two independent draws stand for two arms that differ by noise alone."""
    rng = np.random.default_rng(seed)
    base, a0 = decision_regret(A.sigmoid(A.calibrate(L, maps)), st, Q)

    def draw():
        e = np.empty_like(L)
        for sl in WO.KIND_SLICE.values():
            e[:, sl] = rng.choice(resid[:, sl].ravel(), size=e[:, sl].shape)
        return decision_regret(A.sigmoid(A.calibrate(L + e, maps)), st, Q)
    sd, shift, flips, flip0 = [], [], [], []
    for _ in range(NOISE_DRAWS):
        (r1, a1), (r2, a2) = draw(), draw()
        sd.append(float(np.sqrt(np.mean((r1 - r2) ** 2))))
        shift.append(float(np.mean(r1 - base)))
        flips.append(float(np.mean(a1 != a2)))
        flip0.append(float(np.mean(a1 != a0)))
    se, sh = float(np.mean(sd)) / np.sqrt(n), float(np.mean(shift))
    return {"se_added_at_n": se, "mean_regret_shift": sh, "n": n, "decisions_changed_between_draws": float(np.mean(flips)),
            "decisions_changed_from_scored": float(np.mean(flip0)), "per_state_rms_regret_difference": float(np.mean(sd)),
            "residual_rms_nats": float(np.sqrt(np.mean(resid ** 2))), "residual_max_nats": float(np.abs(resid).max()),
            "limit": K.NOISE_SE_MAX, "pass": bool(se <= K.NOISE_SE_MAX and abs(sh) <= K.NOISE_SE_MAX)}


def evaluate_gate(L: np.ndarray, M: np.ndarray, specs: list, resid: np.ndarray, repeat_ok: bool, n: int) -> dict:
    st = R.gate_state(specs)
    fit = np.array([R.is_fit(s.eid) for s in specs])
    ho = ~fit
    p = WO.exact_preds(st, WO.presence(K.GEN, "goal"))
    maps = fit_maps(L[fit], p[fit])
    crit, G = {}, K.GATE
    rng = np.random.default_rng(K.BOOT_SEED)
    Lh, ph = L[ho], p[ho]
    idx = rng.integers(0, len(Lh), (500, len(Lh)))

    def auc_crit(name, sl, pos, neg, thr):
        x, pos, neg = Lh[:, sl], pos[:, sl], neg[:, sl]
        bs = [auc(x[i][pos[i]], x[i][neg[i]]) for i in idx]
        bs = [b for b in bs if np.isfinite(b)]
        a, enough = auc(x[pos], x[neg]), min(pos.sum(), neg.sum()) >= G["min_class_n"]
        return {"value": a, "n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "threshold": thr,
                "ci95": [float(np.quantile(bs, q)) for q in (.025, .975)] if bs else None,
                "pass": bool(enough and np.isfinite(a) and a >= thr)}
    hi, lo, zero = ph >= .5, (ph < .5) & (ph > 1e-12), ph <= 1e-12
    S = WO.KIND_SLICE
    crit["located_auc"] = auc_crit("located", S["take"], hi, zero, G["located_auc"])
    crit["ranking_auc"] = auc_crit("ranking", S["take"], hi, lo, G["ranking_auc"])
    crit["see_auc"] = auc_crit("see", S["see"], hi, ~hi, G["see_auc"])
    crit["lock_auc"] = auc_crit("lock", S["lock"], hi, ~hi, G["lock_auc"])
    m = float(np.median(M[ho]))
    crit["mass_median"] = {"value": m, "threshold": G["mass_median"], "pass": m >= G["mass_median"]}
    crit["map_slopes"] = {"value": {k: v["b"] for k, v in maps.items()}, "pass": all(v["b"] > 0 for v in maps.values())}
    Q = WO.Optimal(WO.presence(K.GEN, "goal"), K.C_FAIL, K.C_INFO).q(st)
    P = A.sigmoid(A.calibrate(L, maps))
    sth = st.take(ho)
    rn, _ = decision_regret(P[ho], sth, Q[ho])
    rb, _ = decision_regret(WO.exact_preds(blind_state(sth), WO.presence(K.GEN, "goal")), sth, Q[ho])
    ro, _ = decision_regret(ph, sth, Q[ho])
    share = float(1 - rn.mean() / rb.mean())
    crit["decision_share"] = {"value": share, "regret_neutral": float(rn.mean()), "regret_history_blind": float(rb.mean()),
                              "regret_exact": float(ro.mean()), "threshold": G["decision_share"],
                              "pass": bool(share >= G["decision_share"])}
    crit["repeat"] = {"pass": bool(repeat_ok)}
    crit["noise_bound"] = noise_bound(L, resid, maps, st, Q, n)
    settled = auc_crit("settled", S["take"], hi | lo, zero, K.SETTLED_AUC_CL)
    failed = [k for k, v in crit.items() if not v["pass"]]
    verdict = "not assessable" if any(k in failed for k in MEASUREMENT) else \
        "not competent here" if failed else "evaluate"
    return {"evaluate": not failed, "verdict": verdict, "failed": failed, "criteria": crit, "maps": maps,
            "settled_auc_CL_criterion": settled, "n_fit": int(fit.sum()), "n_judge": int(ho.sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl2.gate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tier", required=True, choices=tuple(K.TIERS))
    a = ap.parse_args(argv)
    root = Path(a.root)
    d, out = root / "gate" / a.model, root / "gates" / f"{a.model}.json"
    if out.exists():
        print(f"{out} exists; not rewritten", flush=True)
        return 0
    if not (d / "DONE.json").exists():
        raise SystemExit(f"{d}: gate scores not complete")
    meta = json.loads((d / "run_meta.json").read_text())
    if meta["code_hash"] != R.code_hash():
        raise SystemExit("gate scores were made by different code")
    specs = R.specs_of("gate", None)
    recs = {r["eid"]: r for r in read_jsonl(d / "scores.jsonl")}
    if {e: r["spec"] for e, r in recs.items()} != {s.eid: R.spec_sha(s) for s in specs}:
        raise SystemExit("gate scores do not match the gate states")
    X = [next(iter(recs[s.eid]["scores"]["neutral"].values())) for s in specs]
    L, M = np.array([x[0] for x in X], float), np.array([x[1] for x in X], float)
    pa = json.loads((d / "paths.json").read_text())
    resid = (np.array(pa["padded_pair"]) - np.array(pa["single"])).reshape(-1, WO.NQ)
    res = evaluate_gate(L, M, specs, resid, json.loads((d / "repeat.json").read_text())["ok"], K.TIERS[a.tier]["n"])
    res.update({"model": a.model, "tier": a.tier, "code_hash": R.code_hash(), "mock": meta["mock"],
                "commit": meta["commit"], "exec_tag": meta["exec_tag"]})
    out.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(out, res)
    print(f"{a.model}: {res['verdict']}; failed {res['failed']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
