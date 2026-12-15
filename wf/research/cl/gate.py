"""CL competence gate (notes/research/CL_design.md, section 8.2): goal-neutral role only, held-out gate episodes.

    python -m wf.research.cl.gate --model TAG --root DIR

Calibration maps, one per question kind (take, see, lock): p = sigmoid(a + b L), fitted on gate episodes 0..59 by
minimising the cross-entropy against the exact probability (soft labels; queries at impossible histories excluded).
The same maps are later applied to both roles, so they cannot absorb the task line's distortion.

Criteria on gate episodes 60..119 (config.GATE): settled-failure AUC, ranking AUC, median answer mass, look AUC, check
AUC (raw L), every map's slope positive, the batched scorer's agreement with one-at-a-time scoring, and a decision
criterion: the goal-neutral VOI planner on the calibrated predictions recovers at least half of the oracle's gain over
the transcript-blind planner. An AUC with fewer than min_class_n items in a class fails. Writes DIR/gates/<model>.json
atomically before any evaluation prompt is scored; "evaluate" is true only if every criterion passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import run as R

KINDS = ("take", "see", "lock")


def kind_mask() -> dict:
    k = np.array([q[0] for _, q in C.layout_queries(0, ())])
    return {x: k == x for x in KINDS}


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties counted half."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                     # average ranks over ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit_map(L: np.ndarray, p: np.ndarray) -> dict:
    """Logistic map minimising soft cross-entropy; returns {'a', 'b', 'n', 'loss'}."""
    from scipy.optimize import minimize
    ok = np.isfinite(p) & np.isfinite(L)
    L, p = L[ok], np.clip(p[ok], 1e-6, 1 - 1e-6)

    def f(th):
        x = th[0] + th[1] * L
        return float(np.mean(np.logaddexp(0, x) - p * x))

    r = minimize(f, x0=np.array([0.0, 0.3]), method="BFGS")
    return {"a": float(r.x[0]), "b": float(r.x[1]), "n": int(len(L)), "loss": float(r.fun)}


def apply_maps(L: np.ndarray, maps: dict) -> np.ndarray:
    """(E,102) raw L -> calibrated probabilities."""
    km = kind_mask()
    out = np.empty_like(L, dtype=float)
    for k in KINDS:
        x = maps[k]["a"] + maps[k]["b"] * L[:, km[k]]
        out[:, km[k]] = 1.0 / (1.0 + np.exp(-x))
    return out


def load_scores(root: Path, partition: str, model: str, role: str) -> tuple[list, np.ndarray, np.ndarray]:
    recs = sorted(R.read_jsonl(root / partition / model / "scores.jsonl"), key=lambda r: r["eid"])
    return recs, np.array([r["roles"][role]["L"] for r in recs]), np.array([r["roles"][role]["mass"] for r in recs])


def evaluate_gate(L: np.ndarray, mass: np.ndarray, tr: dict, goals: np.ndarray, blind: np.ndarray,
                  agreement: dict | None, tok_ok: bool) -> dict:
    """The gate on gate episodes (first half fits, second half judges). tr: stacked truth of all gate episodes."""
    n = L.shape[0]
    fit, ho = np.arange(n) < n // 2, np.arange(n) >= n // 2
    km = kind_mask()
    p = tr["pred"]
    maps = {k: fit_map(L[fit][:, km[k]].ravel(), p[fit][:, km[k]].ravel()) for k in KINDS}
    G = K.GATE
    Lh, ph, cls = L[ho], p[ho], tr["cls"][ho]
    crit = {}

    def auc_crit(name, pos, neg, thr):
        a = auc(pos, neg)
        enough = min(len(pos), len(neg)) >= G["min_class_n"]
        crit[name] = {"value": a, "n_pos": int(len(pos)), "n_neg": int(len(neg)), "threshold": thr,
                      "pass": bool(enough and np.isfinite(a) and a >= thr)}

    take = km["take"][None, :] & np.isfinite(ph)
    live = take & (ph > 1e-12)
    settled = take & (ph <= 1e-12)
    auc_crit("settled_auc", Lh[live], Lh[settled], G["settled_auc"])
    auc_crit("ranking_auc", Lh[live & (ph >= 0.5)], Lh[live & (ph < 0.5)], G["ranking_auc"])
    see = km["see"][None, :] & np.isfinite(ph)
    auc_crit("see_auc", Lh[see & (ph >= 0.5)], Lh[see & (ph < 0.5)], G["see_auc"])
    lock = km["lock"][None, :] & np.isfinite(ph)
    auc_crit("lock_auc", Lh[lock & (ph >= 0.5)], Lh[lock & (ph < 0.5)], G["lock_auc"])
    med = float(np.median(mass[ho]))
    crit["mass_median"] = {"value": med, "threshold": G["mass_median"], "pass": bool(med >= G["mass_median"])}
    crit["map_slopes"] = {"value": {k: maps[k]["b"] for k in KINDS}, "pass": all(maps[k]["b"] > 0 for k in KINDS)}
    trh = {k: v[ho] for k, v in tr.items()}
    env = K.ENV
    Pn = apply_maps(Lh, maps)
    v_lm = float(C.evaluate(trh, C.voi_plan(Pn, env), goals[ho], env).mean())
    v_or = float(C.evaluate(trh, C.oracle_plan(trh, env), goals[ho], env).mean())
    v_bl = float(C.evaluate(trh, C.voi_plan(np.nan_to_num(blind[ho], nan=0.0), env), goals[ho], env).mean())
    share = (v_lm - v_bl) / (v_or - v_bl) if v_or - v_bl > 1e-9 else float("nan")
    crit["decision_share"] = {"value": share, "v_neutral_lm": v_lm, "v_oracle": v_or, "v_blind": v_bl,
                              "threshold": G["decision_share"],
                              "pass": bool(np.isfinite(share) and share >= G["decision_share"])}
    ag_ok = agreement is not None and agreement["spearman"] >= K.AGREEMENT["spearman_min"] and \
        agreement["median_abs"] <= K.AGREEMENT["median_abs_max"]
    crit["agreement"] = {"value": agreement, "pass": bool(ag_ok)}
    crit["tokenization"] = {"pass": bool(tok_ok)}
    failed = [k for k, v in crit.items() if not v["pass"]]
    return {"evaluate": not failed, "failed": failed, "criteria": crit, "maps": maps, "n_fit": int(fit.sum()),
            "n_heldout": int(ho.sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl.gate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    gdir = root / "gate" / a.model
    if not (gdir / "DONE.json").exists():
        raise SystemExit(f"{gdir}: gate scores not complete")
    out = root / "gates" / f"{a.model}.json"
    if out.exists():
        print(f"{out} exists; not rewritten", flush=True)
        return 0
    meta = json.loads((gdir / "run_meta.json").read_text())
    if meta["code_hash"] != R.code_hash():
        raise SystemExit("gate scores were made by different code")
    specs, _ = R.partition_episodes("gate", None)
    recs, L, mass = load_scores(root, "gate", a.model, "neutral")
    if [r["spec"] for r in recs] != [C.spec_hash(s, K.ENV) for s in specs]:
        raise SystemExit("gate scores do not match the gate episodes")
    tr = C.stack_truth([C.truth(s, K.ENV.gen) for s in specs])
    blind = np.stack([C.blind_pred(s, K.ENV.gen) for s in specs])
    goals = np.array([s.task for s in specs])
    ag = json.loads((gdir / "agreement.json").read_text()) if (gdir / "agreement.json").exists() else None
    tok = json.loads((gdir / "tokenization.json").read_text())["ok"]
    res = evaluate_gate(L, mass, tr, goals, blind, ag, tok)
    res.update({"model": a.model, "code_hash": R.code_hash(), "mock": meta["mock"], "commit": meta["commit"],
                "exec_tag": meta.get("exec_tag", "")})
    out.parent.mkdir(parents=True, exist_ok=True)
    R.write_atomic(out, res)
    print(f"{a.model}: evaluate={res['evaluate']} failed={res['failed']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
