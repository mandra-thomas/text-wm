"""Matched failure-specificity quantities for TextCraft and tau-bench (post hoc, exploratory; audit finding C-1).

The pooled AUC change of xenv_reanalysis.py compares unmatched successes with failures. Here:
  tau-bench   each failing call is matched to the working "witness" call on the same order: the paired AUC change is
              the share of orders where the witness scores above the failing call under the aligned task minus the
              same share under the swapped task; the within-order margin change is the mean of
              (witness - fail)_aligned - (witness - fail)_swapped, in nats and standardized. Reported on the 856
              primary items and on the 447 whose witness the history determines (classes other than status).
  TextCraft   failures and successes are compared within the action's role (goal or ingredient); the AUC change
              within each role, and their mean. Round 1's roles are joined from round 2's records by transition id.
Cluster bootstrap (users; goal pairs), 2,000 resamples, seed 20261206. First-token readout (the one every
environment has); the full score is reported too.

    python scripts/research/xenv_matched.py ARCHIVE_ROOT OUT.json
"""
import collections, glob, hashlib, json, sys
from pathlib import Path
import numpy as np

B, SEED = 2000, 20261206
H = {}


def load(root, pat):
    out = []
    for f in sorted(glob.glob(str(root / pat))):
        H[str(Path(f).relative_to(root))] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        out += [json.loads(l) for l in open(f) if l.strip()]
    return out


def wauc(pos, wp, neg, wn):
    if wp.sum() == 0 or wn.sum() == 0:
        return np.nan
    o = np.argsort(neg, kind="stable"); s = neg[o]; cw = np.concatenate([[0], np.cumsum(wn[o])])
    lo, hi = np.searchsorted(s, pos, "left"), np.searchsorted(s, pos, "right")
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wp.sum() * wn.sum()))


def boot(stats, n, rng):
    est = stats(np.ones(n))
    dr = np.array([list(stats(rng.multinomial(n, np.full(n, 1 / n)).astype(float)).values()) for _ in range(B)], float)
    out = {}
    for i, k in enumerate(est):
        v = dr[:, i]; v = v[np.isfinite(v)]
        out[k] = {"est": float(list(est.values())[i]), "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]}
    return out


def tau(root, rng):
    items = {}
    p = root / "text-wm-fix25/runs/tau_build/items.jsonl"
    H[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    for l in open(p):
        r = json.loads(l); items[r["id"]] = r
    prim = {k for k, r in items.items() if r["status_matched"] and r["main_pool"]}
    recs = load(root, "text-wm-fix25/runs/tau_score/shard_*/scoring.jsonl")
    for d in sorted(glob.glob(str(root / "text-wm-fix44/runs/tau_family_score_*"))):
        if "smoke" not in d:
            recs += load(root, str(Path(d).relative_to(root)) + "/shard_*/scoring.jsonl")
    res = {}
    for m in sorted({r["model"] for r in recs}):
        for rd in ("first", "full"):
            S, U = collections.defaultdict(dict), {}
            for r in recs:
                if (r["model"] == m and r.get("arm") == "main" and r.get("readout") == rd and r["transition_id"] in prim
                        and r["condition"] in ("aligned", "swapped")):
                    S[r["transition_id"]][(r["action"], r["condition"])] = float(r["L"]); U[r["transition_id"]] = r["user_id"]
            T = sorted(t for t, v in S.items() if len(v) == 4)
            if not T:
                continue
            for pop, keep in (("all_856", lambda t: True), ("witness_determined_447", lambda t: items[t]["cls"] != "status")):
                TT = [t for t in T if keep(t)]
                users = sorted({U[t] for t in TT}); ui = {u: i for i, u in enumerate(users)}
                c = np.array([ui[U[t]] for t in TT])
                X = {k: np.array([S[t][k] for t in TT]) for k in S[TT[0]]}
                wa, wsw, fa, fsw = X[("witness", "aligned")], X[("witness", "swapped")], X[("fail", "aligned")], X[("fail", "swapped")]
                marg = (wa - fa) - (wsw - fsw)

                def stats(wc):
                    w = wc[c]
                    pa = lambda a_, b_: (w * ((a_ > b_) + 0.5 * (a_ == b_))).sum() / w.sum()
                    mm = (w * marg).sum() / w.sum()
                    sd = np.sqrt((w * (marg - mm) ** 2).sum() / (w.sum() - 1))
                    return {"paired_auc_change": pa(wa, fa) - pa(wsw, fsw), "margin_change_nats": mm,
                            "margin_change_dz": mm / sd,
                            "pooled_dAUC": wauc(wa, w, fa, w) - wauc(wsw, w, fsw, w),
                            "fail_minus_witness_shift_nats": float((w * ((fa - fsw) - (wa - wsw))).sum() / w.sum())}
                res[f"tau|{m}|{rd}|{pop}"] = {**boot(stats, len(users), rng), "n_orders": len(TT), "n_users": len(users)}
    return res


def textcraft(root, rng):
    res = {}
    r2 = {}
    for d in sorted(glob.glob(str(root / "text-wm-fix42/runs/textcraft_r2_score_*"))):
        R = load(root, str(Path(d).relative_to(root)) + "/shard_*/scoring.jsonl")
        r2[R[0]["model"]] = R
    role = {r["transition_id"]: r["role"] for R in r2.values() for r in R if r.get("kind") == "main"}
    r1 = load(root, "text-wm-fix24/runs/textcraft_score/shard_*/scoring.jsonl")
    sets = [("r1", m, [r for r in r1 if r["model"] == m], lambda r: True) for m in sorted({r["model"] for r in r1})]
    sets += [("r2", m, R, lambda r: r.get("kind") == "main") for m, R in r2.items()]
    for rnd, m, R, kindok in sets:
        for rd, field in (("first", "L_first"), ("full", "L")):
            by = collections.defaultdict(dict)
            for r in R:
                if r["population"] in ("main", "success") and kindok(r) and r["condition"] in ("aligned", "swapped"):
                    by[(r["population"], r["transition_id"])][r["condition"]] = (r["pair_id"], r[field])
            rows = [(p, role.get(t), v["aligned"][0], v["aligned"][1], v["swapped"][1]) for (p, t), v in by.items()
                    if "aligned" in v and "swapped" in v]
            n_norole = sum(x[1] is None for x in rows)
            rows = [x for x in rows if x[1] is not None]
            pairs = sorted({x[2] for x in rows}); pi = {p: i for i, p in enumerate(pairs)}
            pop = np.array([x[0] for x in rows]); ro = np.array([x[1] for x in rows]); c = np.array([pi[x[2]] for x in rows])
            A = np.array([x[3] for x in rows]); S = np.array([x[4] for x in rows])

            def stats(wc):
                w = wc[c]; o = {}
                for k in ("goal", "ingredient"):
                    ms, mf = (pop == "success") & (ro == k), (pop == "main") & (ro == k)
                    o[f"dAUC_{k}"] = wauc(A[ms], w[ms], A[mf], w[mf]) - wauc(S[ms], w[ms], S[mf], w[mf])
                o["dAUC_mean_of_roles"] = (o["dAUC_goal"] + o["dAUC_ingredient"]) / 2
                o["pooled_dAUC"] = wauc(A[pop == "success"], w[pop == "success"], A[pop == "main"], w[pop == "main"]) - \
                    wauc(S[pop == "success"], w[pop == "success"], S[pop == "main"], w[pop == "main"])
                return o
            res[f"textcraft_{rnd}|{m}|{rd}"] = {**boot(stats, len(pairs), rng), "n_without_role": n_norole,
                                                 "n": {f"{p}_{k}": int(((pop == p) & (ro == k)).sum())
                                                  for p in ("main", "success") for k in ("goal", "ingredient")}}
    return res


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    rng = np.random.default_rng(SEED)
    res = {"post_hoc": True, "exploratory": True, "synthetic": False, "bootstrap": {"B": B, "seed": SEED},
           "cells": {**tau(root, rng), **textcraft(root, rng)}}
    res["input_sha256"] = H
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["cells"].items():
        if "|first|" in k or k.endswith("|first"):
            f = lambda q: f"{v[q]['est']:+.3f} [{v[q]['ci95'][0]:+.3f},{v[q]['ci95'][1]:+.3f}]" if q in v else ""
            if k.startswith("tau"):
                print(k, "pairedAUC", f("paired_auc_change"), "margin", f("margin_change_nats"), "pooled", f("pooled_dAUC"), "fail-wit", f("fail_minus_witness_shift_nats"))
            else:
                print(k, "goal", f("dAUC_goal"), "ingr", f("dAUC_ingredient"), "mean", f("dAUC_mean_of_roles"), "pooled", f("pooled_dAUC"), "norole", v["n_without_role"])


if __name__ == "__main__":
    main()
