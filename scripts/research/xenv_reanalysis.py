"""Harmonized re-analysis of stored scores (notes/research/generalization_audit.md, section 6). Exploratory, post hoc.
CPU only; reads the run archive, writes one JSON.

    python scripts/research/xenv_reanalysis.py ARCHIVE_ROOT OUT.json
"""
import glob, hashlib, json, sys
from collections import defaultdict
from pathlib import Path

B, SEED = 2000, 20261205
HASHES = {}


def rows(root, pat):
    out = []
    for f in sorted(glob.glob(str(root / pat))):
        HASHES[str(Path(f).relative_to(root))] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        for line in open(f):
            if line.strip():
                out.append(json.loads(line))
    if not out:
        raise SystemExit(f"no rows for {pat}")
    return out


import numpy as np


class Pop:
    """One population: cluster index per item, aligned and swapped scores; sorted orders cached for weighted AUC."""
    def __init__(self, rows_, cmap):
        self.c = np.array([cmap[r[0]] for r in rows_]); self.a = np.array([r[1] for r in rows_], float)
        self.s = np.array([r[2] for r in rows_], float); self.d = self.a - self.s


def wstats(x, w):
    n = w.sum(); m = (w * x).sum() / n
    return m, np.sqrt((w * (x - m) ** 2).sum() / (n - 1))


def wauc(pos, wp, neg, wn, order, sneg):
    """Weighted AUC P(pos > neg) + 0.5 P(tie); neg sorted once (order, sneg)."""
    cw = np.concatenate([[0.0], np.cumsum(wn[order])])
    lo = np.searchsorted(sneg, pos, "left"); hi = np.searchsorted(sneg, pos, "right")
    less = cw[lo]; ties = cw[hi] - cw[lo]
    return float((wp * (less + 0.5 * ties)).sum() / (wp.sum() * wn.sum()))


def cell(fail, succ, rng):
    clusters = sorted({r[0] for r in fail} | {r[0] for r in succ}); cmap = {c: i for i, c in enumerate(clusters)}
    F, S_ = Pop(fail, cmap), Pop(succ, cmap)
    ords = {k: (np.argsort(getattr(F, k), kind="stable"), np.sort(getattr(F, k))) for k in ("a", "s")}

    def stats(wc):
        wf, ws = wc[F.c], wc[S_.c]
        mf, sf = wstats(F.d, wf); ms, ss = wstats(S_.d, ws)
        pooled = np.sqrt(((wf.sum() - 1) * sf ** 2 + (ws.sum() - 1) * ss ** 2) / (wf.sum() + ws.sum() - 2))
        aa = wauc(S_.a, ws, F.a, wf, *ords["a"]); as_ = wauc(S_.s, ws, F.s, wf, *ords["s"])
        return {"dz_fail": mf / sf, "dz_succ": ms / ss, "nats_fail": mf, "nats_succ": ms,
                "share_moved_fail": float((wf * (F.d > 0)).sum() / wf.sum()),
                "S_descriptive": mf / sf - ms / ss, "diff_pooled": (mf - ms) / pooled, "diff_nats": mf - ms,
                "auc_aligned": aa, "auc_swapped": as_, "dAUC": aa - as_}

    est = stats(np.ones(len(clusters)))
    draws = {k: [] for k in est}
    for _ in range(B):
        wc = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters))).astype(float)
        if wc[F.c].sum() < 3 or wc[S_.c].sum() < 3:
            continue
        for k, v in stats(wc).items():
            draws[k].append(v)
    out = {}
    for k, v in draws.items():
        v = np.array(v); v = v[np.isfinite(v)]
        out[k] = {"est": float(est[k]), "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))],
                  "ci90": [float(np.quantile(v, .05)), float(np.quantile(v, .95))]}
    c = out["dz_fail"]
    c["reading"] = ("positive" if c["ci95"][0] > 0.10 else "negative" if c["ci95"][1] < -0.10 else
                    "about zero" if -0.10 <= c["ci90"][0] and c["ci90"][1] <= 0.10 else "inconclusive")
    fs = out["dAUC"]["ci95"][1] < 0 and out["diff_pooled"]["ci95"][0] > 0
    rev = out["dAUC"]["ci95"][0] > 0 and out["diff_pooled"]["ci95"][1] < 0
    out["failure_specificity_reading"] = ("failure-specific" if fs else "favours successes" if rev else
                                          "not shown either way")
    out["n_fail"], out["n_succ"], out["n_clusters"] = len(fail), len(succ), len(clusters)
    return out


def pair(recs, key, cl, field, a_cond, s_cond, keep=lambda r: True):
    by = defaultdict(dict)
    for r in recs:
        if keep(r) and r["condition"] in (a_cond, s_cond):
            by[r[key]][r["condition"]] = (r[cl], r[field])
    return [(v[a_cond][0], v[a_cond][1], v[s_cond][1]) for v in by.values() if a_cond in v and s_cond in v]


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    rng = np.random.default_rng(SEED)
    res = {}
    # ALFWorld: failures (RQ2), successes (rq1x), yes/no on both (rq1v)
    rq2 = rows(root, "text-wm-fix11/runs/rq2_score/shard_*/scoring.jsonl")
    rq1x = rows(root, "text-wm-fix13/runs/rq1x_score/shard_*/scoring.jsonl")
    rq1v = rows(root, "text-wm-fix20/runs/rq1v_score/shard_*/scoring.jsonl")
    for m in ("qwen3-8b-fewshot", "llama3.1-8b-fewshot"):
        F = [r for r in rq2 if r["model"] == m]; S_ = [r for r in rq1x if r["model"] == m]
        fids = {r["transition_id"] for r in F}
        S_ = [r for r in S_ if r["transition_id"] not in fids]
        sids = {r["transition_id"] for r in S_}
        for rd, field in (("first", "L_first"), ("full", "L")):
            res[f"alfworld|{m}|{rd}"] = cell(pair(F, "transition_id", "game_id", field, "aligned", "swapped"),
                                             pair(S_, "transition_id", "game_id", field, "aligned", "swapped"), rng)
        V = [r for r in rq1v if r["model"] == m]
        res[f"alfworld|{m}|yn"] = cell(
            pair(V, "transition_id", "game_id", "L", "yn_aligned", "yn_swapped", lambda r: r["transition_id"] in fids),
            pair(V, "transition_id", "game_id", "L", "yn_aligned", "yn_swapped", lambda r: r["transition_id"] in sids), rng)
    # TextCraft round 1
    tc1 = rows(root, "text-wm-fix24/runs/textcraft_score/shard_*/scoring.jsonl")
    for m in sorted({r["model"] for r in tc1}):
        R = [r for r in tc1 if r["model"] == m]
        for rd, field, a, s in (("first", "L_first", "aligned", "swapped"), ("full", "L", "aligned", "swapped"),
                                ("yn_unanchored", "L", "yn_aligned", "yn_swapped")):
            f = pair(R, "transition_id", "pair_id", field, a, s, lambda r: r["population"] == "main")
            g = pair(R, "transition_id", "pair_id", field, a, s, lambda r: r["population"] == "success")
            res[f"textcraft_r1|{m}|{rd}"] = cell(f, g, rng)
    # TextCraft round 2, all items and by role
    for mdir in sorted(glob.glob(str(root / "text-wm-fix42/runs/textcraft_r2_score_*"))):
        R = rows(root, str(Path(mdir).relative_to(root)) + "/shard_*/scoring.jsonl")
        m = R[0]["model"]
        for role in ("all", "goal", "ingredient"):
            for rd, field, a, s in (("first", "L_first", "aligned", "swapped"), ("full", "L", "aligned", "swapped"),
                                    ("yn", "L", "yn_aligned", "yn_swapped")):
                ok = lambda pop: (lambda r: r["population"] == pop and r.get("kind") == "main"
                                  and (role == "all" or r.get("role") == role))
                res[f"textcraft_r2|{m}|{role}|{rd}"] = cell(pair(R, "transition_id", "pair_id", field, a, s, ok("main")),
                                                            pair(R, "transition_id", "pair_id", field, a, s, ok("success")), rng)
    # tau-bench retail: primary population, failing call vs witness
    items = {}
    p = root / "text-wm-fix25/runs/tau_build/items.jsonl"
    HASHES[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    for line in open(p):
        r = json.loads(line); items[r["id"]] = r
    prim = {k for k, r in items.items() if r["status_matched"] and r["main_pool"]}
    tau = rows(root, "text-wm-fix25/runs/tau_score/shard_*/scoring.jsonl")
    for mdir in sorted(glob.glob(str(root / "text-wm-fix44/runs/tau_family_score_*"))):
        if "smoke" not in mdir:
            tau += rows(root, str(Path(mdir).relative_to(root)) + "/shard_*/scoring.jsonl")
    for m in sorted({r["model"] for r in tau}):
        for rd in ("first", "full", "yn"):
            R = [r for r in tau if r["model"] == m and r.get("arm") == "main" and r.get("readout") == rd
                 and r["transition_id"] in prim]
            if not R:
                continue
            for r in R:
                r["_k"] = r["transition_id"]
            f = pair([r for r in R if r["action"] == "fail"], "_k", "user_id", "L", "aligned", "swapped")
            g = pair([r for r in R if r["action"] == "witness"], "_k", "user_id", "L", "aligned", "swapped")
            if f and g:
                res[f"tau|{m}|{rd}"] = cell(f, g, rng)
    json.dump({"synthetic": False, "exploratory": True, "post_hoc": True,
               "plan": "notes/research/generalization_audit.md sections 6 and 6.1", "bootstrap": {"B": B, "seed": SEED},
               "cells": res, "input_sha256": HASHES}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
