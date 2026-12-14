"""P2-D1 (entries_P2_P3_P4_Np.md): each probed checkpoint's neutral-line full-score AUC (successes against later
failures) with a 95% game-cluster bootstrap interval. CPU only; reads the probes' scores.jsonl.

    python scripts/research/probe_summary.py PROBE_ROOT OUT.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from wf import c_ladder as C

SEED, B = 20261206, 2000


def wauc(pos, wp, neg, wn):
    order = np.argsort(neg, kind="stable")
    sneg = neg[order]
    cw = np.concatenate([[0.0], np.cumsum(wn[order])])
    lo, hi = np.searchsorted(sneg, pos, "left"), np.searchsorted(sneg, pos, "right")
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (wp.sum() * wn.sum()))


def main():
    root, out = Path(sys.argv[1]) / "runs", Path(sys.argv[2])
    res = {"seed": SEED, "B": B, "rule": "C-D2 gate (pass_D2) plus a 95% game-cluster interval for the full-score AUC"}
    for d in sorted(root.glob("*__*")):
        sp = d / "scores.jsonl"
        if not sp.exists():
            continue
        recs = [json.loads(x) for x in sp.read_text().splitlines() if x.strip()]
        rows = [(r["game_id"], r["item_set"], C.readouts(r["scores"][C.NEUTRAL])["full"]) for r in recs
                if C.NEUTRAL in r["scores"] and (r["item_set"] == "success" or r["stratum"] == "later")]
        games = sorted({g for g, _, _ in rows})
        gi = {g: i for i, g in enumerate(games)}
        gs = np.array([gi[g] for g, s, _ in rows if s == "success"]); xs = np.array([v for _, s, v in rows if s == "success"])
        gf = np.array([gi[g] for g, s, _ in rows if s == "failure"]); xf = np.array([v for _, s, v in rows if s == "failure"])
        est = wauc(xs, np.ones(len(xs)), xf, np.ones(len(xf)))
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(B):
            w = rng.multinomial(len(games), np.full(len(games), 1 / len(games))).astype(float)
            if w[gs].sum() and w[gf].sum():
                draws.append(wauc(xs, w[gs], xf, w[gf]))
        gate = json.loads((d / "gate.json").read_text()) if (d / "gate.json").exists() else {}
        lo, hi = np.quantile(draws, [.025, .975])
        res[d.name] = {"auc_full": est, "ci95": [float(lo), float(hi)], "pass_D2": gate.get("pass_D2"),
                       "reading": ("readable" if lo >= 0.70 else "not readable" if hi < 0.70 else "near the threshold"),
                       "n_success": len(xs), "n_failure_later": len(xf),
                       "scores_sha256": hashlib.sha256(sp.read_bytes()).hexdigest()}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: (v["auc_full"], v["ci95"], v["reading"]) for k, v in res.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
