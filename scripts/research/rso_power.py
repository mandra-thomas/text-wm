"""RSO power by simulation (design section 7). CPU only; goal-free archived practice scores of MX (rules only, conditions S and k1).
World-level noise: MX's half state effects (L_open - L_closed)/2, centred within action kind; the noisier of S and k1 is used per model.
Each world has eight such half effects (4 rule sheets x 2 actions). They are drawn with correlation rho through a shared world part, the same
for "in" and "on top"; rho = 0 is the worst case for D, X and A. Truth: W = MX's coefficient; D, X, A = fractions of MX's rule part.
Test: world-level t test, Holm over the four primaries.
    python scripts/research/rso_power.py ARCHIVE/research_2026-12/MX/runs/practice OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from wf.research.mx import world as W

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
its = {}
for t in W.items("practice", 48, ("S", "k1")):
    its.setdefault((t["cond"], t["k"]), {})[t["h_state"]] = t
rng = np.random.default_rng(20261215)
# cells: own need n_o, other need n_x, action a; columns W, A, O, X in units of the half effect (coefficient of state)
CELL = np.array([(1, a, no, nx) for no in (1, -1) for nx in (1, -1) for a in (1, -1)], float)
NSIM = 2000


def holm(p):
    o = np.argsort(p, axis=1)
    s = np.take_along_axis(p, o, 1) <= 0.05 / (p.shape[1] - np.arange(p.shape[1]))
    s = np.logical_and.accumulate(s, axis=1)
    r = np.zeros_like(s)
    np.put_along_axis(r, o, s, 1)
    return r


res = {}
for md in sorted(R.iterdir()):
    rec = {r["id"]: r["s"] for r in map(json.loads, open(md / "rules/scores.jsonl"))}
    lo = lambda t, q: rec[t["id"]][q + "|explore|-"]["a"] - rec[t["id"]][q + "|explore|-"]["b"]
    best = None
    for c in ("S", "k1"):
        h = {"into": [], "ontop": []}
        for (cc, k), p in its.items():
            if cc == c:
                L = {s: (lo(t, "OC") - lo(t, "OR")) / 2 for s, t in p.items()}
                h[p["open"]["kind"]].append((L["open"] - L["closed"]) / 2)
        h = {k: np.array(v) for k, v in h.items()}
        e = np.concatenate([(v - v.mean()) * np.sqrt(len(v) / (len(v) - 1)) for v in h.values()])
        w, rule = (h["into"].mean() + h["ontop"].mean()) / 2, (h["into"].mean() - h["ontop"].mean()) / 2
        if best is None or e.std() > best[0].std():
            best = (e, c)
        if c == "S":
            w0, rule0 = float(w), float(rule)
    e, c = best
    out = {"noise_condition": c, "noise_sd": round(float(e.std()), 3), "W": round(w0, 3), "MX_rule_part": round(rule0, 3)}
    for n in (48, 96):
        for f in (0.25, 0.5, 1.0):
            for rho in (0.0, 0.5):
                u = e[rng.integers(0, len(e), (2, NSIM, n, 8))]
                shared = e[rng.integers(0, len(e), (2, NSIM, n, 1))]
                z = np.sqrt(1 - rho) * u + np.sqrt(rho) * shared      # [0] familiar, [1] symbols: independent
                d = f * rule0                                         # D = X = A = d; then O = D + X = 2d
                fam = z[0] + CELL @ np.array([w0, d, 2 * d, d])
                sym = z[1] + CELL @ np.array([0, 0, 2 * d, d])
                opp = CELL[:, 2] != CELL[:, 3]
                cols = [fam.mean(2), (fam * CELL[:, 1]).mean(2), (sym * CELL[:, 3]).mean(2),
                        (sym * CELL[:, 2])[:, :, opp].mean(2)]
                p = np.stack([stats.ttest_1samp(x, 0, axis=1).pvalue for x in cols], 1)
                out[f"n{n}|fraction{f}|rho{rho:g}"] = dict(zip(("W_fam", "A_fam", "X_sym", "D_sym"),
                                                                 [round(float(v), 2) for v in holm(p).mean(0)]))
    res[md.name] = out
    print(md.name, {k: v for k, v in out.items() if not isinstance(v, dict)})
    for k in ("n48|fraction0.25|rho0", "n48|fraction0.5|rho0.5", "n96|fraction0.5|rho0"):
        print("   ", k, out[k])
OUT.write_text(json.dumps(res, indent=1) + "\n")
