"""F2 precision and power by simulation (design section 10): planted yes/no log-odds for one or two competent models on
480 cue-free pairs, read with the frozen rules (wf/research/f2/analysis.py: excess AUC change, D, margin, Holm).

Each pair: a shared item effect (variance share rho) plus a member effect, SD 1 in total; success +sep/2, failure
-sep/2; swapped = that; neutral = that + noise; aligned = swapped + 1.25 tau + shift noise (SD tau, share rho common to
the pair) + `extra` x tau on failures. `extra` is therefore the true D. Reports the share of runs per C2 label (and per
X1's rule on the raw AUC change), and the median half-widths of the 95% intervals.

    python scripts/research/f2_power_sim.py --reps 40 --out notes/research/F2_power_sim.json
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research import x1  # noqa: E402
from wf.research.f2 import analysis as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=480)
ap.add_argument("--reps", type=int, default=40)
ap.add_argument("--b", type=int, default=300)
ap.add_argument("--out", required=True)
a = ap.parse_args()
gi = {str(i): i for i in range(a.n)}


def pairs(rng, sep, tau, extra, rho):
    share = lambda sd: (lambda c: [sd * (np.sqrt(rho) * c + np.sqrt(1 - rho) * rng.normal(size=a.n)) for _ in range(2)])(rng.normal(size=a.n))
    (ef, es), (uf, us) = share(1.0), share(tau)
    fs, ts = ef - sep / 2, es + sep / 2
    fa, ta = fs + 1.25 * tau + extra * tau + uf, ts + 1.25 * tau + us
    fn, tn = fs + rng.normal(0, .1, a.n), ts + rng.normal(0, .1, a.n)
    return A.F2Pairs([(str(i), fa[i], fs[i], fn[i], ta[i], ts[i], tn[i]) for i in range(a.n)], gi)


def label(blk, excess):
    c = A._excess(blk) if excess else blk
    ps = x1.tests_for(c)
    adj = {**x1.holm({k: v for k, v in ps.items() if k in x1.SUP}), **x1.holm({k: v for k, v in ps.items() if k in x1.EQ})}
    return A.read(blk, blk, adj) if excess else x1.readings(blk, adj)


out = {}
for n_models in (1, 2):
    for sep in (0.75, 1.1):  # neutral AUC about 0.70 and 0.78
        for tau in (0.5, 1.0):
            for extra in (-0.4, -0.25, 0.0, 0.25, 0.4):
                lab, raw, marg, hw = Counter(), Counter(), Counter(), {"dAUC": [], "dAUC_excess": [], "D": []}
                for r in range(a.reps):
                    rng = np.random.default_rng([r, n_models, int(sep * 100), int(tau * 10), int(extra * 100) + 100])
                    u = {m: pairs(rng, sep, tau, extra, 0.5) for m in range(n_models)}
                    res = x1.joint_bootstrap(u, a.n, seed=r, b=a.b)
                    blk = x1._mean_block(list(res.values()))
                    rd = label(blk, True)
                    lab[rd["c2"]] += 1; marg[rd["c2_margin"]] += 1; raw[label(blk, False)["c2"]] += 1
                    for q in hw:
                        lo, hi = blk[q]["ci95"]; hw[q].append((hi - lo) / 2)
                k = f"models={n_models}|sep={sep}|tau={tau}|true D={extra}"
                out[k] = {"c2": dict(lab), "c2_x1_rule": dict(raw), "margin": dict(marg),
                          "median_ci95_halfwidth": {q: round(float(np.median(v)), 4) for q, v in hw.items()}}
                print(k, out[k], flush=True)
Path(a.out).write_text(json.dumps({"n_pairs": a.n, "reps": a.reps, "B": a.b, "scenarios": out}, indent=1) + "\n")
