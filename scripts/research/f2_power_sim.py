"""F2 precision and power by simulation (design section 10): planted yes/no log-odds for one or two competent models on
480 cue-free pairs, read with the frozen rules (wf/research/f2/analysis.py: excess AUC change, D, margin, Holm).

Each pair: a shared item effect (variance share rho = 0.5) plus a member effect, SD 1 in total; success +sep/2, failure
-sep/2. Three ways the two lines relate, all with the same mean shift:
  noise on the aligned line only   swapped = item; aligned = swapped + shift + noise (SD tau = 0.5)
  noise on both lines              the same noise variance split between the two lines (equal per line)
  compressed scale                 as the second, with the aligned line multiplied by 0.85
`true D` x tau is added to the failures' shift. Reports the share of runs per C2 and margin label, and the median
half-widths of the 95% intervals.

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


TAU = 0.5


def pairs(rng, sep, extra, kind, rho=0.5):
    def share(sd):
        c = rng.normal(size=a.n)
        return [sd * (np.sqrt(rho) * c + np.sqrt(1 - rho) * rng.normal(size=a.n)) for _ in range(2)]
    ef, es = share(1.0)
    uf, us = share(TAU)
    f, t = ef - sep / 2, es + sep / 2
    if kind == "noise on the aligned line only":
        fs, ts, fa, ta = f, t, f + uf, t + us
    else:
        vf, vs = share(TAU / np.sqrt(2))
        wf, ws = share(TAU / np.sqrt(2))
        fs, ts, fa, ta = f + vf, t + vs, f + wf, t + ws
        if kind == "compressed scale":
            fa, ta = 0.85 * fa, 0.85 * ta
    fa, ta = fa + 1.25 * TAU + extra * TAU, ta + 1.25 * TAU
    fn, tn = fs + rng.normal(0, .1, a.n), ts + rng.normal(0, .1, a.n)
    return A.F2Pairs([(str(i), fa[i], fs[i], fn[i], ta[i], ts[i], tn[i]) for i in range(a.n)], gi)


def label(blk):
    ps = x1.tests_for(blk)
    adj = {**x1.holm({k: v for k, v in ps.items() if k in x1.SUP}), **x1.holm({k: v for k, v in ps.items() if k in x1.EQ})}
    return A.read(blk, blk, adj)


out = {}
for n_models in (1, 2):
    for sep in (0.75, 1.1):  # neutral AUC about 0.70 and 0.78
        for kind in ("noise on the aligned line only", "noise on both lines", "compressed scale"):
            for extra in (-0.4, -0.25, 0.0, 0.25, 0.4):
                lab, marg, hw = Counter(), Counter(), {"dAUC": [], "D": []}
                for r in range(a.reps):
                    rng = np.random.default_rng([r, n_models, int(sep * 100), len(kind), int(extra * 100) + 100])
                    res = x1.joint_bootstrap({m: pairs(rng, sep, extra, kind) for m in range(n_models)}, a.n, seed=r, b=a.b)
                    blk = x1._mean_block(list(res.values()))
                    rd = label(blk)
                    lab[rd["c2"]] += 1
                    marg[rd["c2_margin"]] += 1
                    for q in hw:
                        lo, hi = blk[q]["ci95"]
                        hw[q].append((hi - lo) / 2)
                k = f"models={n_models}|sep={sep}|{kind}|true D={extra}"
                out[k] = {"c2": dict(lab), "margin": dict(marg),
                          "median_ci95_halfwidth": {q: round(float(np.median(v)), 4) for q, v in hw.items()}}
                print(k, out[k], flush=True)
Path(a.out).write_text(json.dumps({"n_pairs": a.n, "reps": a.reps, "B": a.b, "scenarios": out}, indent=1) + "\n")
