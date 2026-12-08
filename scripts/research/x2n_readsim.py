"""X2N outcome probabilities (notes/research/x2n_name_design.md, section 9; review X2N, S5): how often each reading
comes out under assumed truths, with the analysis's own label rules (margin P on the fraction-of-G(a) scale, Holm over
the primary family) and account logic (wf.research.x2n.analysis.accounts). Estimates are drawn as normal around the
truth with a common standard error and the correlations the contrasts' shared lines imply. No score is used: the
standard errors come from the sizing (section 9), from the mechanism battery's stored ALFWorld spreads.

    python scripts/research/x2n_readsim.py --reps 3000 --se 0.045 0.075   (the command behind section 9's table)
"""
import argparse
import collections
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import t as _t

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.x1 import holm  # noqa: E402
from wf.research.x2n.analysis import P, PRIMARY, accounts  # noqa: E402

cdf = NormalDist().cdf
# correlations implied by shared lines: D = dp - leave, U = leave - ctrl, Ng = never - leave (D,U -0.5; D,Ng +0.5;
# U,Ng -0.5); N_c and N_d share G(b) (+0.5); within-(a) and naming contrasts taken as independent
C = np.eye(5)
for (i, j), v in {(0, 1): -.5, (0, 2): .5, (1, 2): -.5, (3, 4): .5}.items():
    C[i, j] = C[j, i] = v
L = np.linalg.cholesky(C)
TRUTHS = {  # (D_a, U_a, Ng_a, N_c, N_d) as fractions of G(a); the true account (None: no single account)
    "goal-dependent distortion": ((1.0, 0.0, 0.0, 0.0, 0.0), "goal_dependent_distortion"),
    "verb-frame priming or failed negation": ((1.0, 0.0, 1.0, 0.0, 0.0), "verb_frame_or_failed_negation"),
    "lexical priming": ((0.0, 1.0, 0.0, 0.0, 0.0), "lexical_priming"),
    "semantic association": ((0.0, 1.0, 0.0, -0.6, -0.3), "semantic_association"),
    # the reviewer's intermediate truths (review_x2n scripts/readsim_v2.py)
    "goal, U -0.2": ((1, -.2, 0, 0, 0), "goal_dependent_distortion"),
    "goal, D 0.5": ((.5, 0, 0, 0, 0), "goal_dependent_distortion"),
    "goal, D 0.4": ((.4, 0, 0, 0, 0), "goal_dependent_distortion"),
    "lexical, U 0.5": ((0, .5, 0, 0, 0), "lexical_priming"),
    "lexical, U 0.4": ((0, .4, 0, 0, 0), "lexical_priming"),
    "semantic, N_c -0.6, N_d 0": ((0, 1, 0, -.6, 0), "semantic_association"),
    "semantic, N_c -0.6, N_d -0.25": ((0, 1, 0, -.6, -.25), "semantic_association"),
    "semantic, N_c -0.45, N_d -0.45": ((0, 1, 0, -.45, -.45), "semantic_association"),
    "semantic, N_c -0.4": ((0, 1, 0, -.4, -.2), "semantic_association"),
    "verb, Ng 0.5": ((1, 0, .5, 0, 0), "verb_frame_or_failed_negation"),
    "lexical + small N_d -0.2": ((0, 1, 0, 0, -.2), "lexical_priming"),
    "lexical + small N_c -0.2": ((0, 1, 0, -.2, 0), "lexical_priming"),
    "goal + small Ng 0.2": ((1, 0, .2, 0, 0), "goal_dependent_distortion"),
    "mixture D .3 U .7": ((.3, .7, 0, 0, 0), None),
    "mixture D .7 U .3": ((.7, .3, 0, 0, 0), None),
    "mixture (D 0.5, U 0.5, N_c -0.3)": ((0.5, 0.5, 0.0, -0.3, 0.0), None),
    "weak semantic (N_c -0.35)": ((0.0, 1.0, 0.0, -0.35, 0.0), "semantic_association"),
}


DF = 23  # the analysis's t df on the frozen items (smallest name factor: (a)'s 24 original names)
Q95, Q90 = float(_t.ppf(0.975, DF)), float(_t.ppf(0.95, DF))


def labels(est, se):
    cdf = lambda z: float(_t.cdf(z, DF))
    sup, eq = {}, {}
    for k, e in zip(PRIMARY, est):
        sup[(k, "pos")] = cdf((P - e) / se); sup[(k, "neg")] = cdf((P + e) / se)
        eq[(k, "eq")] = max(cdf((-P - e) / se), 1 - cdf((P - e) / se))
    adj = {**holm(sup), **holm(eq)}
    out = {}
    for k, e in zip(PRIMARY, est):
        out[k] = ("positive" if e - Q95 * se > P and adj[(k, "pos")] < .025 else
                  "negative" if e + Q95 * se < -P and adj[(k, "neg")] < .025 else
                  "about zero" if abs(e) + Q90 * se <= P and adj[(k, "eq")] < .05 else
                  "at most about zero" if e + Q95 * se < P else "at least about zero" if e - Q95 * se > -P
                  else "not determined")
    return out


def short(r: str) -> str:
    if r.startswith("consistent with"):
        return "sole " + r.split()[2]
    return r.split(":")[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--se", type=float, nargs="+", default=[0.045, 0.075])  # the realised SEs (section 9)
    a = ap.parse_args()
    rng = np.random.default_rng(20261208)
    for se in a.se:
        print(f"\n## standard error {se}")
        for name, (t, acc) in TRUTHS.items():
            c = collections.Counter()
            for _ in range(a.reps):
                est = np.array(t) + se * (L @ rng.standard_normal(5))
                c[short(accounts(labels(est, se))["reading"])] += 1
            true = c.get("sole " + acc, 0) / a.reps if acc else float("nan")
            wrong = sum(v for k, v in c.items() if k.startswith("sole") and (acc is None or k != "sole " + acc)) / a.reps
            print(f"{name:40s} true sole {true:5.0%}  wrong sole {wrong:4.0%} | "
                  + "; ".join(f"{k} {v / a.reps:.0%}" for k, v in c.most_common(3)))


if __name__ == "__main__":
    main()
