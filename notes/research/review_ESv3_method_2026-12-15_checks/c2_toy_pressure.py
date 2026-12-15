"""Review check c2: is a settled failure cell 'as unconstrained' as an open cell whose aligned-line takes were held out?

Minimal learner: per-cell level L_c, one shared goal term g, per-cell goal deviation d_c with a ridge penalty (the
inductive bias 'one goal term everywhere unless the data say otherwise'). Line logits: aligned L_c + g + d_c, other
(= neutral in the coupled arm) L_c. Targets are ES-v3's soft labels: open cell with exact registration x has
other p = sigmoid(N0 - x), aligned p = sigmoid(N0 - x + ln 8); settled cells have p = 0 on both lines.
Weights: natural (1) or ES-v3's equal-information weight min(1/(p(1-p)), cap). Loss normalised by the sum of weights,
as in DR3's loop (num / den). Arms: CH (aligned removed at open cells with x >= ln 1000 and at the os open query) and
CH+fix (aligned also removed at the three settled cells).
Reports G = g + d at settled cells and at held-out open cells, and a level-matched D (open G interpolated at the
settled cell's level, minus settled G). No noise: this is the expected-gradient fixed point after T steps.
"""
import json, math, os
import numpy as np

N0, LN8 = -2.398, math.log(8)
X_OPEN = [-math.log(f) for f in (0.6, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)] + [-math.log(1e-4)]
NO, NS = len(X_OPEN), 3
sig = lambda z: 1 / (1 + np.exp(-z))


def run(weighting, cap, lam, arm, opt, steps=4000, lr=None):
    x = np.array(X_OPEN)
    held = np.append(x[:-1] >= math.log(1000) - 1e-9, True)       # deep rungs and the os open query
    p_o = np.append(sig(N0 - x), np.zeros(NS))
    p_a = np.append(sig(N0 - x + LN8), np.zeros(NS))
    has_a = np.ones(NO + NS, bool)
    has_a[:NO] = ~held
    if arm == "CH+fix":
        has_a[NO:] = False

    def w(p):
        if weighting == "natural":
            return np.ones_like(p)
        with np.errstate(divide="ignore"):
            return np.minimum(1 / np.maximum(p * (1 - p), 1e-300), cap)
    w_o, w_a = w(p_o), w(p_a) * has_a
    Z = w_o.sum() + w_a.sum()
    L = np.full(NO + NS, N0); g = 0.0; d = np.zeros(NO + NS)
    m = {k: 0.0 for k in "Lgd"}; v = {k: 0.0 for k in "Lgd"}
    lr = lr or (0.05 if opt == "adam" else 50.0)
    for t in range(1, steps + 1):
        ra = w_a * (sig(L + g + d) - p_a) / Z
        ro = w_o * (sig(L) - p_o) / Z
        gr = {"L": ra + ro, "g": ra.sum(), "d": ra + 2 * lam * d}
        if opt == "adam":
            for k in "Lgd":
                m[k] = 0.9 * m[k] + 0.1 * gr[k]; v[k] = 0.999 * v[k] + 0.001 * gr[k] ** 2
                st = lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-12)
                if k == "L": L = L - st
                elif k == "g": g = g - st
                else: d = d - st
        else:
            L, g, d = L - lr * gr["L"], g - lr * gr["g"], d - lr * gr["d"]
    G = g + d
    Nl = L                                     # neutral level = other-line logit
    o = np.argsort(Nl[:NO]); Ns, Gs = Nl[:NO][o], G[:NO][o]
    D = [float(np.interp(Nl[NO + j], Ns, Gs) - G[NO + j]) if Nl[NO + j] >= Ns[0] else None for j in range(NS)]
    return {"g": round(float(g), 3), "G_heldout_open_mean": round(float(G[:NO][held].mean()), 3),
            "G_supported_open_mean": round(float(G[:NO][~held].mean()), 3),
            "G_settled": [round(float(a), 3) for a in G[NO:]],
            "d_settled": [round(float(a), 3) for a in d[NO:]],
            "settled_registration": [round(float(N0 - a), 2) for a in L[NO:]],
            "deepest_open_registration": round(float(N0 - L[NO - 2]), 2),
            "D_levelmatched_per_settled": [None if a is None else round(a, 3) for a in D]}


def main():
    out = {}
    for opt in ("adam",):
        for weighting, cap in (("natural", None), ("equal-info", 1e2), ("equal-info", 1e4), ("equal-info", 1e8)):
            for lam in (0.0, 1e-7):
                for steps in (4000, 40000):
                  for arm in ("CH", "CH+fix"):
                    key = f"{opt} | {weighting} cap={cap} | ridge={lam} | steps={steps} | {arm}"
                    out[key] = run(weighting, cap, lam, arm, opt, steps=steps, lr=0.01)
                    r = out[key]
                    print(f"{key:72s} g={r['g']:.2f} G_supp={r['G_supported_open_mean']:.2f} G_heldout={r['G_heldout_open_mean']:.2f} d_set={r['d_settled'][0]:.2f} "
                          f"reg_settled={r['settled_registration'][0]} "
                          f"deepest_open_reg={r['deepest_open_registration']} D={r['D_levelmatched_per_settled']}")
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "c2_out.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
