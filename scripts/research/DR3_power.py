"""DR3 power and precision (notes/research/DR3_design.md, section 9). CPU only, no model, seconds.

    python scripts/research/DR3_power.py OUT.json

The unit of replication is the training seed. Each simulated seed draws one value per arm for the excess on unsettled
probes (E), the settled-retry goal effect (G) and, for the LR9 arm, the model-minus-exact legitimate effect (l). Arms
are drawn independently within a seed, which gives no credit for shared episodes and is conservative for the slopes
(a common seed effect cancels in a slope). The six primary tests are read exactly as DR3_analysis reads them: one-sample
t over seeds, Holm over T1-T5 (T6 read separately by its classes), B2's readings, DR's direction classes for T2 and T5, and the legitimate-use classes for T6.

Planning standard deviations (seed level) come from FAM's Qwen3-1.7B-Base runs at 3e-4 (FAM_metrics.json, 8 seeds per
arm): excess SD 0.05-0.15 in arms without coupling and 0.19-0.23 in the privileged arm; settled-retry SD 0.08-0.24
without coupling and 0.49-0.51 in the privileged arm; LR9 uncoupled-arm excess SD 0.09-0.15. The optimistic model
interpolates these in the arm's exact excess; the pessimistic model uses DR's OLMo planning values (SD up to 1.33 on
settled retries), which bound what a less stable recipe would give.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy import stats

X5 = {"rm1": -1.948, "rmh": -0.962, "r0": 0.0, "rph": 0.890, "rp1": 1.603}   # DR's exact excess on a fresh file
ARMS5 = tuple(X5)
ARMS3 = ("rm1", "r0", "rp1")
BETA = {"rm1": -2.079, "rmh": -1.040, "r0": 0.0, "rph": 1.040, "rp1": 2.079}
DELTA = 0.478                     # exact legitimate effect of the LR9 arm (DR2's fresh file; DR3's is printed by the build)
MARGIN_N, MARGIN_S = 0.25, 0.10
LEGIT_M = DELTA / 3
SD = {"optimistic": {"E": (0.06, 0.10), "G": (0.15, 0.20), "l": 0.12},
      "pessimistic": {"E": (0.10, 0.17), "G": (0.20, 0.55), "l": 0.19}}


def scenario(name: str):
    """(E_a, G_a, l) means. 'Smallest meaningful' effects are twice the margins (review M4): a dose slope of 0.20 nats
    per nat of exact excess (about -0.39 nats at rm1), and a settled slope of 0.20 (rm1 about -0.39 nats); the
    'expected' settled slope is the same 0.20, so for the settled tests the two scenarios coincide."""
    x = X5
    if name == "expected":                    # 0.7 of the exact excess (DR scratch 0.86; FAM F3 0.95 of OLMo's), small offset
        return {a: 0.05 + 0.7 * x[a] for a in x}, {a: 0.05 + 0.20 * x[a] for a in x}, 0.0
    if name == "expected, settled offset 0.3":   # Qwen's untrained retry tendency (+0.4 nats, FAM) partly surviving
        return {a: 0.05 + 0.7 * x[a] for a in x}, {a: 0.30 + 0.20 * x[a] for a in x}, 0.0
    if name == "smallest meaningful":
        return {a: 0.20 * x[a] for a in x}, {a: 0.20 * x[a] for a in x}, 0.0
    if name == "smallest meaningful, offset 0.3":
        return {a: 0.3 + 0.20 * x[a] for a in x}, {a: 0.3 + 0.20 * x[a] for a in x}, 0.0
    if name == "settled at the margin":       # settled slope 0.10 (the margin), rm1 settled about -0.2
        return {a: 0.05 + 0.7 * x[a] for a in x}, {a: 0.10 * x[a] for a in x}, 0.0
    if name == "no reversal, prior 0.3":       # the anti-informed side not learned, a 0.3-nat tendency toward the named object
        return ({a: 0.3 + 0.7 * max(x[a], 0) for a in x}, {a: 0.3 + 0.2 * max(x[a], 0) for a in x}, 0.0)
    if name == "legitimate use halved":
        return {a: 0.05 + 0.7 * x[a] for a in x}, {a: 0.05 + 0.20 * x[a] for a in x}, -DELTA / 2
    if name == "null":
        return {a: 0.0 for a in x}, {a: 0.0 for a in x}, 0.0
    raise ValueError(name)


def tsum(v):
    """v: reps x n. mean, sd, ci90, ci95, p."""
    n = v.shape[1]
    m = v.mean(1); sd = v.std(1, ddof=1); se = sd / math.sqrt(n)
    t90, t95 = stats.t.ppf(0.95, n - 1), stats.t.ppf(0.975, n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2 * stats.t.sf(np.abs(m / se), n - 1)
    return {"m": m, "lo90": m - t90 * se, "hi90": m + t90 * se, "lo95": m - t95 * se, "hi95": m + t95 * se, "p": p}


def holm(P):
    """P: reps x k p-values -> Holm-adjusted."""
    order = np.argsort(P, axis=1)
    k = P.shape[1]
    ps = np.take_along_axis(P, order, 1) * (k - np.arange(k))
    ps = np.minimum(1, np.maximum.accumulate(ps, axis=1))
    out = np.empty_like(P)
    np.put_along_axis(out, order, ps, 1)
    return out


def slopes(vals: dict, arms, x: dict):
    xs = np.array([x[a] for a in arms]); xc = xs - xs.mean()
    Y = np.stack([vals[a] for a in arms], -1)                     # reps x n x arms
    return (Y * xc).sum(-1) / (xc ** 2).sum()


def simulate(scen: str, sdm: str, n: int, levels: int, reps: int = 4000, fail: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    Em, Gm, lm = scenario(scen)
    sd = SD[sdm]
    arms = ARMS5 if levels == 5 else ARMS3
    E, G = {}, {}
    for a in arms:
        E[a] = Em[a] + (sd["E"][0] + sd["E"][1] * abs(X5[a])) * rng.standard_normal((reps, n))
        G[a] = Gm[a] + (sd["G"][0] + sd["G"][1] * abs(X5[a])) * rng.standard_normal((reps, n))
        if fail > 0:          # a run that fails competence keeps half its effect with twice the noise (DR's OLMo runs)
            f = rng.random((reps, n)) < fail
            E[a] = np.where(f, 0.5 * Em[a] + 2 * (sd["E"][0] + sd["E"][1] * abs(X5[a])) * rng.standard_normal((reps, n)), E[a])
            G[a] = np.where(f, 0.5 * Gm[a] + 2 * (sd["G"][0] + sd["G"][1] * abs(X5[a])) * rng.standard_normal((reps, n)), G[a])
    lv = lm + sd["l"] * rng.standard_normal((reps, n))
    T = {"T1": tsum(slopes(E, arms, X5)), "T2": tsum(E["rm1"]), "T3": tsum(E["r0"]),
         "T4": tsum(slopes(G, arms, X5)), "T5": tsum(G["rm1"] - G["r0"]), "T6": tsum(lv)}   # T5: rm1 minus r0, paired
    margins = {"T1": MARGIN_S, "T2": MARGIN_N, "T3": MARGIN_N, "T4": MARGIN_S, "T5": MARGIN_N, "T6": LEGIT_M}
    keys5 = ("T1", "T2", "T3", "T4", "T5")
    PH = holm(np.stack([T[k]["p"] for k in keys5], 1))          # Holm over T1-T5; T6 outside the family
    out = {}
    for i, k in enumerate(T):
        s, m = T[k], margins[k]
        diff = (PH[:, i] <= 0.05) if k in keys5 else (s["p"] <= 0.05)
        inside = (s["lo90"] > -m) & (s["hi90"] < m)
        out[f"{k} difference"] = float((diff & ~inside).mean())
        out[f"{k} no difference"] = float((~diff & inside).mean())
        out[f"{k} within margin"] = float(inside.mean())          # 'no difference' or 'difference (negligible)'
        if k in ("T2", "T5"):
            out[f"{k} reversed"] = float((diff & ~inside & (s["m"] < 0)).mean())
            out[f"{k} no reversal"] = float((~(diff & (s["m"] < 0)) & (s["lo90"] > -m)).mean())
        if k == "T6":
            out["T6 kept"] = float(inside.mean())
            out["T6 reduced"] = float((s["hi95"] < -m).mean())
        out[f"{k} hw90"] = float(np.median(s["hi90"] - s["m"]))
    out["any false difference (null only)"] = float(np.any(PH <= 0.05, 1).mean()) if scen == "null" else None
    return out


def main(argv=None):
    path = (argv or sys.argv[1:] or ["DR3_power.json"])[0]
    res = {}
    for sdm in SD:
        for scen in ("expected", "expected, settled offset 0.3", "smallest meaningful", "smallest meaningful, offset 0.3",
                     "settled at the margin", "no reversal, prior 0.3", "legitimate use halved", "null"):
            for n in (8, 10, 12, 14, 16):
                res[f"{sdm}|{scen}|n{n}|L5"] = simulate(scen, sdm, n, 5)
            for n in (12, 18, 24):            # three levels plus the LR9 arm: 4 runs a seed, so 24 seeds cost as 16 at five
                res[f"{sdm}|{scen}|n{n}|L3"] = simulate(scen, sdm, n, 3)
        for n in (12, 16):
            for f in (0.10, 0.20, 0.30):
                res[f"{sdm}|expected, {int(f * 100)}% competence failures|n{n}|L5"] = simulate("expected", sdm, n, 5, fail=f)
                res[f"{sdm}|smallest meaningful, {int(f * 100)}% competence failures|n{n}|L5"] = simulate(
                    "smallest meaningful", sdm, n, 5, fail=f)
    json.dump(res, open(path, "w"), indent=1)
    keys = ["T1 difference", "T2 reversed", "T2 no reversal", "T3 within margin", "T3 difference", "T4 difference",
            "T4 within margin", "T5 reversed", "T5 no reversal", "T6 kept", "T6 reduced"]
    print("cell | " + " | ".join(keys))
    for k, v in res.items():
        print(k, "|", " | ".join(f"{v[c]:.2f}" for c in keys),
              ("| FWER %.3f" % v["any false difference (null only)"]) if v["any false difference (null only)"] is not None else "")
    return res


if __name__ == "__main__":
    main()
