"""Outcome probabilities of the revised reading (notes/research/synthetic_tsys_design.md sections 3.7-3.8 and 5.3;
review B1). Adapted from the reviewer's readsim.py; CPU, no model, every input an assumption stated below.

One model. Two blocks (design section 5.1):
  design block       all S skeletons; 2 rule families (familiar, arbitrary) x 2 depths (D0, D2), household names;
                     the design family's contrasts F (arbitrary / familiar) and D (D2 / D0) come from it;
  replication block  the first S_rep skeletons; 2 families x 3 namings (household, made-up, shapes) at D0; the
                     replication contrasts N (made-up / household), U and Dd come from it.
On the common scale (cell SD 1) an item's goal effect G (aligned minus swapped) is
    G = g * aF[f] * aN[n] * aD[d] + u_s + u_sf + u_sn + u_sd + e
with the variance shares of the scenarios below. Two further per-item quantities, on the same items:
    U  = undesirable line minus swapped: mean rhoU * G's mean; error correlated 0.6 with G's (assumed);
    Dd = desire_pair minus undesire_leave: mean rhoDd * G's mean; error SD 1, correlation 0.3 with G's (assumed).
Ratios are estimated as ratios of means (so the denominator's uncertainty is included, review B1). The baseline-
stratified depth ratio (D|b) is not simulated from scores: it is drawn around its true value with 1.5 times the SD of
the unstratified depth ratio (assumed cost of stratifying), correlated 0.7 with it.

Labels per ratio against its reference value r0 (1 for every ratio except Dd's, whose r0 is 0):
    "equal"  the 90% interval lies within r0 +/- 0.25 (two one-sided tests at 5%, Holm over the family's equivalence tests);
    "above"  / "below": the one-sided p against r0 is below 0.025 after Holm over the family's superiority tests;
    otherwise "not determined".
Intervals and p-values use each estimate's TRUE sampling SD from the simulation (best case: a real analysis estimates
it by bootstrap). Families (Holm separately): design family {F, D, D|b}; replication family {N, U, Dd}. C1 gate first
(gatekeeping): the mean of G over all cells must read positive (95% lower bound above 0.10) or nothing is read.

    python scripts/research/syn_readsim.py notes/research/syn_readsim.json [reps]
"""
import collections
import json
import sys

import numpy as np
from scipy.stats import norm

SC = {"moderate": dict(s=.3, f=.1, n=.1, d=.1, e=.4), "low sharing": dict(s=.1, f=.1, n=.1, d=.1, e=.6),
      "high sharing": dict(s=.5, f=.05, n=.05, d=.1, e=.3)}
MARGIN = 0.25
ACC = {  # account -> {contrast: allowed labels}
    "lexical priming": {"N": {"equal"}, "U": {"equal"}, "Dd": {"equal"}, "F": {"equal"}, "D": {"equal"}},
    "semantic association": {"N": {"below"}, "U": {"equal"}, "Dd": {"equal"}, "F": {"equal"}},
    "goal-dependent distortion": {"N": {"equal"}, "U": {"below"}, "Dd": {"above"}, "F": {"equal"}},
    "plausibility": {"F": {"below"}},
    "reasoning budget": {"D": {"above"}, "Db": {"above"}},
    "uncertainty": {"D": {"above"}, "Db": {"equal"}},
}
R0 = {"F": 1, "D": 1, "Db": 1, "N": 1, "U": 1, "Dd": 0}
BASE = dict(F=1, D=1, Db=1, N=1, Nshape=1, U=1, Dd=0)
TRUTHS = {
    "lexical priming": ({}, {"lexical priming"}),
    "semantic association": ({"N": .5, "Nshape": .75}, {"semantic association"}),
    "goal-dependent distortion": ({"U": 0, "Dd": 1}, {"goal-dependent distortion"}),
    "plausibility": ({"F": .5}, {"plausibility"}),
    "reasoning budget": ({"D": 1.6, "Db": 1.6}, {"reasoning budget"}),
    "uncertainty": ({"D": 1.6, "Db": 1.0}, {"uncertainty"}),
    "plausibility + budget": ({"F": .5, "D": 1.6, "Db": 1.6}, {"plausibility", "reasoning budget"}),
    "semantic + distortion": ({"N": .5, "Nshape": .75, "U": 0, "Dd": 1}, {"semantic association", "goal-dependent distortion"}),
}


def simulate(S, g, rho, sc, R, rng, shrink=1.0, S_rep=None):
    """shrink < 1 scales every error by that factor: a claim-set mean over k models whose item effects correlate
    rho_m has error variance (1 + (k - 1) rho_m) / k of one model's (k = 3, rho_m = 0.5: shrink 0.816; assumed)."""
    S_rep = S if S_rep is None else S_rep
    aF, aN, aD = np.array([1, rho["F"]]), np.array([1, rho["N"], rho["Nshape"]]), np.array([1, rho["D"]])
    mu = g * aF[:, None, None] * aN[None, :, None] * aD[None, None, :]          # (family 2, naming 3, depth 2)
    sh = (R, S)
    noise = (rng.normal(0, np.sqrt(sc["s"]), sh)[..., None, None, None]
             + rng.normal(0, np.sqrt(sc["f"]), sh + (2,))[..., :, None, None]
             + rng.normal(0, np.sqrt(sc["n"]), sh + (3,))[..., None, :, None]
             + rng.normal(0, np.sqrt(sc["d"]), sh + (2,))[..., None, None, :])
    e = rng.normal(0, np.sqrt(sc["e"]), sh + (2, 3, 2))
    noise, e = shrink * noise, shrink * e
    G = mu + noise + e
    U = rho["U"] * mu + 0.6 * (noise + e) + shrink * np.sqrt(1 - 0.36) * rng.normal(0, 1, G.shape)
    Dd = rho["Dd"] * mu + 0.3 * (noise + e) + shrink * np.sqrt(1 - 0.09) * rng.normal(0, 1, G.shape)
    des = G[:, :, :, 0, :].mean(axis=1)              # design block: household names, all skeletons -> (R, fam, depth)
    rep = G[:, :S_rep, :, :, 0]                      # replication block: D0, first S_rep skeletons -> (R, S_rep, fam, nam)
    repc = rep.mean(axis=1)                          # (R, fam, nam)
    est = {
        "C1": des.mean(axis=(1, 2)),
        "F": des[:, 1, :].mean(axis=1) / des[:, 0, :].mean(axis=1),
        "D": des[:, :, 1].mean(axis=1) / des[:, :, 0].mean(axis=1),
        "N": repc[:, :, 1].mean(axis=1) / repc[:, :, 0].mean(axis=1),
        "U": U[:, :S_rep, :, :, 0].mean(axis=(1, 2, 3)) / rep.mean(axis=(1, 2, 3)),
        "Dd": Dd[:, :S_rep, :, :, 0].mean(axis=(1, 2, 3)) / rep.mean(axis=(1, 2, 3)),
    }
    sdD = est["D"].std()
    z = rng.normal(0, 1, R)
    est["Db"] = rho["Db"] + 1.5 * sdD * (0.7 * (est["D"] - est["D"].mean()) / sdD + np.sqrt(1 - .49) * z)
    return est


def holm(ps):
    order = np.argsort(ps, axis=0)
    m = ps.shape[0]
    adj = np.empty_like(ps)
    for r in range(ps.shape[1]):
        run = 0.0
        for i, k in enumerate(order[:, r]):
            run = max(run, min(1.0, (m - i) * ps[k, r]))
            adj[k, r] = run
    return adj


def labels(est, sds, keys):
    """Holm over superiority (two directions per contrast) and over equivalence, within a family."""
    sup, eq = [], []
    for k in keys:
        x, s, r0 = est[k], sds[k], R0[k]
        sup += [1 - norm.cdf((x - r0) / s), norm.cdf((x - r0) / s)]                # above, below
        eq.append(np.maximum(1 - norm.cdf((x - (r0 - MARGIN)) / s), norm.cdf((x - (r0 + MARGIN)) / s)))
    sup, eq = holm(np.array(sup)), holm(np.array(eq))
    out = {}
    for i, k in enumerate(keys):
        lab = np.full(len(est[k]), "nd", dtype=object)
        lab[sup[2 * i] < 0.025] = "above"
        lab[sup[2 * i + 1] < 0.025] = "below"
        lab[eq[i] < 0.05] = "equal"                         # equivalence first: a change inside the margin is "equal"
        out[k] = lab
    return out


def outcome(lab, i):
    st = {}
    for a, pred in ACC.items():
        s = []
        for k, ok in pred.items():
            l = lab[k][i]
            s.append("con" if l in ok else "und" if l == "nd" else "contra")
        st[a] = "contra" if "contra" in s else "con" if all(x == "con" for x in s) else "und"
    con = [a for a in ACC if st[a] == "con"]
    others = [a for a in ACC if a not in con]
    if len(con) >= 2:
        keys = [set(ACC[a]) for a in con]
        disjoint = all(not (keys[x] & keys[y]) for x in range(len(con)) for y in range(x + 1, len(con)))
        tag = "jointly consistent" if disjoint else "not separated"
        return (tag, frozenset(con), all(st[a] == "contra" for a in others))
    if len(con) == 1:
        return ("sole" if all(st[a] == "contra" for a in others) else "consistent", frozenset(con), None)
    return ("no single account" if all(v == "contra" for v in st.values()) else "undecided", frozenset(), None)


def run(S, g, scn, R, rng, shrink=1.0, S_rep=None):
    res = {}
    for tname, (over, true_set) in TRUTHS.items():
        rho = dict(BASE, **over)
        est = simulate(S, g, rho, SC[scn], R, rng, shrink, S_rep)
        sds = {k: est[k].std() for k in est}
        lab = {**labels(est, sds, ["F", "D", "Db"]), **labels(est, sds, ["N", "U", "Dd"])}
        c1_ok = est["C1"] - 1.96 * sds["C1"] > 0.10
        tally = collections.Counter()
        for i in range(R):
            if not c1_ok[i]:
                tally["C1 gate not passed"] += 1
                continue
            tag, accs, _ = outcome(lab, i)
            if accs == frozenset(true_set) and tag in ("sole", "jointly consistent"):
                tally["right: sole or jointly consistent"] += 1
            elif accs == frozenset(true_set) and tag in ("consistent",):
                tally["right, others not all excluded"] += 1
            elif accs and accs <= frozenset(true_set):
                tally["part of the truth only"] += 1
            elif accs and not accs <= frozenset(true_set):
                tally["WRONG account read consistent"] += 1
            else:
                tally[tag] += 1
        lab_share = {k: {l: round(float(np.mean(lab[k][c1_ok] == l)) * float(np.mean(c1_ok)), 3)
                         for l in ("equal", "above", "below", "nd")} for k in lab}
        res[tname] = {"ratio_sd": {k: round(float(v), 3) for k, v in sds.items() if k != "C1"},
                      "label_shares_after_C1_gate": lab_share,
                      "outcomes": {k: round(v / R, 3) for k, v in tally.most_common()}}
    return res


def null_c1(S, scn, R, rng):
    est = simulate(S, 0.0, dict(BASE), SC[scn], R, rng)
    sd = est["C1"].std()
    return {"C1 read positive under a true null (false positive)": float(np.mean(est["C1"] - 1.96 * sd > 0.10)),
            "C1 read about zero (90% within 0.10)": float(np.mean(np.abs(est["C1"]) + 1.645 * sd < 0.10))}


def main(out, R=2000):
    rng = np.random.default_rng(20261208)
    res = {"assumptions": __doc__, "reps": R, "runs": {}}
    grid = [(135, 90), (180, 90), (270, 135), (270, 180), (360, 180)]
    for S, Sr in grid:
        for g in (0.4, 0.8):
            key = f"S={S}, S_rep={Sr}, reference effect {g}, one model, moderate"
            res["runs"][key] = run(S, g, "moderate", R, rng, S_rep=Sr)
            print(key, flush=True)
    for S, Sr in ((180, 90), (270, 180)):
        for g in (0.4, 0.8):
            key = f"S={S}, S_rep={Sr}, reference effect {g}, claim set of 3 models, moderate"
            res["runs"][key] = run(S, g, "moderate", R, rng, shrink=np.sqrt(2 / 3), S_rep=Sr)
            print(key, flush=True)
    for scn in ("low sharing", "high sharing"):
        key = f"S=270, S_rep=180, reference effect 0.8, one model, {scn}"
        res["runs"][key] = run(270, 0.8, scn, R, rng, S_rep=180)
    res["null_c1"] = {f"S={S}": null_c1(S, "moderate", R, rng) for S in (135, 270)}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
