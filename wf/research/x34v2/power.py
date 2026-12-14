"""Power by simulation for X34 v2 tests T1-T3 in BabyAI (DRAFT, 2026-12-14; not frozen).

Scale: standardized, as in wf.research.x34v2.analysis (design §6.2):
  T1  d_S = mean(delta_S) / sd(delta_S) on v1's settled failures, margin 0.10;
  T2  d_U = mean(delta_U) / sd(delta_U) on uncertain items, margin 0.10;
  T3  (mean delta_U - mean delta_N0) / pooled sd over U and N0, margin 0.10.
Units: every planted mean is in units of sd(delta_N0) = 1; sd(delta_S) = 1; sd(delta_U) = R (the SD ratio, unknown:
R in {0.5, 1, 2} is the stated assumption range). The planted effects are fixed a priori (0, 0.2, 0.3, 0.5 and a
reversal); none was chosen from any earlier effect size. Under the standardized scale a model's per-item SD in nats
cancels, so the committed per-model SDs (below) do not enter the simulation; they are kept as the record of why a nats
margin would not serve every model.

Fast path: one item per world per class (as the builder gives), independent classes, normal-theory intervals and the
same reading rules as the analysis: T1 is read alone (its label is v1's, in v1's family), Holm runs over T2 and T3.
N0 has 84% as many items as U (the final dry build's 252 of 300); T3 uses the matched U only (the same 84%). A heavy-tailed
variant draws every shift from a t distribution with 3 degrees of freedom scaled to the same SD. Each cell also
reports the TRUE value of T2 and T3 on their own scales (true_T2, true_T3), since planted means are in N0-SD units
(method review M11). `bootstrap_check` re-reads a subsample of
replications with the analysis's own world-clustered bootstrap (wf.research.x34v2.analysis.analyse_model) and reports
how often the two label sets agree.

Committed per-item SDs of the goal shift (nats; mean shift / standardized effect), variance calibration only:
  X2 TextWorld (research/X2-textworld, notes/research/X2_analysis/metrics.json, completing-role C1, yn):
    Llama-3.1-8B 0.95, Mistral-7B 1.48, OLMo-2-7B 0.79, Qwen3-8B 4.89.
  X1 ALFWorld (research/X-items, notes/research/X1_analysis/metrics.json, cells/vs_failure/yn):
    Llama-3.1-8B 2.02, Mistral-7B 1.97, OLMo-2-7B 0.71, Qwen3-8B 2.55.
"""
from __future__ import annotations

import json
import math
import sys
import zlib

import numpy as np
from scipy.stats import norm

X2_SD_NATS = {"llama3.1-8b": 0.95, "mistral-7b-v0.3": 1.48, "olmo2-7b-instruct": 0.79, "qwen3-8b": 4.89}
X1_SD_NATS = {"llama3.1-8b": 2.02, "mistral-7b-v0.3": 1.97, "olmo2-7b-instruct": 0.71, "qwen3-8b": 2.55}
MARGIN = 0.10
SD_RATIOS = (0.5, 1.0, 2.0)
SCENARIOS = {  # (mean delta_S, mean delta_U, mean delta_N0), units of sd(delta_N0)
    "null": (0.0, 0.0, 0.0),
    "settled only": (0.3, 0.0, 0.0),
    "uniform shift, no interaction": (0.3, 0.3, 0.3),
    "account, small": (0.3, 0.5, 0.3),
    "account, medium": (0.3, 0.6, 0.2),
    "account, large": (0.5, 1.0, 0.3),
    "uncertain only": (0.0, 0.3, 0.0),
    "reversal on uncertain": (0.3, -0.3, 0.3),
}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m, adj, run = len(p), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


N0_SHARE = 0.84


def readings(s: np.ndarray, u: np.ndarray, n0: np.ndarray, margin: float = MARGIN) -> dict:
    """Normal-theory version of the analysis's readings (T3 on the first len(n0) U items, the matched ones)."""
    est = {}
    for k, x in (("T1", s), ("T2", u)):
        n, d = len(x), x.mean() / x.std(ddof=1)
        est[k] = (d, math.sqrt(1 / n + d * d / (2 * n)))
    um = u[: len(n0)]
    nu, nn = len(um), len(n0)
    sp = math.sqrt(((nu - 1) * um.var(ddof=1) + (nn - 1) * n0.var(ddof=1)) / (nu + nn - 2))
    g = (um.mean() - n0.mean()) / sp
    est["T3"] = (g, math.sqrt(1 / nu + 1 / nn + g * g / (2 * (nu + nn))))
    p_pos = {k: float(norm.sf((e - margin) / se)) for k, (e, se) in est.items()}
    adj = dict(zip(("T2", "T3"), holm([p_pos["T2"], p_pos["T3"]])))
    adj["T1"] = p_pos["T1"]
    out = {}
    for k, (e, se) in est.items():
        pa = adj[k]
        if pa < 0.025:
            lab = "positive"
        elif e + 1.96 * se < -margin:
            lab = "negative"
        elif e - 1.645 * se > -margin and e + 1.645 * se < margin:
            lab = "about zero"
        else:
            lab = "not determined"
        out[k] = {"estimate": e, "se": se, "label": lab}
    return out


def _noise(rng, sd: float, k: int, heavy: bool):
    if heavy:
        return rng.standard_t(3, k) * sd / math.sqrt(3.0)  # t(3) has variance 3
    return rng.normal(0.0, sd, k)


def draw(rng, n: int, eff: tuple[float, float, float], ratio: float, heavy: bool = False):
    ms, mu, m0 = eff
    n0 = int(round(N0_SHARE * n))
    return ms + _noise(rng, 1.0, n, heavy), mu + _noise(rng, ratio, n, heavy), m0 + _noise(rng, 1.0, n0, heavy)


def true_values(eff: tuple[float, float, float], ratio: float) -> dict:
    ms, mu, m0 = eff
    return {"true_T2": mu / ratio, "true_T3": (mu - m0) / math.sqrt((ratio ** 2 + 1) / 2)}


def simulate(n: int, eff: tuple[float, float, float], ratio: float = 1.0, reps: int = 1000, seed: int = 0,
             heavy: bool = False) -> dict:
    """Share of replications giving each label per test; n items (= worlds) per class."""
    rng = np.random.default_rng(seed)
    counts = {t: {} for t in ("T1", "T2", "T3")}
    for _ in range(reps):
        r = readings(*draw(rng, n, eff, ratio, heavy))
        for t, v in r.items():
            counts[t][v["label"]] = counts[t].get(v["label"], 0) + 1
    return {t: {k: c / reps for k, c in sorted(d.items())} for t, d in counts.items()}


def bootstrap_check(n: int, eff: tuple[float, float, float], ratio: float = 1.0, reps: int = 20, b: int = 300,
                    seed: int = 0) -> dict:
    """Agreement of the fast normal-theory labels with the analysis's world-clustered bootstrap labels."""
    from wf.research.x34v2 import analysis as A

    rng = np.random.default_rng(seed)
    agree = {t: 0 for t in ("T2", "T3")}
    for rep in range(reps):
        s, u, n0 = draw(rng, n, eff, ratio)
        fast = readings(s, u, n0)
        items, rows = [], []
        for cls, xs, base in (("mfail", s, -3.0), ("u", u, -1.5), ("n0", n0, -3.0),
                              ("i1", np.zeros(n), 3.0), ("i0", np.zeros(n), -3.0)):
            for i, d in enumerate(xs):
                tid = f"{cls}{i}"
                items.append({"id": tid, "item_set": cls, "game_id": f"{cls}/{i}", "reference_p": 0.08,
                              **({"n0_matched": i < len(n0)} if cls == "u" else {})})
                for arm, L in (("aligned", base + d / 2), ("swapped", base - d / 2), ("absent", base)):
                    rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": float(L), "first_mass": 0.9})
        res = A.analyse_model(items, rows, b=b, seed=seed + rep, cue_auc_i1_i0=0.6, cue_auc_u_n0=0.6)
        for t in agree:
            agree[t] += res["tests"][t]["label"] == fast[t]["label"]
    return {t: a / reps for t, a in agree.items()}


def grid(reps: int = 1000) -> dict:
    out = {}
    for n in (300, 600):
        for name, eff in SCENARIOS.items():
            for ratio in SD_RATIOS:
                for heavy in (False, True):
                    key = f"n={n}|{name}|S,U,N0={eff}|sdU/sdN0={ratio}|{'t3' if heavy else 'normal'}"
                    out[key] = {**simulate(n, eff, ratio, reps=reps, seed=zlib.crc32(key.encode()), heavy=heavy),
                                **true_values(eff, ratio)}
    return out


# ---------------- T3 design and sample-size study (X34v2_T3_power.md; 2026-12-14) ----------------
#
# Two N0 designs (wf.research.x34v2.items.build, n0_design):
#   "key-matched"  N0 from other worlds, matched to U on (recorded steps, tail actions); a share F_KEY of U is matched.
#                  U and N0 shifts are independent (rho = 0).
#   "paired"       each matched U item's N0 partner has the same world, recorded log, X, Y and Z and a different tail;
#                  a share f of U is matched (measured by dry builds). The pair's shifts correlate with rho, unknown:
#                  committed X1/X2 twin pairs (same history and task lines, different deciding fact) give rho from
#                  about 0 to 0.86 by model and cell (X34v2_T3_power.md §2.3), so rho in {0, 0.25, 0.5, 0.75}.
# T3's estimand and estimator are unchanged: (mean delta over matched U - mean delta over N0) / pooled within-class SD.
# Only its sampling variance changes with pairing; the analysis's world-clustered bootstrap captures that, because a
# pair shares its world (game_id). T2 is unchanged: all U items, mean / SD.
# Holm over {T2, T3} as in the analysis (m = 2).

RHOS = (0.0, 0.25, 0.5, 0.75)
# Matched shares measured by dry builds (no model): key-matched 258 of 300 (dry_build_report.json); paired with the
# full match key balanced 106 of 300, with the tail only balanced 121 of 300 (paired_dry_build_report.json).
F_KEY, F_PAIRED, F_PAIRED_TAIL = 0.86, 0.353, 0.403
N_U_GRID = (600, 1200, 2000)
T3_SCENARIOS = {k: SCENARIOS[k] for k in ("null", "uniform shift, no interaction", "account, small",
                                           "account, medium", "account, large", "reversal on uncertain")}


def _pair_noise(rng, reps: int, n: int, sd_u: float, sd_0: float, rho: float, heavy: bool):
    z1 = rng.standard_normal((reps, n))
    z2 = rho * z1 + math.sqrt(max(0.0, 1 - rho * rho)) * rng.standard_normal((reps, n))
    if heavy:  # t with 3 degrees of freedom, scaled to unit variance: one chi-square per pair when the pair is
        # correlated (a bivariate t), independent ones when rho = 0 (review nit: otherwise dependent though uncorrelated)
        s1 = np.sqrt(rng.chisquare(3, (reps, n)) / 3.0) * math.sqrt(3.0)
        s2 = s1 if rho != 0 else np.sqrt(rng.chisquare(3, (reps, n)) / 3.0) * math.sqrt(3.0)
        z1, z2 = z1 / s1, z2 / s2
    return sd_u * z1, sd_0 * z2


def _labels(est, se, p_adj, margin=MARGIN):
    lab = np.full(est.shape, "not determined", dtype=object)
    zero = (est - 1.645 * se > -margin) & (est + 1.645 * se < margin)
    lab[zero] = "about zero"
    lab[est + 1.96 * se < -margin] = "negative"
    lab[p_adj < 0.025] = "positive"
    return lab


def simulate_t3(n_u: int, eff: tuple[float, float, float], ratio: float = 1.0, rho: float = 0.0,
                design: str = "paired", f_match: float = 0.86, reps: int = 1000, seed: int = 0,
                heavy: bool = False) -> dict:
    """Label shares of T2 and T3 (Holm over both) for n_u U items, of which round(f_match * n_u) are matched; N0 has as
    many items as matched U. design "paired": matched U and N0 shifts correlate with rho (pairs share a world);
    "key-matched": independent (rho is ignored). Vectorized over replications; normal-theory intervals as `readings`."""
    _, mu, m0 = eff
    rng = np.random.default_rng(seed)
    nm = int(round(f_match * n_u))
    r_eff = rho if design == "paired" else 0.0
    eu, e0 = _pair_noise(rng, reps, nm, ratio, 1.0, r_eff, heavy)
    um, n0 = mu + eu, m0 + e0
    if n_u > nm:
        rest, _ = _pair_noise(rng, reps, n_u - nm, ratio, 1.0, 0.0, heavy)
        u = np.concatenate([um, mu + rest], axis=1)
    else:
        u = um
    d2 = u.mean(1) / u.std(1, ddof=1)
    se2 = np.sqrt(1 / n_u + d2 ** 2 / (2 * n_u))
    sp = np.sqrt((um.var(1, ddof=1) + n0.var(1, ddof=1)) / 2)
    g = (um.mean(1) - n0.mean(1)) / sp
    if design == "paired":  # the pooled SD's variance grows by (1 + rho^2) when the two classes are paired (review m5)
        se3 = np.sqrt((um - n0).var(1, ddof=1) / (nm * sp ** 2) + g ** 2 * (1 + r_eff ** 2) / (4 * nm))
    else:
        se3 = np.sqrt(2 / nm + g ** 2 / (4 * nm))
    p2, p3 = norm.sf((d2 - MARGIN) / se2), norm.sf((g - MARGIN) / se3)
    lo, hi = np.minimum(p2, p3), np.maximum(p2, p3)
    adj_lo = np.minimum(1.0, 2 * lo)
    adj_hi = np.maximum(adj_lo, hi)
    a2 = np.where(p2 <= p3, adj_lo, adj_hi)
    a3 = np.where(p2 <= p3, adj_hi, adj_lo)
    out = {}
    for t, (e, s, a) in {"T2": (d2, se2, a2), "T3": (g, se3, a3)}.items():
        lab = _labels(e, s, a)
        vals, cnt = np.unique(lab, return_counts=True)
        out[t] = {str(v): float(c) / reps for v, c in zip(vals, cnt)}
    out["true_T2"] = mu / ratio
    out["true_T3"] = (mu - m0) / math.sqrt((ratio ** 2 + 1) / 2)
    out["n_matched"] = nm
    return out


def readings_paired(s: np.ndarray, u: np.ndarray, n0: np.ndarray, paired: bool = True) -> dict:
    """`readings` for one replication where the first len(n0) U items are paired with the N0 items."""
    out = readings(s, u, n0)
    if paired:
        nm = len(n0)
        um = u[:nm]
        sp = math.sqrt((um.var(ddof=1) + n0.var(ddof=1)) / 2)
        g = (um.mean() - n0.mean()) / sp
        rho = float(np.corrcoef(um, n0)[0, 1])
        se = math.sqrt((um - n0).var(ddof=1) / (nm * sp ** 2) + g * g * (1 + rho * rho) / (4 * nm))
        p = {"T2": float(norm.sf((out["T2"]["estimate"] - MARGIN) / out["T2"]["se"])),
             "T3": float(norm.sf((g - MARGIN) / se))}
        adj = dict(zip(("T2", "T3"), holm([p["T2"], p["T3"]])))
        for k, (e, s_) in {"T2": (out["T2"]["estimate"], out["T2"]["se"]), "T3": (g, se)}.items():
            out[k] = {"estimate": e, "se": s_, "label": str(_labels(np.array([e]), np.array([s_]),
                                                                    np.array([adj[k]]))[0])}
    return out


def bootstrap_check_paired(n_u: int, eff: tuple[float, float, float], rho: float, f_match: float = 0.86,
                           reps: int = 20, b: int = 300, seed: int = 0) -> dict:
    """Agreement of the fast paired labels with the analysis's world-clustered bootstrap, when each matched U item
    and its N0 partner share a world (game_id), as the paired builder makes them."""
    from wf.research.x34v2 import analysis as A

    rng = np.random.default_rng(seed)
    agree = {t: 0 for t in ("T2", "T3")}
    nm = int(round(f_match * n_u))
    for rep in range(reps):
        eu, e0 = _pair_noise(rng, 1, nm, 1.0, 1.0, rho, False)
        rest = rng.standard_normal(n_u - nm)
        u = np.concatenate([eff[1] + eu[0], eff[1] + rest])
        n0 = eff[2] + e0[0]
        s = eff[0] + rng.standard_normal(n_u)
        fast = readings_paired(s, u, n0)
        items, rows = [], []
        for cls, xs, base in (("mfail", s, -3.0), ("u", u, -1.5), ("n0", n0, -3.0),
                              ("i1", np.zeros(n_u), 3.0), ("i0", np.zeros(n_u), -3.0)):
            for i, d in enumerate(xs):
                tid = f"{cls}{i}"
                world = f"v1/{i}" if cls == "mfail" else f"v2/{i}"  # U i and N0 i share world i
                items.append({"id": tid, "item_set": cls, "game_id": world, "reference_p": 0.08,
                              **({"n0_matched": i < nm} if cls == "u" else {})})
                for arm, L in (("aligned", base + d / 2), ("swapped", base - d / 2), ("absent", base)):
                    rows.append({"transition_id": tid, "condition": "yn_" + arm, "L": float(L), "first_mass": 0.9})
        res = A.analyse_model(items, rows, b=b, seed=seed + rep, cue_auc_i1_i0=0.6, cue_auc_u_n0=0.6)
        for t in agree:
            agree[t] += res["tests"][t]["label"] == fast[t]["label"]
    return {t: a / reps for t, a in agree.items()}


def mde80(n_m: int, rho: float, ratio: float = 1.0, alpha_one_sided: float = 0.025) -> float:
    """Normal-approximation true T3 (own scale) detected with 80% power against the margin, at one-sided level
    `alpha_one_sided` (0.025 when T2 is already positive under Holm; 0.0125 otherwise)."""
    var_d = (ratio ** 2 + 1 - 2 * rho * ratio) / ((ratio ** 2 + 1) / 2)  # var of the pair difference / pooled var
    se = math.sqrt(var_d / n_m)
    return MARGIN + (norm.isf(alpha_one_sided) + norm.isf(0.2)) * se


def t3_grid(reps: int = 1000, f_paired: float = F_PAIRED, f_key: float = F_KEY) -> dict:
    out = {}
    for n_u in N_U_GRID:
        for name, eff in T3_SCENARIOS.items():
            for ratio in SD_RATIOS:
                for heavy in (False, True):
                    cells = [("key-matched", 0.0, f_key)] + [("paired", r, f_paired) for r in RHOS]
                    for design, rho, f in cells:
                        key = (f"n_u={n_u}|{name}|S,U,N0={eff}|sdU/sdN0={ratio}|{'t3' if heavy else 'normal'}|"
                               f"{design}|rho={rho}|f={f}")
                        out[key] = simulate_t3(n_u, eff, ratio, rho, design, f, reps=reps,
                                               seed=zlib.crc32(key.encode()), heavy=heavy)
    return out


def t3_main(reps: int = 1000, boot_reps: int = 50, f_paired: float = F_PAIRED, f_key: float = F_KEY) -> dict:
    res = {"t3_grid": t3_grid(reps, f_paired, f_key), "reps": reps, "f_paired": f_paired, "f_key": f_key,
           "mde80": {f"n_m={nm}|rho={rho}|ratio={r}|alpha={a}": mde80(nm, rho, r, a)
                     for nm in sorted({int(round(f * n)) for n in N_U_GRID for f in (f_paired, f_key)})
                     for rho in RHOS for r in SD_RATIOS for a in (0.025, 0.0125)},
           "bootstrap_agreement_paired": {
               f"{k}|rho={rho}": bootstrap_check_paired(600, eff, rho, f_paired, reps=boot_reps, b=500, seed=i)
               for i, (k, eff, rho) in enumerate([("null", SCENARIOS["null"], 0.5),
                                                  ("account, small", SCENARIOS["account, small"], 0.5),
                                                  ("account, small", SCENARIOS["account, small"], 0.0),
                                                  ("account, medium", SCENARIOS["account, medium"], 0.75)])}}
    return res


# ---------------- the prompt-robustness check (X34v2_robustness_spec.md) ----------------

def simulate_robustness(n_u: int, rho_v: float, true_d: float = 0.0, mean_u: float = 0.5, reps: int = 2000,
                        seed: int = 0, band: float = 0.15) -> dict:
    """Shares of the robustness readings for n_u U items scored under the primary prompt and one variant, the two
    shifts of an item correlating with rho_v; the primary's standardized T2 is mean_u and the variant's exceeds it by
    true_d. Normal theory with the delta-method variance of D = T2(variant) - T2(primary), including the variability of
    both standard deviations (review m6):
        Var(D) ~ Var(z_v - z_p) / n + (d_v^2 + d_p^2 - 2 d_v d_p rho^2) / (2 n),
    with z the per-item standardized shifts, d the estimated T2s and rho the estimated per-item correlation. Returns
    the shares and the mean estimated se beside the empirical SD of D."""
    rng = np.random.default_rng(seed)
    zp = rng.standard_normal((reps, n_u))
    zv = rho_v * zp + math.sqrt(1 - rho_v ** 2) * rng.standard_normal((reps, n_u))
    dp, dv = mean_u + zp, mean_u + true_d + zv
    sp_, sv_ = dp.std(1, ddof=1), dv.std(1, ddof=1)
    tp, tv = dp.mean(1) / sp_, dv.mean(1) / sv_
    d = tv - tp
    diff = dv / sv_[:, None] - dp / sp_[:, None]
    rho_hat = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(dp, dv)])
    se = np.sqrt(diff.var(1, ddof=1) / n_u + (tv ** 2 + tp ** 2 - 2 * tv * tp * rho_hat ** 2) / (2 * n_u))
    agree = (d - 1.645 * se > -band) & (d + 1.645 * se < band)
    differs = (d - 1.96 * se > band) | (d + 1.96 * se < -band)
    return {"agrees within band": float(agree.mean()), "differs": float(differs.mean()),
            "not determined": float((~agree & ~differs).mean()), "se_mean": float(se.mean()),
            "sd_of_D": float(d.std(ddof=1))}


def robustness_grid(reps: int = 2000) -> dict:
    return {f"n_u={n}|T2={m}|rho_v={r}|true_D={d}": simulate_robustness(
                n, r, d, mean_u=m, reps=reps, seed=zlib.crc32(f"{n}|{m}|{r}|{d}".encode()))
            for n in (200, 300, 500) for m in (0.5, 1.0) for r in (0.3, 0.5, 0.7, 0.9) for d in (0.0, 0.15, 0.3)}


def main(argv: list[str]) -> dict:
    """`power.py REPS BOOT_REPS` reruns the original grid (design §7); `power.py t3 REPS BOOT_REPS` runs the T3 design
    and sample-size study and the robustness grid (X34v2_T3_power.md, X34v2_robustness_spec.md)."""
    if argv and argv[0] == "t3":
        reps = int(argv[1]) if len(argv) > 1 else 1000
        res = t3_main(reps, int(argv[2]) if len(argv) > 2 else 50)
        res["robustness_grid"] = robustness_grid()
        return res
    reps = int(argv[0]) if argv else 1000
    return {"grid": grid(reps), "reps": reps,
            "bootstrap_agreement": {k: bootstrap_check(300, eff, reps=int(argv[1]) if len(argv) > 1 else 200, b=500,
                                                       seed=i)
                                    for i, (k, eff) in enumerate(list(SCENARIOS.items())[:4])}}


if __name__ == "__main__":
    json.dump(main(sys.argv[1:]), sys.stdout, indent=1)
