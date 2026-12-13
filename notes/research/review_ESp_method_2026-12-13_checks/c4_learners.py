"""C4: planted learners through ESp's own estimands (sections 8-12) with a seed-noise model calibrated on DR3's per-run
scores (C2): G per cell = truth + common seed shift tau + independent cell noise sigma_i/sqrt(n_distinct cell histories);
rm1: tau 0.17, sigma_i 1.43; r0: tau 0.035, sigma_i 0.41 (rough decomposition of DR3's Gk0/Gk1 seed SDs). Neutral level
per cell = exact level * b_R + seed shift + noise 0.15. n = 23 seeds, Holm over T1-T4 (T4 simulated null, SD 0.15),
TOST at alpha 0.0125. Reports the SDs of A_delta and D_delta and the rows each learner reaches."""
import numpy as np
from scipy import stats
rng = np.random.default_rng(11)
NS, NSIM, M, ALPHA = 23, 4000, 0.25, 0.05
NDIST = dict(L0=48, L1=48, L2=48, L3=46, L4=12, LOCK=48, ELSE=48)
LAD = ["L0", "L1", "L2", "L3", "L4"]; EX = {c: -2.398 - 1.204 * k for k, c in enumerate(LAD)}
def model(Gtrue, reg, tau, si, bR=1.0):
    """per-seed G and N dicts; Gtrue(cell, N) -> true goal effect."""
    out = []
    for s in range(NS):
        u, v = rng.normal(0, tau), rng.normal(0, 0.3)
        N = {c: EX["L0"] + (EX[c] - EX["L0"]) * bR + v + rng.normal(0, .15) for c in LAD}
        for d, r in reg.items(): N[d] = N["L0"] + 0 * v - r + rng.normal(0, .25)
        G = {c: Gtrue(c, N[c]) + u + rng.normal(0, si / np.sqrt(NDIST[c])) for c in N}
        out.append((G, N))
    return out
def interp(G, N, d):
    xs = sorted(LAD, key=lambda c: N[c]); n = [N[c] for c in xs]
    if not (n[0] <= N[d] <= n[-1]): return None
    i = max(j for j in range(4) if n[j] <= N[d]); i = min(i, 3)
    w = (N[d] - n[i]) / (n[i + 1] - n[i]); return G[xs[i]] * (1 - w) + G[xs[i + 1]] * w
def A(G, Gx, s): return s * ((G["L3"] + G["L4"]) / 2 - (G["L0"] + G["L1"]) / 2 - Gx)
def test(x):
    x = np.asarray(x); n = len(x); m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    p = 2 * stats.t.sf(abs(m / se), n - 1); q = stats.t.ppf(1 - ALPHA / 4, n - 1)
    return p, (m - q * se > -M) and (m + q * se < M), m
def run(arm_true, r0_true, reg_a, reg_0, label, cell="LOCK", tau=.17, si=1.43):
    rows = {}; sdA, sdD = [], []
    for _ in range(NSIM):
        a = model(arm_true, reg_a, tau, si); z = model(r0_true, reg_0, .035, .41)
        Ad = [A(g, 0, -1) - (-1) * (+1) * A(g0, 0, +1) for (g, n), (g0, n0) in zip(a, z)]
        Dd = []
        for (g, n), (g0, n0) in zip(a, z):
            ia, i0 = interp(g, n, cell), interp(g0, n0, cell)
            if ia is not None and i0 is not None: Dd.append(-1 * ((ia - g[cell]) - (i0 - g0[cell])))
        sdA.append(np.std(Ad, ddof=1)); sdD.append(np.std(Dd, ddof=1))
        pA, eA, mA = test(Ad); pD, eD, mD = test(Dd)
        p4 = test(rng.normal(0, .15, NS))[0]
        ps = np.array([pA, pD, 0.5, p4]); o = np.argsort(ps); adj = np.empty(4); run_max = 0
        for k, j in enumerate(o): run_max = max(run_max, min(1, ps[j] * (4 - k))); adj[j] = run_max
        dA, dD = adj[0] <= .05, adj[1] <= .05
        T1 = "nd" if eA else ("diff" if dA else "und"); T2 = "nd" if eD else ("diff" if dD else "und")
        if T2 == "diff" and mD > 0 and T1 == "nd": r = "I.4 selective"
        elif T1 == "nd" and T2 == "nd": r = "I.5 counteraction"
        elif T1 == "diff" and mA < 0 and T2 == "nd": r = "I.6 level-driven"
        elif T1 == "diff" and mA < 0 and T2 == "diff" and mD > 0: r = "I.7 atten+drop"
        elif T1 == "diff" and mA > 0: r = "I.8"
        elif T2 == "diff" and mD < 0: r = "I.9"
        else: r = "I.10 not determined" + (" (D>0 diff)" if T2 == "diff" and mD > 0 else "")
        rows[r] = rows.get(r, 0) + 1
    print(f"{label}: SD(A_delta) {np.mean(sdA):.2f}, SD(D_delta) {np.mean(sdD):.2f}; rows",
          {k: round(v / NSIM, 3) for k, v in sorted(rows.items())})
flat = lambda c, N: -1.92
r0z = lambda c, N: 0.0
reg = dict(LOCK=1.1, ELSE=2.1); reg0 = dict(LOCK=0.9, ELSE=1.3)
run(flat, r0z, reg, reg0, "1 additive counteraction, no artifact (LOCK)")
run(flat, lambda c, N: -0.16 if c == "LOCK" else 0.0, reg, reg0,
    "2 no suppression in rm1; r0 artifact -0.16 at LOCK masked by the learned coupling (LOCK)")
run(lambda c, N: -0.92 if c == "ELSE" else -1.92, r0z, reg, reg0, "3 true drop of 1.0 at ELSE, flat ladder (ELSE)", cell="ELSE")
run(lambda c, N: -1.92 * (0.7 if c in ("L3", "L4") else 1.0) if c != "ELSE" else -0.92, r0z, reg, reg0,
    "4 drop of 1.0 at ELSE + 30% shrink on data-silent L3/L4 only (ELSE)", cell="ELSE")
run(lambda c, N: -1.92 * np.exp(0.15 * (N + 2.398)) , r0z, reg, reg0, "5 exponential level attenuation 0.15/nat, no selectivity (LOCK)")
