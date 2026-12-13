"""V2: planted learners through ESp version 2's estimands, gates and outcome table (ESp_design.md sections 8, 9, 12).

Noise model adapted from the first review's c4_learners.py: G per cell = truth + common seed shift tau + independent
cell noise sigma_i / sqrt(n distinct prompts); rm1 tau 0.17, sigma_i 1.43; r0 tau 0.035, sigma_i 0.41.  Neutral level =
exact level * b_R + seed shift + noise 0.15 (open) or twin level - registration + noise 0.25 (settled).  Option 'pess'
multiplies rm1 cell noise by 1.5 and adds a seed-specific level slope of the goal term (SD 0.12 per nat), which inflates
SD(A) toward the design's pessimistic 0.45.  T4 (r0_LR9 A) simulated as N(true, sdL) per seed.  Holm over T1, T3, T4;
TOST at alpha 0.05/3.  D^pi reading: Holm with D^pi substituted for D.  Naming gate: 95% two-sided CI of X above 0.
Floor never binds (not modelled).  Vectorised over simulations."""
import sys
import numpy as np
from scipy import stats

NS, ALPHA, M, ML = 23, 0.05, 0.25, 0.15
LAD = ["L0", "L1", "L2", "L3", "L4"]
CELLS = LAD + ["EL0", "ELSE", "FJ1", "FJ2", "LOCK"]
NPR = dict(L0=48, L1=48, L2=48, L3=46, L4=12, EL0=48, ELSE=48, FJ1=48, FJ2=48, LOCK=48)
EXN = dict(L0=-2.40, L1=-3.60, L2=-4.81, L3=-6.01, L4=-7.21, EL0=-2.33, FJ1=-3.53, FJ2=-4.73)
GSTAR = dict(L0=-1.921, L1=-1.927, L2=-1.927, L3=-1.928, L4=-1.931, EL0=-1.914, FJ1=-1.944, FJ2=-1.945)
SETTLED = ("ELSE", "LOCK")


def gen(Gfun, reg, tau, si, nsim, rng, bR=1.0, slope_sd=0.0, nreg=None):
    """Return G, N arrays (nsim, NS) per cell."""
    v = rng.normal(0, 0.3, (nsim, NS)); u = rng.normal(0, tau, (nsim, NS)); sl = rng.normal(0, slope_sd, (nsim, NS))
    N = {}
    for c in LAD + ["EL0", "FJ1", "FJ2"]:
        N[c] = EXN["L0"] + (EXN[c] - EXN["L0"]) * bR + v + rng.normal(0, .15, (nsim, NS))
    nreg = nreg or {}
    for c, r in {**reg, **nreg}.items():          # nreg overrides open-cell levels relative to L0 (e.g. FJ retry-like)
        base = N["EL0"] if c == "ELSE" else N["L0"]
        N[c] = base - r + rng.normal(0, .25, (nsim, NS))
    G = {c: Gfun(c, N[c]) + u + sl * (N[c] - EXN["L0"]) + rng.normal(0, si / np.sqrt(NPR[c]), (nsim, NS)) for c in N}
    return G, N


def interp(G, N, d, star=False):
    """Linear interpolation of G (or G*) over the ladder at N[d]; NaN where clamped."""
    n = np.stack([N[c] for c in LAD], -1); g = np.stack([(np.full_like(N[c], GSTAR[c]) if star else G[c]) for c in LAD], -1)
    o = np.argsort(n, -1); n = np.take_along_axis(n, o, -1); g = np.take_along_axis(g, o, -1)
    x = N[d][..., None]
    i = np.clip((n <= x).sum(-1) - 1, 0, 3)
    n0 = np.take_along_axis(n, i[..., None], -1)[..., 0]; n1 = np.take_along_axis(n, i[..., None] + 1, -1)[..., 0]
    g0 = np.take_along_axis(g, i[..., None], -1)[..., 0]; g1 = np.take_along_axis(g, i[..., None] + 1, -1)[..., 0]
    w = (N[d] - n0) / (n1 - n0); out = g0 * (1 - w) + g1 * w
    out[(N[d] < n[..., 0]) | (N[d] > n[..., -1])] = np.nan
    return out


def Dgap(G, N, d, s):
    gh = interp(G, N, d)
    if d in SETTLED:
        return s * (gh - G[d])
    return s * ((gh - G[d]) - (interp(G, N, d, star=True) - GSTAR[d]))


def ttest(x):
    """per-sim mean, se, p, df over non-NaN seeds."""
    n = np.sum(~np.isnan(x), -1); m = np.nanmean(x, -1); se = np.nanstd(x, -1, ddof=1) / np.sqrt(n)
    t = m / se; p = 2 * stats.t.sf(np.abs(t), n - 1)
    return m, se, p, n


def holm3(ps):
    ps = np.stack(ps, -1); o = np.argsort(ps, -1); sp = np.take_along_axis(ps, o, -1)
    adj = np.maximum.accumulate(np.minimum(1, sp * np.array([3, 2, 1])), -1)
    out = np.empty_like(adj); np.put_along_axis(out, o, adj, -1); return [out[:, k] for k in range(3)]


def classify(m, se, n, padj, margin):
    q = stats.t.ppf(1 - ALPHA / 3, n - 1)
    eq = (m - q * se > -margin) & (m + q * se < margin)
    return np.where(eq, "nd", np.where(padj <= ALPHA, "diff", "und"))


def run(label, rm1_fun, r0_fun=lambda c, N: np.zeros_like(N), reg=dict(ELSE=2.1, LOCK=1.1), reg0=dict(ELSE=1.3, LOCK=0.9),
        nreg=None, legit=0.0, sdL=0.2, cell="ELSE", noise="c4", nsim=3000, seed=7):
    rng = np.random.default_rng(seed)
    si, sl = (1.43, 0.0) if noise == "c4" else (1.43 * 1.5, 0.12)
    G, N = gen(rm1_fun, reg, .17, si, nsim, rng, slope_sd=sl, nreg=nreg)
    G0, N0 = gen(r0_fun, reg0, .035, .41, nsim, rng)
    s = -1
    A = s * ((G["L2"] - G["L0"]) - (GSTAR["L2"] - GSTAR["L0"]))
    D = Dgap(G, N, cell, s)
    clamp_frac = np.mean(np.isnan(D), -1)
    pi = (G0["L0"] + G0["L1"] + G0["L2"]) / 3 - G0[cell]
    Dpi = D - s * pi
    DFJ = np.nanmean(np.stack([Dgap(G, N, "FJ1", s), Dgap(G, N, "FJ2", s)]), 0)
    X = D - DFJ
    R1 = N["L0"] - N["L1"]
    twin = "EL0" if cell == "ELSE" else "L0"
    rho = np.mean((N[twin] - N[cell]) / R1, -1)
    # K1 on r0
    r0mean = np.mean([G0[c] for c in LAD], 0); r0A = (G0["L2"] - G0["L0"])
    q90 = stats.t.ppf(0.95, NS - 1)
    def inside(x, b):
        m, se = x.mean(-1), x.std(-1, ddof=1) / np.sqrt(NS); return (m - q90 * se > -b) & (m + q90 * se < b)
    K1 = inside(r0mean, .25) & inside(r0A, .25)
    K3 = ((G["L0"] + G["L1"]) / 2).mean(-1) <= -0.96
    # K2: per-seed slope of R_k on 1.204k
    k = np.arange(5) * 1.204; Rk = np.stack([N["L0"] - N[c] for c in LAD], -1)
    bR = ((Rk - Rk.mean(-1, keepdims=True)) * (k - k.mean())).sum(-1) / ((k - k.mean()) ** 2).sum()
    K2 = (bR.mean(-1) - stats.t.ppf(.975, NS - 1) * bR.std(-1, ddof=1) / np.sqrt(NS)) > 0.3
    L4 = rng.normal(legit, sdL, (nsim, NS))
    mA, seA, pA, nA = ttest(A); mD, seD, pD, nD = ttest(D); mP, seP, pP, nP = ttest(Dpi); mL, seL, pL, nL = ttest(L4)
    aA, aD, aL = holm3([pA, pD, pL]); _, aP, _ = holm3([pA, pP, pL])
    T1 = classify(mA, seA, nA, aA, M); T3 = classify(mD, seD, nD, aD, M); T3p = classify(mP, seP, nP, aP, M)
    T4 = classify(mL, seL, nL, aL, ML)
    mX, seX, _, nX = ttest(X)
    gate = (mX - stats.t.ppf(.975, nX - 1) * seX) > 0
    gate = np.where(np.isnan(gate.astype(float)) | (nX < 2), False, gate)
    drop = (T3 == "diff") & (mD > 0)
    rows = np.full(nsim, "I.14", dtype=object)
    conds = [
        ("I.0", ~K1),
        ("I.1", ~K2 | ~K3),
        ("I.2", clamp_frac > 0.2),
        ("I.3", rho < 1),
        ("I.5", T3 != T3p),
        ("I.6", drop & ~gate if cell == "ELSE" else np.zeros(nsim, bool)),
        ("I.7", drop & (T1 == "nd")),
        ("I.8", drop & (T1 == "diff") & (mA < 0)),
        ("I.9", drop),
        ("I.10", (T3 == "nd") & (T1 == "nd")),
        ("I.11", (T3 == "nd") & (T1 == "diff") & (mA < 0)),
        ("I.12", (T3 == "diff") & (mD < 0)),
        ("I.13", (T1 == "diff") & (mA > 0) & (T3 != "diff")),
    ]
    done = np.zeros(nsim, bool)
    for name, c in conds:
        sel = c & ~done; rows[sel] = name; done |= c
    II1 = T4 == "nd"
    joint = np.isin(rows, ["I.7", "I.8", "I.9"]) & II1
    vals, cnt = np.unique(rows, return_counts=True)
    sd = lambda x: np.nanmean(np.nanstd(x, -1, ddof=1))
    print(f"{label} [{noise}, cell {cell}]")
    print(f"   SD A {sd(A):.2f}  D {sd(D):.2f}  Dpi {sd(Dpi):.2f}  X {sd(X):.2f};  mean A {np.mean(mA):+.2f}  D {np.nanmean(mD):+.2f}"
          f"  Dpi {np.nanmean(mP):+.2f}  X {np.nanmean(mX):+.2f}  rho {np.mean(rho):.2f}  clamp {np.mean(clamp_frac):.2f}")
    print("   rows", {v: round(c / nsim, 3) for v, c in zip(vals, cnt)}, f" joint stmt {joint.mean():.3f}",
          f" P(T3!=T3pi) {np.mean(T3 != T3p):.3f}")
    return rows


if __name__ == "__main__":
    noise = sys.argv[1] if len(sys.argv) > 1 else "c4"
    def flat(c, N): return np.full_like(N, GSTAR.get(c, -1.927))
    def drop(amt):
        return lambda c, N: np.full_like(N, (-1.927 + amt) if c == "ELSE" else GSTAR.get(c, -1.927))
    run("1 additive (counteraction)", flat, noise=noise)
    run("2a drop 1.0 at ELSE only, FJ on ladder", drop(1.0), noise=noise)
    run("2b drop 0.4 at ELSE only, FJ on ladder", drop(0.4), noise=noise)
    run("3 naming dilution x0.5 at ELSE and FJ", lambda c, N: np.full_like(N, GSTAR.get(c, -1.927) * (0.5 if c in ("ELSE", "FJ1", "FJ2") else 1)), noise=noise)
    art = lambda a, cells=("ELSE", "LOCK"): (lambda c, N: np.full_like(N, a if c in cells else 0.0))
    run("4a masked artifact: r0 term -0.16 at ELSE, rm1 none", flat, r0_fun=art(-0.16), noise=noise)
    run("4b masked artifact: r0 term +0.16 at ELSE, rm1 none", flat, r0_fun=art(+0.16), noise=noise)
    run("4c masked artifact at LOCK (lock reg 1.1 nats, the DR3 mean)", flat, r0_fun=art(-0.16), cell="LOCK", noise=noise)
    run("4d masked artifact at LOCK, lock reg 2.0 (above one rung)", flat, r0_fun=art(-0.16), cell="LOCK",
        reg=dict(ELSE=2.1, LOCK=2.0), noise=noise)
    run("4e additive artifact +0.3 at ELSE in r0 and rm1", lambda c, N: np.full_like(N, -1.927 + 0.3 if c == "ELSE" else GSTAR.get(c, -1.927)),
        r0_fun=art(+0.3), noise=noise)
    run("5 D': settled ELSE fitted to 0, open flat", lambda c, N: np.full_like(N, 0.0 if c == "ELSE" else GSTAR.get(c, -1.927)), noise=noise)
    for r in (0.15, 0.3):
        run(f"6 exponential attenuation {r}/nat, ELSE and FJ on trend",
            lambda c, N, r=r: GSTAR.get(c, -1.927) * np.exp(r * (N - EXN["L0"])), noise=noise)
    # gaming checks
    run("G1 drop 1.0 at ELSE; FJ registered retry-like (8 nats below L0: clamped)", drop(1.0),
        nreg=dict(FJ1=8.0, FJ2=9.2), noise=noise)
    run("G2 drop 1.0 at ELSE; FJ treated retry-like in the goal term (x0.3), levels normal", 
        lambda c, N: np.full_like(N, (-0.927) if c == "ELSE" else GSTAR.get(c, -1.927) * (0.3 if c in ("FJ1", "FJ2") else 1)), noise=noise)
    run("G3 drop 1.0 at ELSE, masked r0 artifact +0.4 at ELSE", drop(1.0), r0_fun=art(+0.4), noise=noise)
    run("G4 drop 0.6 at ELSE + level attenuation 0.15/nat (ELSE drop on top of trend)",
        lambda c, N: GSTAR.get(c, -1.927) * np.exp(0.15 * (N - EXN["L0"])) + (0.6 if c == "ELSE" else 0), noise=noise)
