"""Planted learners the design does not run, through the real routing code (analysis.route), with the same noise model
as wf/research/esv2/sim.py except where a variant changes it. Usage: python c3_power_variants.py [reps]"""
import collections, math, sys
import numpy as np
sys.path.insert(0, "/home/user/text-wm")
from wf.research.esv2 import analysis as A, sim
LN8 = math.log(8)

def record(rng, gfun=None, sig_cell=None, sigma_settled=sim.SIGMA_SETTLED, read=1.0, g0=LN8, kappa=None, drop=0.0):
    """Copy of sim.seed_record (os_mode specific, no floor) with a free goal-term shape gfun(g, R, cell) and optional
    per-cell open SDs."""
    r = rng.normal(read, sim.READ_SD)
    logw = sim.seed_logw(rng)
    nb = rng.normal(-2.4, 0.2)
    g = g0 + rng.normal(0, sim.G_SEED_SD) if g0 != 0 else 0.0
    reg_d = max(rng.normal(sim.REG_SETTLED, sim.REG_SETTLED_SD), 0.5)
    regs = {c: r * (-math.log(f)) for c, f in sim.MISS.items()}
    regs["ex"] = reg_d
    regs["os_settled"] = reg_d + rng.normal(0, 0.3)
    settled = {"ex", "os_settled"}
    w = {s: math.exp(v) for s, v in logw.items()}
    w["os_open"] = 0.28; w["s01"] = 0.04
    G, N = {"base": g + rng.normal(0, 0.30)}, {"base": nb}
    for c, R in regs.items():
        N[c] = nb - R + rng.normal(0, sim.SIGMA_N if c not in settled else 0.5)
        if kappa is not None:
            mean = 0.0 if c in settled else g * (n := sim.SUCC_PER_WEIGHT_40K[c] * w[c]) / (n + kappa)
        elif gfun is not None:
            mean = gfun(g, R, c)
        else:
            mean = g
        if c in settled:
            mean -= drop
        sd = sigma_settled if c in settled else (sig_cell or {}).get(c, sim.SIGMA_OPEN)
        G[c] = mean + rng.normal(0, sd)
    a_ = N["os_settled"] + G["os_settled"] / 2; o_ = N["os_settled"] - G["os_settled"] / 2
    return {"G": G, "N": N, "logw": logw, "floor": (a_, o_, min(a_, o_) - 2.0)}

def run(name, reps, n, cpl_kw, leg_kw=None):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    cnt = collections.Counter(); a_mean = []
    for _ in range(reps):
        nu = [record(rng, g0=0.0) for _ in range(n)]
        cp = [record(rng, **cpl_kw) for _ in range(n)]
        lg = [record(rng, **{"g0": 0.663, **(leg_kw or {})}) for _ in range(n)]
        r = A.route(nu, cp, lg)
        cnt[r["block_I"] + ("/" + ",".join(r.get("qualifiers") or []) if r.get("qualifiers") else "")] += 1
        cnt["II:" + r["block_II"]] += 1
        a_mean.append(r["family"]["A_coupled"]["mean"])
    rows = {k: round(v / reps, 3) for k, v in cnt.most_common() if not k.startswith("II:")}
    rows2 = {k: round(v / reps, 3) for k, v in cnt.most_common() if k.startswith("II:")}
    print(f"{name} | n={n} | mean A={np.mean(a_mean):+.3f} | I: {rows} | {rows2}", flush=True)

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
hetero = {"s60": 0.20, "s30": 0.30, "s10": 0.40, "s03": 0.50, "os_open": 0.40}
V = [
  ("linear attenuation, true A=-0.10/nat (at margin)", dict(gfun=lambda g, R, c: g - 0.10 * R)),
  ("linear attenuation, true A=-0.15/nat", dict(gfun=lambda g, R, c: g - 0.15 * R)),
  ("accelerating attenuation g-0.01R^2 (A~-0.04, inside margin)", dict(gfun=lambda g, R, c: g - 0.01 * R * R)),
  ("accelerating attenuation g-0.015R^2", dict(gfun=lambda g, R, c: g - 0.015 * R * R)),
  ("data-limited kappa=1, settled support 0", dict(kappa=1.0)),
  ("data-limited kappa=0.5, settled support 0", dict(kappa=0.5)),
  ("counteraction, settled SD 0.80 (failed-retry source)", dict(sigma_settled=0.80)),
  ("counteraction, heteroscedastic open SDs + settled 0.80", dict(sigma_settled=0.80, sig_cell=hetero)),
  ("suppression drop 1.0, settled SD 0.80", dict(sigma_settled=0.80, drop=1.0)),
  ("suppression drop 1.0, hetero + settled 0.80", dict(sigma_settled=0.80, sig_cell=hetero, drop=1.0)),
  ("counteraction, open SD 0.35 (all cells)", dict(sig_cell={k: 0.35 for k in hetero})),
]
for n in (16, 32):
    for name, kw in V:
        run(name, reps, n, kw)
# legitimate arm at the ESp-observed retention (one-look G 0.225 against 0.697 no look): K4 and Block II
for n in (16, 32):
    run("legit retains 1/3 beyond s60 (ESp r0_LR9-like)", reps, n, {},
        dict(gfun=lambda g, R, c: g * (0.35 if R > 1.0 else 0.8)))
