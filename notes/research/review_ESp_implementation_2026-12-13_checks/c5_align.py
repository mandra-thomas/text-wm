"""Seed alignment: r0 missing at one seed -> Dpi NaN only there; rm1 values unchanged; per-seed values keyed by seed.
Also: independent reimplementation of interp/gap on random data including non-monotone levels."""
import numpy as np
from wf.research.esp import study as S, config as C, analysis as A, probes as PB, planted as PL
rng = np.random.default_rng(5)
def fake_stats(seed, arm):
    r = np.random.default_rng([seed, C.DR3_ARMS.index(arm)])
    st = {}
    for c in PB.CELLS:
        N = PL.OPEN_N.get(c, {"ELSE": -4.4, "LOCK": -3.9, "RETRY": -11}[c] if c in ("ELSE", "LOCK", "RETRY") else -3) + r.normal(0, .2)
        st[c] = {"G": PL.EXACT[arm].get(c, PL.EXACT[arm]["L0"]) + r.normal(0, .3), "N": N, "La": N + 1, "Lo": N, "shift": 0,
                 "flip_succ": 0, "flip_fail": 0, "a_minus_n": 0, "o_minus_n": 0, "n": 48}
    st["floor"] = -12.0
    return st
def recs(drop=()):
    out = {}
    for m in C.models("qwen"):
        status = "repro_failed" if m["key"] in drop else "ok"
        out[m["key"]] = {"meta": m, "status": status, "stats": {None: fake_stats(m["seed"], m["arm"])}}
    return out
full, part = recs(), recs(drop={"r0/seed1405", "rm1/seed1410"})
def core(rr):
    arms = {}
    for arm in C.DR3_ARMS:
        gen = "LR9" if arm == "r0_LR9" else "LR1"
        G, N, stl = S.arm_arrays(rr, "qwen", arm, gen, list(C.DR3_SEEDS))
        arms[arm] = {"G": G, "N": N, "Gs": {**PL.EXACT[arm], "LOCK": 0., "ELSE": 0., "RETRY": 0.}, "layout": None,
                     "floor": {d: A.floor_bound(stl, d) for d in ("ELSE", "LOCK")}, "n_seeds": sum(s is not None for s in stl)}
    return S.dr3_core(arms, True, descriptive=True)
a, b = core(full), core(part)
# compare per-seed Dpi via recomputation
def per_seed(rr):
    G0, _, _ = S.arm_arrays(rr, "qwen", "r0", "LR1", list(C.DR3_SEEDS))
    G1, N1, _ = S.arm_arrays(rr, "qwen", "rm1", "LR1", list(C.DR3_SEEDS))
    est = A.estimands(G1, N1, {**PL.EXACT["rm1"], "LOCK": 0., "ELSE": 0., "RETRY": 0.}, -1)
    pi = A.platform_term(G0, "ELSE")
    return est["D_ELSE"], est["D_ELSE"] + pi
Df, Dpf = per_seed(full); Dp, Dpp = per_seed(part)
seeds = list(C.DR3_SEEDS)
diff = [s for s, x, y in zip(seeds, Dpf, Dpp) if not (np.isclose(x, y) or (np.isnan(x) and np.isnan(y)))]
print("Dpi differs at seeds", diff, "| D differs at", [s for s, x, y in zip(seeds, Df, Dp) if not (np.isclose(x, y) or (np.isnan(x) and np.isnan(y)))])
print("n_seeds part", {k: v for k, v in []}, b["checks"]["K1"], b["block_I"]["rm1|ELSE"]["Dpi"]["n"], b["block_I"]["rm1|ELSE"]["context"]["clamp_share"])

# independent interp
def interp_ref(Gl, Nl, x):
    o = np.argsort(Nl); n, g = np.array(Nl)[o], np.array(Gl)[o]
    if x < n[0] or x > n[-1]: return np.nan
    for i in range(len(n) - 1):
        if n[i] <= x <= n[i + 1]:
            return g[i] + (x - n[i]) / (n[i + 1] - n[i]) * (g[i + 1] - g[i])
bad = 0
for t in range(3000):
    Nl = list(rng.normal(-4, 2, 5)); Gl = list(rng.normal(-1.9, .5, 5)); x = rng.normal(-4, 3)
    if t % 10 == 0: x = Nl[rng.integers(5)]
    G = {f"L{k}": np.array([Gl[k]]) for k in range(5)}; N = {f"L{k}": np.array([Nl[k]]) for k in range(5)}
    G["ELSE"] = np.array([-1.0]); N["ELSE"] = np.array([x])
    gh, _ = A.interp(G, N, {f"L{k}": 0.0 for k in range(5)}, "ELSE")
    r = interp_ref(Gl, Nl, x)
    if not ((np.isnan(r) and np.isnan(gh[0])) or np.isclose(r, gh[0])): bad += 1
print("interp mismatches vs reference", bad)
