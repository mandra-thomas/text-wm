"""Missing models (repro failures or a time-budget stop) counted as clamped / gate-unavailable?"""
import numpy as np
from wf.research.esp import planted as PL, study as S, config as C, analysis as A

def run_missing(spec, miss_arms, n_missing, nsim=200, seed=11):
    rng = np.random.default_rng(seed)
    sims = {}
    for arm in C.DR3_ARMS:
        truth = spec.get(arm) or PL.flat(arm)
        kw = {"reg0": None}
        kw = {}
        if arm == "r0":
            kw = {"reg": {"ELSE": 1.3, "LOCK": 0.9}}
        sims[arm] = PL.simulate_arm(arm, truth, rng, nsim, "calibrated", **kw)
    rows = []
    for i in range(nsim):
        arms_in = {}
        for arm, (G, N) in sims.items():
            g = {c: G[c][i].copy() for c in G}; n = {c: N[c][i].copy() for c in N}
            if arm in miss_arms:
                for c in g:
                    g[c][-n_missing:] = np.nan; n[c][-n_missing:] = np.nan
            Gs = {**PL.EXACT[arm], "LOCK": 0.0, "ELSE": 0.0, "RETRY": 0.0}
            arms_in[arm] = {"G": g, "N": n, "Gs": Gs, "layout": None,
                            "floor": {d: np.zeros(23) for d in ("ELSE", "LOCK")}, "n_seeds": 23 - (n_missing if arm in miss_arms else 0)}
        o = S.dr3_core(arms_in, True, descriptive=False)
        rows.append((o["block_I"]["rm1|ELSE"]["row"], o["block_I"]["rm1|ELSE"]["context"]["clamp_share"],
                     o["block_I"]["rm1|ELSE"]["context"]["gate_valid"]))
    r = [x[0] for x in rows]
    v, c = np.unique(r, return_counts=True)
    return dict(zip(v, c / len(r))), np.mean([x[1] for x in rows]), np.mean([x[2] for x in rows])

drop = {"rm1": PL._drop_at({"ELSE": 1.0})}
for label, spec in (("additive", {}), ("drop 1.0", drop)):
    for miss_arms, k in ((set(), 0), ({"rm1"}, 3), ({"rm1"}, 5), (set(C.DR3_ARMS), 5)):
        print(label, "missing", sorted(miss_arms), k, "->", run_missing(spec, miss_arms, k))
