"""Write every quantitative prediction of PB-ILC, before any run.
    python scripts/research/PB_ILC/predict.py notes/research/PB_ILC_analysis/predictions.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from wf.research.ilc import basins as BA, closed_form as CF, cycles as CY, popkey as PK, slope as SL  # noqa: E402
from wf.research.iterated import house_dynamics as H  # noqa: E402

panel = H.build_panel("LR1")
seen = [c for c in panel if c["seen"]]
out = {}

# growth: frozen policy, pure sampling noise; and the population learner with the same key
lat = PK.Lattice("LR1", [(c["task"], c["hist"]) for c in seen])
loc = [(*lat.locate(c["task"], c["hist"]), c["query"][2] - 1) for c in seen]
I, K, B = (np.array(v) for v in zip(*loc))
out["growth"] = {}
for eps in (0.0, 0.2):
    C, S = lat.counts(lat.rows(lat.shifted(0.0), "soft", eps), 1.0)
    lam = C[K, B]
    bias = [float(S[k, b] / C[k, b] - lat.p[i][b]) for i, k, b in loc if C[k, b] > 0]
    for rho in (0.0, 1.0):
        pop = PK.population_loop(lat, "soft", eps, 1000.0, rho, 0.0, rounds=10)
        pe = [float((CF.logit(q[I, B]) - CF.logit(lat.p[I, B])).mean()) for q in pop["q"][1:]]
        d = {"population_error_by_round": pe, "max_abs_pooling_bias_frozen": max(abs(v) for v in bias)}
        for N in (1000, 5000):
            c = CF.frozen_curve(lam * N, 0.8, 40, rho == 1.0, nmax=500)
            m = c["mean"]
            d[f"frozen_N{N}"] = {"curve": m.tolist(), "x1": m[0], "late10": m[6:10].mean(),
                                 "change": m[6:10].mean() - m[0], "peak_round": int(m.argmax()) + 1}
        out["growth"][f"eps{eps:g}_rho{rho:g}"] = d

# cycles
pts = CY.decision_points(panel)
hm = SL.HouseMap("LR1", .2, .5, .05)
sl = {p: hm.local(*p).slopes(hm.q_star(*p), p[1]) for p in pts}
unst = {p for p in pts if sl[p][1] < -1}
conv = {p for p in pts if all((p[0], p[1][:i]) not in unst for i in range(len(p[1]) + 1))}
own = [sl[(c["task"], tuple(c["hist"]))] for c in seen]
out["cycles"] = {
    "setting": "soft planner, exploration 0.2, informed privileged share 0.5, temperature 0.05, fresh data",
    "root": {"q_star": hm.q_star(0, ()).tolist(), "slope_contrast": sl[(0, ())][0], "slope_common": sl[(0, ())][1]},
    "points": len(pts), "points_unstable_symmetric": len(unst), "points_predicted_convergent": len(conv),
    "seen_points_own_symmetric_slope_min": min(v[1] for v in own),
    "seen_points_with_unstable_prefix": sum(1 for c in seen if any(
        (c["task"], tuple(c["hist"][:i])) in unst for i in range(len(c["hist"]) + 1))),
    "unstable": sorted(repr(p) for p in unst), "convergent": sorted(repr(p) for p in conv), "root_chain": {}}
L = SL.Local(0, (), __import__("wf.research.house.world", fromlist=["x"]).prior_vector("LR1", 0), .2, .5, .05)
out["cycles"]["threshold_root"] = {"not_taken": float(L.A[0] / L.B[0]),
                                   "taken": float((L.A[0] + L.u * L.Wb[0]) / (L.B[0] + L.u * L.W))}
for planner in ("soft", "threshold"):
    for N in (1000, 20000):
        for fz in (False, True):
            a = [CY.alternation(CY.root_chain(planner, N, 30, s, freeze=fz)) for s in range(400)]
            out["cycles"]["root_chain"][f"{planner}_N{N}_{'frozen' if fz else 'loop'}"] = {
                k: [float(np.mean([v[k] for v in a])), float(np.std([v[k] for v in a], ddof=1))] for k in a[0]}

# basins
cells, pl = BA.path_readout()
out["basins"] = {"path_cells": [[c["task"], len(c["hist"]), c["lam1000"]] for c in cells], "scan": [], "settings": {}}
clean = lambda o: {k: ({str(a): (v.tolist() if hasattr(v, "tolist") else v) for a, v in x.items()} if isinstance(x, dict)
                       else x.tolist() if hasattr(x, "tolist") else x) for k, x in o.items()}
for r in (25, 50, 70, 100, 300, 1000, 2000, 5000, 1e4, 3e4, 5e4, 1e5, 3e5, 1e6):
    o = clean(BA.predict(pl, cells, r))
    out["basins"]["scan"].append({k: o[k] for k in ("ratio", "late", "above", "two_state_cells", "only_low", "only_high")})
for name, A in (("only_low", 2000.0), ("both", 25.0), ("only_high", 0.05)):
    o = clean(BA.predict(pl, cells, 50000 / A))
    pn = clean(BA.predict(lat, seen, 50000 / A))
    out["basins"]["settings"][name] = {"N": 50000, "A": A, "path": o, "old_panel_late": pn["late"],
                                       "old_panel_two_state_cells": pn["two_state_cells"]}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))
g = out["growth"]
for k, v in g.items():
    f = v["frozen_N1000"]; f5 = v["frozen_N5000"]
    print(k, "noise-only x1 %.2f late %.2f change %+.2f peak %d | N5000 x1 %.2f late %.2f peak %d" % (
        f["x1"], f["late10"], f["change"], f["peak_round"], f5["x1"], f5["late10"], f5["peak_round"]),
        "| population max |err| %.1e pooling %.1e" % (max(map(abs, v["population_error_by_round"])), v["max_abs_pooling_bias_frozen"]))
c = out["cycles"]
print({k: v for k, v in c.items() if k not in ("unstable", "convergent", "root_chain")})
for k, v in c["root_chain"].items():
    print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})
for s in out["basins"]["scan"]:
    print(s)
for k, s in out["basins"]["settings"].items():
    print(k, s["A"], {a: round(b, 2) for a, b in s["path"]["late"].items()}, s["path"]["above"], "old panel", {a: round(b, 2) for a, b in s["old_panel_late"].items()})
