import json, sys, math, numpy as np
sys.argv = [sys.argv[0]]
import importlib.util
spec = importlib.util.spec_from_file_location("sim", "scripts/research/W8e_scoping_sim.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
from wf.research.w8 import planner as PL
from wf.research.w8c import core as C
D = json.load(open("notes/research/W8e_perseed_probes.json"))
SCALE = {"low": {"1B": (0.15/0.259, 0.35/0.519), "7B": (0.06/0.091, 0.30/0.397)}, "probe": {"1B": (1, 1), "7B": (1, 1)}}
p = C.params(C.W8_CONFIG, "LR9")
for bracket in ("low", "probe"):
    res = {}
    for seed in range(3, 9):
        specs = PL.make_specs(p, 4027 + seed, 400)
        for size in ("1B", "7B"):
            ra, rn = D[f"{size}|{seed}|retry"]; la, ln = D[f"{size}|{seed}|locked"]
            fl = max(rn, 0.003); sr, sl = SCALE[bracket][size]
            S.OFF[size] = dict(floor=fl, retry=S.solve(fl, ra * sr), locked=S.solve(fl, la * sl))
            xw = np.array([e["xsuccess"] for e in C.run(specs, p, C.Cached(S.Mimic(size, "iso_with", seed)), "thr", diagnostics=False)])
            xo = np.array([e["xsuccess"] for e in C.run(specs, p, C.Cached(S.Mimic(size, "iso_without", seed)), "thr", diagnostics=False)])
            res[(size, seed)] = 100 * (xo - xw).mean()
    d = [res[("1B", s)] - res[("7B", s)] for s in range(3, 9)]
    print(bracket, "1B", [round(res[("1B", s)], 1) for s in range(3, 9)], "7B", [round(res[("7B", s)], 1) for s in range(3, 9)])
    print(bracket, "contrast per seed", [round(x, 1) for x in d], "mean %.2f sd %.2f" % (np.mean(d), np.std(d, ddof=1)))
