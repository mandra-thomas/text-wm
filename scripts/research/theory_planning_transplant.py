"""Planning transplant (theory_agent_experience.md section 4.7): predict DR3p's planner outcomes for each coupling arm
from r0's CACHED predictions (DR3p's archive) plus DR3's probe-measured excess, before comparing with DR3p's observed
per-seed values (prediction record: notes/research/theory_ae_prediction_record_2026-12-14_planning.md). CPU, one process.

    python scripts/research/theory_planning_transplant.py --code DR3P_CODE --run DR3P_ARCHIVE/run_full \
        --dr3 DR3_metrics.json --out notes/research/theory_ae_planning_transplant.json

DR3P_CODE is an export of origin/research/DR3p (git archive origin/research/DR3p wf | tar -x -C DR3P_CODE); its
W8c planners, exact policy values and cache reader are imported unchanged. Writes predictions only; the comparison is
scripts/research/theory_planning_compare.py. About 2 min per training seed."""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True); ap.add_argument("--run", required=True); ap.add_argument("--dr3", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", default="1401-1416")
ap.add_argument("--refs", default="none", choices=("none", "all"),
                help="also compute the exact-learner, partial-learner and planted references (slow: about 5 min a seed)")
args = ap.parse_args()
sys.path.insert(0, args.code)
from wf.research.dr3p import episodes as E, policy as PV
from wf.research.dr3p.lm import read_cache
from wf.research.w8c import core as C
from wf.research.w8c.sim import predictor as ref_predictor

WT = 0.05518
ARMS = ("rm1", "rmh", "rph", "rp1")
lo, hi = map(int, args.seeds.split("-"))
SEEDS = list(range(lo, hi + 1))
D3 = json.load(open(args.dr3))
RUN = Path(args.run)


class Tilted:
    """r0's cached predictions; goal takes with exact success strictly in (0, 1) shifted by delta(history length)."""
    def __init__(self, cache, role, gen, delta_of_len):
        self.cache, self.role, self.gen, self.d = cache, role, gen, delta_of_len
        self.name = "tilted"

    def dists(self, keys):
        out = []
        for k in keys:
            d = self.cache[k]
            g, h, a = k
            if a[0] == "take" and a[1] == g:
                ex = C.obs_dist_or_none(self.gen, C.task_line(g, self.role), h, a)
                if ex is not None and 1e-12 < float(ex[0]) < 1 - 1e-12:
                    p = float(np.clip(d[0], 1e-15, 1 - 1e-15))
                    x = math.log(p) - math.log1p(-p) + self.d(len(h))
                    q = 1.0 / (1.0 + math.exp(-x))
                    d = np.array([q, 1.0 - q])
            out.append(d)
        return out


def summary(pv, ov, groups):
    tf = np.array([a[0] == "take" for _, a in pv], float)
    v = np.array([x for x, _ in pv])
    reg = 100 * (ov - v)
    m = lambda x, g: float(x[groups[g]].mean())
    return {"tf_L": m(tf, "L"), "tf_T*": m(tf, "T*"), "tf_T": m(tf, "T"),
            "regret_nat": WT * m(reg, "T") + (1 - WT) * m(reg, "L"), "regret_T": m(reg, "T"), "regret_L": m(reg, "L")}


def contrast(a, b):
    return {"d_L": a["tf_L"] - b["tf_L"], "d_T*": a["tf_T*"] - b["tf_T*"], "cost_nat": a["regret_nat"] - b["regret_nat"],
            "cost_T": a["regret_T"] - b["regret_T"], "cost_L": a["regret_L"] - b["regret_L"]}


out = {"seeds": SEEDS, "per_seed": {}}
t0 = time.time()
for seed in SEEDS:
    rec = E.read(RUN / "refs" / "episodes" / "LR1" / f"seed{seed}.json")
    pairs = E.specs_of(rec)
    specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
    params = E.params("LR1")
    res = {}
    for planner in ("voi", "thr"):
        ov = np.array([v for v, _ in PV.episode_values(C.Cached(C.Exact("LR1")), specs, params, planner)])
        groups = {"T": [i for i, s in enumerate(strata) if s == "T"],
                  "T*": [i for i, s in enumerate(strata) if s == "T" and 1e-9 < ov[i] < 1 - 1e-9],
                  "L": [i for i, s in enumerate(strata) if s == "L"]}
        # T* is defined by the VOI oracle in DR3p; use the VOI oracle's set for both planners
        if planner == "voi":
            tstar = groups["T*"]
        groups["T*"] = tstar
        cache = read_cache(RUN / "lm" / "r0" / f"seed{seed}" / "aligned_cache.jsonl.gz")
        base = summary(PV.episode_values(C.Cached(PV.FromCache(cache, "aligned")), specs, params, planner), ov, groups)
        o_s = summary(PV.episode_values(C.Cached(C.Exact("LR1")), specs, params, planner), ov, groups)
        r = {"r0_aligned": base, "oracle": o_s}
        for arm in ARMS:
            pr = D3["per_run"][f"{arm}|{seed}"]; p0 = D3["per_run"][f"r0|{seed}"]
            dl = {L: pr[f"E_len{L}"] - p0[f"E_len{L}"] for L in range(6)}
            du = pr["E"] - p0["E"]
            for var, fn in (("L", lambda n, dl=dl: dl[min(n, 5)]), ("U", lambda n, du=du: du)):
                s_ = summary(PV.episode_values(C.Cached(Tilted(cache, "aligned", "LR1", fn)), specs, params, planner),
                             ov, groups)
                r[f"{arm}|{var}"] = {"summary": s_, "vs_r0": contrast(s_, base)}
            # exact references: perfect learner and the partial learner at DR3's slope 0.896 (no r0 model involved)
            refs = [] if args.refs == "none" else [("exact", ref_predictor(f"learner_DR_{arm}", "LR1")),
                    ("partial0.896", ref_predictor(f"partial|learner_DR_{arm}|0.896", "LR1"))]
            if arm == "rp1" and refs:
                refs.append(("partial0.83", ref_predictor(f"partial|learner_DR_{arm}|0.83", "LR1")))
            # post hoc diagnostic (not in the prediction record): exact predictions with only the unsettled goal takes
            # shifted by the arm's per-seed probe excess (W8c's Planted predictor): a level shift with no profile
            if refs:
                refs.append(("planted_E", C.Planted("LR1", "unsettled", D3["per_run"][f"{arm}|{seed}"]["E"]
                                                    - D3["per_run"][f"r0|{seed}"]["E"])))
            for nm, pred in refs:
                s_ = summary(PV.episode_values(C.Cached(pred), specs, params, planner), ov, groups)
                # the oracle (= perfect learner of r0's same-information data) as the r0 reference
                r[f"{arm}|{nm}"] = {"summary": s_, "vs_r0": contrast(s_, o_s)}
        res[planner] = r
    out["per_seed"][seed] = res
    print(seed, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(args.out, "w"), indent=1)
