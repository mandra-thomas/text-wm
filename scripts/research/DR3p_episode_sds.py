"""DR3p design input: per-episode SDs of the exact-policy-value regret and of the take-first indicator, for the perfect
and partial learners of DR's arms on the LR1 design set (no trained model). They replace W8c's path-measure SDs as the
episode-sampling part of the power simulation (notes/research/DR3p_design.md, section 11). CPU.

    python scripts/research/DR3p_episode_sds.py --set DESIGN_SET.json --out OUT.json [--n 100]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wf.research.dr3p import episodes as E
from wf.research.dr3p import policy as PV
from wf.research.w8c import core as C
from wf.research.w8c.sim import predictor

NAMES = ["learner_DR_rm1", "learner_DR_rp1", "partial|learner_DR_rp1|0.83", "partial|learner_DR_rm1|0.96",
         "partial|learner_DR_rph|0.88", "partial|learner_DR_rmh|0.88"]


def unit(args):
    set_path, name, n = args
    rec = E.read(set_path)
    pairs = E.specs_of(rec)
    pick = [p for p in pairs if p[0] == "T"][:n] + [p for p in pairs if p[0] == "L"][:n]
    specs, strata = [s for _, s in pick], np.array([st for st, _ in pick])
    p = E.params(rec["gen"])
    o = np.array([v for v, _ in PV.episode_values(C.Cached(C.Exact(rec["gen"])), specs, p, "voi")])
    ev = PV.episode_values(C.Cached(predictor(name, rec["gen"])), specs, p, "voi")
    r = 100 * (o - np.array([v for v, _ in ev]))
    tf = np.array([a[0] == "take" for _, a in ev], float)
    out = {}
    for s in ("T", "L"):
        m = strata == s
        out[s] = {"n": int(m.sum()), "regret_mean": float(r[m].mean()), "regret_ep_sd": float(r[m].std(ddof=1)),
                  "take_first": float(tf[m].mean()), "take_first_ep_sd": float(tf[m].std(ddof=1))}
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    with ProcessPoolExecutor(len(NAMES)) as ex:
        res = dict(ex.map(unit, [(a.set, nm, a.n) for nm in NAMES]))
    json.dump({"set": a.set, "n_per_stratum": a.n, "results": res}, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
