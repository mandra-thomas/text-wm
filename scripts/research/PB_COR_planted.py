"""Planted learners through the frozen analysis (notes/research/PB_COR_design.md, section 4). Each arm is replaced by the
perfect learner of its data plus small seed noise; extra planted models stand for the rival accounts: a learner that keeps
the settled effect after a correct repair, one that lost competence, one that ignores the task line. The analysis must
return the intended reading for every one of them. No trained model is read.

    python scripts/research/PB_COR_planted.py --refs DESIGN_DIR --out DIR --procs 24"""
import argparse
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import PB_COR_analysis as A  # noqa: E402
from wf.research.pbcor import inject as I, measure as M, plan as PN, probes as PR  # noqa: E402

LEARNER = {"ML": "obs", "SAME": "int", "REPLAY": "int", "IPW": "int", "IPWC": "clip_10.0", "IPWH": "clip_10.0", "IPWT": "obs", "SOFTINT": "int",
           "SOFTOBS": "obs", "CONS": "cons_1.0", "RANDLINE": "rand_0.5", "MIX": "mix_0.1"}
SEEDS = list(range(16))


def jit(p, sd, rng, shared=None):
    x = M.logit(np.clip(p, 2e-3, 1 - 2e-3)) + rng.normal(0, sd, p.shape)
    if shared is not None:
        x = x + shared
    return 1 / (1 + np.exp(-x))


def trees(a):
    gen, seed, n = a
    al, ne, goals, out = [], [], [], {k: [] for k in ("obs", "clip_10.0", "mix_0.1", "rand_0.5", "cons_1.0")}
    for g, h in PN.roots(gen, 95000 + seed, n):
        t = PN.ExactTree(gen, g, g, h, 0.5)
        al.append(PN.normalise(t.masses(("int",)))); goals.append(g)
        ne.append(PN.normalise(PN.ExactTree(gen, 2, g, h, 0.5).masses(("int",))))
        for k, kk in (("obs", ("obs",)), ("clip_10.0", ("clip", 10.0)), ("mix_0.1", ("mix", 0.1))):
            out[k].append(PN.normalise(t.masses(kk)))
        for k, v in PN.line_learner(gen, g, h, 0.5, [("rand", 0.5), ("cons", 1.0)]).items():
            out[f"{k[0]}_{k[1]}"].append(v)
    st = lambda z: tuple(np.stack([x[i] for x in z]) for i in range(3))  # noqa: E731
    return gen, seed, st(al), st(ne), np.array(goals), {k: st(v) for k, v in out.items()}


def plan_of(a):
    gen, seed, al, ne, goals, L = a
    q = PN.expectimax(*al)
    res = {}
    for arm, k in LEARNER.items():
        rng = np.random.default_rng([seed, zlib.crc32(arm.encode())])
        f = al if k == "int" else L[k]
        nz = lambda p: tuple(np.clip(np.where(x > 0, x * np.exp(rng.normal(0, 0.05, x.shape)), 0), 0, 1) for x in p)  # noqa: E731
        f_al, f_ne = nz(f), nz(ne)
        X = I.Distortion(f_al, f_ne, al, ne, goals, seed)
        P = {"own": f_al, "own_neutral": f_ne, "exact": al, "exact_neutral": ne, "inj_none": X.inject()}
        P.update({f"inj_{v}": X.inject(v) for v in ("hist", "depth", "mean", "shuf")}); P.update({f"rem_{v}": X.remove(v) for v in ("hist", "depth", "mean")})
        res[arm] = {v: {m: float(r[m].mean()) for m in A.PLANK} for v, r in ((v, PN.evaluate(p, al, q)) for v, p in P.items())}
    return gen, seed, res


def build(refs: Path, plans: dict, variant: str) -> dict:
    D = {}
    for g in A.GENS:
        pr = PR.read(refs / f"probes_{g}.jsonl.gz"); s = np.array([r["stratum"] for r in pr])
        z = np.load(refs / f"allrefs_{g}_0.5.npz")
        tr, ob = z["int"], z["obs"]
        settled = np.isin(s, M.SETTLED)
        for arm, k in LEARNER.items():
            for seed in SEEDS:
                rng = np.random.default_rng([seed, zlib.crc32(arm.encode()), 1])
                p = jit(z[k], 0.15, rng)
                if variant == "learner_spill" and arm not in ("SAME", "REPLAY"):        # the learner, not the data, carries it
                    p[settled, 0] = jit(tr[settled, 0], 0.15, rng, 1.5)
                if arm == "ML" and variant == "data_spill":                              # the confounded signal, generalised
                    p[settled, 0] = jit(tr[settled, 0], 0.15, rng, 1.5)
                if variant == "incompetent" and arm == "IPW":
                    p = jit(0.5 * tr + 0.5 * tr[np.isin(s, M.UT)].mean(), 0.5, rng)
                if variant == "blank" and arm == "IPW":
                    p = jit(np.repeat(tr[:, 2:], 3, 1), 0.15, rng)
                m = M.measures(p, tr, ob, s, g, [r["len"] for r in pr]); m.update(A.registered(p, s))
                w = {k2: [1.0] * 6 for k2 in ("ess_share", "mean", "max", "q99", "q999", "top_0.1pct_mass")}
                D.setdefault((g, arm), {})[seed] = {"measures": m, "plan": {"variants": plans[(g, seed)][arm]},
                                                    "meta": {"seed": seed, "weights": w, "log": {"share_steps_clipped": 0.0}}}
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--episodes", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.procs) as ex:
        ts = list(ex.map(trees, [(g, s, a.episodes) for g in A.GENS for s in SEEDS]))
        plans = {(g, s): r for g, s, r in ex.map(plan_of, ts)}
    S = {}
    for v in ("data_spill", "learner_spill", "incompetent", "blank"):
        R = A.analyse(build(Path(a.refs), plans, v))
        S[v] = {"primary": {k: [x["reading"], x["holm"]] for k, x in R["primary"].items()}, "gate": R["gate"],
                "arms": {k: [x["reading"], x["inapp"][0], x.get("legit", [None])[0], x["kl"][0], x.get("reg_nats_all", [None])[0]] for k, x in R["arms"].items()},
                "regret": {k: [round(x[y]["regret"][0], 2) for y in ("own", "inj_none", "inj_hist", "inj_depth", "inj_mean", "inj_shuf", "rem_hist", "rem_mean")] for k, x in R["plan"].items()}}
        if v == "data_spill":
            (out / "planted_report.md").write_text(A.report(R))
    (out / "planted.json").write_text(json.dumps(S, indent=1))
    for v, x in S.items():
        print("==", v, json.dumps(x["primary"]), json.dumps(x["gate"]))
        for k, y in x["arms"].items():
            if v == "data_spill" or k.endswith(" IPW"):
                print("  ", k, y[0], [None if z is None else round(z, 3) for z in y[1:]])
    for k, y in S["data_spill"]["regret"].items():
        print("regret own,none,hist,depth,mean,shuf,remhist,remmean", k, y)


if __name__ == "__main__":
    main()
