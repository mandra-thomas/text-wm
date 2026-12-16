"""Exact learners of every arm, before any model is trained (notes/research/PB_COR_design.md, section 4). CPU.

    python scripts/research/PB_COR_design.py --out DIR --procs 24 [--episodes 96]

Writes DIR/probes_<gen>.jsonl.gz (the study's probe files), DIR/design_learners.json: for each generator and logger
exploration share, the probe readings and the planner's regret decomposition for the perfect learner of every arm, and
the weights' effective sample sizes."""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbcor import data as D, exact as X, measure as M, plan as PN, probes as PR  # noqa: E402

KINDS = [("int",), ("obs",), ("clip", 5.0), ("clip", 10.0), ("clip", 20.0), ("clip", 50.0), ("mix", 0.05), ("mix", 0.1),
         ("mix", 0.25), ("rand", 0.25), ("rand", 0.5), ("rand", 1.0), ("cons", 0.1), ("cons", 0.3), ("cons", 1.0), ("cons", 3.0)]
TREE_KINDS = [k for k in KINDS if k[0] in ("obs", "clip", "mix")]
PROBE_SEED = 7100


def _ref(a):
    pr, k, eps = a
    return PR.reference(pr, k, eps)


def _tree(a):
    gen, g, h, eps = a
    t = PN.ExactTree(gen, g, g, h, eps)
    out = {k: PN.normalise(t.masses(k)) for k in [("int",)] + TREE_KINDS}
    out.update(PN.line_learner(gen, g, h, eps, [k for k in KINDS if k[0] == "rand" or k == ("cons", 1.0)]))
    nt = PN.ExactTree(gen, 2, g, h, eps)                        # the exact model under the neutral line: no task use
    out[("blank",)] = PN.normalise(nt.masses(("int",)))
    ex = tuple(x[None] for x in out[("int",)])
    q = PN.expectimax(*ex)
    return {str(k): {m: float(v[0]) for m, v in PN.evaluate(tuple(x[None] for x in p), ex, q).items()}
            for k, p in out.items()}


def _ess(a):
    gen, eps, seed = a
    d = D.episodes(gen, "P", eps, 5000, seed)
    q = D.exact_quantities(gen, eps, d, targets=False)
    uni = np.full_like(q["logm"], -np.log(24.0))
    return {"exact": D.weight_report(D.cumulative(q["logm"], q["logmu"], None)),
            "exact_clip10": D.weight_report(D.cumulative(q["logm"], q["logmu"], 10.0)),
            "transcript_clip10": D.weight_report(D.cumulative(uni, q["logm"], 10.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--episodes", type=int, default=96)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"kinds": [str(k) for k in KINDS]}
    with ProcessPoolExecutor(a.procs) as ex:
        prs = dict(zip(("LR1", "LR9"), ex.map(PR.build, ("LR1", "LR9"), (PROBE_SEED, PROBE_SEED))))
        for gen, pr in prs.items():
            PR.write(out / f"probes_{gen}.jsonl.gz", pr)
            res[f"probes_sha_{gen}"] = PR.sha(pr)
        print("probes", time.strftime("%T"), flush=True)
        for gen, pr in prs.items():
            s = [r["stratum"] for r in pr]
            for eps in (0.5, 0.2):
                kinds = KINDS if eps == 0.5 else [k for k in KINDS if k[0] != "cons"]
                parts = [pr[i::24] for i in range(24)]
                refs = {}
                jobs = [(p, k, eps) for k in kinds for p in parts]
                rr = list(ex.map(_ref, jobs, chunksize=1))
                for i, k in enumerate(kinds):
                    arr = np.empty((len(pr), 3))
                    for j in range(24):
                        arr[j::24] = rr[i * 24 + j]
                    refs[k] = arr
                for k in kinds:
                    res[f"{gen}|{eps}|{k}"] = {"probe": M.measures(refs[k], refs[("int",)], refs[("obs",)], s, gen)}
                if eps == 0.5:                                        # the study's logger: the probe references
                    np.savez(out / f"refs_{gen}.npz", int=refs[("int",)], obs=refs[("obs",)])
                np.savez(out / f"allrefs_{gen}_{eps}.npz", **{"_".join(map(str, k)): v for k, v in refs.items()})
                blank = np.repeat(refs[("int",)][:, 2:], 3, axis=1)
                res[f"{gen}|{eps}|('blank',)"] = {"probe": M.measures(blank, refs[("int",)], refs[("obs",)], s, gen)}
                trees = list(ex.map(_tree, [(gen, g, h, eps) for g, h in PN.roots(gen, 9100, a.episodes)]))
                for k in trees[0]:
                    res.setdefault(f"{gen}|{eps}|{k}", {})["plan"] = {m: float(np.mean([t[k][m] for t in trees])) for m in trees[0][k]}
                e = list(ex.map(_ess, [(gen, eps, 9200 + i) for i in range(16)]))
                res[f"{gen}|{eps}|ess"] = {w: {m: np.mean([x[w][m] for x in e], axis=0).tolist() for m in e[0][w]} for w in e[0]}
                print(gen, eps, time.strftime("%T"), flush=True)
                json.dump(res, open(out / "design_learners.json", "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict) and "probe" in v:
            p, q = v["probe"], v.get("plan", {})
            print(k, " ".join(f"{m}={p[m]:.3f}" for m in ("goal_take", "goal_look", "legit", "inapp", "inapp_take", "inapp_look", "kl", "brier", "shift_settled") if m in p),
                  "|", " ".join(f"{m}={100 * q[m]:.2f}" for m in ("regret", "reg_settled", "reg_premature", "reg_wrong_box", "reg_deferred", "reg_wrong_info", "reg_pass_info", "n_info", "v_star") if m in q))


if __name__ == "__main__":
    main()
