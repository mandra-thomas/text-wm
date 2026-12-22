"""The competence rule on the planted learners (design, sections 7 and 8.6; review M1 and m3).

    python scripts/research/PBST_planted_competence.py ITEMS.json OUT.json [reps] [seeds] [workers]

For each planted learner, noise 1 and 2, `reps` replicates of `seeds` seeds (seed = 1000 x replicate + k, as
planted.study): competence (PBST_main.competence) of the uncoupled full-support run at the end checkpoint, neutral line.
The planted learners have no stage-1 run, so the stage-1 half of the gate is not exercised here. Reported per learner
and noise: the share of seed-runs that pass under the rule (KL + retries) and under the earlier rule (KL + retries +
carried), and the share of replicates whose seeds pass the 80% gate. Requirement (design, 8.6): every learner except
"coarse" passes in at least 95% of seed-runs under the rule, and "coarse" fails the 80% gate.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.pbst import analysis as AN, planted as PL                                         # noqa: E402

_spec = importlib.util.spec_from_file_location("PBST_main", Path(__file__).with_name("PBST_main.py"))
M = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(M)
_I = None


def cell(job):
    items, acc, noise, rep, ns = job
    global _I
    if _I is None:
        _I = AN.Items(json.load(open(items)))
    new, old = [], []
    for k in range(ns):
        L = PL.run(acc, _I, 0, "full", 1000 * rep + k, noise)[-1, :, 2]
        c = M.competence(L, _I)
        new.append(c["pass"]); old.append(c["pass"] and c["carried"] >= M.REG_NATS)
    return acc, noise, float(np.mean(new)), float(np.mean(old))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    items, out = sys.argv[1], sys.argv[2]
    reps, ns, w = (int(x) for x in (sys.argv[3:6] + ["20", "32", "8"][len(sys.argv) - 3:])[:3])
    jobs = [(items, a, nz, r, ns) for a in PL.ACCOUNTS for nz in (1.0, 2.0) for r in range(reps)]
    res = {}
    with ProcessPoolExecutor(w) as ex:
        for acc, nz, sn, so in ex.map(cell, jobs, chunksize=4):
            res.setdefault(f"{acc}|noise{nz:g}", []).append((sn, so))
    tab = {}
    for k, v in res.items():
        v = np.array(v)
        tab[k] = {"pass_share": round(float(v[:, 0].mean()), 4), "pass_share_old_rule": round(float(v[:, 1].mean()), 4),
                  "gate_met_share": float((v[:, 0] >= M.SEED_SHARE).mean()),
                  "gate_met_share_old_rule": float((v[:, 1] >= M.SEED_SHARE).mean())}
    req = {k: (t["gate_met_share"] == 0.0 if k.startswith("coarse|") else t["pass_share"] >= 0.95) for k, t in tab.items()}
    json.dump({"replicates": reps, "seeds": ns, "rule": "KL <= 0.5 x constant and retries >= 2 nats (uncoupled run only)",
               "learners": tab, "requirement_met": req, "all_met": all(req.values())}, open(out, "w"), indent=1)
    for k, t in tab.items():
        print(f"{k:22s} {t} {'ok' if req[k] else 'REQUIREMENT NOT MET'}")
    print("all met:", all(req.values()))
