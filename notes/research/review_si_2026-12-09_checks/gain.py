"""Toy check: seed SD of the primary legitimate-use loss difference (L) against a history-reading-differenced
task-gain measure G = mean[KL(pi||pbar_model) - KL(pi||p)], pbar_model = model's own mean of aligned/other probs."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]   # repository root
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from wf.research.si import world as W, items as I, toy as T, metrics as M
import SI_toy_pilot as S
recs = json.load(open(ROOT / "runs_mock" / "si" / "probes.json"))["main_E1"]
PI = S.oracle_matrix(recs); mk = S.masks(recs)
def job(seed):
    eps = I.gen_episodes(W.E1, "same", 0.2, 20000, seed); rows = T.take_rows(W.E1, eps)
    Xp = T.probe_design({"E1": W.E1}, recs, "interactive")
    out = {}
    for arm in ("N", "SEL", "DUP", "NSEL25", "NSEL"):
        X, y, D, _ = T.arm_rows(W.E1, eps, rows, arm, seed, "interactive")
        P = T.predict(T.fit(X, y), Xp)
        m = mk["U_rel"]; i, j = M.LI["al_I"], M.LI["ot_I"]
        pa, po, qa, qo = P[m, i], P[m, j], PI[m, i], PI[m, j]
        L = 0.5 * (M.kl_bern(qa, pa) + M.kl_bern(qo, po))
        pb = (pa + po) / 2
        Lbar = 0.5 * (M.kl_bern(qa, pb) + M.kl_bern(qo, pb))
        out[arm] = (float(L.mean()), float((Lbar - L).mean()), M.inappropriate_dependence(P, mk["D_all"])["tv"])
    return out
if __name__ == "__main__":
    with Pool(6) as p: res = p.map(job, range(6))
    delta = 0.0023
    for arm in ("SEL", "DUP", "NSEL25", "NSEL"):
        dL = np.array([r[arm][0] - r["N"][0] for r in res]); dG = np.array([r[arm][1] - r["N"][1] for r in res])
        print(f"{arm}: mean dL {dL.mean():+.5f} sd {dL.std(ddof=1)/delta:.2f} delta | mean dG {dG.mean():+.5f} sd {dG.std(ddof=1)/delta:.2f} delta")
    print("N: L", np.mean([r["N"][0] for r in res]), "G", np.mean([r["N"][1] for r in res]), "V", M.legitimate_use(PI, PI, mk["U_rel"])["value"])
