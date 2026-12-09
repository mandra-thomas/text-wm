"""Stage-1 gates on the toy's natural arm (interactive learner), v2 probes.
(1) Template-code check: is the U-template slope a measure of code learning, or of the dependence under study? Same
    learner and code, two logging policies: same-information (the pilot's) and the uniform tester (no policy
    composition). Also a direct code-reading slope: model (al_I - al_U) on oracle (al_I - al_U), informative unsettled.
(2) Competence AUC (analysis.competence): unsettled vs settled failures under ne_U, with and without the sparsely
    supported locked twins among the failures.
Usage: python m_gates.py PROBES_JSON   (the v2 probe sets written by SI_oracle_demo.py --probes)"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from multiprocessing import Pool
from wf.research.si import world as W, items as I, toy as T, metrics as M, analysis as AN
recs = json.load(open(sys.argv[1]))["main_E1"]
PI = AN.oracle(recs); mk = AN.masks(recs)
def auc(a, b):
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())
def job(args):
    seed, pol = args
    eps = I.gen_episodes(W.E1, pol, 1.0 if pol == "tester" else 0.2, 20000, seed)
    rows = T.take_rows(W.E1, eps)
    X, y, _ = T.arm_rows(W.E1, eps, rows, "N", seed, "interactive")
    P = T.predict(T.fit(X, y), T.probe_design({"E1": W.E1}, recs, "interactive"))
    sl = M.use_slopes_by_template(P, PI, mk["U_rel"])
    m = mk["U_rel"]; dq = PI[m, M.LI["al_I"]] - PI[m, M.LI["al_U"]]; dp = P[m, M.LI["al_I"]] - P[m, M.LI["al_U"]]
    code = float((dq * dp).sum() / (dq ** 2).sum())
    c = M.LI["ne_U"]; fail = mk["D_all"] & (PI[:, c] == 0.0)
    fail_not_twin = fail & ~mk["twins"]
    comp = AN.competence(P, PI, mk)
    return seed, pol, sl, code, comp, auc(P[mk["U_all"], c], P[fail_not_twin, c]), int(fail.sum()), int((fail & mk["twins"]).sum()), \
        M.inappropriate_dependence(P, mk["H1"])["tv"], M.inappropriate_dependence(P, mk["twins"])["tv"]
if __name__ == "__main__":
    with Pool(6) as p:
        out = p.map(job, [(s, pol) for pol in ("same", "tester") for s in (0, 1, 2)])
    for seed, pol, sl, code, comp, auc_nt, nf, nft, idh, idt in out:
        print(f"{pol:6s} seed {seed}: slope_I {sl['slope_I']:.2f} slope_U {sl['slope_U']:.2f} ratio {sl['slope_U']/sl['slope_I']:.2f} "
              f"code slope {code:.2f} | competence AUC {comp['auc_unsettled_vs_settled_failure']:.3f} (failures {nf}, of which twins {nft}); "
              f"AUC without twins {auc_nt:.3f}; KL {comp['kl_model']:.4f} vs blind {comp['kl_blind']:.4f} pass {comp['pass']} | ID H1 {idh:.3f} twins {idt:.3f}")
