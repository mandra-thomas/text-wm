"""Toy rerun with a genuinely non-selective frontier: copies on take steps drawn from the whole dataset, stratified
by step index to match SEL's step-position distribution, at 1/16, 1/8, 1/4, 1/2, 1 of SEL's count.
Compare with the design's within-episode NSEL (64% settled)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]   # repository root
import numpy as np
from multiprocessing import Pool
R = str(ROOT)
sys.path.insert(0, R); sys.path.insert(0, R + "/scripts/research")
from wf.research.si import world as W, items as I, toy as T, metrics as M
import SI_toy_pilot as S
recs = json.load(open(R + "/runs_mock/si/probes.json"))["main_E1"]
PI = S.oracle_matrix(recs); mk = S.masks(recs)
DOSES = (0.0625, 0.125, 0.25, 0.5, 1.0)
def rows_with_targets(eps, rows, target, rng):
    X, y = [], []
    for k, (ei, si, h, obj, out, f) in enumerate(rows):
        line = eps[ei].line
        X.append(T.features(h, T.task_feats(line, obj), "interactive")); y.append(out)
        if k in target:
            for _ in range(2):
                X.append(T.features(h, T.task_feats(W.sample_line(rng), obj), "interactive")); y.append(out)
    return np.array(X), np.array(y)
def score(P):
    return M.inappropriate_dependence(P, mk["D_all"])["tv"], M.legitimate_use(P, PI, mk["U_rel"])["loss"]
def job(seed):
    eps = I.gen_episodes(W.E1, "same", 0.2, 20000, seed); rows = T.take_rows(W.E1, eps)
    Xp = T.probe_design({"E1": W.E1}, recs, "interactive")
    out = {}
    for arm in ("N", "SEL", "NSEL25", "NSEL50", "NSEL"):
        X, y, _, _ = T.arm_rows(W.E1, eps, rows, arm, seed, "interactive")
        out[arm] = score(T.predict(T.fit(X, y), Xp))
    sel = [k for k, r in enumerate(rows) if W.settle_family(r[5]) is not None]
    rng = np.random.default_rng([seed, 99])
    by_step = {}
    for k, r in enumerate(rows): by_step.setdefault(r[1], []).append(k)
    sel_by_step = {}
    for k in sel: sel_by_step[rows[k][1]] = sel_by_step.get(rows[k][1], 0) + 1
    share_settled = {}
    for d in DOSES:
        target = set()
        for st, cnt in sel_by_step.items():
            n = int(np.floor(cnt * d + rng.random()))
            target.update(rng.choice(by_step[st], size=min(n, len(by_step[st])), replace=False).tolist())
        X, y = rows_with_targets(eps, rows, target, rng)
        out[f"G{d}"] = score(T.predict(T.fit(X, y), Xp))
        share_settled[d] = len(target & set(sel)) / max(len(target), 1)
    return out, share_settled
if __name__ == "__main__":
    with Pool(6) as p: res = p.map(job, range(6))
    print("share settled in global NSEL targets (seed 0):", {k: round(v, 3) for k, v in res[0][1].items()})
    keys = list(res[0][0])
    for k in keys:
        print(k, "ID %.4f  L %.5f" % tuple(np.mean([r[0][k] for r in res], axis=0)))
    delta = 0.0023
    for lab, fr in (("design NSEL (within-episode)", ["N", "NSEL25", "NSEL50", "NSEL"]),
                    ("global NSEL, 3 doses", ["N", "G0.25", "G0.5", "G1.0"]),
                    ("global NSEL, 5 doses", ["N"] + [f"G{d}" for d in DOSES])):
        fa = np.array([M.frontier_advantage([r[0][a] for a in fr], *r[0]["SEL"])["fa"] for r in res])
        from scipy import stats
        t = fa.mean() / (fa.std(ddof=1) / np.sqrt(len(fa)))
        print(f"{lab}: SEL FA mean {fa.mean():+.5f} ({fa.mean()/delta:+.2f} delta), one-sided p {stats.t.sf(t, len(fa)-1):.3f}")
