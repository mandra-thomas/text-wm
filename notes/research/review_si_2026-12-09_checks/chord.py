"""Bias of the piecewise-linear frontier when the tested arm lies exactly ON a smooth non-selective frontier
(null: no selectivity). Frontier shaped after the toy's interactive N/NSEL25/NSEL50/NSEL means."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]   # repository root
import numpy as np
from scipy import stats
sys.path.insert(0, str(ROOT))
from wf.research.si import metrics as M
delta = 0.0023
doses = np.array([0, .25, .5, 1.0]); Ls = np.array([0.0058, 0.0045, 0.0070, 0.0084])
ID = lambda d: 0.047 + 0.09 * np.exp(-d / 0.155)
c = np.polyfit(doses, Ls, 3); L = lambda d: np.polyval(c, d)
print("check fit IDs", np.round(ID(doses), 4), "losses", np.round(L(doses), 5))
for ds in (0.05, 0.1, 0.15, 0.2):
    fa = M.frontier_advantage([(ID(d), L(d)) for d in doses], ID(ds), L(ds))["fa"]
    print(f"null arm at dose {ds}: ID {ID(ds):.4f}, true loss {L(ds):.5f}, FA (no noise) {fa:+.5f} = {fa/delta:+.2f} delta")
rng = np.random.default_rng(1)
for ds in (0.1,):
    for n in (8, 12):
        for sd_id, sd_l in ((0.01, 0.7 * delta), (0.015, 1.0 * delta)):
            rej = []; fas = []
            for r in range(4000):
                f = []
                for s in range(n):
                    seed_shift = rng.normal(0, [sd_id / np.sqrt(2), sd_l / np.sqrt(2)])     # shared seed component (rho .5)
                    pts = [(ID(d) + seed_shift[0] + rng.normal(0, sd_id / np.sqrt(2)), L(d) + seed_shift[1] + rng.normal(0, sd_l / np.sqrt(2))) for d in doses]
                    x = (ID(ds) + seed_shift[0] + rng.normal(0, sd_id / np.sqrt(2)), L(ds) + seed_shift[1] + rng.normal(0, sd_l / np.sqrt(2)))
                    f.append(M.frontier_advantage(pts, *x)["fa"])
                f = np.array(f); fas.append(f.mean())
                rej.append(stats.t.sf(f.mean() / (f.std(ddof=1) / np.sqrt(n)), n - 1) < 0.05)
            print(f"dose {ds} n {n} sd_id {sd_id} sd_loss {sd_l/delta:.1f}d: mean FA {np.mean(fas)/delta:+.2f} delta, P(frontier component rejects) {np.mean(rej):.3f}")
