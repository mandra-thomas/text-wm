import numpy as np
from scipy import stats
from wf.research.esp import analysis as A
rng = np.random.default_rng(1)
bad = 0
for t in range(500):
    xs = {k: rng.normal(rng.normal(0, .3), rng.uniform(.1, .6), 23) for k in "abc"}
    r = A.read_family({k: (v, 0.25) for k, v in xs.items()})
    ps = {k: stats.ttest_1samp(v, 0).pvalue for k, v in xs.items()}
    order = sorted(ps, key=ps.get); run = 0; adj = {}
    for i, k in enumerate(order):
        run = max(run, min(1, (3 - i) * ps[k])); adj[k] = run
    for k in xs:
        lo, hi = stats.t.interval(1 - 2 * 0.05 / 3, 22, loc=xs[k].mean(), scale=stats.sem(xs[k]))
        eq = lo > -0.25 and hi < 0.25
        cls = "nd" if eq else ("diff+" if adj[k] <= .05 and xs[k].mean() > 0 else "diff-" if adj[k] <= .05 else "und")
        if not np.isclose(adj[k], r[k]["p_holm"]) or cls != r[k]["class"]: bad += 1
        c95 = stats.t.interval(.95, 22, loc=xs[k].mean(), scale=stats.sem(xs[k]))
        if not np.allclose(c95, r[k]["ci95"]): bad += 1
print("stat mismatches", bad)
# K1 90% interval
x = rng.normal(0.1, 0.2, 23)
lo, hi = stats.t.interval(.90, 22, loc=x.mean(), scale=stats.sem(x))
print("inside90", A.inside(x, .25, .9), lo > -.25 and hi < .25)
