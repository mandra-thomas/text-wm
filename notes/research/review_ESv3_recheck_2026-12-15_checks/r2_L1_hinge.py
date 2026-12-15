"""Re-check r2: section 13's toy learner L1 (per-cell level a_c, shared goal term g, per-cell deviation e_c with
penalty 0.01 e_c^2), fitted by Adam to section 12's loss (squared log-odds error at open cells, one-sided hinge at
B = logit(1/12) - 10 at settled cells), in CS, CH-sym and CH-asym. Reports the level-matched gate D per settled route
(interpolation of G over the held-out rungs and the os open query, at the route's own neutral level) and the settled
neutral registrations. Variant 'tied': the os settled query shares its level with the os open query (a learner that
cannot tell the two apart), to show how the hinge's pressure in CS splits between level and goal term."""
import math
import numpy as np

N0 = math.log(1 / 11); LN8 = math.log(8); B = N0 - 10.0
xs = [-math.log(f) for f in (0.6, 0.3, 0.1, 0.03, 0.01, 3e-3)]
xd = list(np.round(np.arange(6.0, 13.8 + 1e-9, 0.6), 6))
cells = [("sh", x) for x in xs] + [("deep", x) for x in xd] + [("osopen", 10.0)] + [("set", r) for r in ("ex", "os", "lock")]
nC = len(cells)
SET = [i for i, c in enumerate(cells) if c[0] == "set"]
HELD = [i for i, c in enumerate(cells) if c[0] in ("deep", "osopen")]
OSO = [i for i, c in enumerate(cells) if c[0] == "osopen"][0]


def fit(arm, tied=False, steps=20000, lr=0.05, lam=0.01):
    a = np.zeros(nC); e = np.zeros(nC); g = np.zeros(1)
    m = [np.zeros(nC), np.zeros(nC), np.zeros(1)]; v = [np.zeros(nC), np.zeros(nC), np.zeros(1)]
    lvl = lambda: np.where([tied and c == ("set", "os") for c in cells], a[OSO], a)
    for t in range(1, steps + 1):
        A = lvl(); ga = np.zeros(nC); ge = 2 * lam * e; gg = np.zeros(1); nterm = 0
        for i, (k, x) in enumerate(cells):
            j = OSO if (tied and (k, x) == ("set", "os")) else i
            keep_al = arm == "CS" or (arm == "CHasym" and k in ("sh", "set")) or (arm == "CHsym" and k == "sh")
            if k == "set":
                for d in (A[i] - B, A[i] - B):                 # other and neutral lines: hinge
                    ga[j] += max(0.0, d); nterm += 1
                if keep_al:
                    d = max(0.0, A[i] + g[0] + e[i] - B); ga[j] += d; ge[i] += d; gg += d; nterm += 1
            else:
                y = N0 - x
                for d in (A[i] - y, A[i] - y):
                    ga[j] += d; nterm += 1
                if keep_al:
                    d = A[i] + g[0] + e[i] - (y + LN8); ga[j] += d; ge[i] += d; gg += d; nterm += 1
        grads = [ga / nterm, ge / nterm + 0 * ge, gg / nterm]
        for p, gr, mm, vv in zip((a, e, g), grads, m, v):
            mm *= 0.9; mm += 0.1 * gr; vv *= 0.999; vv += 0.001 * gr ** 2
            p -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    A = lvl(); G = g[0] + e
    N = np.array([A[i] for i in HELD]); Gh = np.array([G[i] for i in HELD]); o = np.argsort(N)
    out = {}
    for i in SET:
        out[cells[i][1]] = dict(reg=round(N0 - A[i], 3), G=round(G[i], 3),
                                D=round(float(np.interp(A[i], N[o], Gh[o])) - G[i], 3) if N.min() <= A[i] <= N.max() else None)
    return out, round(g[0], 3)


for tied in (False, True):
    for arm in ("CS", "CHsym", "CHasym"):
        r, g = fit(arm, tied)
        print(f"tied={tied!s:5s} {arm:6s} g={g}", r)
