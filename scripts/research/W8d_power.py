"""W8d precision simulation (design section 8): one-sample t test over seeds, Holm first step and alpha 0.05, the
"no difference" reading (90% interval within +-2 and not significant), and the minimum detectable effect at 80% power."""
import sys as _sys
import numpy as np
from scipy import stats
rng = np.random.default_rng(1)
R = 20000
def sim(n, sd, delta, margin=2.0):
    x = rng.normal(delta, sd, size=(R, n))
    m, s = x.mean(1), x.std(1, ddof=1)
    se = s/np.sqrt(n)
    t = m/se
    p = 2*stats.t.sf(np.abs(t), n-1)
    h90 = stats.t.ppf(0.95, n-1)*se
    within = (m-h90 >= -margin) & (m+h90 <= margin)
    return (p <= 0.05/3).mean(), (p <= 0.05).mean(), (~(p <= 0.05) & within).mean(), np.median(stats.t.ppf(0.975, n-1)*se)
for n, sds in ((6, (0.5, 1.0, 1.6, 2.5)), (5, (1.0, 1.6, 2.5, 3.5))):
    print(f"n={n}")
    for sd in sds:
        row = []
        for d in (0, 1, 2, 3, 4, 5):
            a, b, c, hw = sim(n, sd, d)
            row.append(f"d={d}: {a:.2f}/{b:.2f};{c:.2f}")
        print(f"  sd={sd}: median 95% half-width {hw:.2f} | " + " | ".join(row))
# MDE (80%) at alpha/3 and alpha
for n in (5, 6):
    for sd in (0.5, 1.0, 1.6, 2.5, 3.1, 3.5):
        for alpha in (0.05/3, 0.05):
            d = 0.0
            while True:
                d += 0.05
                x = rng.normal(d, sd, size=(8000, n)); m, s = x.mean(1), x.std(1, ddof=1)
                p = 2*stats.t.sf(np.abs(m/(s/np.sqrt(n))), n-1)
                if (p <= alpha).mean() >= 0.8: break
            print(f"MDE80 n={n} sd={sd} alpha={alpha:.4f}: {d:.2f}")


# ---- revised operating characteristics (reviews M6 and N1): S3 at alpha (S1 rejected first) and alpha/2, and the
# V3 secondary. Run with --revised.
import sys  # noqa: E402
REVISED = r"""
import numpy as np
from scipy import stats
rng = np.random.default_rng(2)
R = 20000
def sim(n, sd, d, alpha, margin=2.0):
    x = rng.normal(d, sd, size=(R, n)); m, s = x.mean(1), x.std(1, ddof=1); se = s/np.sqrt(n)
    p = 2*stats.t.sf(np.abs(m/se), n-1); h90 = stats.t.ppf(0.95, n-1)*se
    w = (m-h90 >= -margin) & (m+h90 <= margin); sig = p <= alpha
    return sig.mean(), (~sig & w).mean(), (~sig & ~w).mean()
def mde(n, sd, alpha):
    d = 0.0
    while True:
        d += 0.05
        x = rng.normal(d, sd, size=(8000, n)); m, s = x.mean(1), x.std(1, ddof=1)
        if (2*stats.t.sf(np.abs(m/(s/np.sqrt(n))), n-1) <= alpha).mean() >= 0.8: return d
for al in (0.05, 0.025):
  print(f"n=6, S3 judged at alpha={al} (0.05: S1 rejected first, the expected case; 0.025: S1 not rejected)")
  for sd in (0.7, 1.0, 1.4):
    cells = []
    for d in (0, 1, 2, 3):
        a, b, c = sim(6, sd, d, al)
        cells.append(f"true {d}: diff {a:.2f}, no diff {b:.2f}, not det {c:.2f}")
    print(f"sd {sd}: " + " | ".join(cells) + f" | MDE80 {mde(6, sd, al):.2f}")
print("V3 secondary (difference of two models), n=6, alpha 0.05 unadjusted")
for sd in (2.3, 3.25, 4.0):
    print(f"sd {sd}: MDE80 {mde(6, sd, 0.05):.2f}; true 0 no diff {sim(6, sd, 0, 0.05)[1]:.2f}")
"""
if "--revised" in sys.argv:
    exec(REVISED)
