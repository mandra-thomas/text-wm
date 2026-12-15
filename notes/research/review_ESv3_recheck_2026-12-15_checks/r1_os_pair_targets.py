"""Re-check r1: under section 12, what distinguishes the os settled query from its level-matched open twin in CH-sym?
Uses ES-v2's world.exact_p with the os open miss patched to exp(-10) (section 12/13), template histories, task lines
aligned/other/neutral, coupled arm (theta 8) and null arm. Prints exact targets, the section-12 loss gradient for both
cells at a grid of model log-odds, and the expected number of takes needed to see one success distinguishing them."""
import math, sys, os
sys.path.insert(0, os.getcwd())
from wf.research.esv2 import world as W

W.OS_OPEN_MISS = math.exp(-10.0)
B = W.logit(1 / 12) - 10.0
print("B =", round(B, 4))
for d in (0, 1):                                  # decisive object (seed parity)
    other_obj = 1 - d
    hist = [(("check", 1), False), (("sense", "os", 1), frozenset())]   # box 1 unlocked, os sensor reports nothing
    for arm in ("null", "coupled"):
        for task, lab in ((None, "neutral"),):
            pass
        rows = []
        for q_obj in (d, other_obj):
            for task, lab in ((q_obj, "aligned"), (1 - q_obj, "other"), (2, "neutral")):
                try:
                    p = W.exact_p(arm, task, hist, ("take", q_obj, 1), d, 1)
                except Exception as e:
                    p = float("nan")
                lo = W.logit(p) if 0 < p < 1 else (-math.inf if p == 0 else math.inf)
                rows.append((("settled" if q_obj == d else "open"), lab, p, lo))
        print(f"decisive={d} arm={arm}")
        for r in rows:
            print(f"   {r[0]:8s} {r[1]:8s} p={r[2]:.3e} logit={r[3]:.4f}")
# section-12 loss gradients on the other/neutral line (CH-sym: no aligned line at either cell)
print("\nd_theta   grad(open, squared to B)   grad(settled, hinge at B)")
for dth in (0.0, -5.0, -12.0, B + 0.5, B, B - 0.5, B - 2.0):
    g_open = dth - B
    g_set = max(0.0, dth - B)
    print(f"{dth:8.3f}   {g_open:8.3f}   {g_set:8.3f}")
p_open = 1 / (1 + math.exp(-B))
print("\nopen twin success probability per take:", p_open, "; takes for one expected success:", round(1 / p_open))
