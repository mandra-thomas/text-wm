"""V3: with ESp_power.sim unchanged, how often does a true null (no drop, flat ladder) give T3 'no difference' while T1
is 'not determined' -- a case the version-2 table routes to I.14 'not determined' (no row reads T3 alone on the null
side, while I.9 reads T3 alone on the drop side)."""
import numpy as np
from scripts.research.ESp_power import sim
for sdA, sdD in ((0.35, 0.35), (0.45, 0.35), (0.45, 0.5)):
    dA, _, eA = sim(0.0, sdA, 0.25, seed=2); dD, _, eD = sim(0.0, sdD, 0.25, seed=4)
    undA = ~eA & ~dA
    print(f"sdA {sdA} sdD {sdD}: P(I.10 = T3 nd & T1 nd) {np.mean(eD & eA):.2f};  "
          f"P(T3 nd & T1 not determined -> I.14) {np.mean(eD & undA):.2f};  P(T3 nd) {eD.mean():.2f}")
