"""Decisive-object balance and exposure range for the proposed seeds (design section 8: main 1500-1531, pilot 1590-1593)."""
import sys, numpy as np
sys.path.insert(0, "/home/user/text-wm")
from wf.research.esv2 import world as W
for name, seeds in (("main first 16", range(1500, 1516)), ("main 32", range(1500, 1532)), ("pilot", range(1590, 1594))):
    sds = [W.seed_design(s) for s in seeds]
    d = [sd.os_decisive for sd in sds]
    w = np.array([[sd.weights[s] for s in W.PRIMARY] for sd in sds])
    print(f"{name:14s} coin-decisive {sum(d)}/{len(d)}; s03 weight range {w[:,3].min():.3f}-{w[:,3].max():.3f} "
          f"(ratio {w[:,3].max()/w[:,3].min():.1f}); max within-seed ratio {max(r.max()/r.min() for r in w):.1f}")
