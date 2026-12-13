"""Planted acceptance distributions; I.3 qualifier on the lock learner; extra learners the design lists but the code lacks."""
import sys
import numpy as np
from wf.research.esp import planted as PL, config as C
sys.path.insert(0, "scripts/research"); import ESp_planted as EP
nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 200
for noise in ("calibrated", "pessimistic"):
    res = PL.acceptance(nsim, noise)
    print("==", noise)
    for k, v in res.items():
        sh = {a: round(b, 3) for a, b in sorted(v["shares"].items(), key=lambda t: -t[1])}
        print(f"  {'PASS' if EP.verdict(k, v) else 'FAIL'} {k}: exp {v['expected_share']:.3f} forb {v['forbidden_share']:.3f} {sh}")
# I.3 qualifier on the DR3-like lock learner
spec = PL.PLANTED["DR3-like lock (1.1 nats) with a masked artifact"][0]
outs = PL.run(spec, nsim, "calibrated")
q = [("I.3" in o["block_I"]["rm1|LOCK"]["qualifiers"]) for o in outs]
rho = [o["block_I"]["rm1|LOCK"]["context"]["rho"] for o in outs]
print("lock learner: share with I.3 qualifier", np.mean(q), "rho mean", np.mean(rho))
# sloped null ladder (design: I.0 expected)
def sloped(c, N):
    return np.full_like(N, {"L0": 0.3, "L1": 0.15, "L2": 0.0, "L3": -0.15, "L4": -0.3}.get(c, 0.0))
outs = PL.run({"r0": sloped}, nsim, "calibrated")
print("sloped null ladder (r0 A = -0.3):", PL.row_shares(outs))
# legit kept / faded (block II)
def faded(c, N):
    return np.full_like(N, 0.663 * np.exp(-0.3 * max(0, -2.4 - PL.OPEN_N.get(c, -2.4))))
for nm, sp in (("legit kept", {}), ("legit faded", {"r0_LR9": faded})):
    outs = PL.run(sp, nsim, "calibrated")
    rows = [o["block_II"]["row"] for o in outs]
    v, c = np.unique(rows, return_counts=True)
    print(nm, dict(zip(v, c / len(rows))))
