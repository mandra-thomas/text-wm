"""Fixed planted list: shares at both noise levels with the repository's verdict, at 400 simulations."""
import sys
import numpy as np
from wf.research.esp import planted as PL
sys.path.insert(0, "scripts/research"); import ESp_planted as EP
nsim = int(sys.argv[1])
for noise in ("calibrated", "pessimistic"):
    res = PL.acceptance(nsim, noise)
    print("==", noise)
    for k, v in res.items():
        sh = {str(a): round(float(b), 3) for a, b in sorted(v["shares"].items(), key=lambda t: -t[1])}
        print(f"  {'PASS' if EP.verdict(k, v) else 'FAIL'} {k}: exp {v['expected_share']:.3f} forb {v['forbidden_share']:.3f} {sh}")
