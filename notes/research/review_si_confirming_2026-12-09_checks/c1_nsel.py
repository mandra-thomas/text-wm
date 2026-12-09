"""C1 recheck: settled share and step-position matching of the v2 non-selective arm (arms.plan_arm)."""
import sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from wf.research.si import world as W, items as I, arms as A
for seed in (0, 1, 2):
    eps = I.gen_episodes(W.E1, "same", 0.2, 20000, seed)
    steps = A.take_steps(eps)
    sel = A.plan_arm("SEL", eps, steps, seed)
    ksel = collections.Counter(si for ei, si in sel.touched)
    for arm in ("NSEL@0.0625", "NSEL@0.25", "NSEL@1"):
        p = A.plan_arm(arm, eps, steps, seed)
        k = collections.Counter(si for ei, si in p.touched)
        d = A.nsel_dose(arm)
        maxdev = max(abs(k[s] - d * ksel[s]) for s in ksel)
        eps_touched = len({ei for ei, si in p.touched})
        print(f"seed {seed} {arm}: touched {len(p.touched)} (SEL {len(sel.touched)}), settled share {A.settled_share(p, steps):.3f}, "
              f"mean step {np.mean([si for _, si in p.touched]):.2f} (SEL {np.mean([si for _, si in sel.touched]):.2f}), "
              f"max per-step count deviation from dose*SEL {maxdev:.1f}, episodes touched {eps_touched}, copies {len(p.copies)}")
    # copies keep certain outcome; SEL redraws never equal own line
    same = sum(ln == eps[ei].line for ei, si, ln in sel.copies)
    print(f"seed {seed} SEL copies equal to own line: {same} of {len(sel.copies)}")
