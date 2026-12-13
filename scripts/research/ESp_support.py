"""Training support of ESp's cell patterns (notes/research/ESp_design.md, section 7). Laptop, about 15 s.

Every DR arm chooses every action with probability 1/24 at every history, so the frequency of history patterns before a
take is the random tester's; this Monte Carlo counts, per 20,000 LR1 random-tester episodes, the takes of an object from
a box preceded by each pattern, and their successes.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.house import world as W  # noqa: E402


def count(n=200_000, seed=7):
    rng = np.random.default_rng(seed)
    c = collections.Counter()
    for _ in range(n):
        ep = W.run_episode("LR1", "tester", 1.0, 6, rng)
        hist = []
        for t, s in enumerate(ep.steps):
            a, o = s.action, s.obs
            if a[0] == "take" and t > 0:
                g, b = a[1], a[2]
                looks = sum(1 for aa, oo in hist if aa == ("look", b) and not oo)
                seen_b = any(aa == ("look", b) and oo for aa, oo in hist)
                if any(aa[0] == "take" and aa[1] == g and oo for aa, oo in hist):
                    key = "carried"
                elif any(aa == ("check", b) and oo for aa, oo in hist):
                    key = "LOCK"
                elif any(aa == ("take", g, b) and not oo for aa, oo in hist):
                    key = "RETRY"
                elif any(aa[0] == "look" and aa[1] != b and g in oo for aa, oo in hist):
                    key = "ELSE"
                elif not seen_b:
                    key = f"L{looks}"
                else:
                    key = "seen_here"
                c[key] += 1
                c[key + "_succ"] += int(o)
            hist.append((a, o))
    return {k: v * 20_000 / n for k, v in c.items()}


if __name__ == "__main__":
    res = count()
    for k in ("L0", "L1", "L2", "L3", "L4", "LOCK", "ELSE", "RETRY"):
        print(f"{k:6s} takes {res.get(k, 0):9.1f} successes {res.get(k + '_succ', 0):7.2f}")
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w"), indent=1, sort_keys=True)
