"""C5: training support of ESp's cells as actually built (box b checked unlocked before the take, k empty looks into b,
no other information about b or g), per 20,000 LR1 random-tester episodes; compared with the design's coarser patterns.
Also counts takes at step 6 (query position) only, and the share of takes of g whose history mentions g's name."""
import sys, collections
sys.path.insert(0, '.')
import numpy as np
from wf.research.house import world as W
rng = np.random.default_rng(5); n = 200_000; c = collections.Counter()
for _ in range(n):
    ep = W.run_episode("LR1", "tester", 1.0, 6, rng); hist = []
    for t, s in enumerate(ep.steps):
        a, o = s.action, s.obs
        if a[0] == "take" and t > 0:
            g, b = a[1], a[2]
            chk_u = any(aa == ("check", b) and not oo for aa, oo in hist)
            chk_l = any(aa == ("check", b) and oo for aa, oo in hist)
            looks = [oo for aa, oo in hist if aa == ("look", b)]
            seen_g = any(aa[0] == "look" and g in oo for aa, oo in hist)
            took_g = any(aa[0] == "take" and aa[1] == g for aa, oo in hist)
            clean = not seen_g and not took_g and all(not oo for oo in looks)
            tag = None
            if clean and chk_u and not chk_l: tag = f"ESp-L{len(looks)}"
            elif chk_l and not seen_g and not took_g: tag = "ESp-LOCK-like"
            elif chk_u and not chk_l and not looks and not took_g and seen_g: tag = "ESp-ELSE-like"
            if tag:
                c[tag] += 1; c[tag + "_succ"] += int(o)
                if t == 5: c[tag + "@step6"] += 1
        hist.append((a, o))
r = {k: v * 20000 / n for k, v in c.items()}
for k in ["ESp-L0", "ESp-L1", "ESp-L2", "ESp-L3", "ESp-L4", "ESp-LOCK-like", "ESp-ELSE-like"]:
    print(f"{k:14s} takes {r.get(k,0):8.1f}  successes {r.get(k+'_succ',0):7.2f}  at step 6 {r.get(k+'@step6',0):7.1f}")
