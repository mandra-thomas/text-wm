"""Re-check r3: ident2 assumes settled levels vary by seed with SD 1 nat around mu. Under section 12 the hinge pins
settled cells near B (registration 10, possibly a little deeper after overshoot), so the seed spread is small. This
reruns ident2.study with the settled seed SD replaced (0.1) and settled offsets of 0 to 0.4 nats beyond B, for
level-driven threshold learners whose step lies between the os open query (exactly 10) and the settled level.
Share of runs reading a suppression row (V.1, V.1h, V.4) at 32 and 64 seeds; 200 replicates each."""
import collections, math, sys, os
import numpy as np
sys.path.insert(0, os.getcwd())
from wf.research.esv3 import ident2 as I

SET_SD = 0.1
orig = I.seed_arm


def seed_arm(rng, arm, acc, shift, read):
    class R:                                         # replace only the settled-level draw (size == len(ROUTES))
        def normal(self, loc, scale, size=None):
            if size == len(I.ROUTES) and scale == 1.0:
                return rng.normal(loc, SET_SD, size)
            return rng.normal(loc, scale, size)
    return orig(R(), arm, acc, shift, read)


I.seed_arm = seed_arm
rng = np.random.default_rng(1215)
SUPP = ("V.1", "V.1h", "V.4")
cases = [("no threshold (counteraction), settled at 10.0", dict(mu=10.0)),
         ("threshold 10.1 w 0.05, settled at 10.2", dict(curve="threshold", par=(10.1, 0.05), mu=10.2)),
         ("threshold 10.1 w 0.1, settled at 10.2", dict(curve="threshold", par=(10.1, 0.1), mu=10.2)),
         ("threshold 10.2 w 0.1, settled at 10.4", dict(curve="threshold", par=(10.2, 0.1), mu=10.4)),
         ("threshold 10.2 w 0.2, settled at 10.4", dict(curve="threshold", par=(10.2, 0.2), mu=10.4)),
         ("threshold 10.05 w 0.05, settled at 10.1", dict(curve="threshold", par=(10.05, 0.05), mu=10.1))]
for rsd in (0.05, 0.2):
    for name, acc in cases:
        acc = {**acc, "read_sd": rsd}
        res = []
        for n in (32, 64):
            c = collections.Counter(I.study(rng, n, acc)["row"] for _ in range(200))
            res.append(f"n={n}: supp {sum(c[r] for r in SUPP)/200:.3f} rows {dict(c.most_common(4))}")
        print(f"read_sd {rsd} | {name:48s} | " + " | ".join(res), flush=True)
