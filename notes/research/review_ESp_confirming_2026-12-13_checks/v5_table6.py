"""V5: recompute the version-2 section 6 table (all 13 cells, all arms) and the exact neutral levels with refs.py."""
import sys, math, collections, time
sys.path.insert(0, '.')
import numpy as np
from wf.research.esp import probes as PB, refs as R
t = time.time(); rows = PB.build(); refs = R.build_refs(rows)
def lg(p): return None if p <= 0 or p >= 1 else math.log(p / (1 - p))
tab = collections.defaultdict(list); lvl = collections.defaultdict(list)
for r in rows:
    for k, d in refs[r["probe_id"]].items():
        a, o, n = lg(d["aligned"]), lg(d["other"]), lg(d["neutral"])
        if a is not None and o is not None: tab[(k, r["cell"])].append(a - o)
        if n is not None: lvl[(k, r["cell"])].append(n)
cells = ["L0", "L1", "L2", "L3", "L4", "EL0", "FJ1", "FJ2", "SO1", "SO2"]
for k in ["rm1|LR1", "rmh|LR1", "r0|LR1", "rph|LR1", "rp1|LR1", "r0_LR9|LR9", "P|LR1", "P|LR9", "PR|LR9"]:
    print(f"{k:11s}", " ".join(f"{np.mean(tab[(k, c)]):+.3f}" for c in cells))
print("levels int|LR1", " ".join(f"{c}:{np.mean(lvl[('int|LR1', c)]):+.2f}" for c in cells))
print("settled cells with any finite exact goal effect:", [(k, c) for (k, c) in tab if c in ("ELSE", "LOCK", "RETRY")][:5])
print(f"{time.time() - t:.1f}s")
