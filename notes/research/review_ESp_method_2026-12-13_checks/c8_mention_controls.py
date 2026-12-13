"""C8: exact goal effects and neutral levels of candidate open 'mention' control cells that put an object's name in the
history without settling the take (to separate a lexical-mention effect from settlement at the sighting cell):
  FJ1: check b unlocked; take g from box j -> Nothing happens; look b -> empty     (names the queried object g)
  FJ2: as FJ1 with two empty looks into b
  SO1: check b unlocked; look j -> the OTHER object seen; look b -> empty         (names the other line's object)
  SO2: as SO1 with two empty looks into b
fillers as in ESp (same per-probe filler lists). Compared with L1/L2 and ELSE's typical level."""
import sys, math, collections
sys.path.insert(0, '.')
import numpy as np
from wf.research.esp import probes as PB, refs as R
fl = PB.filler_lists()
def lg(p): return math.log(p / (1 - p))
def block(cell, b, g, j):
    c = (("check", b), False); lb = (("look", b), frozenset())
    if cell.startswith("FJ"): return [c, (("take", g, j), False)] + [lb] * int(cell[2])
    if cell.startswith("SO"): return [c, (("look", j), frozenset({1 - g}))] + [lb] * int(cell[2])
    return PB.evidence_block(cell, b, g, j)
res = collections.defaultdict(list)
for (b, g, lay, pat), (fill, j) in sorted(fl.items()):
    for cell in ("L1", "L2", "FJ1", "FJ2", "SO1", "SO2"):
        blk = block(cell, b, g, j); n = 5 - len(blk)
        f = [(("check", x), lk) for x, lk in fill[:n]]
        h = blk + f if lay == "early" else f + blk
        q = ("take", g, b)
        for arm, gen in (("rm1", "LR1"), ("r0", "LR1"), ("r0_LR9", "LR9")):
            pa, po, pn = (R.prob(arm, gen, t, h, q) for t in (g, 1 - g, 2))
            res[(arm, cell)].append((lg(pa) - lg(po), lg(pn)))
for k, v in sorted(res.items()):
    v = np.array(v); print(f"{k[0]:7s} {k[1]:4s} exact G {v[:,0].mean():+.3f} [{v[:,0].min():+.2f},{v[:,0].max():+.2f}]  neutral level {v[:,1].mean():+.2f}")
