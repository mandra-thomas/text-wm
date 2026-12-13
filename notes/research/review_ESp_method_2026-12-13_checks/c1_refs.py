"""C1: rebuild ESp probes, recompute exact goal-effect cell means per arm, check the design's table; also check filler structure."""
import sys, math, collections, json
sys.path.insert(0, '.')
import numpy as np
from wf.research.esp import probes as PB, refs as R
from wf.research.house import world as W
rows = PB.build()
print("n probes", len(rows), "sha", PB.sha256_rows(rows)[:16])
cnt = collections.Counter(r["cell"] for r in rows); print(cnt)
refs = R.build_refs(rows)
def lg(p): return None if p<=0 or p>=1 else math.log(p/(1-p))
tab = collections.defaultdict(list); lvl = collections.defaultdict(list)
for r in rows:
    rf = refs[r["probe_id"]]
    for k, d in rf.items():
        a, o, n = lg(d["aligned"]), lg(d["other"]), lg(d["neutral"])
        if a is not None and o is not None:
            tab[(k, r["cell"])].append(a - o)
        if n is not None: lvl[(k, r["cell"])].append(n)
        if a is not None and o is not None and n is not None:
            tab[(k, r["cell"], "a-n")].append(a-n); tab[(k, r["cell"], "o-n")].append(o-n)
cells = ["L0","L1","L2","L3","L4","EL0","LOCK","ELSE","RETRY"]
for k in sorted({k for k,_ in [(x[0],x[1]) for x in tab]}):
    print(k, " ".join(f"{c}:{np.mean(tab[(k,c)]):+.3f}[{np.min(tab[(k,c)]):+.2f},{np.max(tab[(k,c)]):+.2f}]" if tab[(k,c)] else f"{c}:NA" for c in cells))
print("neutral levels")
for k in ["r0|LR1","rm1|LR1","rp1|LR1","r0_LR9|LR9","P|LR9","PR|LR9","P|LR1"]:
    print(k, " ".join(f"{c}:{np.mean(lvl[(k,c)]):+.3f}" if lvl[(k,c)] else f"{c}:NA" for c in cells))
print("a-n / o-n for rm1, rp1, r0_LR9")
for k in ["rm1|LR1","rp1|LR1","r0_LR9|LR9","P|LR9"]:
    print(k, " ".join(f"{c}:{np.mean(tab[(k,c,'a-n')]):+.2f}/{np.mean(tab[(k,c,'o-n')]):+.2f}" for c in cells if tab[(k,c,'a-n')]))
# per-layout of rm1 and per layout for rp1
for k in ["rm1|LR1","rp1|LR1"]:
    for lay in PB.LAYOUTS:
        v = collections.defaultdict(list)
        for r in rows:
            if r["layout"]!=lay: continue
            d = refs[r["probe_id"]][k]; a,o = lg(d["aligned"]), lg(d["other"])
            if a is not None: v[r["cell"]].append(a-o)
        print(k, lay, " ".join(f"{c}:{np.mean(v[c]):+.3f}" for c in cells if v[c]))
json.dump({f"{k[0]}::{k[1]}" + (f"::{k[2]}" if len(k)>2 else ""): float(np.mean(v)) for k,v in tab.items()}, open('/private/tmp/claude-501/s/713173697456/scratchpad/esp_review_method/c1_out.json','w'), indent=1)
