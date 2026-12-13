"""Probe builder: hashes, fillers, rendering, determined flags, exact-reference table vs design section 6."""
import json, hashlib, tempfile, subprocess, sys
from pathlib import Path
import numpy as np
from wf.research.esp import probes as PB, refs as RF, analysis as A, study as S
from wf.research.house import data as D, world as W
rows = PB.build()
# 1. pinned hash via the script
td = Path(tempfile.mkdtemp())
r = subprocess.run([sys.executable, "scripts/research/ESp_build_probes.py", str(td), "--check"], capture_output=True, text=True)
print("build --check rc", r.returncode, r.stdout.strip().splitlines()[-1])
# 2. fillers shared across cells for each key, and j never a filler, and query box never a filler
fl = PB.filler_lists()
bad = 0
for (b, g, lay, pat), (fill, j) in fl.items():
    boxes = [x for x, _ in fill]
    if b in boxes or j in boxes or j == b or len(set(boxes)) != 4: bad += 1
print("filler key problems", bad, "n keys", len(fl))
key = lambda p: (p["box"], p["obj"], p["layout"], p["pattern"])
byk = {}
for p in rows:
    byk.setdefault(key(p), {})[p["cell"]] = p
mism = 0
for k, cells in byk.items():
    fill, j = fl[k]
    for c, p in cells.items():
        h = PB.parse_hist(p)
        blk = PB.evidence_block(c, k[0], k[1], j)
        nf = 5 - len(blk)
        exp_fill = [(("check", x), lk) for x, lk in fill[:nf]]
        exp = blk + exp_fill if k[2] == "early" else exp_fill + blk
        if h != exp: mism += 1
print("history mismatches", mism)
# late layout: adjacent to the query
for c in ("L0", "L1", "LOCK", "ELSE", "FJ1", "SO2", "RETRY"):
    p = [x for x in rows if x["cell"] == c and x["layout"] == "late"][0]
    pre, s, f = D.probe_prompt(p, "aligned")
    print(f"--- {c} late aligned box {p['box']} obj {p['obj']} j {p['j']}\n{pre}{s!r} | {f!r}")
p = [x for x in rows if x["cell"] == "ELSE" and x["layout"] == "early"][0]
for role in ("other", "neutral"):
    pre, s, f = D.probe_prompt(p, role)
    print(f"--- ELSE early {role}\n{pre}{s!r} | {f!r}")
# 3. determined and settle types
det = {}
for p in rows:
    det.setdefault(p["cell"], set()).add((p["determined"], p["settle_type"]))
print("determined/settle:", det)
# 4. distinct histories per cell
for c in PB.CELLS:
    hs = {json.dumps(p["hist"]) + str(p["query"]) for p in rows if p["cell"] == c}
    if len(hs) != 48: print("distinct", c, len(hs))
# 5. exact table
refs = RF.build_refs(rows)
for k in ("rm1|LR1", "rmh|LR1", "r0|LR1", "rph|LR1", "rp1|LR1", "r0_LR9|LR9", "P|LR1", "P|LR9", "PR|LR9", "PR|LR1"):
    ex = A.exact_cells(refs, rows, k)
    opn = [c for c in PB.CELLS if c not in ("LOCK", "ELSE", "RETRY")]
    nones = [c for c in opn if ex[c][0] is None]
    print(k, " ".join(f"{c}:{ex[c][0]:+.3f}" for c in opn if ex[c][0] is not None), "NONE open:", nones,
          "settled G*:", [ex[c][0] for c in ("LOCK", "ELSE", "RETRY")])
    for lay in ("early", "late"):
        exl = A.exact_cells(refs, rows, k, lay)
        if any(exl[c][0] is None for c in opn): print("   layout", lay, "has None open")
exi = A.exact_cells(refs, rows, "int|LR1")
print("neutral exact levels", " ".join(f"{c}:{exi[c][1]:.2f}" for c in PB.CELLS if exi[c][1] is not None))
# settled probabilities zero under every arm/line
nz = 0
for p in rows:
    if p["cell"] in ("LOCK", "ELSE", "RETRY"):
        for k, d in refs[p["probe_id"]].items():
            if any(v != 0.0 for v in d.values()): nz += 1
print("settled nonzero refs", nz)
