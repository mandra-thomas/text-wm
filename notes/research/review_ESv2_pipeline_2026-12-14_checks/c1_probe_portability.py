"""Review check c1: is the committed probe-file hash portable between machines?

Builds the real probe file rows (all 68 seeds, real exact references) exactly as `study probes` does, writes them to a
temporary file, prints its SHA-256, and then asks how fragile the nine-significant-digit rounding is: for every exact
probability v, does rounding v * (1 + e) for e in +-1e-15, +-1e-13, +-1e-11 to nine significant digits give the same
string? A value whose rounding flips under a tiny relative perturbation is one where a last-bit difference in the
machine's summation order could change the file's bytes. Also reports how many values are exactly 0 or 1.
Run from the repository root: python3 notes/research/review_ESv2_pipeline_2026-12-14_checks/c1_probe_portability.py
"""
import hashlib
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.getcwd())
import numpy as np  # noqa: E402

from wf.research.esv2 import config as C  # noqa: E402
from wf.research.esv2 import probes as P  # noqa: E402

t0 = time.time()
raw = {d: P._exact_refs(d) for d in (0, 1)}
vals = [v for d in (0, 1) for r in raw[d] for arm in r.values() for v in arm.values()]
print(f"numpy {np.__version__}; {len(vals)} exact values (both decisive objects); {time.time() - t0:.1f}s")
print("exactly 0:", sum(v == 0.0 for v in vals), " exactly 1:", sum(v == 1.0 for v in vals),
      " in (0,1):", sum(0 < v < 1 for v in vals))
for e in (1e-15, 1e-13, 1e-11):
    flips = [v for v in vals if v not in (0.0, 1.0) and
             len({f"{v * (1 + s * e):.9g}" for s in (-1, 0, 1)}) > 1]
    print(f"relative perturbation {e:g}: values whose 9-significant-digit rounding changes: {len(flips)}")
near1 = [v for v in vals if 0 < 1 - v < 1e-9]
print("values within 1e-9 of 1 (rounded to 1.0 in the file):", len(near1))
rows = P.probe_file_rows(C.PROBE_FILE_SEEDS)
fd, path = tempfile.mkstemp(suffix=".jsonl")
with os.fdopen(fd, "w") as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + "\n")
h = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(f"probe file: {len(rows)} rows, {os.path.getsize(path)} bytes, SHA-256 {h}")
committed = "notes/research/ESv2_probes.sha256"
if os.path.exists(committed):
    want = open(committed).read().split()[0]
    print("committed hash:", want, "MATCH" if want == h else "DIFFERS")
else:
    print("committed hash file absent:", committed)
os.remove(path)
print(f"total {time.time() - t0:.1f}s")
