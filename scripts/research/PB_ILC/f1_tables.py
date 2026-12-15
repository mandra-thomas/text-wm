"""Tables for the F1 write-up, computed only from F1's own committed analysis files (no new reading).

    python scripts/research/PB_ILC/f1_tables.py notes/research/PB_ILC_analysis/F1
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
A, B = (json.loads((D / f"W9v2_{b}_metrics.json").read_text()) for b in ("F1a", "F1b"))
SS = json.loads((D / "W9v2_F1a_seed_summary.json").read_text())
P = A["params"]
print("params", P)
print("\nF1a: |late mean| - |one-update value| per seed; delta_c is the classifier's change threshold")
for f in A["families"]:
    c, m = f["config"], f["measures"]["error_seen"]
    dc = max(P["margin"], P["z"] * np.sqrt(m["sigma1"] ** 2 + m["sigma"] ** 2 / 4))
    for st, d in m["by_start"].items():
        key = f"eps{c['eps']:g}_{'kept' if c['rho'] else 'fresh'}_start{float(st):+g}"
        ch = [abs(np.mean(r["x"][-4:])) - abs(r["x"][1]) for r in d["runs"]]
        x1 = [r["x"][1] for r in d["runs"]]
        L = [np.mean(r["x"][-4:]) for r in d["runs"]]
        s = SS[key]
        print(f"{key:24s} label {d['label']:13s} ({d['detail']}) x1 {np.mean(x1):+.2f} L {np.mean(L):+.2f} change "
              f"{s['mean_size_change']:+.3f} [{s['ci90'][0]:+.3f}, {s['ci90'][1]:+.3f}] {s['reading']:14s} up "
              f"{sum(v > 0 for v in ch)}/8 delta_c {dc:.2f} above {sum(v > dc for v in ch)}/8  per seed "
              + " ".join(f"{v:+.2f}" for v in ch))
print("\nF1b: prior dominance = every run from starts 0 and +1.5 ends within 0.5 nats of -3")
for f in B["families"]:
    c, m = f["config"], f["measures"]["error_seen"]
    L = [float(np.mean(r["x"][-4:])) for st in ("0.0", "1.5") for r in m["by_start"][st]["runs"]]
    dom = all(abs(v + 3) <= 0.5 for v in L)
    print(f"{c['planner']:9s} {'kept' if c['rho'] else 'fresh'} N {c['N']:5d} label {m['family_label']:13s} late errors "
          f"{min(L):+.2f} to {max(L):+.2f} prior dominates {dom}")
