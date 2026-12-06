"""T0 by readout scale (audit M-1, post hoc): the milestones of T0_curves.py on d_z, nats and share moved, from the
committed notes/research/T0_curves_metrics.json. CPU only.

    python scripts/research/T0_scale_check.py notes/research/T0_curves_metrics.json
"""
import json
import statistics as st
import sys
from collections import defaultdict

m = json.load(open(sys.argv[1]))
out = {}
for q in ("dz", "mean_nats", "share_moved"):
    gaps, grow = [], []
    for k, r in m["runs"].items():
        if k.startswith("T_informed"):
            continue
        pts, end = r["points"], r["points"][-1]
        comp = next((p["frac"] for p in pts if p["auc"] >= 0.95), None)
        eff = next((p["frac"] for p in pts if end[q] > 0 and p[q] >= 0.8 * end[q]), None)
        if comp is not None and eff is not None:
            gaps.append(eff - comp)
            at = next(p for p in pts if p["frac"] == comp)
            grow.append(end[q] / at[q] - 1 if at[q] else float("nan"))
    out[q] = {"mean_gap_effect80_minus_competence": st.fmean(gaps), "runs": len(gaps),
              "runs_rising_over_10pct_after_auc_0.95": sum(g > 0.10 for g in grow)}
arm = defaultdict(lambda: defaultdict(list))
for r in m["runs"].values():
    for i, p in enumerate(r["points"]):
        for q in ("dz", "mean_nats", "share_moved", "auc"):
            arm[r["arm"]][f"{i}|{q}"].append(p[q])
out["arm_means"] = {a: {k: st.fmean(v) for k, v in d.items()} for a, d in arm.items()}
print(json.dumps(out, indent=1))
