"""Print design section 7's tables from notes/research/ESv2_power.json (so the note is transcribed by code, not by hand).

    python scripts/research/ESv2_power_table.py [notes/research/ESv2_power.json]

The acceptance column follows ES's rule (stated row in at least 0.90 of runs, each forbidden row at most 0.05), with a
fourth value, "at the nominal level", when the largest forbidden rate lies within two Monte Carlo standard errors of
0.05 (pipeline review finding 8: the intersection-union rule's error at its own null is about 0.05 by construction,
so pass or fail there is decided by simulation noise).
"""
import json
import math
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "notes/research/ESv2_power.json"
d = json.load(open(path))


def verdict(v):
    if v["accept"] is None:
        return "not applicable (known confusion)"
    worst = max(v["forbidden"].values()) if v["forbidden"] else 0.0
    se = math.sqrt(0.05 * 0.95 / v["reps"])
    if v["p_stated"] >= 0.90 and abs(worst - 0.05) <= 2 * se:
        return "at the nominal level"
    return "yes" if v["accept"] else "no"


print("| Planted learner (coupled arm unless stated) | True attenuation slope | Expected row(s) | Expected row at 16 / 32 / 64 seeds | Largest forbidden row, 16 / 32 / 64 | Accepted at 16 / 32 / 64 |")
print("|---|---|---|---|---|---|")
for name, v in d["planted"].items():
    ns = [k for k in ("16", "32", "64") if k in v]
    ts = v.get("true_slope")
    slope = "—" if ts is None else f"{ts:+.3f}"
    rows = ", ".join(v[ns[0]]["stated"])
    ps = " / ".join(f"{v[n]['p_stated']:.2f}" for n in ns)
    fb = " / ".join(f"{max(v[n]['forbidden'].values()) if v[n]['forbidden'] else 0:.3f}" for n in ns)
    acc = " / ".join(verdict(v[n]) for n in ns)
    print(f"| {name} | {slope} | {rows} | {ps} | {fb} | {acc} |")
print()
print("reps:", d["reps"], "|", d.get("reps_note"))
print("sensitivity:", json.dumps(d["sensitivity"]))
print("false_positive:", json.dumps(d["false_positive"]))
print("gate_calibration:", json.dumps(d["gate_calibration"]))
print("additivity_power:", json.dumps(d["additivity_power"]))
print("additivity_rows:", json.dumps(d.get("additivity_rows")))
