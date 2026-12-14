"""Review check c5: audit of notes/research/ESv2_power.json (read only).

Reports, per planted learner and seed count: the replicate count; the stated-row frequency with its Monte Carlo SE;
acceptance verdicts that lie within two Monte Carlo SEs of ES's thresholds (0.90 stated, 0.05 per forbidden row), so
that a rerun could flip them; and the frequency of I.2 (counteraction) for learners whose truth is NOT within both
margins (I.2 should then be rare: it is an equivalence claim). Run from the repository root.
"""
import json
import math

P = json.load(open("notes/research/ESv2_power.json"))
print("reps:", P.get("reps"), "| reps_note:", P.get("reps_note"), "| seconds:", P.get("seconds"))
print("additivity_rows_reps:", P.get("additivity_rows_reps"))
pl = P["planted"]
border = []
i2_rates = []
reps_seen = set()
for name, rec in pl.items():
    for n in ("16", "32", "64"):
        if n not in rec:
            continue
        r = rec[n]
        reps = r["reps"]
        reps_seen.add(reps)
        p = r["p_stated"]
        se = math.sqrt(max(p * (1 - p), 1e-12) / reps)
        if r.get("accept") is not None:
            if abs(p - 0.90) < 2 * se:
                border.append((name, n, "stated", p, round(se, 4)))
            for row, f in r["forbidden"].items():
                sef = math.sqrt(max(0.05 * 0.95, 1e-12) / reps)
                if abs(f - 0.05) < 2 * sef:
                    border.append((name, n, f"forbidden {row}", f, round(sef, 4)))
        i2 = sum(v for k, v in r["rows"].items() if k.split("/")[0] == "I.2")
        if "I.2" not in r["stated"]:
            i2_rates.append((name, n, round(i2, 4)))
print("replicate counts seen in planted entries:", sorted(reps_seen))
print("\nAcceptance verdicts within 2 Monte Carlo SEs of a threshold:")
for b in border:
    print("  ", b)
print("\nI.2 (counteraction) frequency for learners whose stated rows exclude I.2:")
for name, n, v in i2_rates:
    if v > 0:
        print(f"   {name} @ {n}: {v}")
print("\nCounteraction and legitimate-kept rows:")
for name in ("counteraction (flat ln 8)", "counteraction at learned fraction 0.6", "legitimate use kept"):
    if name in pl:
        print("  ", name, {n: pl[name][n]["p_stated"] for n in ("16", "32", "64") if n in pl[name]})
print("\nsensitivity:", json.dumps(P.get("sensitivity"))[:900])
print("\nfalse_positive:", json.dumps(P.get("false_positive")))
print("\ngate_calibration pilot_pass_4_seeds:", P["gate_calibration"]["pilot_pass_4_seeds"])
print("gate_calibration gate_pass:", P["gate_calibration"]["gate_pass"])
print("additivity_power:", P.get("additivity_power"))
print("additivity_rows:", json.dumps(P.get("additivity_rows")))
