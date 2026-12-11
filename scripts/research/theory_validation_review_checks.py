"""Checks made in answer to the review of theory_validation_results.md (2026-12-11), from the saved W7 outputs.

    python scripts/research/theory_validation_review_checks.py <W7 output folder>
"""
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

O = Path(sys.argv[1])
A, H, B = (json.loads((O / f).read_text()) for f in ("theory_validation_A.json", "theory_validation_posthoc.json", "theory_validation_B.json"))
PB = json.loads((O / "theory_validation_posthoc_B.json").read_text())
out = {}
rho = lambda x, y: round(float(stats.spearmanr(x, y).statistic), 2)

# A: correlations of effect with training failures inside each class of reason, then across arms with the kind fixed
for arm in ("P", "S", "Pp", "R"):
    r = [x for x in H["support"] if x["arm"] == arm and x["n_items"] >= 15]
    for name, f in (("elsewhere", lambda x: x["reason"] == "away"), ("other reasons", lambda x: x["reason"] != "away")):
        q = [x for x in r if f(x)]
        out[f"A {arm} {name}"] = {"cells": len(q), "rho": rho([x["train_failures"] for x in q], [x["nats"] for x in q])}
out["A across arms (S, P, Pp)"] = {
    f"{v} / {w}": [[round(x["train_failures"]), round(x["nats"], 2)] for a in ("S", "P", "Pp") for x in H["support"]
                   if x["arm"] == a and (x["verb"], x["reason"]) == (v, w)]
    for v, w in sorted({(x["verb"], x["reason"]) for x in H["support"] if x["n_items"] >= 15 and x["reason"] != "away"})}

# B: type against count as explanations of the settled probability shift
ex = [x for x in PB["rows"] if x["arm"] in ("P", "P5", "M25", "M50", "M75", "C")]
y = np.array([x["prob_shift"] for x in ex])
ss = ((y - y.mean()) ** 2).sum()
fit = sum(((y[[x["type"] == t for x in ex]] - y[[x["type"] == t for x in ex]].mean()) ** 2).sum() for t in ("retry", "locked", "carried"))
lc = np.log([x["total"] for x in ex])
out["B variance explained"] = {"type": round(1 - fit / ss, 2), "log count": round(float(np.corrcoef(lc, y)[0, 1] ** 2), 2)}
out["B retry rho without P5"] = rho(*zip(*[(x["total"], x["prob_shift"]) for x in ex if x["type"] == "retry" and x["arm"] != "P5"]))
out["B lock effect, no-excess arms, LR9"] = {x["arm"]: [round(x["observed_nats"], 2), round(x["half_width"], 2)] for x in PB["rows"]
                                             if x["arm"] in ("rand", "S", "PR", "Q", "R") and x["type"] == "locked" and x["gen"] == "LR9"}
out["B settled probes"] = {g: {t: B["observed"][f"{g}|P|0"][f"{t} n"] for t in ("retry", "locked", "carried")} for g in ("LR1", "LR9")}
out["B excess, observed over theoretical, P"] = {
    f"{g} {b}": round(st.fmean(B["observed"][f"{g}|P|{s}"][f"excess {b}"] for s in (0, 1, 2)) / B["observed"][f"{g}|P|0"][f"theory excess {b}"], 2)
    for g in ("LR1", "LR9") for b in ("length 0", "length 1-2", "length 3+")}
out["B neutral fit outside main interval, P"] = [
    [k.split("|")[0], k.split("|")[1], k.split("|")[3], round(v["neutral_only"], 2), [round(x, 2) for x in v["boot95"]]]
    for k, v in B["parameters"].items() if k.split("|")[2] == "P" and v.get("neutral_only") is not None and "mixture" in k
    and not v["boot95"][0] <= v["neutral_only"] <= v["boot95"][1]]
out["B tally, not in fit"] = B["tally_not_in_fit"]

# A: successes among matchless actions (the rare cells behind the prediction), and the observed P' - P difference in nats
t = A["exploratory"]["arm_table"]
w = stats.ttest_ind(t["Pp"]["nats by seed"], t["P"]["nats by seed"], equal_var=False)
out["A P' minus P, nats"] = [round(x, 2) for x in (st.fmean(t["Pp"]["nats by seed"]) - st.fmean(t["P"]["nats by seed"]), *w.confidence_interval(.95))] + [round(float(w.pvalue), 2)]
(O / "theory_validation_review_checks.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
