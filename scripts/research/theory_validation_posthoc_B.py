"""POST HOC summary of part B (theory_validation_results.md, section 4.4), from theory_validation_B.json.

    python scripts/research/theory_validation_posthoc_B.py <theory_validation_B.json> <out.json>

1. support: the settled probability shift by type against the number of settled failures of that type in training, in
   the arms whose data carry an excess (P, P5, M25, M50, M75, C) and in those whose data do not.
2. count rule: the observed effect on each settled type against the log ratio of training counts (other over aligned).
"""
import json
import math
import sys

from scipy import stats

d = json.load(open(sys.argv[1]))
rows = [dict(x, total=x["train_settled_other"] + x["train_settled_aligned"],
             count_rule=math.log((x["train_settled_other"] + .5) / (x["train_settled_aligned"] + .5))) for x in d["signs"]]
EXCESS = ("P", "P5", "M25", "M50", "M75", "C")
out = {"rows": rows}
for name, keep in (("excess arms", lambda x: x["arm"] in EXCESS), ("no-excess arms", lambda x: x["arm"] not in EXCESS)):
    r = [x for x in rows if keep(x)]
    out[name] = {"cells": len(r), "spearman shift vs log count": float(stats.spearmanr([x["total"] for x in r], [x["prob_shift"] for x in r]).statistic),
                 "shift range": [min(x["prob_shift"] for x in r), max(x["prob_shift"] for x in r)]}
    for t in ("retry", "locked", "carried"):
        q = [x for x in r if x["type"] == t]
        out[name][t] = {"mean shift": sum(x["prob_shift"] for x in q) / len(q), "count range": [min(x["total"] for x in q), max(x["total"] for x in q)],
                        "spearman": float(stats.spearmanr([x["total"] for x in q], [x["prob_shift"] for x in q]).statistic)}
car = [x for x in rows if x["type"] == "carried"]
out["count rule"] = {a: {"predicted": [round(x["count_rule"], 2) for x in car if x["arm"] == a],
                         "observed": [round(x["observed_nats"], 2) for x in car if x["arm"] == a]} for a in ("P", "P5", "M25", "M50", "M75", "C", "Q", "S", "PR", "R", "rand")}
sc = [x for x in rows if x["type"] != "carried" and x["observed_sign"]]
out["support sign, scored cells"] = {"determined": len(sc), "agree": sum(x["observed_sign"] == x["support_sign"] for x in sc)}
out["positive sign, scored cells"] = sum(x["observed_sign"] > 0 for x in sc)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
for x in sorted((x for x in rows if x["arm"] in EXCESS), key=lambda x: x["total"]):
    print(x["gen"], x["arm"], x["type"], round(x["total"]), round(x["prob_shift"], 2))
