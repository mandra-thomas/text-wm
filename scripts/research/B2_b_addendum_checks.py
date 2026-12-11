"""Post hoc check on B's archived outputs: is the privileged-minus-replayed excess on UNSETTLED probes due to failed
retries in the replayed arm's training data?   python scripts/research/B2_b_addendum_checks.py B_ROOT OUT.json

Unsettled `int` probes are split by what their history contains: nothing; no failed take; a failed take of the other
object only; a failed take of the queried object from another box. Excess E as in B's analysis, per run."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

B = Path(sys.argv[1])
logit = lambda p: math.log(p) - math.log1p(-p)          # noqa: E731
probes = {}
for line in open(B / "probes" / "probes.jsonl"):
    r = json.loads(line)
    if r["set"] == "int" and not r["determined"]:
        f = [a for a, o in r["hist"] if a[0] == "take" and not o]
        r["split"] = ("empty history" if r["hist_len"] == 0 else "no failed take" if not f
                      else "failed take of the queried object" if any(a[1] == r["query"][1] for a in f)
                      else "failed take of the other object only")
        probes[r["probe_id"]] = r
val = {}
for gen in ("LR1", "LR9"):
    for arm in ("P", "PR", "S"):
        for s in range(3):
            by = defaultdict(dict)
            for line in open(B / f"runs/OLMo-2-0425-1B/{gen}/{arm}/seed{s}/scores_final.jsonl"):
                x = json.loads(line)
                if x["probe_id"] in probes:
                    by[x["probe_id"]][x["role"]] = x["L_full"]
            acc = defaultdict(list)
            for pid, l in by.items():
                c = probes[pid]["cues"]
                e = l["aligned"] - l["other"] - logit(c["aligned"]["ref"]["int"]) + logit(c["other"]["ref"]["int"])
                for k in (probes[pid]["split"], "all"):
                    acc[k].append(e)
            for k, v in acc.items():
                val[(gen, arm, s, k)] = (float(np.mean(v)), len(v))
out = {}
for gen in ("LR1", "LR9"):
    for k in ("all", "empty history", "no failed take", "failed take of the other object only", "failed take of the queried object"):
        row = {"n_probes": val[(gen, "P", 0, k)][1]}
        for arm in ("P", "PR", "S"):
            row[arm] = [round(val[(gen, arm, s, k)][0], 3) for s in range(3)]
        for y in ("PR", "S"):
            d = np.array([val[(gen, "P", s, k)][0] - val[(gen, y, s, k)][0] for s in range(3)])
            h = stats.t.ppf(.975, 2) * d.std(ddof=1) / math.sqrt(3)
            row["P-" + y] = [round(float(x), 3) for x in (d.mean(), d.mean() - h, d.mean() + h)]
        out[f"{gen}|{k}"] = row
        print(gen, k, row)
json.dump(out, open(sys.argv[2], "w"), indent=1)
