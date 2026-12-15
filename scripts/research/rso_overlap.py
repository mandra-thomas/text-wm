"""RSO, EXPLORATORY and post hoc (goal-free archived scores only): what the SYN competence pilot already says about one-requirement worlds.
SYN cell D0, yes/no readout, neutral line. Effect = score(success twin) - score(matched failure), averaged over the two namings, one value per
skeleton (45). F familiar (a box must be open), C reversed (a box must be closed), B arbitrary property words.
(F+C)/2 = part that follows the printed rule, (F-C)/2 = part that follows the word "open", if the two simply add up.
    python scripts/research/rso_overlap.py ARCHIVE/research_2026-12/SYN OUT.json"""
import collections
import json
import sys

import numpy as np

A, OUT = sys.argv[1:3]
item = {r["id"]: r for r in map(json.loads, open(A + "/items/items_competence.jsonl"))}
rng = np.random.default_rng(20261215)
res = {}
for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"):
    for key, scale in (("L", "nats"), ("p_success", "probability")):
        d = collections.defaultdict(dict)
        for r in map(json.loads, open(f"{A}/competence/{m}/scores.jsonl")):
            t = item[r["transition_id"]]
            if r["condition"] == "R2|neutral|goal" and t["cell"] == "D0":
                d[t["seed"]][t["family"], t["naming"], t["role"]] = r[key]
        sep = lambda f: np.array([np.mean([v[f, n, "twin"] - v[f, n, "mfail"] for n in ("household", "madeup")])
                                  for v in d.values()])
        F, C, B = sep("familiar"), sep("counter"), sep("arbitrary")
        out = {"n_skeletons": len(F)}
        for nm, x in (("familiar", F), ("reversed", C), ("arbitrary", B), ("follows_rule", (F + C) / 2),
                      ("follows_open", (F - C) / 2)):
            b = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
            out[nm] = [round(float(v), 3) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]
            out["share_in_rule_direction_" + nm] = round(float((x > 0).mean()), 2)
        res[f"{m}|{scale}"] = out
json.dump(res, open(OUT, "w"), indent=1)
for k, v in res.items():
    print(k, {a: b for a, b in v.items() if isinstance(b, list)}, "rule direction, reversed:", v["share_in_rule_direction_reversed"])
