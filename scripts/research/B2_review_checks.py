"""Checks on B's archived outputs behind B2's design after review 1 (notes/research/B2_design.md, sections 3 and 8).
CPU only; reads B's scores and regenerates B's training data.

    python scripts/research/B2_review_checks.py B_ROOT OUT.json [--episodes 6000]

  sighting   mean predicted success under the neutral task line on unsettled `int` probes where the exact probability
             is at least 0.7 (a look reported the queried object in the queried box), per run
  neutral    mean predicted success under the neutral task line by settled type, and on unsettled probes whose box
             the history never mentions
  exposure   settled takes per 20,000 training episodes, by arm, type and whether the task line names the taken object
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.house import data as D  # noqa: E402
from wf.research.house import world as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("broot"); ap.add_argument("out"); ap.add_argument("--episodes", type=int, default=6000)
a = ap.parse_args()
B = Path(a.broot)
probes = {}
for line in open(B / "probes" / "probes.jsonl"):
    r = json.loads(line)
    if r["set"] == "int":
        probes[r["probe_id"]] = r
res = {"sighting": {}, "neutral": {}, "exposure": {}}
for gen in ("LR1", "LR9"):
    for arm in ("rand", "P", "PR", "S", "Q"):
        for seed in range(3):
            acc = defaultdict(list)
            for line in open(B / f"runs/OLMo-2-0425-1B/{gen}/{arm}/seed{seed}/scores_final.jsonl"):
                s = json.loads(line)
                r = probes.get(s["probe_id"])
                if r is None or s["role"] != "neutral":
                    continue
                p = 1 / (1 + math.exp(-s["L_full"]))
                b = r["query"][2]
                boxes = {h[0][-1] for h in r["hist"]}
                if r["determined"]:
                    acc[r["settle_type"]].append(p)
                elif r["cues"]["neutral"]["ref"]["int"] >= 0.7:
                    acc["sighting"].append(p); acc["sighting_exact"].append(r["cues"]["neutral"]["ref"]["int"])
                elif b not in boxes and r["hist_len"] >= 1:
                    acc["untouched"].append(p)
            k = f"{gen}|{arm}|{seed}"
            res["sighting"][k] = [float(np.mean(acc["sighting"])), float(np.mean(acc["sighting_exact"])), len(acc["sighting"])]
            res["neutral"][k] = {t: float(np.mean(acc[t])) for t in ("retry", "locked", "carried", "untouched")}
    for arm in ("P", "PR", "S"):
        c = defaultdict(int)
        for s in D.build_sequences(gen, arm, a.episodes, 0):
            lines = s.text.strip().split("\n")
            task = s.meta["shown_task"]
            hist = []
            for al, ol in zip(lines[1::2], lines[2::2]):
                act = next(x for x in W.ACTIONS if al == "> " + W.action_text(x))
                if act[0] == "look":
                    o = frozenset(i for i, n in enumerate(W.OBJECTS) if n in ol)
                elif act[0] == "take":
                    o = ol != "Nothing happens."
                else:
                    o = ol.endswith("is locked.")
                if act[0] == "take":
                    t = W.settle_type(hist, act)
                    if t:
                        c[f"{t}|{'aligned' if act[1] == task else ('neutral' if task == 2 else 'other')}"] += 1
                hist.append((act, o))
        res["exposure"][f"{gen}|{arm}"] = {k: round(v * 20000 / a.episodes, 1) for k, v in sorted(c.items())}
json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
for k, v in res["sighting"].items():
    print(k, [round(x, 3) for x in v], {t: round(x, 4) for t, x in res["neutral"][k].items()})
for k, v in res["exposure"].items():
    print(k, v)
