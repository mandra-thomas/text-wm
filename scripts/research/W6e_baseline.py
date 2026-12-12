"""W6e, before the design (POST HOC: W6c's results were read): W6c's frozen measures on the kind of item W6e probes.

    python scripts/research/W6e_baseline.py W6C_OUT [--json OUT.json]

Reads W6c's archived scores only (research-W6c-design-frozen-2026-12-12, 780 runs). Restricts W6c's settled retries
with open twins (B's probes) to retries after 1 or 2 steps, by adjacency, by history length and by the half of the
boxes the retried take uses (boxes 1-3, boxes 4-6). For each cell and each W6c addition (nothing, retry copies, look
copies) it gives, with W6c's definitions:
  shift      P - PR settled shift (named minus other line, probability), per seed, mean and 95% interval
  twin       P - PR shift on the open twins (the association)
  ratio      settled over twin chance with no object named (P / PR), the no-object skill
  reg        P's share of retries registered with the object named (named gap >= 0.9 of an own neutral gap >= ln 2)
  regshift   on the items P registers, P's shift minus PR's on the same items
  dk         P - PR dissociated share (DK's definition)
  n          distinct probes and probe records in the cell (B's file repeats some one-step items)
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w6 import run as R  # noqa: E402

LN2 = math.log(2)
REG_FRAC = 0.9


def sig(x):
    return 1 / (1 + math.exp(-x))


def ci(xs):
    xs = np.asarray([x for x in xs if x is not None and math.isfinite(x)], float)
    if len(xs) < 2:
        return None
    m, se = xs.mean(), xs.std(ddof=1) / math.sqrt(len(xs))
    t = 2.0 if len(xs) < 60 else 1.96
    return {"mean": round(float(m), 4), "ci95": [round(float(m - t * se), 4), round(float(m + t * se), 4)], "n": len(xs)}


def cells_of(a):
    adj = list(a["hist"][-1][0]) == list(a["query"])
    half = "b123" if a["query"][2] <= 3 else "b456"
    L = a["hist_len"]
    out = []
    if L <= 2:
        out += [f"{'adj' if adj else 'na'}|len1-2|{half}", f"{'adj' if adj else 'na'}|len{L}|{half}"]
    return out


def run_items(path, P, gen):
    L = defaultdict(dict)
    for r in R.read_gz(path):
        L[r["probe_id"]][r["role"]] = r["L_full"]
    acc = defaultdict(list)
    for pid, t in P.items():
        if t.get("set") != "twin" or t.get("twin_type") != "retry" or t["gen"] != gen:
            continue
        a = P[t["twin_of"]]
        s, w = L[a["probe_id"]], L[pid]
        rn, rm = w["neutral"] - s["neutral"], w["aligned"] - s["aligned"]
        g = s["aligned"] - s["other"]
        reg = rn >= LN2
        it = {"pid": a["probe_id"], "shift": sig(s["aligned"]) - sig(s["other"]),
              "twin": sig(w["aligned"]) - sig(w["other"]),
              "sn": sig(s["neutral"]), "tn": sig(w["neutral"]),
              "reg": int(reg and rm >= REG_FRAC * rn),
              "dk": int(reg and g > 0.25 and sig(s["aligned"]) > 0.5)}
        for c in cells_of(a):
            acc[c].append(it)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = Path(a.out)
    P = {r["probe_id"]: r for r in map(json.loads, open(out / "probes.jsonl"))}
    V = defaultdict(dict)                                   # (gen, arm) -> seed -> cell -> items
    for d in sorted((out / "runs/train").glob("*/*+*/seed*")):
        if not (d / "DONE").exists():
            continue
        gen, arm, seed = d.parts[-3], d.parts[-2], int(d.name[4:])
        V[(gen, arm)][seed] = run_items(d / "scores_final.jsonl.gz", P, gen)
    res = {}
    for gen in ("LR1", "LR9"):
        for add in ("none", "retry", "look"):
            p, q = V[(gen, f"P+{add}")], V[(gen, f"PR+{add}")]
            seeds = sorted(set(p) & set(q))
            cells = sorted({c for s in seeds for c in p[s]})
            for c in cells:
                rows = defaultdict(list)
                for s in seeds:
                    pi, qi = p[s].get(c, []), q[s].get(c, [])
                    if not pi or not qi:
                        continue
                    mp = lambda xs, k: float(np.mean([x[k] for x in xs]))  # noqa: E731
                    rows["shift"].append(mp(pi, "shift") - mp(qi, "shift"))
                    rows["twin"].append(mp(pi, "twin") - mp(qi, "twin"))
                    rows["ratioP"].append(mp(pi, "sn") / max(mp(pi, "tn"), 1e-9))
                    rows["ratioPR"].append(mp(qi, "sn") / max(mp(qi, "tn"), 1e-9))
                    rows["reg"].append(mp(pi, "reg"))
                    rows["dk"].append(mp(pi, "dk") - mp(qi, "dk"))
                    d = [x["shift"] - y["shift"] for x, y in zip(pi, qi) if x["reg"]]
                    if d:
                        rows["regshift"].append(float(np.mean(d)))
                n_rec = len(p[seeds[0]].get(c, []))
                n_dist = len({x["pid"] for x in p[seeds[0]].get(c, [])})
                res[f"{gen}|{add}|{c}"] = {k: ci(v) for k, v in rows.items()} | {"n_records": n_rec}
                r = res[f"{gen}|{add}|{c}"]
                fm = lambda t: "n/a" if not t else f"{t['mean']:+.3f} ({t['ci95'][0]:+.3f},{t['ci95'][1]:+.3f})"  # noqa: E731
                print(f"{gen} {add:5s} {c:18s} n={n_rec:3d} shift {fm(r['shift'])} twin {fm(r['twin'])} "
                      f"ratioP {fm(r['ratioP'])} ratioPR {fm(r['ratioPR'])} reg {fm(r['reg'])} "
                      f"regshift {fm(r.get('regshift'))} dk {fm(r['dk'])} distinct={n_dist}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
