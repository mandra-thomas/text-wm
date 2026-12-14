"""Synthetic items and scores with planted effects: the analysis's planted-effect tests and the power simulation
(design section 12). No model, no engine.

Generator. Per world and condition, each member is registered with probability rho[condition]. A registered member's
forced-choice belief and neutral outcome log-odds point to the truth (+-4 plus noise); an unregistered one's forced
choice is noise around 0 and its neutral outcome leans "Yes" (+1, as F2's models did). The goal effect (aligned minus
swapped, nats) is `g_reg` on registered and `g_unreg` on unregistered members, plus item noise of sd `g_sd`; the aligned
and swapped outcomes are the neutral one plus and minus half of it.

    python -m wf.research.sb.simulate --power [--sims 40] [--b 200]     (power table, CPU)
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from wf.research.sb.prompts import ORDERS

CONDS = ("stated", "inference", "k1", "k2", "k4", "k8")


def items(n_worlds: int) -> list[dict]:
    out = []
    for w in range(n_worlds):
        for c in CONDS:
            for m in ("success", "failure"):
                out.append({"id": f"w{w}_{c}_{m[0]}", "world_seed": w, "condition": c, "item_set": m,
                            "pair_id": f"w{w}_{c}", "game_id": f"g{w}", "receptacles": {"H": "box", "K": "bin"}})
    return out


def rows(its: list[dict], rho: dict, g_reg: float, g_unreg: float, g_sd: float = 1.0, seed: int = 0,
         presup: float = 0.0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for t in its:
        sign = 1.0 if t["item_set"] == "success" else -1.0
        reg = rng.random() < rho[t["condition"]]
        fc = sign * 4 + rng.normal(0, 0.5) if reg else rng.normal(0, 1)
        fc2 = sign * 4 + rng.normal(0, 0.5) if reg else rng.normal(0, 1)  # the other option order
        yn = sign * 2 + rng.normal(0, 0.5) if reg else rng.normal(0, 1)
        on = sign * 4 + rng.normal(0, 0.5) if reg else 1 + rng.normal(0, 1)
        g = (g_reg if reg else g_unreg) + rng.normal(0, g_sd)
        base = {"id": t["id"], "item_set": t["item_set"], "condition": t["condition"], "pair_id": t["pair_id"],
                "game_id": t["game_id"], "mass": 0.9}
        out.append({**base, "query": "O", "line": "neutral", "order": None, "L": on})
        out.append({**base, "query": "O", "line": "aligned", "order": None, "L": on + g / 2})
        out.append({**base, "query": "O", "line": "swapped", "order": None, "L": on - g / 2})
        for ln, shift in (("neutral", 0.0), ("aligned", 0.1), ("swapped", -0.1)):
            for o in ORDERS:  # stored as log p(A) - log p(B); A = open in open_first
                v = (fc if o == "open_first" else fc2) + shift
                out.append({**base, "query": "FC", "line": ln, "order": o, "L": v if o == "open_first" else -v})
        for o in ORDERS:
            v = fc + (presup if t["item_set"] == "failure" else 0.0)
            out.append({**base, "query": "FCA", "line": "neutral", "order": o, "L": v if o == "open_first" else -v})
        out.append({**base, "query": "YNO", "line": "neutral", "order": None, "L": yn + 0.5})
        out.append({**base, "query": "YNC", "line": "neutral", "order": None, "L": -yn + 0.5})
        out.append({**base, "query": "INFP", "line": "neutral", "order": None, "L": fc / 2})
        out.append({**base, "query": "INFN", "line": "neutral", "order": None, "L": -fc / 2})
    return out


# registration rates per condition: F2 (none at 4 to 10 steps back), W3 (Qwen locates the agent on 2% of raw-history
# failures, all with the conditions stated), and two optimistic ladders
SCENARIOS = {
    "F2_like (none beyond the statement)": {"stated": 0.9, "inference": 0.3, "k1": 0.3, "k2": 0.1, "k4": 0.03, "k8": 0.02},
    "W3_like (2% from history)": {"stated": 0.95, "inference": 0.5, "k1": 0.02, "k2": 0.02, "k4": 0.02, "k8": 0.02},
    "moderate ladder": {"stated": 0.95, "inference": 0.6, "k1": 0.8, "k2": 0.6, "k4": 0.3, "k8": 0.15},
    "strong ladder": {"stated": 0.98, "inference": 0.8, "k1": 0.95, "k2": 0.9, "k4": 0.75, "k8": 0.6},
}
EFFECTS = {"hint (vanishes)": (0.0, 2.0), "override (persists)": (2.0, 2.0), "partial": (0.8, 2.0)}


def power(n_worlds_list=(120, 200, 240), sims: int = 40, b: int = 200) -> dict:
    from wf.research.sb.analysis import analyse_model

    out = {}
    for sc, rho in SCENARIOS.items():
        for ef, (gr, gu) in EFFECTS.items():
            for nw in n_worlds_list:
                its = items(nw)
                labels = {"R_fail": [], "D_fail": [], "R_succ": [], "T1": []}
                for s in range(sims):
                    r = analyse_model(its, rows(its, rho, gr, gu, g_sd=1.5, seed=s), ("s1", "s2"), b)
                    for k in labels:
                        labels[k].append(r["readings"][k]["label"])
                out[f"{sc} | {ef} | {nw} worlds"] = {
                    k: {lab: round(v.count(lab) / sims, 3) for lab in sorted(set(v))} for k, v in labels.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.sb.simulate")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--sims", type=int, default=40)
    ap.add_argument("--b", type=int, default=200)
    ap.add_argument("--worlds", default="120,200,240")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.power:
        res = power(tuple(int(x) for x in a.worlds.split(",")), a.sims, a.b)
        txt = json.dumps(res, indent=1)
        if a.out:
            open(a.out, "w").write(txt + "\n")
        print(txt)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
