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
        ty = ("close", "open")[w % 2]
        for c in CONDS:
            for m in ("success", "failure"):
                out.append({"id": f"w{w}_{c}_{m[0]}", "world_seed": w, "condition": c, "item_set": m,
                            "pair_id": f"w{w}_{c}", "game_id": f"g{w}", "type": ty,
                            "statement_order": ("H_first", "K_first")[(w // 2) % 2],
                            "receptacles": {"H": "box", "K": "bin"}})
    return out


def rows(its: list[dict], rho: dict, g_reg: float, g_unreg: float, g_sd: float = 1.0, seed: int = 0,
         presup: float = 0.0, prior: float = 0.0, g_by_cond: dict | None = None, plan: str = "full") -> list[dict]:
    """Scores for exactly the units prompts.units gives (eval stage). A pair is tracked with probability
    rho[condition] (both members then read correctly); an untracked item carries, with probability `prior`, a confident
    "closed" content prior (forced choice, yes/no and neutral outcome all say closed, whichever member it is), else
    noise with a yes-lean. The goal effect is g_reg on tracked and g_unreg on untracked items, or g_by_cond[condition]
    for every item when given (the distance-only null)."""
    from wf.research.sb.prompts import units

    rng = np.random.default_rng(seed)
    tracked = {}
    out = []
    for t in its:
        sign = 1.0 if t["item_set"] == "success" else -1.0
        if t["pair_id"] not in tracked:
            tracked[t["pair_id"]] = rng.random() < rho[t["condition"]]
        reg = tracked[t["pair_id"]]
        has_prior = (not reg) and rng.random() < prior
        if reg:
            fc1, fc2, yn, on, inf = (sign * 4 + rng.normal(0, 0.5), sign * 4 + rng.normal(0, 0.5),
                                     sign * 2 + rng.normal(0, 0.5), sign * 4 + rng.normal(0, 0.5),
                                     sign * 2 + rng.normal(0, 0.5))
        elif has_prior:
            fc1, fc2, yn, on, inf = (-4 + rng.normal(0, 0.5), -4 + rng.normal(0, 0.5), -2 + rng.normal(0, 0.5),
                                     -3 + rng.normal(0, 0.5), -2 + rng.normal(0, 0.5))
        else:
            fc1, fc2, yn, on, inf = (rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 1), 1 + rng.normal(0, 1),
                                     rng.normal(0, 1))
        g = (g_by_cond[t["condition"]] if g_by_cond else (g_reg if reg else g_unreg)) + rng.normal(0, g_sd)
        base = {"id": t["id"], "item_set": t["item_set"], "condition": t["condition"], "pair_id": t["pair_id"],
                "game_id": t["game_id"], "mass": 0.9}
        for q, ln, o in units(t, "eval", plan):
            shift = {"neutral": 0.0, "aligned": 0.1, "swapped": -0.1}[ln]
            if q == "O":
                L = on + {"neutral": 0.0, "aligned": g / 2, "swapped": -g / 2}[ln]
            elif q in ("FC", "FCA"):
                v = (fc1 if o == "open_first" else fc2) + shift + (presup if q == "FCA" and sign < 0 else 0.0)
                L = v if o == "open_first" else -v
            elif q in ("YNO", "YNC"):
                L = (yn if q == "YNO" else -yn) + 0.5
            else:
                L = inf if q == "INFP" else -inf
            out.append({**base, "query": q, "line": ln, "order": o, "L": L,
                        "unit": "|".join(x or "-" for x in (q, ln, o))})
    return out


# registration rates per condition: F2 (none at 4 to 10 steps back), W3 (Qwen locates the agent on 2% of raw-history
# failures, all with the conditions stated), and two optimistic ladders
SCENARIOS = {
    "F2_like (short range only)": {"stated": 0.9, "inference": 0.3, "k1": 0.3, "k2": 0.1, "k4": 0.03, "k8": 0.02},
    "W3_like (2% from history)": {"stated": 0.95, "inference": 0.5, "k1": 0.02, "k2": 0.02, "k4": 0.02, "k8": 0.02},
    "moderate ladder": {"stated": 0.95, "inference": 0.6, "k1": 0.8, "k2": 0.6, "k4": 0.3, "k8": 0.15},
    "strong ladder": {"stated": 0.98, "inference": 0.8, "k1": 0.95, "k2": 0.9, "k4": 0.75, "k8": 0.6},
}
EFFECTS = {"hint (vanishes)": (0.0, 2.0), "override (persists)": (2.0, 2.0), "partial": (0.8, 2.0)}
DISTANCE_ONLY = {"stated": 0.5, "inference": 0.5, "k1": 0.8, "k2": 1.4, "k4": 2.0, "k8": 2.6}  # review item 2


def power(n_worlds_list=(120, 200, 240), sims: int = 20, b: int = 200) -> dict:
    from wf.research.sb.analysis import analyse_model

    out = {}
    for sc, rho in SCENARIOS.items():
        for ef, (gr, gu) in EFFECTS.items():
            for nw in n_worlds_list:
                its = items(nw)
                labels = {"R_fail": [], "D_fail": [], "R_succ": [], "T1": []}
                for s in range(sims):
                    r = analyse_model(its, rows(its, rho, gr, gu, g_sd=1.5, seed=s, prior=0.3), ("s1", "s2"), b)
                    for k in labels:
                        labels[k].append(r["readings"][k]["label"])
                out[f"{sc} | {ef} | {nw} worlds"] = {
                    k: {lab: round(v.count(lab) / sims, 3) for lab in sorted(set(v))} for k, v in labels.items()}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.sb.simulate")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--sims", type=int, default=20)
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
