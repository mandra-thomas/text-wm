"""PAR costing (design note, section 6). CPU.

    python -m wf.research.par.cost [--smoke ROOT]   (prints central and upper GPU-h per model and plan; with a smoke,
                                                     the measured per-forward and per-generation rates replace the
                                                     defaults for the smoked models, upper = 1.5 x measured)

Counts per model: per cell, practice 162 items x 1 line x 3 forwards (R1 two, R2 one) and evaluation n x 3 lines x 3
forwards; reference-cell generations 162 + 3n; the reasoning cell (expanded) 40 + 3 x 40 traces of up to 1,024 tokens
plus one scoring forward each. Rates (L40S, 7B to 9B, about 1,000-token prompts): 0.07 s per forward central and 0.12
upper (measured 0.05 to 0.09 s per short scored prompt; BabyAI 0.17 s at about 1,900 tokens); Mistral x1.3 (its
measured wave A ratio); 27B and 31B x3.5 on one H100; greedy short generation 0.5 s central, 1.05 s upper; reasoning 25
tokens/s central and 15 upper for 9B, 10 and 6 for 27B, 600 tokens per trace central and 1,024 upper; loading 0.05
GPU-h per 7B-9B model, 0.30 per large model (node-local download and hashing); smoke 0.25.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.par import items as I
from wf.research.par.plans import N_EVAL, PLANS

RATE = {"forward": (0.07, 0.12), "gen": (0.5, 1.05)}
FACTOR = {"mistral-7b-v0.3": 1.3, "qwen3.8-27b": 3.5, "gemma4-31b-it": 3.5}
LOAD = {"qwen3.8-27b": 0.30, "gemma4-31b-it": 0.30, "qwen3.5-9b": 0.15}
THINK = {"qwen3.5-9b": (25.0, 15.0), "qwen3.8-27b": (10.0, 6.0)}
THINK_TOKENS = (600, 1024)
THINK_TRACES = 40 + 3 * 40
SMOKE_GPU_H = 0.25


def counts(model: str, cells: tuple[str, ...]) -> dict:
    n_pr = I.check()["files"]["practice"]["n"]
    n_ev = N_EVAL[model]
    fw = len(cells) * (n_pr * 3 + n_ev * 3 * 3)
    return {"forwards": fw, "generations": n_pr + 3 * n_ev, "cells": len(cells), "n_eval": n_ev}


def model_cost(model: str, cells: tuple[str, ...], think: bool, smoke: dict | None = None) -> dict:
    c = counts(model, cells)
    f = FACTOR.get(model, 1.0)
    fr, gr = [x * f for x in RATE["forward"]], [x * f for x in RATE["gen"]]
    if smoke:
        fr = [smoke["s_per_forward"], 1.5 * smoke["s_per_forward"]]
        gr = [smoke["s_per_generation"], 1.5 * smoke["s_per_generation"]]
    load = LOAD.get(model, 0.05)
    out = {}
    for j, name in enumerate(("central", "upper")):
        h = (c["forwards"] * fr[j] + c["generations"] * gr[j]) / 3600 + load
        if think:
            tps = THINK[model][j]
            h += THINK_TRACES * (THINK_TOKENS[j] / tps + 3 * fr[j]) / 3600 + load
        out[name] = round(h, 2)
    return {**c, **out, "rates": {"forward": fr, "gen": gr}}


def smoke_rates(root: Path) -> dict:
    out = {}
    for p in (root / "smoke").glob("*/smoke.json"):
        s = json.loads(p.read_text())
        per = [v["s_per_forward"] for v in s["cells"].values() if "s_per_forward" in v]
        if per:
            out[s["model"]] = {"s_per_forward": max(per), "s_per_generation": s["s_per_generation"]}
    return out


def plans(root: Path | None = None) -> dict:
    sm = smoke_rates(root) if root else {}
    res = {}
    for p, spec in PLANS.items():
        per = {m: model_cost(m, cells, m in spec["think"], sm.get(m)) for m, cells in spec["models"].items()}
        res[p] = {"per_model": per, "central": round(sum(v["central"] for v in per.values()) + SMOKE_GPU_H, 2),
                  "upper": round(sum(v["upper"] for v in per.values()) + SMOKE_GPU_H, 2),
                  "large_card_gpu_h_central": round(sum(v["central"] for m, v in per.items()
                                                        if m in ("qwen3.8-27b", "gemma4-31b-it")), 2)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.par.cost")
    ap.add_argument("--smoke", default=None, help="study root with smoke/<model>/smoke.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = plans(Path(a.smoke) if a.smoke else None)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
