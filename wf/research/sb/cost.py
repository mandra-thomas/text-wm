"""Costing helper: GPU-hours per model and per plan, from unit counts and seconds per unit.

    python -m wf.research.sb.cost [--smoke-root ROOT] [--plan minimal|preferred|expanded] [--json]

Seconds per unit default to an F2-derived baseline (an 8B model on an L40S, about 0.12 s per single forward pass at
these prompt lengths) times models.REL_COST; with --smoke-root they are the smoke's measured score time per unit (load
time added once per job). Units per world come from prompts.units (practice: neutral line; eval: the plan's units).
Plans (design section 9; every plan scores the belief question with the action shown under all three lines):
  minimal    Qwen3-8B and OLMo-2-7B-Instruct on 200 evaluation worlds
  preferred  the four anchor models and Qwen3.5-9B on 200, Qwen3.8-27B on 120
  expanded   every roster model on 240, plus the reasoning condition (Qwen3.8-27B thinking on, 48 worlds)
Every plan scores all 48 practice worlds for every model it includes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wf.research.sb import models as MD

N_PRACTICE = 48
BASE_S_PER_UNIT = 0.12
LOAD_H = {m: 0.05 for m in MD.ANCHORS} | {"qwen3.5-9b": 0.08, "qwen3.8-27b": 0.15, "gemma4-31b-it": 0.17}
# units per world (prompts.units): practice 12 O + 8 x 8 Study 2 + 4 x 4 (stated and inference: FC both orders, YNO,
# YNC) = 92; eval "core" 36 + 80 + 32 (FC under the goal lines) = 148; "full" + 32 (FCA under the goal lines) = 180
UNITS_PER_WORLD = {"practice": 92, "core": 148, "full": 180}
PLANS = {
    # the minimal tier of the Paper A gap audit (2 models, about 2.5 GPU-h): the two anchor models that passed F2's
    # evidence-in-the-last-step gate, so the likeliest to register at short distances
    "minimal": {"units": "full", "worlds": {"qwen3-8b": 200, "olmo2-7b-instruct": 200}, "reasoning_worlds": 0},
    "preferred": {"units": "full", "worlds": {**{m: 200 for m in MD.ANCHORS}, "qwen3.5-9b": 200,
                                                   "qwen3.8-27b": 120}, "reasoning_worlds": 0},
    "expanded": {"units": "full", "worlds": {m: 240 for m in MD.ROSTER}, "reasoning_worlds": 48},
}
# reasoning: 4 conditions x 2 members x 3 lines = 24 generations per world, budget 384 tokens, batch 8; about 3 s per
# generation on an 80 GB card at batch 8 (planning value; replace with the reasoning smoke's timing)
REASONING_S_PER_GEN = 3.0
REASONING_UNITS_PER_WORLD = 24


def measured_s_per_unit(smoke_root: Path | None) -> dict[str, float]:
    out = {}
    if smoke_root is None:
        return out
    for m in MD.ROSTER:
        p = smoke_root / "smoke" / m / "timing.jsonl"
        if p.exists():
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            n = sum(r["n_scored"] for r in rows)
            if n:
                out[m] = sum(r["score_s"] for r in rows) / n
    return out


def estimate(plan: str, smoke_root: Path | None = None) -> dict:
    cfg = PLANS[plan]
    meas = measured_s_per_unit(smoke_root)
    per = {}
    for m, nw in cfg["worlds"].items():
        spu = meas.get(m, BASE_S_PER_UNIT * MD.REL_COST[m])
        prac = N_PRACTICE * UNITS_PER_WORLD["practice"] * spu / 3600
        ev = nw * UNITS_PER_WORLD[cfg["units"]] * spu / 3600
        per[m] = {"eval_worlds": nw, "s_per_unit": spu, "measured": m in meas, "practice_h": round(prac, 3),
                  "eval_h": round(ev, 3), "load_h": LOAD_H[m], "total_h": round(prac + ev + LOAD_H[m], 3)}
    reason = 0.0
    if cfg["reasoning_worlds"]:
        reason = cfg["reasoning_worlds"] * REASONING_UNITS_PER_WORLD * REASONING_S_PER_GEN / 3600 + LOAD_H["qwen3.8-27b"]
    total = sum(v["total_h"] for v in per.values()) + reason
    return {"plan": plan, "per_model": per, "reasoning_h": round(reason, 3), "total_gpu_h": round(total, 2),
            "wall_h_per_job": {m: round(v["total_h"] * 1.3 + 0.1, 2) for m, v in per.items()},
            "note": "one GPU per job; wall time = 1.3 x estimate + 0.1 h for the node-local download and checks"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.sb.cost")
    ap.add_argument("--smoke-root", default=None)
    ap.add_argument("--plan", default=None, choices=tuple(PLANS))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.smoke_root) if a.smoke_root else None
    out = {p: estimate(p, root) for p in ([a.plan] if a.plan else PLANS)}
    if a.json:
        print(json.dumps(out, indent=1))
    else:
        for p, e in out.items():
            print(f"{p}: {e['total_gpu_h']} GPU-h (reasoning {e['reasoning_h']})")
            for m, v in e["per_model"].items():
                print(f"  {m:20s} worlds {v['eval_worlds']:4d}  {v['s_per_unit']:.3f} s/unit"
                      f"{' (measured)' if v['measured'] else ''}  total {v['total_h']:.2f} h")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
