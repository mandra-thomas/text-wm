"""GPU-hour projection for Studies 6 and 7 per tier, from the smoke's measured rates where they exist.

    python -m wf.paperA.cost --root ROOT [--planned]       (CPU; prints a table and writes ROOT/cost.json)

Work per model and tier: scored passes (two-candidate arm = 2 passes, yes/no arm = 1), greedy generations and sampled
units (one call returning K samples), counted from the built items (or, with --planned or before the build, from the
design's expected 15 items per game: 8 C, Ft, S, M, S2, M2, WF, WS). Rates: the smoke's seconds per scored arm and per
greedy and sampled unit for every model smoked; otherwise the gap audit's rates (section 6.1: 0.11 s per pass for 7-9B,
0.50 s for 27-32B; 0.45 s per greedy generation, scaled by 3.8 for 27-32B; a K-sample unit at 1.5 x a greedy one).
Upper = 1.9 x central (the audit's 0.20 / 0.11 ratio). Loading 0.05 GPU-h per job; node-local download and hash check
0.10 GPU-h for a 9B model and 0.30 for 27-31B.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.paperA import common as K
from wf.paperA import models as M

DEFAULT = {"pass_s": 0.11, "greedy_s": 0.45, "sample_unit_s": 0.45 * 1.5}
# D1: measured scoring rates of the same checkpoints, prompts and stack (wave B, sacct and job logs on ICE, 43,746
# passes per model, loading included): Qwen3.5-9B 1h32m on one L40S (job 7306811), Qwen3.8-27B 5h00m on one
# A100-80GB (7306816). Gemma-4-31B's only complete run used two cards with a float32 check (7350401), so its rate is the
# 27B rate scaled by parameters (31.3/27.4). Generation has no measured rate on these models: greedy = 4.1 x a pass
# (the audit's 0.45/0.11), a 4-sample unit 1.5 x greedy. Downloads measured: 12 min, 42 min, 2.5 min.
MEASURED = {"qwen3.5-9b": 5520 / 43746, "qwen3.8-27b": 17999 / 43746, "gemma4-31b-it": 17999 / 43746 * 31.3 / 27.4}
GREEDY_PER_PASS = 4.1
BIG_FACTOR = {"pass_s": 0.50 / 0.11, "greedy_s": 3.8, "sample_unit_s": 3.8}
UPPER = 1.9
LOAD_H = 0.05
DOWNLOAD_H = {"qwen3.5-9b": 0.20, "qwen3.8-27b": 0.71, "gemma4-31b-it": 0.05, M.THINK: 0.0}  # D1: measured (wave B);
# the reasoning condition runs inside Qwen3.8 27B's job on the same download
PLANNED_PER_GAME = {"C": 8, "Ft": 1, "S": 1, "M": 1, "S2": 1, "M2": 1, "WF": 1, "WS": 1}
PLANNED_PRACTICE_PER_GAME = 15
SAMPLES_RATE_BASE = 4  # the default sample-unit rate is for 4 samples; scaled by the tier's sample count
# A 4-sample reasoning unit on 27B (review finding 10): up to 1,536 new tokens decoded at about 35 tokens/s on one
# A100-80GB (the 4 samples share the steps), so about 45 s; a smoke of the condition replaces this.
THINK_TRACE_S = 45.0


def counts(tier: str, items: list[dict] | None, order: list[str] | None, n_practice: int | None) -> dict:
    from wf.paperA.run import THINK_GAMES

    g = K.N_SCORED_EVAL_GAMES[tier]
    if items is not None and order is not None:
        ev = [t for t in items if t["game_id"] in set(order[:g])]
        vg = set(order[:K.N_VALIDITY_GAMES])
        n_items, n_c_val = len(ev), sum(t["kind"] == "C" and t["game_id"] in vg for t in ev)
        n_val = sum(t["game_id"] in vg for t in ev)
        n_think = sum(t["game_id"] in set(order[:THINK_GAMES]) and t["kind"] in ("C", "S2", "M2") for t in ev)
    else:
        per = sum(PLANNED_PER_GAME.values())
        n_items, n_c_val, n_val = g * per, K.N_VALIDITY_GAMES * PLANNED_PER_GAME["C"], K.N_VALIDITY_GAMES * per
        n_think = 12 * (PLANNED_PER_GAME["C"] + 2)
    n_prac = n_practice if n_practice is not None else K.N_PRACTICE_GAMES * PLANNED_PRACTICE_PER_GAME
    n_prac_samp = round(n_prac * K.N_PRACTICE_SAMPLE_GAMES / K.N_PRACTICE_GAMES)
    two, yn = 3, 3  # core arms: aligned/swapped/absent two-candidate, and the three yes/no arms
    passes = n_items * (2 * two + yn) + n_c_val * 4 + n_prac * (2 + 1)
    greedy = n_items * len(K.GREEDY_ARMS) + n_val * len(K.VALIDITY_GREEDY_ARMS) + n_prac
    sample_units = n_val * len(K.SAMPLE_ARMS) + n_prac_samp
    return {"items": n_items, "practice_items": n_prac, "passes": passes, "greedy": greedy,
            "sample_units": sample_units, "think_units": n_think * 2}


def rates(root: Path | None, tag: str) -> tuple[dict, str]:
    if root is not None:
        p = root / "smoke" / tag / "timing.json"
        if p.exists():
            t = json.loads(p.read_text())
            if all(k in t for k in ("s_per_score_arm", "s_per_greedy", "s_per_sample_unit")):
                # a scored practice arm averages one two-candidate (2 passes) and one yes/no arm (1 pass)
                return {"pass_s": t["s_per_score_arm"] * 2 / 3, "greedy_s": t["s_per_greedy"],
                        "sample_unit_s": t["s_per_sample_unit"]}, "smoke"
    if tag in MEASURED:
        p = MEASURED[tag]
        return {"pass_s": p, "greedy_s": p * GREEDY_PER_PASS, "sample_unit_s": p * GREEDY_PER_PASS * 1.5}, \
            "measured pass rate (wave B), generation by ratio"
    base = dict(DEFAULT)
    if tag in M.BIG:
        base = {k: v * BIG_FACTOR[k] for k, v in base.items()}
    return base, "audit default"


def project(root: Path | None, planned: bool = False) -> dict:
    items = order = None
    n_prac = None
    if root is not None and not planned and (root / "items" / "BUILD_DONE_eval").exists():
        from wf.paperA.run import game_order, root_items

        items, order = root_items(root, "eval"), game_order(root)
        n_prac = len(root_items(root, "practice"))
    out = {}
    for tier, tags in M.TIERS.items():
        c = counts(tier, items, order, n_prac)
        rows = {}
        for tag in tags:
            r, src = rates(root, tag)
            if tag == M.THINK:
                h = c["think_units"] * THINK_TRACE_S / 3600
            else:
                scale = K.N_SAMPLES[tier] / SAMPLES_RATE_BASE
                h = (c["passes"] * r["pass_s"] + c["greedy"] * r["greedy_s"]
                     + c["sample_units"] * r["sample_unit_s"] * scale) / 3600
            fixed = LOAD_H + DOWNLOAD_H.get(tag, 0.0)
            rows[tag] = {"central": round(h + fixed, 3), "upper": round(h * UPPER + fixed, 3), "rate_source": src,
                         "gpu": M.gpu_constraint(tag)}
        out[tier] = {"counts": c, "models": rows, "central": round(sum(r["central"] for r in rows.values()), 2),
                     "upper": round(sum(r["upper"] for r in rows.values()), 2)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wf.paperA.cost")
    p.add_argument("--root")
    p.add_argument("--planned", action="store_true")
    a = p.parse_args(argv)
    root = Path(a.root) if a.root else None
    rep = project(root, a.planned)
    for tier, r in rep.items():
        print(f"{tier}: central {r['central']} GPU-h, upper {r['upper']} GPU-h; counts {r['counts']}")
        for tag, m in r["models"].items():
            print(f"   {tag:22s} {m['central']:6.2f} ({m['upper']:.2f})  {m['gpu']}  [{m['rate_source']}]")
    if root is not None:
        K.write_json_atomic(root / "cost.json", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
