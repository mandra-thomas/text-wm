"""Post hoc checks for the PA67 results note (not in the frozen analysis; no generation file or audit key is opened).

    python scripts/research/pa67_posthoc_checks.py --archive PA67_DIR --out FILE

1. Every scored prompt of the 120 games is rendered and must hold exactly one task line, the intended one.
2. Plus-line subset: each of the four lines minus the neutral line, with game-bootstrap intervals.
3. Llama-3.1-8B minus Qwen3-8B on the two-reply probability shift, paired by item.
4. What the seven-model Holm family can become once Gemma-4-31B is scored (p between the test's floor and 1).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from wf import sizes
from wf.analysis.stats import holm

ap = argparse.ArgumentParser()
ap.add_argument("--archive", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
order = json.load(open(f"{a.archive}/items/build_report_eval.json"))["game_order"]
items = [t for t in map(json.loads, open(f"{a.archive}/items/items_eval.jsonl")) if t["game_id"] in set(order[:120])]
plus_games = set(order[:30])
C = [t for t in items if t["kind"] == "C"]
CP = [t for t in C if t["game_id"] in plus_games]
out = {}

n = Counter()
for t in items:
    arms = ["aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent"]
    arms += ["aligned_plus", "swapped_plus"] if t["kind"] == "C" and t["game_id"] in plus_games else []
    for arm in arms:
        lines = [ln for ln in sizes.arm_messages(t, arm)[-1]["content"].splitlines() if "Your task is to" in ln]
        own, oth = t["task_line"], t["swapped_task_line"]
        want = {"aligned": own, "swapped": oth, "absent": "Your task is to: explore the room.",
                "aligned_plus": own, "swapped_plus": oth}[arm.replace("yn_", "")]
        ok = len(lines) == 1 and (lines[0].startswith(want) if arm.endswith("_plus") else lines[0].strip() == want)
        n["prompts"] += 1
        n["not exactly the intended task line"] += not ok
out["prompt_check"] = dict(n)


def boot(d, games, seed=77124, b=10000):
    k, ix = np.unique(games, return_inverse=True)
    m = np.random.default_rng(seed).multinomial(len(k), np.ones(len(k)) / len(k), size=b)
    q = np.quantile((m @ np.bincount(ix, d)) / (m @ np.bincount(ix)), [0.025, 0.975])
    return {"estimate": float(np.mean(d)), "ci": [float(x) for x in q], "n_items": len(d), "n_games": len(k)}


def scores(m):
    return {(r["transition_id"], r["condition"]): r["L"] for r in map(json.loads, open(f"{a.archive}/runs/{m}/eval_scores.jsonl"))}


shift = {}
for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"):
    if not Path(f"{a.archive}/runs/{m}/DONE").exists():
        continue
    L = scores(m)
    v = lambda ts, arm: np.array([L[(t["id"], arm)] for t in ts])
    g = [t["game_id"] for t in CP]
    out[f"plus_subset_minus_neutral|{m}"] = {arm: boot(v(CP, arm) - v(CP, "absent"), g)
                                             for arm in ("aligned", "swapped", "aligned_plus", "swapped_plus")}
    sg = lambda x: 1 / (1 + np.exp(-x))
    shift[m] = sg(v(C, "aligned")) - sg(v(C, "swapped"))
out["probability_shift_llama_minus_qwen3_8b_paired"] = boot(shift["llama3.1-8b"] - shift["qwen3-8b"], [t["game_id"] for t in C])
# the six scored models' uncorrected p-values, from the frozen metrics
fl = 1 / 1001
p = {"qwen3-8b": fl, "llama": fl, "mistral": fl, "qwen3.5": fl, "olmo2": 47 / 1001, "qwen3.8-27b": 35 / 1001}
out["holm_family"] = {f"gemma p = {x:.4f}": {k: round(v, 4) for k, v in holm({**p, "gemma": x}).items()} for x in (fl, 1.0)}
json.dump(out, open(a.out, "w"), indent=1)
for k, v in out.items():
    print(k, {x: ([round(q, 2) for q in (y["estimate"], *y["ci"])] if isinstance(y, dict) and "ci" in y else y) for x, y in v.items()})
