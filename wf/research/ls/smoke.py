"""The contrast-blind smoke readout and the cost helper (design note, section 8).

    python -m wf.research.ls.smoke --root DIR            # readout of DIR/smoke/<model>/ -> DIR/smoke/readout.json
    python -m wf.research.ls.smoke --root DIR --cost     # plus the projected GPU-hours of each plan

The readout is contrast-blind: per model it reports only whether the tokenization gate passed, the load and scoring
times, prompt lengths, the median probability mass on "Yes" plus "No", and how often the top token is one of them. No
difference between any two prompt types is computed or printed.

Cost projection: per model, seconds per prompt from the smoke (models not in the smoke: the slowest smoked anchor's
seconds per prompt scaled by parameter count, with a stated range), times the prompts each plan scores (practice 12 x
92, evaluation n x 356, the reasoning condition's generations), plus load time and, for node-local weights, a download
range observed in wave B (2.5 to 39 minutes).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from wf.research.ls import build as B
from wf.research.ls.frozen import PLANS
from wf.research.ls.models import ROSTER, THINK_MODELS
from wf.research.ls.score import read_jsonl, write_atomic

DOWNLOAD_MIN = (2.5, 39.0)       # wave B node-local downloads: Gemma 4 31B 2.5 min, Qwen3-32B 39 min (ICE logs)
SCALE_RANGE = (0.7, 1.6)         # parameter scaling and A100-vs-L40S uncertainty for models not smoked
THINK_PROMPTS, THINK_TOKENS, THINK_TOK_PER_S = 12 * 14, 1536, 20.0  # unbatched greedy, 27B on one A100 (assumed)
# Rates when no smoke measures them (gap audit section 6.1): seconds per prompt, central and upper, by size class.
PRIOR_RATE = {"small": (0.11, 0.20), "large": (0.50, 0.66)}


def readout(root: Path) -> dict:
    out = {}
    for tag in ROSTER:
        d = root / "smoke" / tag
        if not (d / "DONE.json").exists():
            out[tag] = {"status": "not smoked" if not d.exists() else "incomplete"}
            continue
        recs = read_jsonl(d / "scores.jsonl")
        tg = json.loads((d / "tokenization_gate.json").read_text())
        tm = read_jsonl(d / "timing.jsonl")
        vals = [v for r in recs for v in r["scores"].values()]
        n = sum(x["n_prompts_scored"] for x in tm)
        sec = sum(x["score_s"] for x in tm)
        cands = set(tg["candidates"])
        out[tag] = {"status": "smoked", "tokenization_ok": tg["ok"], "candidate_text": tg["candidate_text"],
                    "prompt_tokens_max": tg["prompt_tokens_max"], "n_prompts": n,
                    "seconds_per_prompt": sec / n if n else None, "load_s": max(x["load_s"] for x in tm),
                    "median_mass": statistics.median(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for v in vals),
                    "share_top_is_yes_or_no": sum(v["top"] in cands for v in vals) / len(vals),
                    "gpu": tm[-1]["gpu"]}
    return out


def project(ro: dict) -> dict:
    """Projected GPU-hours per plan, low and high. Smoked models: their measured seconds per prompt (high: x1.5).
    Others: the program's measured rates by size class (PRIOR_RATE: 7-9B central and upper; 27-32B central and
    upper), plus load time and, for node-local weights, the download range observed in wave B."""
    smoked = {t: r for t, r in ro.items() if r.get("status") == "smoked" and r.get("seconds_per_prompt")}
    n_prac = B.N_ITEMS["practice"] * len(B.prompt_types(B.PARTITION_ARMS["practice"]))
    n_eval_item = len(B.prompt_types(B.PARTITION_ARMS["evaluation"]))
    plans = {}
    for name, plan in PLANS.items():
        lo_tot = hi_tot = 0.0
        per = {}
        for tag in plan["models"]:
            spec = ROSTER[tag]
            n = n_prac + plan["n_eval"] * n_eval_item
            if tag in smoked:
                s = smoked[tag]["seconds_per_prompt"]
                lo, hi = n * s + smoked[tag]["load_s"], 1.5 * n * s + 2 * smoked[tag]["load_s"]
            else:
                c, u = PRIOR_RATE["large" if spec.params_b > 15 else "small"]
                lo, hi = n * c + 120, n * u + 600
            if spec.weights == "local":
                lo += DOWNLOAD_MIN[0] * 60
                hi += DOWNLOAD_MIN[1] * 60
            if plan["think"] and tag in THINK_MODELS:
                t_think = THINK_PROMPTS * THINK_TOKENS / THINK_TOK_PER_S
                lo += 0.4 * t_think
                hi += 1.0 * t_think + 600
            per[tag] = {"gpu_h_low": lo / 3600, "gpu_h_high": hi / 3600, "prompts": n,
                        "basis": "smoke" if tag in smoked else "program rates"}
            lo_tot += lo / 3600
            hi_tot += hi / 3600
        plans[name] = {"gpu_h_low": lo_tot, "gpu_h_high": hi_tot, "per_model": per, "n_eval": plan["n_eval"]}
    return {"plans": plans, "prior_rate_s_per_prompt": PRIOR_RATE, "download_minutes": DOWNLOAD_MIN}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ls.smoke")
    ap.add_argument("--root", required=True)
    ap.add_argument("--cost", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    rec = {"readout": readout(root)}
    if a.cost:
        rec["cost"] = project(rec["readout"])
    write_atomic(root / "smoke" / "readout.json", rec)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
