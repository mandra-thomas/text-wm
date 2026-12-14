"""The contrast-blind smoke readout and the cost helper (design note, section 8).

    python -m wf.research.ls.smoke --root DIR            # readout of DIR/smoke/<model>/ -> DIR/smoke/readout.json
    python -m wf.research.ls.smoke --root DIR --cost     # plus the projected GPU-hours of each plan

The readout is contrast-blind: per model it reports only whether the tokenization gate passed, the load and scoring
times, prompt lengths, the median probability mass on "Yes" plus "No", and how often the top token is one of them. No
difference between any two prompt types is computed or printed.

Cost projection: per model, seconds per prompt from the smoke (models not in the smoke: the slowest smoked anchor's
seconds per prompt scaled by parameter count, with a stated range), times the prompts each plan scores (practice 12 x
88, evaluation n x 232, the reasoning condition's generations), plus load time and, for node-local weights, a download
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
from wf.research.ls.models import ROSTER
from wf.research.ls.score import read_jsonl, write_atomic

DOWNLOAD_MIN = (2.5, 39.0)       # wave B node-local downloads: Gemma 4 31B 2.5 min, Qwen3-32B 39 min (ICE logs)
SCALE_RANGE = (0.7, 1.6)         # parameter scaling and A100-vs-L40S uncertainty for models not smoked
THINK_PROMPTS, THINK_TOKENS, THINK_TOK_PER_S = 16 * 14, 768, 20.0   # unbatched greedy, 27B on one A100 (assumed)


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
    smoked = {t: r for t, r in ro.items() if r.get("status") == "smoked" and r["seconds_per_prompt"]}
    if not smoked:
        raise SystemExit("no smoked model: nothing to project from")
    ref_tag = max(smoked, key=lambda t: smoked[t]["seconds_per_prompt"] / ROSTER[t].params_b)
    ref = smoked[ref_tag]["seconds_per_prompt"] / ROSTER[ref_tag].params_b
    ref_load = max(r["load_s"] for r in smoked.values())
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
                lo = hi = n * s + smoked[tag]["load_s"]
            else:
                s = ref * spec.params_b
                lo = n * s * SCALE_RANGE[0] + ref_load
                hi = n * s * SCALE_RANGE[1] + ref_load * spec.params_b / 8
            if spec.weights == "local" and tag not in smoked:
                lo += DOWNLOAD_MIN[0] * 60
                hi += DOWNLOAD_MIN[1] * 60
            elif spec.weights == "local":
                hi += DOWNLOAD_MIN[1] * 60          # the smoke's own download time is not in its load time
            if plan["think"] and tag == "qwen3.8-27b":
                t_think = THINK_PROMPTS * THINK_TOKENS / THINK_TOK_PER_S
                lo += 0.5 * t_think
                hi += 2.0 * t_think
            per[tag] = {"gpu_h_low": lo / 3600, "gpu_h_high": hi / 3600, "prompts": n}
            lo_tot += lo / 3600
            hi_tot += hi / 3600
        plans[name] = {"gpu_h_low": lo_tot, "gpu_h_high": hi_tot, "per_model": per, "n_eval": plan["n_eval"]}
    return {"reference_model": ref_tag, "seconds_per_prompt_per_billion": ref, "plans": plans}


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
