"""The contrast-blind smoke readout with the cost projection (design note, section 9).

    python -m wf.research.bg.smoke --root DIR --models a,b,c,d

Reports, per model: completion, the tokenization gate, agreement of the float32 head with the model's own logits,
exact repeatability, the bf16 body's arithmetic noise against float32 (first model only), answer mass, seconds per
prompt and the projected GPU-hours. It compares no two prompt types and prints no difference between any two lines.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from wf.research.bg import build as B
from wf.research.ls.score import read_jsonl, write_atomic

# Seconds per prompt measured in LS (evaluation partition, prompts of 437 to 466 tokens; timing.jsonl, 2026-12-14).
LS_RATE = {"qwen3-8b": 0.0539, "llama3.1-8b": 0.0502, "mistral-7b-v0.3": 0.0497, "olmo2-7b-instruct": 0.0494,
           "qwen3.5-9b": 0.0810, "gemma4-31b-it": 0.0908, "qwen3.8-27b": 0.1587}
N_PROMPTS = sum(B.N_ITEMS[p] * len(B.prompt_types(p)) for p in ("calibration", "practice", "evaluation"))


def readout(root: Path, models: list[str]) -> dict:
    out: dict = {"prompts_per_model": N_PROMPTS, "models": {}}
    for m in models:
        d = root / "smoke" / m
        if not (d / "DONE.json").exists():
            out["models"][m] = {"pass": False, "status": "incomplete"}
            continue
        tg, hc = (json.loads((d / f).read_text()) for f in ("tokenization_gate.json", "head_check.json"))
        vals = [v for r in read_jsonl(d / "scores.jsonl") for v in r["scores"].values()]
        tm = read_jsonl(d / "timing.jsonl")
        sec = sum(t["score_s"] for t in tm) / max(1, sum(t["n_prompts"] for t in tm))
        mass = statistics.median(math.exp(v["lp_yes"]) + math.exp(v["lp_no"]) for v in vals)
        fp = d / "fp32_check.json"
        out["models"][m] = {"pass": bool(tg["ok"] and hc["ok"]), "status": "complete", "answers": tg["candidate_text"],
                            "prompt_tokens_max": tg["prompt_tokens_max"], "head_check": hc, "answer_mass_median": mass,
                            "float32_noise_nats": json.loads(fp.read_text()) if fp.exists() else None,
                            "seconds_per_prompt": sec, "load_s": max(t["load_s"] for t in tm), "gpu": tm[-1]["gpu"],
                            "projected_gpu_hours": (N_PROMPTS * sec + max(t["load_s"] for t in tm)) / 3600}
    out["pass"] = all(v["pass"] for v in out["models"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.bg.smoke")
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", required=True)
    a = ap.parse_args(argv)
    r = readout(Path(a.root), a.models.split(","))
    (Path(a.root) / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(Path(a.root) / "gates" / "smoke_readout.json", r)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
