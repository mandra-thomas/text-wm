"""The contrast-blind smoke readout with the cost projection (design note, section 9).

    python -m wf.research.bg.smoke --root DIR --models a,b,c,d      # readout of a separate smoke job
    python -m wf.research.bg.smoke --root DIR --start MODEL          # start gate inside a main job; exit 1 = stop

The start gate lets one job run the smoke, the practice gate and the main in sequence. Its rules are fixed here, and the
decision is written to gates/start_<model>.json before any calibration, practice or evaluation prompt is scored. A
model continues only if all hold: every tokenization check passed; the float32 head agrees with the model's own logits
and repeats exactly; the median answer mass is at least 0.5. A model stopped by these stays stopped: the same gate file
is read again on a resume. Speed is a property of the node and not of the model: above three times LS's seconds per
prompt the model is left for a resume (exit 3), no verdict is written, and the smoke files are set aside so that the
resume times it again. The same holds for memory: the smoke's peak must stay within PEAK_SHARE_MAX of the card.

The arithmetic of the main scoring is decided here too, by speed alone. A 7-9B model is scored with a float32 body if
its float32 seconds per prompt on the smoke items are at most FP32_MAX_S, the time that fits its job's limit; otherwise
in bf16. The measured noise is reported and plays no part in the decision. The choice is written to the same gate file
before any calibration prompt and holds for every later item of the model, on a resume as well.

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
from wf.research.bg.score import PEAK_SHARE_MAX, is_done
from wf.research.ls.score import read_jsonl, write_atomic

# Seconds per prompt measured in LS (evaluation partition, prompts of 437 to 466 tokens; timing.jsonl, 2026-12-14).
LS_RATE = {"qwen3-8b": 0.0539, "llama3.1-8b": 0.0502, "mistral-7b-v0.3": 0.0497, "olmo2-7b-instruct": 0.0494,
           "qwen3.5-9b": 0.0810, "gemma4-31b-it": 0.0908, "qwen3.8-27b": 0.1587}
N_PROMPTS = sum(B.N_ITEMS[p] * len(B.prompt_types(p)) for p in ("calibration", "practice", "evaluation"))


MAX_SLOWDOWN = 3.0
# anchors: 33,472 prompts in (2:45 - 5 min) / 4 models - 150 s of loading and smoke, with 15 min of the 3:00 limit to
# spare; Qwen3.5-9B: what is left of its job after Gemma-4-31B
FP32_MAX_S = {"qwen3-8b": 0.067, "llama3.1-8b": 0.067, "mistral-7b-v0.3": 0.067, "olmo2-7b-instruct": 0.067, "qwen3.5-9b": 0.10}


def start_gate(root: Path, m: str) -> dict:
    p = root / "gates" / f"start_{m}.json"
    if p.exists():
        return json.loads(p.read_text())
    r = readout(root, [m])["models"][m]
    if r["status"] != "complete":
        return {"continue": False, "why": "smoke incomplete"}        # not written: a resume finishes the smoke first
    rules = {"tokenization_and_head": r["pass"], "answer_mass": r["answer_mass_median"] >= 0.5}
    slow = r["seconds_per_prompt"] > MAX_SLOWDOWN * LS_RATE[m]
    full = r["memory"] is not None and r["memory"]["share"] > PEAK_SHARE_MAX
    if all(rules.values()) and (slow or full):
        aside = root / "smoke_slow"
        aside.mkdir(exist_ok=True)
        (root / "smoke" / m).rename(aside / f"{m}_{len(list(aside.glob(m + '_*')))}")
        return {"continue": False, "why": ("slow node" if slow else f"peak memory {r['memory']} above {PEAK_SHARE_MAX} of the card")
                + ": no verdict, resume to try again", "resume": True, "readout": r}
    fs = (r["float32_noise_nats"] or {}).get("float32_seconds_per_prompt")
    g = {"continue": all(rules.values()), "rules": rules, "readout": r,
         "main_dtype": "float32" if fs is not None and fs <= FP32_MAX_S.get(m, 0.0) else "bfloat16"}
    p.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(p, g)
    return g


def readout(root: Path, models: list[str]) -> dict:
    out: dict = {"prompts_per_model": N_PROMPTS, "models": {}}
    for m in models:
        d = root / "smoke" / m
        if not is_done(root, "smoke", m):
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
                            "memory": max((t["memory"] for t in tm if t.get("memory")), key=lambda x: x["share"], default=None),
                            "projected_gpu_hours": (N_PROMPTS * sec + max(t["load_s"] for t in tm)) / 3600}
    out["pass"] = all(v["pass"] for v in out["models"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.bg.smoke")
    ap.add_argument("--root", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--models")
    g.add_argument("--start")
    a = ap.parse_args(argv)
    if a.start:
        s = start_gate(Path(a.root), a.start)
        print(json.dumps(s), flush=True)
        return 0 if s["continue"] else 3 if s.get("resume") else 1
    r = readout(Path(a.root), a.models.split(","))
    (Path(a.root) / "gates").mkdir(parents=True, exist_ok=True)
    write_atomic(Path(a.root) / "gates" / "smoke_readout.json", r)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
