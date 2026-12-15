"""CL smoke readout (notes/research/CL_design.md, section 9.3). Contrast-blind: the smoke scores only goal-neutral
prompts, and this readout reads only pipeline facts (tokenization, agreement of the batched path with one-at-a-time
scoring, timing) and projects the cost of each plan from the measured rate.

    python -m wf.research.cl.smoke --root DIR [--models a:b:c]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import run as R


def readout(root: Path, models: list[str]) -> dict:
    out = {"models": {}, "plans": {}}
    for m in models:
        d = root / "smoke" / m
        rec = {"done": (d / "DONE.json").exists()}
        if (d / "tokenization.json").exists():
            t = json.loads((d / "tokenization.json").read_text())
            rec["tokenization_ok"] = t.get("ok")
            rec["prompt_tokens_max"] = t.get("prompt_tokens_max")
        if (d / "agreement.json").exists():
            a = json.loads((d / "agreement.json").read_text())
            rec["agreement"] = a
            rec["agreement_ok"] = a["spearman"] >= K.AGREEMENT["spearman_min"] and \
                a["median_abs"] <= K.AGREEMENT["median_abs_max"]
        tim = R.read_jsonl(d / "timing.jsonl")
        if tim:
            p, s = sum(x["prompts"] for x in tim), sum(x["sec"] for x in tim)
            rec.update({"prompts": p, "sec_per_prompt": s / p, "load_sec": tim[0]["load_sec"]})
        if (d / "run_meta.json").exists():
            meta = json.loads((d / "run_meta.json").read_text())
            rec["gpu"], rec["prefix"] = meta.get("gpu"), meta.get("prefix")
        out["models"][m] = rec
    for plan, n in K.N_PLANS.items():
        per = {}
        for m in K.ROSTER_PLANS[plan]:
            r = out["models"].get(m, {})
            if "sec_per_prompt" not in r:
                per[m] = None
                continue
            gate_h = (K.N_GATE * C.N_QUERIES * r["sec_per_prompt"] + r["load_sec"]) / 3600
            eval_h = n * 2 * C.N_QUERIES * r["sec_per_prompt"] / 3600
            per[m] = {"gate_gpu_h": gate_h, "eval_gpu_h_if_competent": eval_h}
        out["plans"][plan] = per
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl.smoke")
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", default=":".join(K.ROSTER_PLANS["minimal"] + K.ROSTER_PLANS["large"]))
    a = ap.parse_args(argv)
    root = Path(a.root)
    ro = readout(root, a.models.split(":"))
    (root / "smoke").mkdir(parents=True, exist_ok=True)
    R.write_atomic(root / "smoke" / "readout.json", ro)
    print(json.dumps(ro, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
