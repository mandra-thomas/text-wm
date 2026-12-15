"""CL2 smoke readout: pipeline facts from goal-neutral prompts only, and the cost of each tier at the measured rate
(notes/research/CL2_design.md, section 9).

    python -m wf.research.cl2.smoke --root DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wf.research.cl.run import read_jsonl, write_atomic
from wf.research.cl2 import config as K
from wf.research.cl2 import world as WO

# Prompts per evaluation episode: means counted by the real loop and cache with the mock scorer (CL2_power.json,
# prompts_per_episode), including the handover questions under the two extra lines.
PROMPTS = {"house": 181, "two": 206}
GATE_PROMPTS = K.N_GATE * 18 + K.N_GATE2 * 2 * 20 + 96 + 3 * K.PATH_STATES * 56      # a padded pair costs about 3 singles
GATE_GOAL_PROMPTS = K.N_GATE // 2 * 18 + K.N_GATE2 * 19 + 96


def readout(root: Path) -> dict:
    out = {"models": {}, "tiers": {}}
    for m in K.PRECISION:
        d = root / "smoke" / m
        if not d.exists():
            continue
        rec = {"done": (d / "DONE.json").exists()}
        for f, key in (("tokenization", "tokenization"), ("repeat", "repeat")):
            if (d / f"{f}.json").exists():
                rec[key] = json.loads((d / f"{f}.json").read_text())
        if (d / "paths.json").exists():
            pa = json.loads((d / "paths.json").read_text())
            rec["numerical_paths"], rec["bf16_sec_per_prompt"] = pa["summary"], pa.get("bf16_sec_per_prompt")
        if (d / "run_meta.json").exists():
            meta = json.loads((d / "run_meta.json").read_text())
            rec["gpu"], rec["precision"], rec["mock"] = meta["gpu"], meta["precision"], meta["mock"]
        tm = read_jsonl(d / "timing.jsonl")
        if tm:
            rec["sec_per_prompt"] = sum(t["sec"] for t in tm) / max(1, sum(t["prompts"] for t in tm))
            rec["load_sec"] = tm[0]["load_sec"]
            rec["answer_mass_median_neutral"] = {}
            rows = read_jsonl(d / "scores.jsonl")
            for f in ("house", "tool", "direct"):
                ms = sorted(x for r in rows if f in r["scores"] for v in r["scores"][f]["neutral"].values() for x in v[1])
                rec["answer_mass_median_neutral"][f] = ms[len(ms) // 2]
        if rec["done"]:
            rec["peak_gb"] = json.loads((d / "DONE.json").read_text())["peak_gb"]
        rec["clean"] = bool(rec["done"] and rec.get("tokenization", {}).get("ok") and rec.get("repeat", {}).get("ok"))
        out["models"][m] = rec
    for t, v in K.TIERS.items():
        per = {}
        for m in v["models"]:
            r = out["models"].get(m, {})
            if "sec_per_prompt" in r:
                g = (GATE_PROMPTS * r["sec_per_prompt"] + r["load_sec"]) / 3600
                e = ((GATE_GOAL_PROMPTS + sum(K.n_of(t, c, m) * PROMPTS[c] for c in PROMPTS)) * r["sec_per_prompt"]) / 3600
                per[m] = {"gate_gpu_h": g, "evaluation_gpu_h_if_gate_passes": e}
        out["tiers"][t] = {"per_model": per, "total_if_all_pass": sum(x["gate_gpu_h"] + x["evaluation_gpu_h_if_gate_passes"]
                                                                      for x in per.values()),
                           "models_without_a_rate": [m for m in v["models"] if m not in per]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.cl2.smoke")
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    ro = readout(Path(a.root))
    write_atomic(Path(a.root) / "smoke" / "readout.json", ro)
    print(json.dumps(ro, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
