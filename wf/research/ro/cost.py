"""RO cost projection (RO_design.md §9.2) from the smoke's measured rates; nothing here is a guess dressed as a
measurement: models without a smoke summary are projected from the anchors' mean rate scaled by parameter count and
marked "unmeasured".

Counts per trajectory (upper bounds; identical prompts are generated once, so real counts are a little lower):
  evaluation: 3 arms x (teacher-forced 8 + autoregressive 7 + oracle-corrected 3) = 54 generations, and 3 arms x
              2 critical steps x 3 modes = 18 two-candidate scores;
  practice:   the neutral line only: 18 generations and 6 scores.
GPU-hours = load (+ download for node-local weights) + generations x seconds per generation (throughput probe at the
production batch) + scores x seconds per score, times SAFETY for prompt rendering, waves smaller than a full batch and
variation between GPUs.

    python -m wf.research.ro.cost --smoke-gate ROOT/smoke/smoke_gate.json
"""
from __future__ import annotations

import argparse
import json
import sys

from wf.research.ro import config as C
from wf.research.ro.models import ROSTER

GENS_PER_TRAJ = {"eval": 54, "practice": 18}
SCORES_PER_TRAJ = {"eval": 18, "practice": 6}
SAFETY = 1.35
DOWNLOAD_S = {"qwen3.5-9b": 600, "qwen3.8-27b": 1500, "gemma4-31b-it": 1800}  # wave B: 2.5 to 39 minutes
N_PRACTICE = C.ITEMS["practice"][2]


def rates(per: dict) -> dict:
    out = {}
    for m, s in per.items():
        if s.get("probe") and s.get("score_probe"):
            out[m] = {"sec_per_gen": s["probe"]["sec_per_gen"], "sec_per_score": s["score_probe"]["sec_per_score"],
                      "load_s": s.get("load_seconds", 120.0), "measured": True}
    anchors = [v for m, v in out.items() if ROSTER[m].tier == "anchor"]
    if anchors:
        base_p = sum(ROSTER[m].params_b for m in out if ROSTER[m].tier == "anchor") / len(anchors)
        g = sum(v["sec_per_gen"] for v in anchors) / len(anchors)
        sc = sum(v["sec_per_score"] for v in anchors) / len(anchors)
        for m, spec in ROSTER.items():
            if m not in out:
                f = spec.params_b / base_p
                out[m] = {"sec_per_gen": g * f, "sec_per_score": sc * f, "load_s": 120.0 * f, "measured": False}
    return out


def project(per: dict) -> dict:
    r = rates(per)
    plans = {}
    for name, plan in C.PLANS.items():
        pm = {}
        for m in plan["models"]:
            if m not in r:
                pm[m] = None
                continue
            v = r[m]
            secs = v["load_s"] + DOWNLOAD_S.get(m, 0)
            for part, n in (("practice", N_PRACTICE), ("eval", plan["n_eval"])):
                secs += n * (GENS_PER_TRAJ[part] * v["sec_per_gen"] + SCORES_PER_TRAJ[part] * v["sec_per_score"])
            pm[m] = {"gpu_h": round(secs * SAFETY / 3600, 3), "measured": v["measured"]}
        known = [x["gpu_h"] for x in pm.values() if x]
        plans[name] = {"n_eval": plan["n_eval"], "per_model": pm, "total_gpu_h": round(sum(known), 2),
                       "all_measured": all(x and x["measured"] for x in pm.values())}
    return {"rates": r, "plans": plans, "safety": SAFETY, "gens_per_traj": GENS_PER_TRAJ,
            "scores_per_traj": SCORES_PER_TRAJ}


def table(c: dict) -> str:
    lines = ["plan       n_eval  GPU-h  (per model; * = projected from the anchors, not measured)"]
    for name, p in c["plans"].items():
        per = ", ".join(f"{m} {v['gpu_h']}{'' if v['measured'] else '*'}" for m, v in p["per_model"].items() if v)
        lines.append(f"{name:10s} {p['n_eval']:6d}  {p['total_gpu_h']:5.2f}  ({per})")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.cost")
    ap.add_argument("--smoke-gate", required=True)
    a = ap.parse_args(argv)
    g = json.loads(open(a.smoke_gate).read())
    print(table(project({m: v for m, v in g["per_model"].items()})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
