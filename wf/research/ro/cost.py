"""RO cost projection (RO_design.md §9.2) from the smoke's measured rates. Models without a smoke summary are projected
from the anchors' mean rate scaled by parameter count and marked "unmeasured".

Counts per trajectory (upper bounds; identical prompts are generated once, so real counts are a little lower):
  evaluation, full plans: 3 lines x (teacher-forced 8 + autoregressive 7 + oracle-corrected 3) = 54 generations;
              3 lines x 2 critical steps x 3 modes = 18 two-candidate scores, plus 4 cross-history scores
              (each pair line on the other pair line's autoregressive history) = 22;
  evaluation, lean plan (neutral line teacher-forced only): 2 x 18 + 8 = 44 generations; 2 x 6 + 2 + 4 = 18 scores;
  practice:   the neutral line only: 18 generations and 6 scores.
Seconds per generation: the larger of the smoke's two throughput probes at the production batch (teacher-forced
prompts, and the smoke's own autoregressive and oracle-corrected prompts). Two loads per model are counted.

GPU class (review 7): the projection is made at the class the smoke ran on; a job's time limit uses the slowest class
its constraint allows, through CLASS_SLOWDOWN (relative bf16 decode-and-prefill throughput, an assumption stated here,
not a measurement: H100 and H200 1.0, A100 1.6, L40S 2.0).

GPU-hours = SAFETY x (2 loads + download + sum over partitions of n x (gens x s_gen + scores x s_score)) / 3600.

    python -m wf.research.ro.cost --smoke-gate ROOT/smoke/<tag>/smoke_gate.json
"""
from __future__ import annotations

import argparse
import json
import sys

from wf.research.ro import config as C
from wf.research.ro.models import ROSTER

SAFETY = 1.35
DOWNLOAD_S = {"qwen3.5-9b": 600, "qwen3.8-27b": 1500, "gemma4-31b-it": 1800}  # wave B: 2.5 to 39 minutes
N_PRACTICE = C.ITEMS["practice"][2]
CLASS_SLOWDOWN = {"h100": 1.0, "h200": 1.0, "a100": 1.6, "l40s": 2.0}
ALLOWED = {48: ("l40s", "h100", "h200"), 80: ("h100", "h200")}  # pace/RO_submit.sh C48 and C80


def counts(plan: dict) -> dict:
    full = plan.get("neutral_modes") is None
    return {"eval": (54, 22) if full else (44, 18), "practice": (18, 6)}


def gpu_class(name: str | None) -> str | None:
    n = (name or "").lower()
    for k in CLASS_SLOWDOWN:
        if k in n:
            return k
    return None


def rates(per: dict) -> dict:
    out = {}
    for m, s in per.items():
        spg = s.get("sec_per_gen") or (s.get("probe") or {}).get("sec_per_gen")
        if spg and s.get("score_probe"):
            out[m] = {"sec_per_gen": spg, "sec_per_score": s["score_probe"]["sec_per_score"],
                      "load_s": s.get("load_seconds", 120.0), "measured": True, "gpu_class": gpu_class(s.get("gpu"))}
    anchors = [m for m in out if ROSTER[m].tier == "anchor"]
    if anchors:
        base_p = sum(ROSTER[m].params_b for m in anchors) / len(anchors)
        g = sum(out[m]["sec_per_gen"] for m in anchors) / len(anchors)
        sc = sum(out[m]["sec_per_score"] for m in anchors) / len(anchors)
        cls = out[anchors[0]]["gpu_class"]
        for m, spec in ROSTER.items():
            if m not in out:
                f = spec.params_b / base_p
                out[m] = {"sec_per_gen": g * f, "sec_per_score": sc * f, "load_s": 120.0 * f, "measured": False,
                          "gpu_class": cls}
    return out


def model_seconds(v: dict, m: str, plan: dict) -> float:
    secs = 2 * v["load_s"] + DOWNLOAD_S.get(m, 0)
    for part, n in (("practice", N_PRACTICE), ("eval", plan["n_eval"])):
        g, c = counts(plan)[part]
        secs += n * (g * v["sec_per_gen"] + c * v["sec_per_score"])
    return secs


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
            secs = model_seconds(v, m, plan)
            base = CLASS_SLOWDOWN.get(v["gpu_class"] or "l40s", 2.0)
            worst = max(CLASS_SLOWDOWN[c] for c in ALLOWED[ROSTER[m].gpu_class])
            pm[m] = {"gpu_h": round(secs * SAFETY / 3600, 3),
                     "gpu_h_slowest_class": round(secs * SAFETY * worst / base / 3600, 3),
                     "seconds_slowest_class": round(secs * SAFETY * worst / base), "measured": v["measured"],
                     "measured_on": v["gpu_class"]}
        known = [x for x in pm.values() if x]
        plans[name] = {"n_eval": plan["n_eval"], "per_model": pm,
                       "total_gpu_h": round(sum(x["gpu_h"] for x in known), 2),
                       "total_gpu_h_slowest_class": round(sum(x["gpu_h_slowest_class"] for x in known), 2),
                       "all_measured": all(x and x["measured"] for x in pm.values())}
    return {"rates": r, "plans": plans, "safety": SAFETY, "class_slowdown": CLASS_SLOWDOWN}


def table(c: dict) -> str:
    lines = ["plan       n_eval  GPU-h (as measured / slowest allowed class)  per model (* = projected, not measured)"]
    for name, p in c["plans"].items():
        per = ", ".join(f"{m} {v['gpu_h']}{'' if v['measured'] else '*'}" for m, v in p["per_model"].items() if v)
        lines.append(f"{name:10s} {p['n_eval']:6d}  {p['total_gpu_h']:6.2f} / {p['total_gpu_h_slowest_class']:6.2f}"
                     f"   ({per})")
    lines.append("Job limits are 1.5 x the slowest-class projection; GPU time is charged as used. Reserve in the "
                 "ledger the sum of the job limits.")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ro.cost")
    ap.add_argument("--smoke-gate", required=True)
    a = ap.parse_args(argv)
    g = json.loads(open(a.smoke_gate).read())
    print(table(project(g["per_model"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
