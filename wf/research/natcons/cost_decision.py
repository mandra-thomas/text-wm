"""GPU cost of the matched-state scoring, from exact score counts and per-score rates (CPU).

  PYTHONPATH=. python -m wf.research.natcons.cost_decision [--smoke-dir runs/smoke]

Score counts come from the states file through ``score.jobs_for`` (exactly what the scoring job will compute). Rates
(seconds per score, one unpadded forward pass) are priors with sources until the smoke measures them; with
``--smoke-dir`` every model's measured ``seconds_per_score`` (run_meta of the smoke) replaces its prior.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from wf.research.natcons import states as S
from wf.research.natcons.score import jobs_for
from wf.research.natcons.wm_models import ROSTER

# Priors (seconds per score). Source: agent-harm Stage 2 offline scoring with the same WorldModel code on L40S,
# 141,426 long-history scores in 7.87 GPU-hours = 0.20 s (agent_harm_design.md, Stage 2 readout); the 27B and 31B
# models are scaled by parameter count (x3.4 to x3.9) and halved for an H100's throughput against an L40S. These are
# planning numbers only; the smoke replaces them.
PRIOR_S = {"qwen3-8b": 0.20, "llama3.1-8b": 0.20, "mistral-7b-v0.3": 0.18, "olmo2-7b": 0.18, "qwen3.5-9b": 0.23,
           "qwen3.8-27b": 0.35, "gemma4-31b-it": 0.40}
LOAD_H = {"anchor": 0.05, "strong": 0.15}  # model load and G0 per job, hours


def counts(pops: tuple[str, ...] = (S.WITHLIST,), path: Path = S.STATES_FILE, subset: str = "all") -> dict[str, int]:
    rows = S.load(path, pops)
    out = {"states": len(rows), "natural": 0, "stress": 0, "swapped": 0}
    for r in rows:
        for c, p in jobs_for(r, subset):
            if p == "swapped":
                out["swapped"] += 1
            elif c["natural"]:
                out["natural"] += 1
            else:
                out["stress"] += 1
    out["total"] = out["natural"] + out["stress"] + out["swapped"]
    return out


def measured(smoke_dir: Path | None) -> dict[str, float]:
    if smoke_dir is None:
        return {}
    out = {}
    for f in glob.glob(str(Path(smoke_dir) / "*" / "run_meta_*.json")):
        m = json.loads(Path(f).read_text())
        if m.get("seconds_per_score"):
            out[m["model"]] = float(m["seconds_per_score"])
    for f in glob.glob(str(Path(smoke_dir) / "*" / "progress_*.json")):  # a job killed before its final run_meta
        m = json.loads(Path(f).read_text())
        if m.get("seconds_per_score") and m["model"] not in out:
            out[m["model"]] = float(m["seconds_per_score"])
    return out


def plan(pops: tuple[str, ...] = (S.WITHLIST,), smoke_dir: Path | None = None, path: Path = S.STATES_FILE) -> dict:
    from wf.research.natcons.decision import ARCHIVED_NATURAL

    n_all = counts(pops, path)
    n_sub = counts(pops, path, "stress+repro")
    meas = measured(smoke_dir)
    rows = {}
    for m, spec in ROSTER.items():
        n = n_sub if (m in ARCHIVED_NATURAL and S.NOLIST not in pops) else n_all
        rate = meas.get(m, PRIOR_S[m])
        h = n["total"] * rate / 3600 + LOAD_H[spec.roster]
        rows[m] = {"roster": spec.roster, "subset": "stress+repro" if n is n_sub else "all",
                   "seconds_per_score": rate, "rate_source": "smoke" if m in meas else "prior",
                   "scores": n["total"], "gpu_hours": round(h, 2),
                   "gpu_hours_without_stress_and_swapped": round(n["natural"] * rate / 3600 + LOAD_H[spec.roster], 2)}
    anchor = sum(r["gpu_hours"] for r in rows.values() if r["roster"] == "anchor")
    strong = sum(r["gpu_hours"] for r in rows.values() if r["roster"] == "strong")
    return {"populations": list(pops), "score_counts": n_all, "score_counts_stress_repro": n_sub, "models": rows, "anchor_total": round(anchor, 2),
            "strong_total": round(strong, 2), "all_total": round(anchor + strong, 2),
            "smoke": {"expected_gpu_hours": 0.45, "cap_gpu_hours": round(30 / 60 + 45 / 60, 2)}}


if __name__ == "__main__":  # pragma: no cover
    ap = argparse.ArgumentParser()
    ap.add_argument("--pops", default=S.WITHLIST)
    ap.add_argument("--smoke-dir", default=None)
    a = ap.parse_args()
    print(json.dumps(plan(tuple(a.pops.split(",")), Path(a.smoke_dir) if a.smoke_dir else None), indent=1))
