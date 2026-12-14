"""GPU-hour costing from the smoke's measured rates (CPU, reads two gate files and the built item files; no score).

For each model and run: calls = items x planned arms (per item set) x readouts; seconds = calls x the smoke's mean
seconds per call for that kind (BabyAI v2 items, v1 BabyAI items, τ items; reply score R1 = a two-candidate call for
BabyAI, one call for τ; yes/no R2 = one call), plus one model load per job, times a safety factor. Prints a table and
writes JSON. Owner plan (2026-12-14): v2 at the configured per-class count with R1 and R2; T1 with both v1
constructions; the robustness variant on the v2 items.

    python -m wf.research.x34v2.cost --root R2 [--per-class N] [--safety 1.25] [--robustness-factor 1.0] [--out F]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from wf.research.x34v2.score import MODELS, context_rule, parse_plan

KIND = {"v2": "v2", "v1x4": "babyai", "v1x4crossed": "babyai", "v1x3": "tau"}


def calls(counts: Counter, plan: dict, readouts: tuple[str, ...], env: str) -> dict[str, int]:
    """Calls by readout kind ("pair" = two-candidate reply score, "one" = one forward pass)."""
    out = Counter()
    for s, n in counts.items():
        lines = plan.get(s, plan.get("*", ()))
        for r in readouts:
            how = "pair" if (r == "R1" and env != "tau") else "one"
            out[how] += n * len(lines)
    return dict(out)


def seconds(c: dict[str, int], rates: dict, kind: str) -> float | None:
    s = 0.0
    for how, n in c.items():
        r = rates.get(f"{kind}/{how}")
        if n and r is None:
            return None
        s += n * (r["mean_s_per_call"] if r else 0.0)
    return s


def cost(root: Path, per_class: int | None, safety: float, robustness_factor: float, readouts=("R1", "R2"),
         models=MODELS) -> dict:
    gate = json.loads((root / "gates" / "build_gate.json").read_text())
    smoke = json.loads((root / "gates" / "smoke_gate.json").read_text())
    rows = {}
    for run, spec in gate["files"].items():
        recs = [json.loads(x) for x in Path(spec["path"]).read_text().splitlines() if x.strip()]
        counts = Counter(r["item_set"] for r in recs)
        if run == "v2" and per_class:
            built = gate["config"]["per_class"]
            counts = Counter({k: round(v * per_class / built) for k, v in counts.items()})
        kind = KIND[spec["analysis"]]
        plans = [spec["plan"]] + (["t1min"] if spec["analysis"] in ("v1x4", "v1x4crossed") else []) + \
                (["v1core"] if spec["analysis"] == "v1x3" else [])
        for plan_name in plans:
            plan = parse_plan(plan_name)
            per_model = {}
            for m in models:
                if not context_rule(m, {"env": "tau" if kind == "tau" else "babyai"}):
                    per_model[m] = {"gpu_h": 0.0, "note": "context rule: not run"}
                    continue
                rates = smoke["models"].get(m, {}).get("rates", {})
                c = calls(counts, plan, readouts, kind)
                s = seconds(c, rates, kind)
                per_model[m] = {"calls": c, "gpu_h": None if s is None else safety * s / 3600}
            key = f"{run}/{plan_name}"
            rows[key] = {"counts": dict(counts), "per_model": per_model,
                         "total_gpu_h": None if any(v["gpu_h"] is None for v in per_model.values())
                         else sum(v["gpu_h"] for v in per_model.values())}
    if "v2/v2" in rows and rows["v2/v2"]["total_gpu_h"] is not None:
        rows["v2/robustness_variant (estimate)"] = {
            "per_model": {m: {"gpu_h": v["gpu_h"] * robustness_factor if v["gpu_h"] is not None else None}
                          for m, v in rows["v2/v2"]["per_model"].items()},
            "total_gpu_h": rows["v2/v2"]["total_gpu_h"] * robustness_factor,
            "note": "assumes the variant's prompts cost robustness_factor times the primary's; re-cost from its own smoke"}
    smoke_gpus = {m: v.get("gpu") for m, v in smoke["models"].items()}
    default = [k for k in rows if k.split("/")[1] == gate["files"].get(k.split("/")[0], {}).get("plan")]
    # one scoring job per model loads the model once (review P15); a missing rate makes the total unknown (None),
    # never zero
    per_model_job = {}
    for m in models:
        hs = [rows[k]["per_model"][m]["gpu_h"] for k in default]
        load = (smoke["models"].get(m, {}).get("load_s") or 0.0) / 3600
        per_model_job[m] = None if any(h is None for h in hs) else sum(hs) + safety * load
    return {"safety_factor": safety, "readouts": list(readouts), "per_class_v2": per_class or gate["config"]["per_class"],
            "rates_from_gpus": smoke_gpus, "rows": rows,
            "per_model_job_hours_default_plans": per_model_job, "default_plan_rows": default,
            "note": "rates measured on the smoke's GPU; an L40S/A100 is slower than an H100/H200, so a job that lands "
                    "on a slower type than the smoke's can exceed this estimate (the safety factor covers part of that)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34v2.cost")
    ap.add_argument("--root", required=True)
    ap.add_argument("--per-class", type=int, default=None)
    ap.add_argument("--safety", type=float, default=1.25)
    ap.add_argument("--robustness-factor", type=float, default=1.0)
    ap.add_argument("--readouts", default="R1,R2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = cost(Path(a.root), a.per_class, a.safety, a.robustness_factor, tuple(a.readouts.split(",")))
    print(f"{'run/plan':42s}" + "".join(f"{m:>20s}" for m in MODELS) + f"{'total':>10s}")
    for k, r in res["rows"].items():
        cells = "".join(f"{(v['gpu_h'] if v.get('gpu_h') is not None else float('nan')):20.2f}"
                        for v in (r["per_model"].get(m, {}) for m in MODELS))
        tot = r["total_gpu_h"]
        print(f"{k:42s}{cells}{(tot if tot is not None else float('nan')):10.2f}")
    print("per-model scoring job (default plans, all runs, one load):",
          {m: (round(h, 2) if h is not None else "UNKNOWN: a rate is missing") for m, h in
           res["per_model_job_hours_default_plans"].items()})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
