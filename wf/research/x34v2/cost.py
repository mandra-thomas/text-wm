"""GPU-hour costing from the smoke's measured rates (CPU, reads two gate files and the built item files; no score).

For each model and run: calls = items x planned arms (per item set) x readouts; seconds = calls x the smoke's mean
seconds per call for that kind (BabyAI v2 items, v1 BabyAI items, τ items; reply score R1 = a two-candidate call for
BabyAI, one call for τ; yes/no R2 = one call), plus one model load per job, times a safety factor. Prints a table and
writes JSON. Plan (2026-12-14): v2 as built (U 2,000, I0 and I1 600) with R1 and R2 on the 600-U core and R2 on the
rest; T1 with both v1 constructions; X3 both constructions; the two robustness variants on the robustness subset.

    python -m wf.research.x34v2.cost --root R2 [--safety 1.25] [--robustness-factor 1.2] [--out F]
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


def _row(counts, plan_name, readouts, kind, smoke, safety, models, factor=1.0) -> dict:
    plan = parse_plan(plan_name)
    per_model = {}
    for m in models:
        if not context_rule(m, {"env": "tau" if kind == "tau" else "babyai"}):
            per_model[m] = {"gpu_h": 0.0, "note": "context rule: not run"}
            continue
        rates = smoke["models"].get(m, {}).get("rates", {})
        c = calls(counts, plan, readouts, kind)
        s = seconds(c, rates, kind)
        per_model[m] = {"calls": c, "gpu_h": None if s is None else factor * safety * s / 3600}
    return {"counts": dict(counts), "readouts": list(readouts), "per_model": per_model,
            "total_gpu_h": None if any(v["gpu_h"] is None for v in per_model.values())
            else sum(v["gpu_h"] for v in per_model.values())}


def cost(root: Path, safety: float, robustness_factor: float, readouts=("R1", "R2"), models=MODELS) -> dict:
    """Rows "<scoring run>/<plan>". v2 is costed as the scoring runs actually submitted (power study §4.1): v2core
    (R1 and R2 on the core), v2ext (R2 on the rest of U and N0), and v2rob under each robustness variant (R2, three
    lines, the robustness subset; `robustness_factor` scales the primary rate for the variants' longer prompts); the
    row "v2/v2 (all items, both readouts)" is for comparison only. v1's files: their plan and the cheaper one."""
    from wf.research.x34v2.score import DERIVED, subset_items

    gate = json.loads((root / "gates" / "build_gate.json").read_text())
    smoke = json.loads((root / "gates" / "smoke_gate.json").read_text())
    rows, primary_rows, robust_rows = {}, [], {}
    for run, spec in gate["files"].items():
        if spec.get("pass") is False:
            continue
        recs = [json.loads(x) for x in Path(spec["path"]).read_text().splitlines() if x.strip()]
        kind = KIND[spec["analysis"]]
        if spec["analysis"] == "v2":
            rows["v2/v2 (all items, both readouts; comparison only)"] = _row(
                Counter(r["item_set"] for r in recs), "v2", ("R1", "R2"), kind, smoke, safety, models)
            for name, d in DERIVED.items():
                if d["base"] != run:
                    continue
                counts = Counter(r["item_set"] for r in subset_items(recs, d["subset"]))
                for v in d["variants"]:
                    key = f"{name}/v2" if v == "primary" else f"{name}/v2 ({v})"
                    rows[key] = _row(counts, "v2", d["readouts"], kind, smoke, safety, models,
                                     1.0 if v == "primary" else robustness_factor)
                    (primary_rows.append(key) if v == "primary" else robust_rows.setdefault(v, []).append(key))
            continue
        counts = Counter(r["item_set"] for r in recs)
        plans = [spec["plan"]] + (["t1min"] if spec["analysis"] in ("v1x4", "v1x4crossed") else []) + \
                (["v1core"] if spec["analysis"] == "v1x3" else [])
        for plan_name in plans:
            rows[f"{run}/{plan_name}"] = _row(counts, plan_name, readouts, kind, smoke, safety, models)
        primary_rows.append(f"{run}/{spec['plan']}")

    def job_hours(keys):  # one job per model loads the model once (review P15); a missing rate -> None, never zero
        out = {}
        for m in models:
            hs = [rows[k]["per_model"][m]["gpu_h"] for k in keys]
            load = (smoke["models"].get(m, {}).get("load_s") or 0.0) / 3600
            out[m] = None if any(h is None for h in hs) else sum(hs) + safety * load
        return out

    return {"safety_factor": safety, "readouts_v1": list(readouts), "robustness_factor": robustness_factor,
            "rates_from_gpus": {m: v.get("gpu") for m, v in smoke["models"].items()}, "rows": rows,
            "per_model_job_hours_primary": job_hours(primary_rows), "primary_rows": primary_rows,
            "per_model_job_hours_robust": {v: job_hours(ks) for v, ks in robust_rows.items()},
            "note": "rates measured on the smoke's GPU; an L40S/A100 is slower than an H100/H200, so a job that lands "
                    "on a slower type than the smoke's can exceed this estimate (the safety factor covers part of that)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34v2.cost")
    ap.add_argument("--root", required=True)
    ap.add_argument("--safety", type=float, default=1.25)
    ap.add_argument("--robustness-factor", type=float, default=1.2)  # fewshot_gap adds one example
    ap.add_argument("--readouts", default="R1,R2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = cost(Path(a.root), a.safety, a.robustness_factor, tuple(a.readouts.split(",")))
    print(f"{'run/plan':52s}" + "".join(f"{m:>20s}" for m in MODELS) + f"{'total':>10s}")
    for k, r in res["rows"].items():
        cells = "".join(f"{(v['gpu_h'] if v.get('gpu_h') is not None else float('nan')):20.2f}"
                        for v in (r["per_model"].get(m, {}) for m in MODELS))
        tot = r["total_gpu_h"]
        print(f"{k:52s}{cells}{(tot if tot is not None else float('nan')):10.2f}")
    fmt = lambda d: {m: (round(h, 2) if h is not None else "UNKNOWN: a rate is missing") for m, h in d.items()}  # noqa: E731
    print("per-model PRIMARY scoring job (score stage; X34V2_SCORE_TIME):", fmt(res["per_model_job_hours_primary"]))
    for v, d in res["per_model_job_hours_robust"].items():
        print(f"per-model ROBUSTNESS job, variant {v} (robust stage; X34V2_ROBUST_TIME):", fmt(d))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
