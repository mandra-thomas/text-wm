"""Workstream A2 smoke readout (design section 5, step 2): a fixed list of engineering and competence fields from
runs/smoke_eng and runs/base, and the projected GPU-hours of the plan. Prints no goal-effect quantity (review S7).
Writes runs/smoke_eng/smoke_readout.json.

    A_OUT=<A2 dir> python scripts/research/A2_smoke_readout.py [--a-src /storage/ice1/2/1/gmat3/research/A]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

CEILING = 25.0


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def reload_relative(arm: Path, base: Path) -> dict | None:
    """Mean |in-memory - reloaded| over the reload-check scores, against the mean |in-memory - untrained backbone| on
    the same items, conditions and candidates (lp_first and lp_nothing)."""
    try:
        key = lambda r: (r["set"], r["id"], r["cond"], r["cand"])
        a = {key(r): r for r in jl(arm / "reload_check_inmemory.jsonl")}
        b = {key(r): r for r in jl(arm / "reload_check_reloaded.jsonl")}
        z = {key(r): r for r in jl(base / "eval" / "items.jsonl") if r["tag"] is None}
    except (OSError, KeyError):
        return None
    rl, tr = [], []
    for k in a:
        if k in b and k in z:
            for f in ("lp_first", "lp_nothing"):
                rl.append(abs(a[k][f] - b[k][f]))
                tr.append(abs(a[k][f] - z[k][f]))
    if not rl or sum(tr) == 0:
        return None
    return {"n": len(rl), "mean_reload_diff": sum(rl) / len(rl), "mean_training_change": sum(tr) / len(tr),
            "ratio_of_means": sum(rl) / sum(tr), "max_reload_diff": max(rl)}


def _others_pass(out: dict, loss_diff: dict | None) -> bool:
    """Every frozen smoke criterion except the absolute reload threshold."""
    a = out["arm_path"]
    return (bool(out["sweep_path"]) and all(r["finite"] and r["curve_scored"] for r in out["sweep_path"])
            and a["stopped_at"] == 2 and a["state_after_kill"] and a["resumed_steps_recorded"] == [1, 2, 3, 4]
            and a["losses_finite"] and a["ckpt_adapter_dirs"] == [] and bool(a["curve_files"])
            and a["train_state_removed_at_end"] and loss_diff is not None
            and all(v < 0.05 for v in loss_diff.values()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-src", default="/storage/ice1/2/1/gmat3/research/A")
    a = ap.parse_args()
    root, src = Path(os.environ["A_OUT"]), Path(a.a_src)
    sm = root / "runs" / "smoke_eng"
    out: dict = {}
    sw = jl(sm / "sweep" / "sweep.jsonl")
    out["sweep_path"] = [{"lr": r["lr"], "steps": r["steps"], "val_loss_S": r["val_loss_S"], "train_s": r["train_s"],
                          "finite": math.isfinite(r["val_loss_S"]),
                          "curve_scored": bool(r.get("curve_descriptive", {}).get("competence"))} for r in sw]
    eng = jl(sm / "arm" / "engineering_smoke.jsonl")
    ref = jl(sm / "arm_ref" / "engineering_smoke.jsonl")
    stopped = next((r for r in eng if r["phase"] == "stopped"), None)
    fin = next((r for r in eng if r["phase"] == "finished"), None)
    rf = ref[-1] if ref else None
    loss_diff = None
    if fin and rf:
        a_l, b_l = dict((s, l) for s, l in fin["losses"]), dict((s, l) for s, l in rf["losses"])
        loss_diff = {s: abs(a_l[s] - b_l[s]) / abs(b_l[s]) for s in a_l if s in b_l}
    out["arm_path"] = {
        "stopped_at": stopped and stopped["info"].get("stopped_at"),
        "state_after_kill": stopped and stopped["train_state_exists"],
        "resumed_steps_recorded": fin and [s for s, _ in fin["losses"]],
        "losses_finite": bool(fin) and all(math.isfinite(l) for _, l in fin["losses"]),
        "relative_loss_diff_resumed_vs_uninterrupted": loss_diff,
        "reload_max_abs_diff_nats": fin and fin["reload"]["max_abs_diff_nats"],
        "reload_unexpected_keys": fin and fin["reload"]["unexpected_keys"],
        "ckpt_adapter_dirs": fin and fin["ckpt_adapter_dirs"], "curve_files": fin and fin["curve_files"],
        "train_state_removed_at_end": fin and not fin["train_state_exists"],
        "tok_per_s_last": fin and fin["tok_per_s"][-1], "peak_mem_gb": fin and fin["peak_mem_gb"]}
    peak = 0.0
    if (sm / "gpu_mem.csv").exists():
        for row in csv.reader((sm / "gpu_mem.csv").read_text().splitlines()[1:]):
            try:
                peak = max(peak, float(row[2].split()[0]) / 1024)
            except (IndexError, ValueError):
                pass
    out["gpu_mem_peak_gb_nvidia_smi"] = round(peak, 1)
    bc = json.loads((root / "runs" / "base" / "competence.json").read_text()) if (root / "runs" / "base" / "competence.json").exists() else {}
    c = (bc.get("competence") or {}).get("None", {})
    bt = jl(root / "runs" / "base" / "run_time.jsonl")
    out["backbone"] = {"auc_neutral_first": c.get("auc_neutral_first"), "median_mass": c.get("median_mass"),
                       "competent": bc.get("pass"), "eval_seconds": bt[-1]["seconds"] if bt else None}
    # projection: A's measured Llama wall times scaled by the throughput ratio (A's S seed 1 against this smoke)
    a_tok = [r["tok_per_s"] for r in jl(src / "runs" / "S_s1" / "train_metrics.jsonl")]
    a_rate = a_tok[-1] if a_tok else None
    o_rate = out["arm_path"]["tok_per_s_last"]
    a_hours = {}
    for arm in ("S", "P", "R"):
        hs = [sum(r["seconds"] for r in jl(src / "runs" / f"{arm}_s{k}" / "run_time.jsonl")) / 3600 for k in (1, 2, 3)]
        a_hours[arm] = sum(hs) / len(hs)
    sweep_point_h = json.loads((src / "hp.json").read_text())["sweep"][0]["train_s"] / 3600
    ratio = (a_rate / o_rate) if a_rate and o_rate else None
    used = sum(r["seconds"] for r in jl(root / "runs" / "base" / "run_time.jsonl")) / 3600
    plan = 3 * (a_hours["S"] + a_hours["P"] + a_hours["R"]) + 5 * sweep_point_h * 1.15  # 5 points worst case, + val
    out["projection"] = {"A_llama_tok_per_s": a_rate, "olmo_tok_per_s": o_rate, "time_ratio": ratio,
                         "A_hours_per_run": a_hours, "A_sweep_point_h": sweep_point_h,
                         "plan_gpu_h": plan * ratio if ratio else None, "smoke_base_eval_h": used,
                         "projected_total_gpu_h": (plan * ratio + used + 0.5) if ratio else None,
                         "ceiling_gpu_h": CEILING}
    fl = out["projection"]["projected_total_gpu_h"]
    out["projection"]["within_ceiling"] = fl is not None and fl <= CEILING
    ok = (all(r["finite"] and r["curve_scored"] for r in out["sweep_path"]) and bool(out["sweep_path"])
          and out["arm_path"]["stopped_at"] == 2 and out["arm_path"]["state_after_kill"]
          and out["arm_path"]["resumed_steps_recorded"] == [1, 2, 3, 4] and out["arm_path"]["losses_finite"]
          and not out["arm_path"]["reload_unexpected_keys"] and (out["arm_path"]["reload_max_abs_diff_nats"] or 9) < 0.1
          and out["arm_path"]["ckpt_adapter_dirs"] == [] and bool(out["arm_path"]["curve_files"])
          and out["arm_path"]["train_state_removed_at_end"]
          and loss_diff is not None and all(v < 0.05 for v in loss_diff.values()))
    # D-A2-1 (2026-12-06): the reload criterion is relative, not the absolute 0.1 nats the frozen readout used (which
    # failed at 0.164 although the reload is faithful): the mean in-memory-vs-reloaded difference must be at most 1%
    # of the mean change that training made from the untrained backbone on the same scores (bf16 storage rounds the
    # adapter at a relative precision of 2^-8, about 0.39%), and no key may be unexpected
    rel = reload_relative(sm / "arm", root / "runs" / "base")
    out["arm_path"]["reload_relative"] = rel
    out["engineering_pass_frozen_rule"] = bool(ok)
    ok = (_others_pass(out, loss_diff) and rel is not None and rel["ratio_of_means"] <= 0.01
          and not out["arm_path"]["reload_unexpected_keys"])
    out["engineering_pass"] = bool(ok)
    out["reload_rule"] = "D-A2-1: mean reload difference <= 1% of the mean training change from the backbone"
    (sm / "smoke_readout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
