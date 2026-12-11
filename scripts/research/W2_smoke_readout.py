"""W2 smoke readout (stage 0 job; the only writer of gates/smoke_gate.json). Prints no goal-effect quantity.

Checks on the engineering smoke runs under $W2_OUT/smoke: every loss is finite; the resumed run (N_a: killed after
step 2) has steps 1-4 and the uninterrupted run's (N_b) losses within 1%; the saved bf16 adapter, rescored on the last
checkpoint's plan in the same batches, reproduces the in-memory scores to within 2% of the change training made from
the untrained backbone. Then projects every planned run's time from the measured rates (median x 1.2) and writes the
plan: for every job in pace/W2_jobs.json, the runs, in order, that fit 90% of its time limit. The gate passes only if
the checks pass AND the plan keeps at least K.MIN_SEEDS seeds of every screening arm.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import gates as G  # noqa: E402

FIT, MARGIN = 0.90, 1.2


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> int:
    sm = K.W2_OUT / "smoke"
    rep, problems = {"checks": {}}, []
    runs = {d.name: d for d in sorted(sm.iterdir()) if d.is_dir() and (d / "train_metrics.jsonl").exists()}
    need = {"N_a", "N_b", "F", "X", "Y", "F7"}
    if not need <= set(runs):
        problems.append(f"missing smoke runs {sorted(need - set(runs))}")
    metrics = {n: load(d / "train_metrics.jsonl") for n, d in runs.items()}
    losses_ok = all(math.isfinite(m["loss"]) for ms in metrics.values() for m in ms)
    rep["checks"]["finite_losses"] = losses_ok
    if not losses_ok:
        problems.append("non-finite loss")
    if "N_a" in metrics and "N_b" in metrics:
        a = {m["step"]: m["loss"] for m in metrics["N_a"]}
        b = {m["step"]: m["loss"] for m in metrics["N_b"]}
        rel = max((abs(a[k] - b[k]) / abs(b[k]) for k in b if k in a), default=float("inf"))
        ok = sorted(a) == [1, 2, 3, 4] and sorted(b) == [1, 2, 3, 4] and rel < 0.01
        rep["checks"]["resume"] = {"pass": ok, "steps": sorted(a), "max_rel_loss_diff": rel}
        if not ok:
            problems.append("resume check failed")
        def key(r):
            return (r["set"], r["id"], r["cond"])
        ck = {key(r): r for r in load(sm / "N_a" / "ckpt" / "step_00004.jsonl")}
        fin = {key(r): r for r in load(sm / "N_a" / "reload_ckpt.jsonl")}
        base = {key(r): r for r in load(K.W2_OUT / "runs" / "olmo2-1b_base" / "ckpt" / "step_00000.jsonl")}
        ks = [k for k in ck if k in fin and k in base]
        dif = [abs(ck[k][f] - fin[k][f]) for k in ks for f in ("lp_first", "lp_nothing")]
        chg = [abs(ck[k][f] - base[k][f]) for k in ks for f in ("lp_first", "lp_nothing")]
        md, mc = sum(dif) / len(dif), sum(chg) / len(chg)
        ok = mc > 0 and md <= 0.02 * mc
        rep["checks"]["reload"] = {"pass": ok, "n": len(ks), "mean_abs_diff_nats": md, "max_abs_diff_nats": max(dif),
                                   "mean_change_from_base_nats": mc, "ratio": md / mc if mc else None}
        if not ok:
            problems.append("reload check failed")
    def steps(name):
        return [m["train_step_s"] for m in metrics.get(name, []) if m["step"] >= 2]

    def evals(*names):
        return [m["ckpt_eval_s"] for n in names for m in metrics.get(n, []) if "ckpt_eval_s" in m]

    done_a = json.loads((sm / "N_a" / "DONE.json").read_text())
    rep["gpu"], rep["peak_mem_gb_1b"] = done_a["gpu"], done_a["peak_mem_gb"]
    check = json.loads((K.W2_OUT / "data" / "check.json").read_text())
    n_full = max(v["opt_steps"] for v in check["samples"].values())
    loads = {n: json.loads((d / "sample.json").read_text()).get("load_s", 60) for n, d in runs.items()}
    load_s = st.median(v for n, v in loads.items() if n != "F7")  # 1B runs; the 7B model loads more slowly
    s1b, c1b = steps("N_a") + steps("N_b") + steps("F") + steps("X") + steps("Y"), evals("N_a", "N_b", "Y")
    r1 = (load_s + 30 + MARGIN * (n_full * st.median(s1b) + len(K.ckpts(n_full)) * (st.median(c1b) + 2)
                                  + done_a["final_eval_s"])) / 3600
    s7, c7 = steps("F7"), evals("F7")
    # the 7B final evaluation (A2's item plan): 3.62M tokens against 0.63M in the checkpoint plan (700 s / 102 s in A2)
    r7 = (loads["F7"] + 120 + MARGIN * ((n_full) * st.median(s7) + len(K.ckpts(n_full, True)) * (st.median(c7) + 3)
                                   + 7 * st.median(c7))) / 3600
    rep["rates"] = {"1b_train_step_s": s1b, "1b_ckpt_eval_s": c1b, "1b_final_eval_s": done_a["final_eval_s"],
                    "7b_train_step_s": s7, "7b_ckpt_eval_s": c7, "opt_steps": n_full,
                    "load_s": loads, "per_run_hours_1b": r1, "anchor_hours_7b": r7}
    jobs = json.loads((ROOT / "pace" / "W2_jobs.json").read_text())
    plan = {"allowed": [], "dropped": [], "jobs": {}}
    for name, j in jobs.items():
        limit, t, kept = FIT * j["hours"], 0.0, []
        for run in j["runs"]:
            cost = r7 if run.startswith("olmo2-7b") else r1
            if cost is not None and t + cost <= limit:
                t += cost
                kept.append(run)
            else:
                plan["dropped"].append(run)
        plan["allowed"] += kept
        plan["jobs"][name] = {"hours_limit": j["hours"], "projected_hours": round(t, 3), "runs": kept}
    rep["plan"] = plan
    for a in K.SCREEN_ARMS:
        k = sum(r.startswith(f"olmo2-1b:{a}:") for r in plan["allowed"])
        if k < K.MIN_SEEDS:
            problems.append(f"the plan keeps only {k} seeds of screening arm {a} (minimum {K.MIN_SEEDS})")
    rep["pass"] = not problems
    rep["problems"] = problems
    (sm / "smoke_readout.json").write_text(json.dumps(rep, indent=1))
    G.write("smoke", rep)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
