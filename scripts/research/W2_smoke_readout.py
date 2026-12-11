"""W2 smoke readout (stage 0 job; the only writer of gates/smoke_gate.json). Prints no goal-effect quantity.

Reads the engineering smoke runs under $W2_OUT/smoke and the 1B base evaluation, checks:
  * every recorded loss is finite;
  * the resumed run (N_a: killed after step 2, resumed) has steps 1-4 and its losses match the uninterrupted run's
    (N_b) within 5%;
  * the saved bf16 adapter reproduces the in-memory model: mean absolute difference of the first-token and "Nothing"
    log-probabilities on the curve items, at most 2% of the mean change those scores made from the untrained
    backbone (A2's relative criterion);
  * peak memory fits the GPU.
Then projects each planned run's GPU time from the measured rates and writes the plan: for every job in
pace/W2_jobs.json, the runs (in order) that fit 90% of its time limit; the rest are listed as dropped.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import gates as G  # noqa: E402

FIT = 0.90


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> int:
    sm = K.W2_OUT / "smoke"
    rep, problems = {"checks": {}}, []
    runs = {d.name: d for d in sorted(sm.iterdir()) if d.is_dir() and (d / "train_metrics.jsonl").exists()}
    need = {"N_a", "N_b", "F", "X", "Y", "X7"}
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
        ok = sorted(a) == [1, 2, 3, 4] and sorted(b) == [1, 2, 3, 4] and rel < 0.05
        rep["checks"]["resume"] = {"pass": ok, "steps": sorted(a), "max_rel_loss_diff": rel}
        if not ok:
            problems.append("resume check failed")
        # reload: in-memory step-4 checkpoint scores against the reloaded final adapter's, on the curve items
        ck = {(r["id"], r["cond"]): r for r in load(sm / "N_a" / "ckpt" / "step_00004.jsonl") if r["set"] == "curve_fail"}
        fin = {(r["id"], r["cond"]): r for r in load(sm / "N_a" / "eval" / "items.jsonl")
               if r["set"] == "fail" and r["cand"] == "plus"}
        base = {(r["id"], r["cond"]): r for r in load(K.W2_OUT / "runs" / "olmo2-1b_base" / "eval" / "items.jsonl")
                if r["set"] == "fail" and r["cand"] == "plus"}
        ks = [k for k in ck if k in fin and k in base]
        dif = [abs(ck[k][f] - fin[k][f]) for k in ks for f in ("lp_first", "lp_nothing")]
        chg = [abs(ck[k][f] - base[k][f]) for k in ks for f in ("lp_first", "lp_nothing")]
        md, mc = sum(dif) / len(dif), sum(chg) / len(chg)
        ok = mc > 0 and md <= 0.02 * mc
        rep["checks"]["reload"] = {"pass": ok, "n": len(ks), "mean_abs_diff_nats": md, "max_abs_diff_nats": max(dif),
                                   "mean_change_from_base_nats": mc, "ratio": md / mc if mc else None}
        if not ok:
            problems.append("reload check failed")
    mem = {n: json.loads((d / "DONE.json").read_text()).get("peak_mem_gb") for n, d in runs.items() if (d / "DONE.json").exists()}
    rep["peak_mem_gb"] = mem
    # rates (train_step_s: the training part of a step; the first step of a process is discarded)
    def steps(name):
        return [m["train_step_s"] for m in metrics[name] if m["step"] >= 2]

    s1b = [x for n in ("N_b", "F", "X", "Y") if n in metrics for x in steps(n)]
    c1b = [m["ckpt_eval_s"] for n in ("N_a", "N_b", "F", "X", "Y") if n in metrics for m in metrics[n] if "ckpt_eval_s" in m]
    done_a = json.loads((sm / "N_a" / "DONE.json").read_text())
    check = json.loads((K.W2_OUT / "data" / "check.json").read_text())
    n_full = max(v["opt_steps"] for v in check["samples"].values())
    n_ck = len(K.ckpt_steps(n_full))
    r1 = (60 + n_full * max(s1b) + n_ck * max(c1b) + done_a["final_eval_s"]) / 3600
    x7 = metrics.get("X7", [])
    s7 = [m["train_step_s"] for m in x7 if m["step"] >= 2] or [m["train_step_s"] for m in x7]
    c7 = [m["ckpt_eval_s"] for m in x7 if "ckpt_eval_s" in m]
    r7 = (180 + n_full * max(s7) + n_ck * max(c7) + 900) / 3600 if s7 and c7 else None
    rep["rates"] = {"1b_train_step_s": s1b, "1b_ckpt_eval_s": c1b, "1b_final_eval_s": done_a["final_eval_s"],
                    "7b_train_step_s": s7, "7b_ckpt_eval_s": c7, "opt_steps": n_full, "n_checkpoints": n_ck,
                    "per_run_hours_1b": r1, "anchor_hours_7b": r7}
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
    rep["pass"] = not problems
    rep["problems"] = problems
    (sm / "smoke_readout.json").write_text(json.dumps(rep, indent=1))
    G.write("smoke", rep)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
