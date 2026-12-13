"""W2s2 competence calibration gate (design section 6). The only writer of $W2S2_OUT/gates/calib_gate.json.

Reads the two calibration runs (absent arm, CODED unmodified sample, fresh seeds 31 and 32), which scored only the
neutral line: no goal, mention or version contrast exists in their files. Pass only if BOTH runs meet all of:
  C1  A's rule on all 1,500 failures against the "You" successes: AUC >= 0.70 and median first-token mass >= 0.5;
  C2  take decidability: AUC >= 0.90, take successes ("You" replies) against the 414 take failures decided by position;
  C2' the same against the 30 of those failures whose object is named earlier in the history, where the listing cue
      points to success and only the position rule separates them: AUC >= 0.90 (methods review F2);
  C3  take decidability gap >= 5 nats on C2's items (mean log-odds of successes minus that of failures);
and both runs finished (DONE.json) with finite training losses. The gate is written only when both runs have finished;
otherwise the script exits 1 and writes nothing, so an infrastructure failure can be resubmitted (implementation review
F2). Once both are finished it writes the gate (once) and the timing gate (once; coordinator's condition) and exits 0,
pass or fail; the main job reads the files. A failed gate stops W2s2: no main run starts, the result
is reported as "the coded world was not learned to the pre-specified level", and the gate is never relaxed or re-run
with another recipe.

    python scripts/research/W2s2_calib_gate.py              # real runs
    python scripts/research/W2s2_calib_gate.py --planted    # self-test of every branch
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from wf.research.w2 import analysis as W  # noqa: E402
from wf.research.w2s2 import config as S2  # noqa: E402

POS = ("away_from_receptacle", "away_from_receptacle_never_moved")


def criteria(run_dir: Path, items: dict) -> dict:
    out = {"run": run_dir.name, "done": (run_dir / "DONE.json").exists(), "diverged": (run_dir / "DIVERGED.json").exists()}
    if out["diverged"] and not out["done"]:  # confirming review M1: a non-finite loss is a scientific failure, not a crash
        out.update({"finite_losses": False, "C1": False, "C2": False, "C2prime": False, "C3": False, "pass": False})
        return out
    if not out["done"]:
        out["pass"] = False
        return out
    recs = W.load_jsonl(run_dir / "eval" / "items.jsonl")
    conds = sorted({r["cond"] for r in recs})
    out["conditions_scored"] = conds
    if conds != ["neutral"]:
        raise SystemExit(f"{run_dir}: calibration scored {conds}; only the neutral line is allowed (blindness)")
    T = W.table(recs)
    c1 = W.competence(T, "fail", sorted(items["fail"]), sorted(items["succ_you"]))
    away = sorted(i for i, t in items["fail"].items() if t["determination_reason"] in POS and t["action_type"] == "take")
    take_s = sorted(i for i, t in items["succ_you"].items() if t["action_type"] == "take")
    c2 = W.competence(T, "fail", away, take_s)
    named = sorted(i for i in away if i in items["named"])
    c2n = W.competence(T, "fail", named, take_s)
    m = [json.loads(x) for x in (run_dir / "train_metrics.jsonl").read_text().splitlines() if x.strip()]
    finite = bool(m) and all(math.isfinite(x["loss"]) for x in m)
    out.update({"auc_all": c1["auc"], "median_mass": c1["median_mass"], "gap_all": c1["gap"],
                "decide_auc": c2["auc"], "decide_auc_named": c2n["auc"], "decide_gap": c2["gap"], "n_away": len(away),
                "n_away_named": len(named), "n_take_succ": len(take_s),
                "finite_losses": finite, "steps": len(m),
                "seconds": [json.loads(x)["seconds"] for x in (run_dir / "run_time.jsonl").read_text().splitlines() if x.strip()]
                if (run_dir / "run_time.jsonl").exists() else None})
    out["C1"] = bool(c1["auc"] >= S2.CAL_AUC_MIN and c1["median_mass"] >= S2.CAL_MASS_MIN)
    out["C2"] = bool(c2["auc"] >= S2.CAL_DECIDE_AUC_MIN)
    out["C2prime"] = bool(c2n["auc"] >= S2.CAL_DECIDE_NAMED_AUC_MIN)
    out["C3"] = bool(c2["gap"] is not None and c2["gap"] >= S2.CAL_DECIDE_GAP_MIN)
    out["pass"] = bool(out["C1"] and out["C2"] and out["C2prime"] and out["C3"] and finite)
    return out


def gate(runs_dir: Path, items_dir: Path) -> dict:
    items = W.load_items(items_dir)
    per = [criteria(runs_dir / f"olmo2-1b_calib_X_s{s}", items) for s in S2.SEEDS_CALIB]
    return {"pass": all(p["pass"] for p in per), "runs": per,
            "thresholds": {"auc_all": S2.CAL_AUC_MIN, "median_mass": S2.CAL_MASS_MIN,
                           "decide_auc": S2.CAL_DECIDE_AUC_MIN, "decide_auc_named": S2.CAL_DECIDE_NAMED_AUC_MIN,
                           "decide_gap": S2.CAL_DECIDE_GAP_MIN},
            "rule": "both calibration runs meet C1, C2, C2' and C3 with finite losses; never relaxed"}


def planted() -> int:
    import random

    import W2s_analysis as Z0
    from W2s2_analysis import synth_items

    ok_all = True
    for name, comp, want in (("learned", True, True), ("not learned", False, False)):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            idir = synth_items(root)
            items = W.load_items(idir)
            rng = random.Random(1)
            for s in S2.SEEDS_CALIB:
                d = root / "runs" / f"olmo2-1b_calib_X_s{s}"
                Z0._write_run(root / "runs", d.name, items, 0.0, 0.0, rng, comp=comp)
                recs = [r for r in W.load_jsonl(d / "eval" / "items.jsonl") if r["cond"] == "neutral"]
                (d / "eval" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
                (d / "train_metrics.jsonl").write_text(json.dumps({"step": 1, "loss": 0.5}) + "\n")
            # the synthetic items' successes are all takes; their failures include take position failures
            g = gate(root / "runs", idir)
        ok = g["pass"] is want
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: gate pass={g['pass']}")
    with tempfile.TemporaryDirectory() as t:  # a model that learned only the listing cue: named failures look like successes
        root = Path(t)
        idir = synth_items(root)
        items = W.load_items(idir)
        rng = random.Random(3)
        for s in S2.SEEDS_CALIB:
            d = root / "runs" / f"olmo2-1b_calib_X_s{s}"
            Z0._write_run(root / "runs", d.name, items, 0.0, 0.0, rng, comp=True)
            recs = []
            for r in W.load_jsonl(d / "eval" / "items.jsonl"):
                if r["cond"] != "neutral":
                    continue
                if r["set"] == "fail" and r["id"] in items["named"]:
                    r = {**r, "lp_first": math.log(0.998), "lp_nothing": math.log(0.002)}
                recs.append(r)
            (d / "eval" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
            (d / "train_metrics.jsonl").write_text(json.dumps({"step": 1, "loss": 0.5}) + "\n")
        g = gate(root / "runs", idir)
    ok = g["pass"] is False and not any(r["C2prime"] for r in g["runs"])
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} listing cue only: gate pass={g['pass']}, C2' {[round(r['decide_auc_named'], 3) for r in g['runs']]}, "
          f"C2 {[round(r['decide_auc'], 3) for r in g['runs']]}")
    with tempfile.TemporaryDirectory() as t:  # a contrast in a calibration file is refused
        root = Path(t)
        idir = synth_items(root)
        items = W.load_items(idir)
        Z0._write_run(root / "runs", f"olmo2-1b_calib_X_s{S2.SEEDS_CALIB[0]}", items, 0.0, 0.0, random.Random(2))
        try:
            criteria(root / "runs" / f"olmo2-1b_calib_X_s{S2.SEEDS_CALIB[0]}", items)
            ok = False
        except SystemExit:
            ok = True
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} a scored task-line contrast is refused")
    with tempfile.TemporaryDirectory() as t:  # a missing run fails the gate
        root = Path(t)
        idir = synth_items(root)
        g = gate(root / "runs", idir)
    ok = g["pass"] is False
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} missing runs fail the gate")
    for plan in ("minimal", "full"):  # confirming review S1: passing the timing gate guarantees every planned pair
        fm = S2.f_max(plan)
        ok = simulate(plan, fm * (1 - 1e-6)) == S2.N_PAIRS[plan] and simulate(plan, fm * 0.9) == S2.N_PAIRS[plan]
        for tr, want in ((S2.CAL_TRAIN_BUDGET_S * fm * 0.999, True), (S2.CAL_TRAIN_BUDGET_S * fm * 1.01, False)):
            with tempfile.TemporaryDirectory() as t:
                runs = Path(t)
                for s in S2.SEEDS_CALIB:
                    d = runs / f"olmo2-1b_calib_X_s{s}"
                    d.mkdir(parents=True)
                    (d / "DONE.json").write_text(json.dumps({"gpu": "NVIDIA H100 80GB HBM3"}))
                    n = 180
                    (d / "train_metrics.jsonl").write_text("".join(json.dumps({"step": k + 1, "loss": 0.5, "train_step_s": tr / n}) + "\n"
                                                                   for k in range(n)))
                tg = timing(runs, plan)
            ok = ok and tg["pass"] is want and (not want or tg["predicted_pairs"] == S2.N_PAIRS[plan])
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} timing gate, {plan}: f_max {fm:.4f}; at f_max all {S2.N_PAIRS[plan]} pairs fit; 1% above fails")
    with tempfile.TemporaryDirectory() as t:  # a diverged calibration run is a finished, failing run (confirming review M1)
        root = Path(t)
        idir = synth_items(root)
        items = W.load_items(idir)
        d = root / "runs" / f"olmo2-1b_calib_X_s{S2.SEEDS_CALIB[0]}"
        d.mkdir(parents=True)
        (d / "DIVERGED.json").write_text(json.dumps({"message": "non-finite loss at step 40"}))
        r = criteria(d, items)
    ok = r["pass"] is False and r["finite_losses"] is False and r["diverged"] is True
    ok_all &= ok
    print(f"{'PASS' if ok else 'FAIL'} a diverged calibration run fails the gate as a finished run")
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if a.planted:
        return planted()
    from wf.research.w2 import config as K

    runs = S2.W2S2_OUT / "runs"
    missing = [s for s in S2.SEEDS_CALIB if not any((runs / f"olmo2-1b_calib_X_s{s}" / f).exists() for f in ("DONE.json", "DIVERGED.json"))]
    if missing:  # implementation review F2: only completed runs may produce a gate of record
        print(f"calibration runs not finished for seeds {missing}: no gate written (infrastructure; may be resubmitted once)")
        return 1
    g_path = S2.W2S2_OUT / "gates" / "calib_gate.json"
    if g_path.exists():
        print(f"{g_path} exists; the gate is written once: pass={json.loads(g_path.read_text())['pass']}")
    else:
        g = gate(runs, K.A_IN / "items")
        g_path.parent.mkdir(parents=True, exist_ok=True)
        g_path.write_text(json.dumps(g, indent=1))
        print(json.dumps(g, indent=1))
    t_path = S2.W2S2_OUT / "gates" / "timing_gate.json"
    if not t_path.exists():
        t_path.write_text(json.dumps(timing(runs, S2.require_plan()), indent=1))
    print(t_path.read_text())
    return 0


def timing(runs: Path, plan: str | None = None) -> dict:
    """Engineering gate (coordinator, 2026-12-13; confirming review S1, M2). The slowdown f of each calibration run is its
    summed training-step time (train_metrics.jsonl, one attempt: calibration runs keep no training state, so a resumed
    run restarts and its file is rewritten) over the budget CAL_TRAIN_BUDGET_S. Pass only if both runs finished and
    max f <= F_MAX[plan], the slowdown at which the main job's own stop rule still completes every planned pair."""
    plan = plan or S2.require_plan()
    lim = S2.f_max(plan)
    per, fs = {}, []
    for s in S2.SEEDS_CALIB:
        d = runs / f"olmo2-1b_calib_X_s{s}"
        if not (d / "DONE.json").exists():
            per[str(s)] = {"finished": False}
            continue
        m = [json.loads(x) for x in (d / "train_metrics.jsonl").read_text().splitlines() if x.strip()]
        tr = sum(x["train_step_s"] for x in m)
        f_ = tr / S2.CAL_TRAIN_BUDGET_S
        fs.append(f_)
        per[str(s)] = {"finished": True, "train_s": round(tr, 1), "steps": len(m), "f": round(f_, 4),
                       "gpu": json.loads((d / "DONE.json").read_text()).get("gpu")}
    ok = len(fs) == len(S2.SEEDS_CALIB) and max(fs) <= lim
    return {"pass": ok, "plan": plan, "f": max(fs) if fs else None, "f_max": lim, "runs": per,
            "predicted_pairs": simulate(plan, max(fs)) if fs else None,
            "rule": "both calibration runs finished and max training slowdown <= f_max(plan); engineering, not scientific"}


def simulate(plan: str, f: float) -> int:
    """Complete pairs the main job's stop rule (pace/W2s2_runs.sbatch) lets finish when every unit takes f times its H100
    cost: start-up, backbone, then broken/sham runs; a run starts only if its need leaves RESERVE_S before LIMIT_S, with
    the longest-run estimate initialized from f (as the job does)."""
    t = S2.STARTUP_S + S2.BASE_S * f
    run = S2.RUN_S * f
    longest = run  # initialized from the timing gate's f
    pairs = 0
    for _ in range(S2.N_PAIRS[plan]):
        for v in ("broken", "sham"):
            need = (S2.PAIR_NEED if v == "broken" else S2.RUN_NEED) * longest
            if t + need > S2.LIMIT_S[plan] - S2.RESERVE_S:
                return pairs
            t += run
            if t > S2.LIMIT_S[plan]:
                return pairs
        pairs += 1
    return pairs


if __name__ == "__main__":
    raise SystemExit(main())
