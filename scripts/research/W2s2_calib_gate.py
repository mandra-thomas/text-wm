"""W2s2 competence calibration gate (design section 6). The only writer of $W2S2_OUT/gates/calib_gate.json.

Reads the two calibration runs (absent arm, CODED unmodified sample, fresh seeds 31 and 32), which scored only the
neutral line: no goal, mention or version contrast exists in their files. Pass only if BOTH runs meet all of:
  C1  A's rule on all 1,500 failures against the "You" successes: AUC >= 0.70 and median first-token mass >= 0.5;
  C2  take decidability: AUC >= 0.90, take successes ("You" replies) against the 414 take failures decided by position;
  C3  take decidability gap >= 5 nats on the same items (mean log-odds of successes minus that of failures);
and both runs finished (DONE.json) with finite training losses. A failed gate stops W2s2: no main run starts, the result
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
    out = {"run": run_dir.name, "done": (run_dir / "DONE.json").exists()}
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
    m = [json.loads(x) for x in (run_dir / "train_metrics.jsonl").read_text().splitlines() if x.strip()]
    finite = bool(m) and all(math.isfinite(x["loss"]) for x in m)
    out.update({"auc_all": c1["auc"], "median_mass": c1["median_mass"], "gap_all": c1["gap"],
                "decide_auc": c2["auc"], "decide_gap": c2["gap"], "n_away": len(away), "n_take_succ": len(take_s),
                "finite_losses": finite, "steps": len(m),
                "seconds": [json.loads(x)["seconds"] for x in (run_dir / "run_time.jsonl").read_text().splitlines() if x.strip()]
                if (run_dir / "run_time.jsonl").exists() else None})
    out["C1"] = bool(c1["auc"] >= S2.CAL_AUC_MIN and c1["median_mass"] >= S2.CAL_MASS_MIN)
    out["C2"] = bool(c2["auc"] >= S2.CAL_DECIDE_AUC_MIN)
    out["C3"] = bool(c2["gap"] is not None and c2["gap"] >= S2.CAL_DECIDE_GAP_MIN)
    out["pass"] = bool(out["C1"] and out["C2"] and out["C3"] and finite)
    return out


def gate(runs_dir: Path, items_dir: Path) -> dict:
    items = W.load_items(items_dir)
    per = [criteria(runs_dir / f"olmo2-1b_calib_X_s{s}", items) for s in S2.SEEDS_CALIB]
    return {"pass": all(p["pass"] for p in per), "runs": per,
            "thresholds": {"auc_all": S2.CAL_AUC_MIN, "median_mass": S2.CAL_MASS_MIN,
                           "decide_auc": S2.CAL_DECIDE_AUC_MIN, "decide_gap": S2.CAL_DECIDE_GAP_MIN},
            "rule": "both calibration runs meet C1, C2 and C3 with finite losses; never relaxed"}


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
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if a.planted:
        return planted()
    from wf.research.w2 import config as K

    g_path = S2.W2S2_OUT / "gates" / "calib_gate.json"
    if g_path.exists():
        print(f"{g_path} exists; the gate is written once")
        return 0 if json.loads(g_path.read_text())["pass"] else 1
    g = gate(S2.W2S2_OUT / "runs", K.A_IN / "items")
    g_path.parent.mkdir(parents=True, exist_ok=True)
    g_path.write_text(json.dumps(g, indent=1))
    print(json.dumps(g, indent=1))
    return 0 if g["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
