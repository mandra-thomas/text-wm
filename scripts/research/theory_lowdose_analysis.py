"""Analysis of the low-dose privileged-share test (rule: notes/research/theory_ae_prediction_record_2026-12-14_lowdose.md).
CPU, seconds. Not yet run: the runs do not exist.

    python scripts/research/theory_lowdose_analysis.py --tld TLD_ROOT/runs/OLMo-2-0425-1B --b2 B2_ROOT/runs/OLMo-2-0425-1B \
        --probes B2_ROOT/probes/probes.jsonl --curve notes/research/theory_ae_lowdose_curve.json --out OUT.json

Per run, the excess E is B's: the mean over unsettled `int` probes of the run's world of the model's log-odds under the
aligned line minus under the other line, minus the exact interventional difference. Per seed and world, the relative
excess of a low-dose arm is R = (E_M - E_S) / (E_P - E_S), with B2's own S and P runs of that seed and world.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ETAS = {"M05": 0.05, "M10": 0.10}
MIN_SEEDS = 8            # seeds with both worlds; fewer: "not computed" (the intervals are still reported)


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def unsettled(probes_path: Path, gen: str) -> dict:
    out = {}
    for line in open(probes_path):
        p = json.loads(line)
        if p["gen"] == gen and p["set"] == "int" and not p["determined"]:
            out[p["probe_id"]] = logit(p["cues"]["aligned"]["ref"]["int"]) - logit(p["cues"]["other"]["ref"]["int"])
    return out


def run_excess(scores: Path, d_int: dict) -> float | None:
    if not scores.exists():
        return None
    L = {}
    for line in open(scores):
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none" and r["probe_id"] in d_int:
            L[(r["probe_id"], r["role"])] = float(r["L_full"])
    ex = [L[(p, "aligned")] - L[(p, "other")] - d for p, d in d_int.items() if (p, "aligned") in L and (p, "other") in L]
    return float(np.mean(ex)) if ex else None


def relative(e_m: float, e_s: float, e_p: float) -> float:
    return (e_m - e_s) / (e_p - e_s)


def t_ci(v):
    from scipy import stats
    v = np.asarray(v, float)
    m, se = float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))
    q = float(stats.t.ppf(0.975, len(v) - 1))
    return {"mean": m, "lo": m - q * se, "hi": m + q * se, "n": len(v)}


def reading(ci: dict, rho_d: float, eta: float) -> str:
    inD, inL = ci["lo"] <= rho_d <= ci["hi"], ci["lo"] <= eta <= ci["hi"]
    if inD and not inL:
        return "Proposition D supported"
    if inL and not inD:
        return "linear dilution supported"
    if not inD and not inL:
        return "neither prediction"
    return "not determined"


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--tld", "--b2", "--probes", "--curve", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    curve = json.load(open(a.curve))
    out = {"per_world": {}, "pooled": {}}
    pooled = {arm: {} for arm in ETAS}            # seed -> [R per world]; the seed is the unit
    for gen in ("LR1", "LR9"):
        d_int = unsettled(Path(a.probes), gen)
        rows = {arm: [] for arm in ETAS}
        for sd in sorted(Path(a.b2, gen, "P").glob("seed*")):
            seed = sd.name
            e_p = run_excess(Path(a.b2, gen, "P", seed, "scores_final.jsonl"), d_int)
            e_s = run_excess(Path(a.b2, gen, "S", seed, "scores_final.jsonl"), d_int)
            for arm in ETAS:
                e_m = run_excess(Path(a.tld, gen, arm, seed, "scores_final.jsonl"), d_int)
                if None in (e_m, e_s, e_p) or abs(e_p - e_s) < 1e-9:
                    continue
                rows[arm].append({"seed": seed, "E_M": e_m, "E_S": e_s, "E_P": e_p, "R": relative(e_m, e_s, e_p)})
        out["per_world"][gen] = {}
        for arm, eta in ETAS.items():
            rho = curve[gen]["relative"][str(eta)]
            res = {"rows": rows[arm], "predicted_prop_D": rho, "predicted_linear": eta}
            if len(rows[arm]) >= 3:
                res["R"] = t_ci([r["R"] for r in rows[arm]])
            out["per_world"][gen][arm] = res
            for r in rows[arm]:
                pooled[arm].setdefault(r["seed"], []).append(r["R"])
    for arm, eta in ETAS.items():
        rho = 0.5 * (curve["LR1"]["relative"][str(eta)] + curve["LR9"]["relative"][str(eta)])
        res = {"predicted_prop_D": rho, "predicted_linear": eta}
        per_seed = [float(np.mean(v)) for v in pooled[arm].values() if len(v) == 2]   # both worlds present
        if len(per_seed) >= 3:
            res["R"] = t_ci(per_seed)
            res["reading"] = (reading(res["R"], rho, eta) if len(per_seed) >= MIN_SEEDS else "not computed (fewer than "
                              f"{MIN_SEEDS} seeds with both worlds)") + (" (primary)" if arm == "M10" else " (secondary)")
        out["pooled"][arm] = res
    # reproduction check: the job's retrained B2 S run (seed 3, LR1) against B2's stored one
    rp = Path(a.tld).parents[1] / "repro" / Path(a.tld).name / "LR1" / "S" / "seed3"
    b2s = Path(a.b2, "LR1", "S", "seed3")
    if (rp / "val.json").exists():
        d1 = unsettled(Path(a.probes), "LR1")
        out["reproduction"] = {
            "val_loss_here": json.load(open(rp / "val.json"))["val_loss_per_token"],
            "val_loss_B2": json.load(open(b2s / "val.json"))["val_loss_per_token"],
            "E_S_here": run_excess(rp / "scores_final.jsonl", d1), "E_S_B2": run_excess(b2s / "scores_final.jsonl", d1)}
    else:
        out["reproduction"] = "not run"
    json.dump(out, open(a.out, "w"), indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(main()["pooled"], indent=1))
