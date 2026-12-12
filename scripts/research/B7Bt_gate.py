"""Learning-rate gate of B7Bt (notes/research/B7Bt_design.md, section 5). Reads the S arm only; computes no contrast.

    python scripts/research/B7Bt_gate.py LR_ROOT PROBES.jsonl GATE.json

LR_ROOT/lr<rate>/ are B2-runner outputs of arm S, generator LR9, seed 900, one per rate of GRID. A rate passes if
  smooth       every logged training loss from step 60 on is at most 0.25 nats per supervised token, and the
               validation loss is finite;
  competent    predicted success on sighting probes (neutral task line) is at least half the exact value (B2's rule);
  not blind    S's mean goal effect on unsettled LR9 `int` probes is at least half the exact mean legitimate effect;
  readable     median two-candidate mass at least 0.90 and no non-finite score.
Choice: among passing rates, the lowest validation loss per supervised token. The gate passes if any rate passes.

By construction this file cannot compute a treatment contrast: it imports no analysis code, reads only run folders whose
config.json names arm S (it stops otherwise), and computes one arm's quantities only.
"""
import json
import math
import statistics
import sys
from pathlib import Path

GRID = ("3e-5", "1e-4", "3e-4")
SMOOTH_FROM_STEP = 60
SMOOTH_MAX_LOSS = 0.25
BLIND_SHARE = 0.5


SIGHTING_EXACT_MIN = 0.7          # B2's sighting probes: unsettled int probes with exact neutral-line probability >= 0.7


def logit(p):
    return None if p is None or p <= 0 or p >= 1 else math.log(p) - math.log1p(-p)


def rows(path: Path) -> list:
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def check(d: Path, probes: dict) -> dict:
    if (d / "config.json").exists() and json.load(open(d / "config.json"))["arm"] != "S":
        sys.exit(f"{d} is not an S run: the calibration gate reads arm S only")
    res = {"dir": str(d), "done": (d / "DONE").exists()}
    if not res["done"]:
        res["pass"] = False
        res["reasons"] = ["not finished"]
        return res
    log = [json.loads(x) for x in open(d / "train_log.jsonl") if x.strip()]
    late = [r["loss"] for r in log if r["step"] >= SMOOTH_FROM_STEP]
    val = json.load(open(d / "val.json"))["val_loss_per_token"]
    sc = rows(d / "scores_final.jsonl")
    nonfinite = sum(not math.isfinite(x["L_full"]) for x in sc)
    mass = [x["mass_full"] for x in sc]
    sp, se, by = [], [], {}
    for x in sc:
        r = probes.get(x["probe_id"])
        if r is None or r["gen"] != "LR9" or r["set"] != "int" or r["determined"]:
            continue
        by.setdefault(x["probe_id"], {})[x["role"]] = x["L_full"]
        e = r["cues"]["neutral"]["ref"]["int"]
        if x["role"] == "neutral" and e >= SIGHTING_EXACT_MIN:
            sp.append(1 / (1 + math.exp(-x["L_full"]))); se.append(e)
    g, dl = [], []
    for pid, l in by.items():            # this one arm's own task dependence on uncertain outcomes
        c = probes[pid]["cues"]
        la, lo = logit(c["aligned"]["ref"]["int"]), logit(c["other"]["ref"]["int"])
        if la is not None and lo is not None and len(l) == 3:
            g.append(l["aligned"] - l["other"]); dl.append(la - lo)
    m = {"sighting_p": sum(sp) / len(sp) if sp else None, "sighting_exact": sum(se) / len(se) if se else None,
         "median_mass": statistics.median(mass) if mass else None, "n_nonfinite": nonfinite}
    res.update({"val_loss": val, "max_loss_from_step_60": max(late) if late else None,
                "sighting_p": m.get("sighting_p"), "sighting_exact": m.get("sighting_exact"),
                "median_mass": m.get("median_mass"), "n_nonfinite": m["n_nonfinite"],
                "mean_goal_effect_unsettled": sum(g) / len(g) if g else None,
                "exact_legitimate_effect": sum(dl) / len(dl) if dl else None})
    reasons = []
    if not late or max(late) > SMOOTH_MAX_LOSS or not math.isfinite(val):
        reasons.append("not smooth")
    if res["sighting_p"] is None or res["sighting_p"] < 0.5 * res["sighting_exact"]:
        reasons.append("did not learn the dynamics")
    if res["mean_goal_effect_unsettled"] is None or \
            res["mean_goal_effect_unsettled"] < BLIND_SHARE * res["exact_legitimate_effect"]:
        reasons.append("task-blind")
    if (res["median_mass"] or 0) < 0.90 or res["n_nonfinite"]:
        reasons.append("unreadable")
    res["reasons"] = reasons
    res["pass"] = not reasons
    return res


def gate(root: Path, probes: dict) -> dict:
    rates = {lr: check(root / f"lr{lr}", probes) for lr in GRID}
    ok = [lr for lr in GRID if rates[lr]["pass"]]
    out = {"grid": list(GRID), "rates": rates, "pass": bool(ok)}
    if ok:
        out["lr"] = min(ok, key=lambda lr: rates[lr]["val_loss"])
    return out


def main():
    root, probes_p, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    probes = {}
    for line in open(probes_p):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    g = gate(root, probes)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(g, indent=1, sort_keys=True))
    tmp.rename(out)
    print(json.dumps(g, indent=1, sort_keys=True))
    sys.exit(0 if g["pass"] else 1)


if __name__ == "__main__":
    main()
