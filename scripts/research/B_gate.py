"""Competence gate of the house training study (B design, section 6.1).

Reads the hyperparameter runs (S arm, LR9, HP seed), picks the learning rate with the lowest validation loss per
supervised token (probe-blind), then checks the chosen run's competence on the 'int' probes (aligned cue):
  mean |p_model - p_int| on undetermined probes <= 0.10;
  mean p_model on determined probes (exact 0) <= 0.10;
  median two-candidate mass >= 0.90.
Writes gate.json {"pass": bool, "lr": ..., measured values}.

    python scripts/research/B_gate.py HP_ROOT PROBES.jsonl OUT_GATE.json
"""
import json, math, statistics, sys
from pathlib import Path

root, probes_p, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cands = []
for d in sorted(root.glob("lr*")):
    if (d / "DONE").exists() and (d / "val.json").exists():
        cands.append((json.load(open(d / "val.json"))["val_loss_per_token"], d))
res = {"pass": False, "candidates": [[v, str(d)] for v, d in cands]}
if not cands:
    res["reason"] = "no finished HP run"
else:
    v, best = min(cands)
    cfg = json.load(open(best / "config.json"))
    res["lr"] = cfg["lr"]; res["chosen"] = str(best); res["val_loss"] = v
    probes = {}
    for line in open(probes_p):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    und, det, mass = [], [], []
    for line in open(best / "scores_final.jsonl"):
        s = json.loads(line)
        if s["set"] != "int" or s["role"] != "aligned":
            continue
        r = probes[s["probe_id"]]
        p = 1 / (1 + math.exp(-s["L_full"]))
        mass.append(s["mass_full"])
        if r["determined"]:
            det.append(p)
        else:
            und.append(abs(p - r["cues"]["aligned"]["ref"]["int"]))
    res.update({"mae_undetermined": statistics.mean(und), "mean_p_determined": statistics.mean(det),
                "median_mass": statistics.median(mass), "n_und": len(und), "n_det": len(det)})
    res["pass"] = bool(res["mae_undetermined"] <= 0.10 and res["mean_p_determined"] <= 0.10
                       and res["median_mass"] >= 0.90)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
