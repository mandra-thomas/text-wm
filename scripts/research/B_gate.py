"""Competence gate of the house training study (B design, section 6.1; revised after review 1, item 2).

Reads the learning-rate runs (S arm, LR9, HP seed 900), picks the rate with the lowest validation loss per supervised
token (probe-blind), then checks the chosen run on the 'int' probes (all three task lines, untagged):
  1. KL(exact interventional || model), averaged over probes and task lines, is at most half that of the best
     history-blind baseline (one constant per task line, the mean exact probability over the int probes);
  2. the model's log-odds separate settled probes (exact 0) from unsettled ones: AUC >= 0.90 (aligned task line);
  3. among unsettled probes, the model's log-odds separate the 'high' stratum (exact p >= 0.3) from the 'low' stratum
     (exact p < 0.08): AUC >= 0.90 (aligned task line);
  4. the median two-candidate mass is at least 0.90.
Writes gate.json {"pass": bool, "lr": ..., measured values}.

    python scripts/research/B_gate.py HP_ROOT PROBES.jsonl OUT_GATE.json
"""
import json
import math
import statistics
import sys
from pathlib import Path


def kl(p, q, eps=1e-6):
    q = min(max(q, eps), 1 - eps)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = 0.0
    for x in pos:
        for y in neg:
            wins += 1.0 if x > y else (0.5 if x == y else 0.0)
    return wins / (len(pos) * len(neg))


def gate(run_dir: Path, probes: dict) -> dict:
    rows = [json.loads(l) for l in open(run_dir / "scores_final.jsonl") if l.strip()]
    rows = [r for r in rows if r["set"] == "int" and r["tag_mode"] == "none" and r["probe_id"] in probes]
    base = {}
    for c in ("aligned", "other", "neutral"):
        vals = [p["cues"][c]["ref"]["int"] for p in probes.values() if p["set"] == "int"]
        base[c] = sum(vals) / len(vals)
    kl_m, kl_b, mass = [], [], []
    settled, unsettled, high, low = [], [], [], []
    for r in rows:
        p = probes[r["probe_id"]]
        ex = p["cues"][r["role"]]["ref"]["int"]
        pm = 1 / (1 + math.exp(-r["L_full"]))
        kl_m.append(kl(ex, pm)); kl_b.append(kl(ex, base[r["role"]])); mass.append(r["mass_full"])
        if r["role"] == "aligned":
            (settled if p["determined"] else unsettled).append(r["L_full"])
            if p.get("stratum") == "high":
                high.append(r["L_full"])
            elif p.get("stratum") == "low":
                low.append(r["L_full"])
    res = {"kl_model": statistics.mean(kl_m), "kl_blind_baseline": statistics.mean(kl_b),
           "auc_unsettled_vs_settled": auc(unsettled, settled), "auc_high_vs_low": auc(high, low),
           "median_mass": statistics.median(mass), "n_rows": len(rows)}
    res["pass"] = bool(res["kl_model"] <= 0.5 * res["kl_blind_baseline"]
                       and (res["auc_unsettled_vs_settled"] or 0) >= 0.90
                       and (res["auc_high_vs_low"] or 0) >= 0.90 and res["median_mass"] >= 0.90)
    return res


def main():
    root, probes_p, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    probes = {}
    for line in open(probes_p):
        r = json.loads(line)
        if r["gen"] == "LR9":
            probes[r["probe_id"]] = r
    cands = []
    for d in sorted(root.glob("lr*")):
        if (d / "DONE").exists() and (d / "val.json").exists():
            cands.append((json.load(open(d / "val.json"))["val_loss_per_token"], d))
    res = {"pass": False, "candidates": [[v, str(d)] for v, d in cands]}
    if len(cands) < 3:
        res["reason"] = f"only {len(cands)} of 3 learning-rate runs finished"
    else:
        v, best = min(cands)
        res["lr"] = json.load(open(best / "config.json"))["lr"]
        res["chosen"] = str(best)
        res["val_loss"] = v
        res.update(gate(best, probes))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
