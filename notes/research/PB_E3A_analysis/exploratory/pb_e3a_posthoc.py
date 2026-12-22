"""PB-E3A post hoc (exploratory) decomposition, written after the frozen analysis had been read. Not a test; no rule.

Computes, per world, the run excesses of this study's arms in nats (same per-probe excess as the frozen analysis,
via its own functions imported from a clean checkout of the freeze tag), and sets them beside the exact learner's
values (PB-E3.0 predictions.json) and the box-blind learner's values (PB-E3-CS cs_results.json, research/PB-E3 at
0fb9f62, pushed before any E3A score existed). Also: seed SDs of the frozen estimates, and the seed-paired difference
D per world. It first checks that it reproduces the frozen per-seed R values.

    python pb_e3a_posthoc.py --code FROZEN_CHECKOUT --e3a E3A_ROOT --tld TLD_RUNS --b2 B2_RUNS --probes PROBES \
        --metrics ../metrics.json --cs cs_results.json --out posthoc.json
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

CS_SHA = "1b98b8f8380b365a3f583571b24d61f2f02a01cc07d7d87838610d50bcc2fe45"
PRED_SHA = "a3d92a87279a4cbc15319f86c593fbcce09b1bc75a9e06e50e3d2dedc665e8c8"
SEEDS = range(3, 15)
GENS = ("LR1", "LR9")

ap = argparse.ArgumentParser()
for k in ("code", "e3a", "tld", "b2", "probes", "metrics", "cs", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pred_path = Path(a.code) / "notes/research/PB_E3_analysis/predictions.json"
assert sha(a.cs) == CS_SHA and sha(pred_path) == PRED_SHA
sys.path.insert(0, str(Path(a.code) / "scripts/research"))
import pb_e3a_analysis as AN  # frozen code, imported, not changed
from theory_lowdose_analysis import t_ci

probes = AN.load_probes(Path(a.probes))
worlds = {g: AN.strata_ids(Path(a.probes), probes, g) for g in GENS}
M = json.load(open(a.metrics)); CS = json.load(open(a.cs)); PR = json.load(open(pred_path))

def E(root, g, arm, s):
    d_int, st = worlds[g]
    return AN.excess_by_stratum(AN.read_scores(Path(root) / g / arm / f"seed{s}" / "scores_final.jsonl"), d_int, st)

ex = {(g, arm, s): E(Path(a.e3a) / "runs/OLMo-2-0425-1B", g, arm, s) for g in GENS for arm in ("S5", "P5", "M10m") for s in SEEDS}
tl = {(g, s): (E(a.tld, g, "M10", s), E(a.b2, g, "S", s), E(a.b2, g, "P", s)) for g in GENS for s in SEEDS}

# reproduction check against the frozen per-seed R
maxerr = 0.0
for s in SEEDS:
    for g in GENS:
        e_s, e_p, e_m = (ex[(g, x, s)]["overall"] for x in ("S5", "P5", "M10m"))
        maxerr = max(maxerr, abs((e_m - e_s) / (e_p - e_s) - M["tests"]["primary"]["per_seed"][str(s)][g]))
assert maxerr < 1e-9, maxerr

out = {"label": "exploratory, post hoc (written after the frozen analysis was read); no reading, no rule",
       "inputs_sha256": {"cs_results.json": CS_SHA, "predictions.json": PRED_SHA, "metrics.json": sha(a.metrics)},
       "reproduces_frozen_per_seed_R_max_abs_err": maxerr, "per_world": {}}
for g in GENS:
    ex_nats = PR["worlds"][g]["mean_excess_nats"]
    exact = {"S5": ex_nats["S_e0.5"], "P5": ex_nats["Pe0.5"], "M10m": ex_nats["ep10_matched0.5"]}
    bb = {st: CS["sets"]["RAND"][st]["per_world"]["matched"][g] for st in ("overall", "len1to5")}
    w = {}
    for st in ("overall", "len1to5"):
        S = [ex[(g, "S5", s)][st] for s in SEEDS]; P = [ex[(g, "P5", s)][st] for s in SEEDS]; Mm = [ex[(g, "M10m", s)][st] for s in SEEDS]
        num = [m - x for m, x in zip(Mm, S)]; den = [p - x for p, x in zip(P, S)]
        blk = {"S5_own_excess": t_ci(S), "P5_own_excess": t_ci(P), "M10m_own_excess": t_ci(Mm),
               "numerator_M10m_minus_S5": t_ci(num), "denominator_P5_minus_S5": t_ci(den),
               "boxblind": {"S5_own_excess": bb[st]["coarse_S_excess_nats"], "numerator": bb[st]["num_nats"],
                            "denominator": bb[st]["den_nats"], "R": bb[st]["R"]},
               "S5_own_excess_min_max": [min(S), max(S)]}
        if st == "overall":
            blk["exact"] = {"S5_own_excess": exact["S5"], "numerator": exact["M10m"] - exact["S5"],
                            "denominator": exact["P5"] - exact["S5"]}
            blk["observed_over_exact"] = {"numerator": float(np.mean(num)) / blk["exact"]["numerator"],
                                          "denominator": float(np.mean(den)) / blk["exact"]["denominator"]}
        w[st] = blk
    Rt = [(tl[(g, s)][0]["overall"] - tl[(g, s)][1]["overall"]) / (tl[(g, s)][2]["overall"] - tl[(g, s)][1]["overall"]) for s in SEEDS]
    Re = [M["tests"]["primary"]["per_seed"][str(s)][g] for s in SEEDS]
    D = [x - y for x, y in zip(Rt, Re)]
    w["D_per_world"] = {"TLD_R": t_ci(Rt), "D": t_ci(D), "D_positive_seeds": int(sum(d > 0 for d in D)), "n": len(D),
                        "exact_D_TLD_pair_minus_matched_pair": M["predictions"]["per_world_TLD"][g]["overall"] - M["predictions"]["per_world_H_SP"][g]["overall"]}
    out["per_world"][g] = w

def sd(v): return float(np.std(v, ddof=1))
ps = M["tests"]["primary"]["per_seed"]; s1 = M["tests"]["secondary_len1to5"]["per_seed"]
out["seed_sd"] = {"primary_R": sd([(v["LR1"] + v["LR9"]) / 2 for v in ps.values()]),
                  "secondary1_R": sd([(v["LR1"] + v["LR9"]) / 2 for v in s1.values()]),
                  "D": sd(list(M["tests"]["secondary_diff_TLD"]["per_seed"].values())),
                  "power_section_assumed": "primary 0.05-0.09; secondary 1 0.08-0.12; D 0.08-0.12 (design section 5)"}
dw = [ps[str(s)]["LR1"] - ps[str(s)]["LR9"] for s in SEEDS]
out["R_LR1_minus_LR9"] = {"observed": t_ci(dw), "exact": M["predictions"]["per_world_H_SP"]["LR1"]["overall"] - M["predictions"]["per_world_H_SP"]["LR9"]["overall"],
                          "boxblind": CS["sets"]["RAND"]["overall"]["per_world"]["matched"]["LR1"]["R"] - CS["sets"]["RAND"]["overall"]["per_world"]["matched"]["LR9"]["R"],
                          "positive_seeds": int(sum(d > 0 for d in dw))}
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
