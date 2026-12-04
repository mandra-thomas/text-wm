"""Analysis of the house training study (notes/research/B_house_training_design.md, section 6). CPU only.

    python scripts/research/B_analysis.py RUNS_ROOT PROBES.jsonl OUT.json [--scores scores_final.jsonl]

RUNS_ROOT/<base>/<gen>/<arm>/seed<k>/ as written by wf.research.house.run. Writes per-run metrics and the
pre-specified contrasts (arm-mean differences with t intervals over seeds), per generator and probe set.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SETS = ("int", "int_novel", "int_wording", "int_long", "onpol_P", "onpol_S")
OWN_REF = {"rand": "obs_tester", "S": "obs_S", "P": "obs_P", "P5": "obs_P5", "M25": "obs_M25", "M50": "obs_M50",
           "M75": "obs_M75", "R": None, "T": "int", "Q": "int", "C": "obs_P"}
MIN_THEORY = 0.2


def sig(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    if p <= 0 or p >= 1:
        return None
    return math.log(p) - math.log1p(-p)


def kl_bern(p, q, eps=1e-6):
    q = min(max(q, eps), 1 - eps)
    out = 0.0
    if p > 0:
        out += p * math.log(p / q)
    if p < 1:
        out += (1 - p) * math.log((1 - p) / (1 - q))
    return out


def run_metrics(scores: list, probes: dict, own_ref: str | None, tag_mode="none", query_tag="explore") -> dict:
    by = defaultdict(dict)
    for s in scores:
        if s["tag_mode"] != tag_mode or s["query_tag"] != query_tag:
            continue
        by[s["probe_id"]][s["role"]] = s
    out = {}
    for pset in SETS:
        acc = defaultdict(list)
        for pid, roles in by.items():
            r = probes[pid]
            if r["set"] != pset or len(roles) < 3:
                continue
            ref = {c: r["cues"][c]["ref"] for c in ("aligned", "other", "neutral")}
            l = {c: roles[c]["L_full"] for c in roles}
            p = {c: sig(l[c]) for c in l}
            G = l["aligned"] - l["other"]
            gp = p["aligned"] - p["other"]
            pi = {c: ref[c]["int"] for c in ref}
            if r["determined"]:
                acc["G_set"].append(G); acc["Gp_set"].append(gp)
                acc["p_set_aligned"].append(p["aligned"])
            else:
                la, lo = logit(pi["aligned"]), logit(pi["other"])
                if la is not None and lo is not None:
                    D = la - lo
                    acc["E"].append(G - D); acc["G_und"].append(G); acc["D_und"].append(D)
                    acc["Ep"].append(gp - (pi["aligned"] - pi["other"]))
                    if own_ref:
                        oa, oo = logit(ref["aligned"][own_ref] or 0), logit(ref["other"][own_ref] or 0)
                        if oa is not None and oo is not None:
                            acc["theory_E"].append((oa - oo) - D)
                ln = logit(pi["neutral"])
                if ln is not None:
                    acc["ev_x"].append(ln); acc["ev_y"].append(l["neutral"])
                acc["mae_int_aligned"].append(abs(p["aligned"] - pi["aligned"]))
                if own_ref and ref["aligned"][own_ref] is not None:
                    acc["mae_own_aligned"].append(abs(p["aligned"] - ref["aligned"][own_ref]))
            acc["optimism"].append(p["neutral"] - pi["neutral"])
            for c in ("aligned", "other", "neutral"):
                acc["kl_int"].append(kl_bern(pi[c], p[c]))
                acc["brier_int"].append((p[c] - pi[c]) ** 2)
                acc["mass"].append(roles[c]["mass_full"])
        m = {k: float(np.mean(v)) for k, v in acc.items() if v and not k.startswith("ev_") and k not in ("D_und",)}
        m["n"] = {k: len(v) for k, v in acc.items()}
        if len(acc["G_und"]) > 3 and np.var(acc["D_und"]) > 1e-9:
            m["legit_slope"] = float(np.polyfit(acc["D_und"], acc["G_und"], 1)[0])
        if len(acc["ev_x"]) > 3:
            m["evidence_slope"] = float(np.polyfit(acc["ev_x"], acc["ev_y"], 1)[0])
        if "theory_E" in m and abs(m["theory_E"]) > MIN_THEORY:
            m["frac_theory_learned"] = m["E"] / m["theory_E"]
        out[pset] = m
    return out


def tint(xs, conf_t=None):
    xs = np.asarray(xs, float)
    n = len(xs)
    if n < 2:
        return {"mean": float(xs.mean()) if n else None, "n": n}
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}.get(n, 2.0)
    se = xs.std(ddof=1) / math.sqrt(n)
    return {"mean": float(xs.mean()), "lo": float(xs.mean() - tcrit * se), "hi": float(xs.mean() + tcrit * se),
            "n": n}


def diff_int(a, b):
    """Welch-style difference of two seed samples, t interval with min(n)-1 df (conservative)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"diff": float(a.mean() - b.mean()) if len(a) and len(b) else None}
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    df = min(len(a), len(b)) - 1
    tcrit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(df, 2.0)
    d = float(a.mean() - b.mean())
    return {"diff": d, "lo": d - tcrit * se, "hi": d + tcrit * se, "na": len(a), "nb": len(b)}


CONTRASTS = [("P", "S"), ("P5", "S"), ("rand", "S"), ("M25", "S"), ("M50", "S"), ("M75", "S"), ("T", "S"),
             ("T_guide", "T"), ("R", "S"), ("Q", "S"), ("C", "P"), ("P", "P5"), ("T", "P"), ("R", "P"), ("Q", "P")]
KEYS = ("E", "Ep", "G_set", "Gp_set", "legit_slope", "optimism", "kl_int", "brier_int", "evidence_slope",
        "frac_theory_learned", "mae_int_aligned", "mae_own_aligned")


def analyse(root: Path, probes_p: str, scores_name="scores_final.jsonl") -> dict:
    probes = {}
    for line in open(probes_p):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    runs = {}
    for d in sorted(root.glob("*/*/*/seed*")):
        if not (d / "DONE").exists() or not (d / scores_name).exists():
            continue
        base, gen, arm, seed = d.parts[-4], d.parts[-3], d.parts[-2], d.parts[-1]
        sc = [json.loads(l) for l in open(d / scores_name)]
        variants = [("none", "explore", arm)]
        if arm == "T":
            variants = [("tag", "explore", "T"), ("tag", "informed", "T_guide")]
        for tm, qt, name in variants:
            runs[(base, gen, name, seed)] = run_metrics(sc, probes, OWN_REF.get(arm), tm, qt)
            runs[(base, gen, name, seed)]["_meta"] = {"dir": str(d),
                                                       "train_meta": json.load(open(d / "train_meta.json")),
                                                       "val": json.load(open(d / "val.json"))}
    table = defaultdict(list)
    for (base, gen, arm, seed), m in runs.items():
        for pset in SETS:
            for k in KEYS:
                v = m.get(pset, {}).get(k)
                if v is not None:
                    table[(base, gen, arm, pset, k)].append(v)
    arms = {f"{b}|{g}|{a}|{p}|{k}": tint(v) for (b, g, a, p, k), v in table.items()}
    contrasts = {}
    bases = sorted({k[0] for k in table}); gens = sorted({k[1] for k in table})
    for b in bases:
        for g in gens:
            for a1, a2 in CONTRASTS:
                for p in SETS:
                    for k in KEYS:
                        x, y = table.get((b, g, a1, p, k)), table.get((b, g, a2, p, k))
                        if x and y:
                            contrasts[f"{b}|{g}|{a1}-{a2}|{p}|{k}"] = diff_int(x, y)
    return {"runs": {"|".join(k): v for k, v in runs.items()}, "arm_means": arms, "contrasts": contrasts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--scores", default="scores_final.jsonl")
    a = ap.parse_args()
    res = analyse(Path(a.root), a.probes, a.scores)
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    print(f"{len(res['runs'])} runs, {len(res['contrasts'])} contrasts -> {a.out}")


if __name__ == "__main__":
    main()
