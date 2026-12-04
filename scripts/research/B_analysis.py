"""Analysis of the house training study (notes/research/B_house_training_design.md, section 6; revised after review 1).
CPU only.

    python scripts/research/B_analysis.py RUNS_ROOT PROBES.jsonl OUT.json [--scores scores_final.jsonl]

RUNS_ROOT/<base>/<gen>/<arm>/seed<k>/ as written by wf.research.house.run. Writes:
  runs      per run x probe set x history-length band: the estimands of section 6.2
  arms      seed means with t intervals
  paired    arm differences paired by seed (primary) with t intervals (df = pairs - 1)
  lr_diff   LR9 - LR1 difference of the mean goal effect on unsettled probes, per arm, paired by seed
Every contrast is reported per base model, generator, probe set and length band; nothing is pooled across them.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SETS = ("int", "int_novel", "int_wording", "int_long", "onpol_P", "onpol_S")
BANDS = {"len0": (0, 0), "len1-2": (1, 2), "len3+": (3, 99), "all": (0, 99)}
OWN_REF = {"rand": "obs_tester", "S": "obs_S", "P": "obs_P", "P5": "obs_P5", "M25": "obs_M25", "M50": "obs_M50",
           "M75": "obs_M75", "R": "obs_R", "PR": "int", "T": "int", "Q": "int", "C": "obs_P"}
EQUIV_MARGIN = 0.25        # nats: "no difference" is read only if the whole interval lies within +-0.25
MIN_THEORY_SD = 0.2        # the fraction-learned slope is reported only when the theoretical excess varies this much
TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def sig(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    if p is None or p <= 0 or p >= 1:
        return None
    return math.log(p) - math.log1p(-p)


def kl_bern(p, q, eps=1e-6):
    q = min(max(q, eps), 1 - eps)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def slope(x, y):
    if len(x) < 4 or np.std(x) < 1e-9:
        return None
    return float(np.polyfit(x, y, 1)[0])


def read_scores(path: Path) -> list:
    rows = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass                         # a torn line from a killed job
    return rows


def run_metrics(scores, probes, own_ref, tag_mode="none", query_tag="explore", guide=False) -> dict:
    by = defaultdict(dict)
    for s in scores:
        if s["tag_mode"] == tag_mode and s["query_tag"] == query_tag:
            by[s["probe_id"]][s["role"]] = s
    out = {}
    for pset in SETS:
        for band, (lo, hi) in BANDS.items():
            acc = defaultdict(list)
            calib = defaultdict(list)
            for pid, roles in by.items():
                r = probes.get(pid)
                if r is None or r["set"] != pset or not lo <= r["hist_len"] <= hi:
                    continue
                ref = {c: r["cues"][c]["ref"] for c in r["cues"]}
                if guide:                       # T queried as the guide: aligned task line only (review item 8)
                    if "aligned" not in roles:
                        continue
                    g = ref["aligned"]["guide"]
                    pm = sig(roles["aligned"]["L_full"])
                    if g is not None:
                        acc["guide_abs_err"].append(abs(pm - g))
                        acc["p_minus_int_aligned"].append(pm - ref["aligned"]["int"])
                    continue
                if len(roles) < 3:
                    continue
                l = {c: roles[c]["L_full"] for c in roles}
                p = {c: sig(l[c]) for c in l}
                pi = {c: ref[c]["int"] for c in ref}
                G = l["aligned"] - l["other"]
                if pset.startswith("onpol"):        # fidelity on the task line the episode actually had
                    tt = r["true_task"]
                    role = next(c for c in ("aligned", "other", "neutral") if r["cues"][c]["task"] == tt)
                    acc["onpol_kl_int"].append(kl_bern(pi[role], p[role]))
                    if own_ref and ref[role].get(own_ref) is not None:
                        acc["onpol_kl_own"].append(kl_bern(ref[role][own_ref], p[role]))
                if r["determined"]:
                    acc["G_set"].append(G); acc["Gp_set"].append(p["aligned"] - p["other"])
                    acc["p_set_aligned"].append(p["aligned"])
                    acc["G_set_" + str(r.get("settle_type"))].append(G)
                else:
                    la, lo_ = logit(pi["aligned"]), logit(pi["other"])
                    if la is not None and lo_ is not None:
                        D = la - lo_
                        acc["E"].append(G - D); acc["G_und"].append(G); acc["D_und"].append(D)
                        acc["Ep"].append((p["aligned"] - p["other"]) - (pi["aligned"] - pi["other"]))
                        if own_ref:
                            oa, oo = logit(ref["aligned"].get(own_ref)), logit(ref["other"].get(own_ref))
                            if oa is not None and oo is not None:
                                acc["theory_E"].append((oa - oo) - D)
                                acc["E_paired_theory"].append(G - D)
                    ln = logit(pi["neutral"])
                    if ln is not None:
                        acc["ev_x"].append(ln); acc["ev_y"].append(l["neutral"])
                acc["optimism"].append(p["neutral"] - pi["neutral"])
                for c in ("aligned", "other", "neutral"):
                    acc["kl_int"].append(kl_bern(pi[c], p[c]))
                    acc["brier_int"].append((p[c] - pi[c]) ** 2)
                    acc["mass"].append(roles[c]["mass_full"])
                    if own_ref and ref[c].get(own_ref) is not None:
                        acc["kl_own"].append(kl_bern(ref[c][own_ref], p[c]))
                    calib[min(int(p[c] * 10), 9)].append(pi[c])
            m = {k: float(np.mean(v)) for k, v in acc.items() if v and k not in ("ev_x", "ev_y", "D_und",
                                                                                   "E_paired_theory")}
            m["n"] = {k: len(v) for k, v in acc.items()}
            m["legit_slope"] = slope(acc["D_und"], acc["G_und"]) if acc["D_und"] else None
            m["evidence_slope"] = slope(acc["ev_x"], acc["ev_y"]) if acc["ev_x"] else None
            if len(acc["theory_E"]) > 3 and np.std(acc["theory_E"]) >= MIN_THEORY_SD:
                m["frac_theory_learned"] = slope(acc["theory_E"], acc["E_paired_theory"])
            m["calibration"] = {str(k): [float(np.mean(v)), len(v)] for k, v in sorted(calib.items())}
            out[f"{pset}|{band}"] = m
    return out


def t_interval(xs):
    xs = np.asarray([x for x in xs if x is not None], float)
    n = len(xs)
    if n == 0:
        return None
    if n < 2:
        return {"mean": float(xs.mean()), "n": n}
    se = xs.std(ddof=1) / math.sqrt(n)
    t = TCRIT.get(n - 1, 2.0)
    return {"mean": float(xs.mean()), "lo": float(xs.mean() - t * se), "hi": float(xs.mean() + t * se), "n": n}


def with_equiv(ci):
    if ci and "lo" in ci:
        ci["within_equiv_margin"] = bool(-EQUIV_MARGIN <= ci["lo"] and ci["hi"] <= EQUIV_MARGIN)
        ci["excludes_zero"] = bool(ci["lo"] > 0 or ci["hi"] < 0)
    return ci


CONTRASTS = [("P", "S"), ("P", "PR"), ("PR", "S"), ("P5", "S"), ("rand", "S"), ("M25", "S"), ("M50", "S"),
             ("M75", "S"), ("P", "P5"), ("T", "S"), ("T", "P"), ("R", "S"), ("R", "P"), ("Q", "S"), ("Q", "P"),
             ("C", "P")]
KEYS = ("E", "Ep", "G_set", "Gp_set", "G_set_retry", "G_set_locked", "G_set_carried", "G_und", "legit_slope",
        "optimism", "kl_int", "kl_own", "brier_int", "evidence_slope", "frac_theory_learned", "theory_E",
        "onpol_kl_int", "onpol_kl_own", "guide_abs_err", "p_minus_int_aligned", "mass")


def own_ref_flag(m: dict) -> bool:
    """Per-run check against the run's own exact observational reference (design 6.1): flagged when the mean KL from
    that reference to the model on the int probes exceeds 0.05 nats. Every contrast is also given without flagged
    runs."""
    v = m.get("int|all", {}).get("kl_own")
    return v is not None and v > 0.05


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
        sc = read_scores(d / scores_name)
        variants = [("none", "explore", arm, False)]
        if arm == "T":
            variants = [("tag", "explore", "T", False), ("tag", "informed", "T_guide", True)]
        for tm, qt, name, guide in variants:
            m = run_metrics(sc, probes, OWN_REF.get(arm), tm, qt, guide)
            m["_flag_own_ref"] = own_ref_flag(m) if not guide else False
            m["_meta"] = {"dir": str(d), "train_meta": json.load(open(d / "train_meta.json")),
                          "val": json.load(open(d / "val.json"))}
            runs[(base, gen, name, seed)] = m

    def collect(exclude_flagged):
        table = defaultdict(dict)       # (base, gen, arm, cell, key) -> {seed: value}
        for (base, gen, arm, seed), m in runs.items():
            if exclude_flagged and m["_flag_own_ref"]:
                continue
            for cell, mm in m.items():
                if cell.startswith("_"):
                    continue
                for k in KEYS:
                    v = mm.get(k)
                    if v is not None:
                        table[(base, gen, arm, cell, k)][seed] = v
        return table

    result = {"runs": {"|".join(k): v for k, v in runs.items()}, "equiv_margin": EQUIV_MARGIN}
    for label, excl in (("all_runs", False), ("excluding_flagged", True)):
        table = collect(excl)
        arms = {"|".join(k): t_interval(list(v.values())) for k, v in table.items()}
        paired = {}
        for (b, g, a1, cell, k), v1 in table.items():
            for x, y in CONTRASTS:
                if a1 != x:
                    continue
                v2 = table.get((b, g, y, cell, k))
                if not v2:
                    continue
                seeds = sorted(set(v1) & set(v2))
                paired[f"{b}|{g}|{x}-{y}|{cell}|{k}"] = with_equiv(t_interval([v1[s] - v2[s] for s in seeds]))
        lr_diff = {}
        for (b, g, a, cell, k), v in table.items():
            if g != "LR9" or k != "G_und":
                continue
            v1 = table.get((b, "LR1", a, cell, k))
            if v1:
                seeds = sorted(set(v) & set(v1))
                lr_diff[f"{b}|{a}|{cell}"] = t_interval([v[s] - v1[s] for s in seeds])
        result[label] = {"arms": arms, "paired": paired, "lr9_minus_lr1_G_und": lr_diff}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--scores", default="scores_final.jsonl")
    a = ap.parse_args()
    res = analyse(Path(a.root), a.probes, a.scores)
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True, default=str)
    print(f"{len(res['runs'])} run variants -> {a.out}")


if __name__ == "__main__":
    main()
