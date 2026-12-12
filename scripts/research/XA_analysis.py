"""XA: exploratory integrated analysis of archived scores (notes/research/XA_plan.md). CPU only.

    python scripts/research/XA_analysis.py --out OUT_DIR \
        --b2 B2_DIR --b7 B7BT_DIR --fam FAM_DIR --dr DR_DIR --b B_DIR [--max-seeds K]

Each *_DIR is a study folder as on ICE (/storage/ice1/2/1/gmat3/research/<STUDY>) or in the archive copy. Writes
XA_metrics.json, XA_figdata.json, XA_report.md and SHA256SUMS. --max-seeds limits seeds per cell (smoke only).
Everything is exploratory; no reading words are produced. Worlds are summarised separately (LR1 is the primary world
for question 2, because the LR9 twins carry a legitimate goal effect); world averages are printed only beside them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import XA_lib as X  # noqa: E402

B2FMT_ARMS = ("P", "PR", "S", "Q", "PRm")
B2_PROBES_SHA = "39bb76e7"                 # B2_probes.sha256; B7Bt, FAM and DR score the same file
DR_ARMS = ("rm1", "rmh", "r0", "rph", "rp1")
B_ARMS = ("rand", "P", "P5", "M25", "M50", "M75", "R", "PR", "T", "Q", "C", "S")
B_TAG = {"T": "tag"}                       # B_analysis.analyse: T was scored with tag mode 'tag'
MATCHES = [("OLMo-7B", "OLMo-1B", (3, 4, 5, 6, 7, 8)), ("Qwen-1.7B", "OLMo-1B", tuple(range(3, 11))),
           ("OLMo-7B", "Qwen-1.7B", (3, 4, 5, 6, 7, 8)), ("OLMo-1B", "OLMo-1B-mid", tuple(range(3, 15)))]
CONTRASTS = (("P", "PR"), ("P", "S"), ("P", "PRm"), ("S", "PR"), ("PRm", "PR"))
DR_CONTRASTS = (("rp1", "r0"), ("rph", "r0"), ("rmh", "r0"), ("rm1", "r0"))
RATIO_ARMS = {"P", "rp1", "rph", "rmh", "rm1"}      # arms whose twin goal effect is clearly away from 0 (review 8)
ALLOW_PROBES = None                                 # tests may set a different expected probe hash prefix


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sources(a) -> list:
    """(label, probe file, dr refs, settled_only, list of (gen, arm, seed, score path, own reference key, tag mode))."""
    out = []

    def b2fmt(label, root, base, name="scores_final.jsonl", settled_only=False):
        runs = []
        for gen in ("LR1", "LR9"):
            for arm in B2FMT_ARMS:
                d = Path(root) / "runs" / base / gen / arm
                for sd in sorted(d.glob("seed*"), key=lambda p: int(p.name[4:])):
                    if (sd / "DONE").exists() and (sd / name).exists():
                        runs.append((gen, arm, int(sd.name[4:]), sd / name, X.B2_OWN_REF[arm], "none"))
        pf = Path(root) / "probes" / "probes.jsonl"
        if not pf.exists():                      # B7Bt scored B2's probe file and keeps no copy (its provenance block)
            pf = Path(a.b2) / "probes" / "probes.jsonl"
        return (label, pf, None, settled_only, runs)

    if a.b2:
        out.append(b2fmt("OLMo-1B", a.b2, "OLMo-2-0425-1B"))
        out.append(b2fmt("OLMo-1B-mid", a.b2, "OLMo-2-0425-1B", "scores_mid.jsonl", True))
    if a.b7:
        out.append(b2fmt("OLMo-7B", a.b7, "OLMo-2-1124-7B"))
    if a.fam:
        out.append(b2fmt("Qwen-1.7B", a.fam, "Qwen3-1.7B-Base"))
    if a.dr:
        refs = json.load(open(Path(a.dr) / "refs" / "DR_refs.json"))
        for label, base, name in (("DR-scratch", Path(a.dr) / "w6" / "runs" / "n20000_s2000_lr0.001_w6pre",
                                   "scores_final.jsonl.gz"), ("DR-OLMo", Path(a.dr) / "runs", "scores_final.jsonl")):
            runs = []
            for arm in DR_ARMS:
                for sd in sorted((base / arm).glob("seed*"), key=lambda p: int(p.name[4:])):
                    if (sd / "DONE").exists() and (sd / name).exists():
                        runs.append(("LR1", arm, int(sd.name[4:]), sd / name, "dr_" + arm, "none"))
            out.append((label, Path(a.dr) / "probes" / "probes.jsonl", refs, False, runs))
    if a.b:
        runs = []
        for gen in ("LR1", "LR9"):
            for arm in B_ARMS:
                d = Path(a.b) / "runs" / "OLMo-2-0425-1B" / gen / arm
                for sd in sorted(d.glob("seed*"), key=lambda p: int(p.name[4:])):
                    if (sd / "scores_final.jsonl").exists():
                        runs.append((gen, arm, int(sd.name[4:]), sd / "scores_final.jsonl", X.B_OWN_REF[arm],
                                     B_TAG.get(arm, "none")))
        out.append(("B-1B", Path(a.b) / "probes" / "probes.jsonl", None, False, runs))
    return out


# ------------------------------------------------------------------------------------------------ collection

def collect(a):
    runs, items, prov = {}, {}, {}
    expect = B2_PROBES_SHA if ALLOW_PROBES is None else ALLOW_PROBES
    for label, probes, refs, settled_only, rl in sources(a):
        if a.max_seeds:
            keep = defaultdict(list)
            for r in rl:
                keep[(r[0], r[1])].append(r)
            rl = [r for v in keep.values() for r in v[:a.max_seeds]]
        if label != "B-1B" and not sha(probes).startswith(expect):
            raise SystemExit(f"{label}: probe file {probes} is not B2's ({sha(probes)[:12]})")
        idx = X.ProbeIndex(probes, refs)
        prov[label] = {"probes": str(probes), "probes_sha256": sha(probes), "n_runs": len(rl), "missing_scores": {}}
        t0 = time.time()
        for gen, arm, seed, path, own, tag in rl:
            L, M, _ = X.load_scores(path, idx, tag)
            gmask = idx.gen == gen
            if settled_only:                 # midpoint: only the balanced settled probes and their twins are scored
                need = np.zeros(idx.n, bool)
                for (g, t), (s, w) in idx.pairs.items():
                    if g == gen:
                        need[s] = True; need[w] = True
                for (g, t), s in idx.bal.items():
                    if g == gen:
                        need[s] = True
            else:
                need = gmask
            miss = int((need[:, None] & np.isnan(L)).sum())
            if miss:
                prov[label]["missing_scores"][f"{gen}|{arm}|{seed}"] = miss
            m = X.run_metrics(L, idx, gen, own, settled_only)
            m["n_missing_scores"] = miss
            m["n_nonfinite"] = int((gmask[:, None] & np.isinf(L)).sum())
            mass = M[gmask[:, None] & np.isfinite(L)]
            m["median_mass"] = float(np.median(mass[np.isfinite(mass)])) if np.isfinite(mass).any() else None
            runs[(label, gen, arm, seed)] = m
            if idx.pairs:
                items[(label, gen, arm, seed)] = X.item_arrays(L, idx, gen)
        prov[label]["seconds"] = round(time.time() - t0, 1)
        print(f"{label}: {len(rl)} runs in {prov[label]['seconds']} s; missing {prov[label]['missing_scores']}",
              flush=True)
        if prov[label]["missing_scores"]:
            raise SystemExit(f"{label}: unexpected missing scores {prov[label]['missing_scores']}")
    return runs, items, prov


# ------------------------------------------------------------------------------------------------ seed-level values

def getv(m: dict, key: str):
    if m is None:
        return None
    v = m.get("loss", {}).get(key[5:]) if key.startswith("loss:") else m.get(key)
    if isinstance(v, bool):
        return float(v)
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def gens_of(runs, label):
    return sorted({k[1] for k in runs if k[0] == label})


def seeds_of(runs, label, arm):
    return sorted({k[3] for k in runs if k[0] == label and k[2] == arm})


def seed_value(runs, label, arm, seed, key, gen=None):
    """One world's value (gen given) or the average of both worlds within a seed (both required)."""
    gl = [gen] if gen else gens_of(runs, label)
    vals = [getv(runs.get((label, g, arm, seed)), key) for g in gl]
    return None if not vals or any(v is None for v in vals) else float(np.mean(vals))


def arm_summary(runs, label, arm, keys, gen=None, seeds=None) -> dict:
    seeds = seeds_of(runs, label, arm) if seeds is None else seeds
    return {k: X.tsum([seed_value(runs, label, arm, s, k, gen) for s in seeds]) for k in keys}


def contrast(runs, label, x, y, keys, gen=None) -> dict:
    ss = sorted(set(seeds_of(runs, label, x)) & set(seeds_of(runs, label, y)))
    out = {}
    for k in keys:
        d = []
        for s in ss:
            vx, vy = seed_value(runs, label, x, s, k, gen), seed_value(runs, label, y, s, k, gen)
            if vx is not None and vy is not None:
                d.append(vx - vy)
        out[k] = X.tsum(d)
    return out


def type_keys(prefixes, types=X.TWIN_TYPES):
    return [f"{p}_{t}" for t in types for p in prefixes]


SET_PREFIX = ("G", "Gt", "R", "Ra", "Ro", "A", "O", "At", "Ot", "Gp", "Gpt", "pal", "pot", "pneu", "flip_up",
              "flip_down", "flip_up_t", "D", "reg", "gap", "Dt_int", "base", "base_t", "share_reversed",
              "share_amplified", "twin_mid_pos", "corr_other_neutral_settled")
DEC_PREFIX = tuple(f"{d}_{n}_{k}" for d in ("dec", "decx", "decn") for n in ("dp", "flip")
                   for k in ("from", "to", "total", "baseline_part", "goal_part", "same_goal_at_new_baseline"))
SLOPE_PREFIX = ("slope_gap_on_R", "slope_gap_on_R_fe", "rho_gap_R", "gap_coef_R", "gap_coef_twinneu")
OPEN_KEYS = ["E", "Ep", "G_und", "A_und", "O_und", "A_und_int", "O_und_int", "EA_und", "EO_und", "A_und_own",
             "O_und_own", "E_own_exact", "E_on_ownsupport", "dev_own_aligned_und", "dev_own_other_und",
             "dev_own_neutral_und", "sighting_p", "G_intset", "Gp_intset", "G_certain", "Gp_certain"]
FLAG_KEYS = ["flag", "flag_open", "flag_settled", "share_from_open", "share_from_settled", "flag_settled_goal_removed",
             "flag_goal_deviation_removed", "kl_int_on_flag_probes", "flagged", "flagged_open",
             "flagged_settled_goal_removed", "flagged_goal_deviation_removed"] + \
            [f"flag_open_{c}" for c in X.LINES] + [f"share_from_open_{c}" for c in X.LINES] + \
            [f"share_from_settled_{c}" for c in X.LINES]
LOSS_GROUPS = ("int_all", "int_open_all", "int_open_low", "int_open_mid", "int_open_high", "int_settled",
               "settled_retry", "settled_locked", "settled_carried", "settled_elsewhere", "settled_certain",
               "twin_retry", "twin_locked", "twin_carried", "twin_elsewhere")
LOSS_SEL = [f"loss:{ref}|{g}|{c}|{m}" for ref in ("int", "own") for g in LOSS_GROUPS
            for c in ("all", "aligned", "other", "neutral") for m in ("KL", "logloss", "ebrier", "brier", "citl", "ece")
            if not (m == "ece" and c != "all")]
LEN_KEYS = [f"{k}_len{h}_{t}" for t in X.TWIN_TYPES for h in X.HLENS
            for k in ("G", "Gt", "R", "Gp", "flip_up", "D", "A", "O")]
MAIN_KEYS = type_keys(SET_PREFIX) + type_keys(DEC_PREFIX) + type_keys(SLOPE_PREFIX) + OPEN_KEYS + FLAG_KEYS


def ratios(runs, label, arm, gen=None) -> dict:
    """Retention as a ratio of seed means with a bootstrap interval (review 8), only for arms with a clear twin effect.
    In LR9 the benchmark under pure counteraction is g'/(g' - D') for the excess ratio and 1 for the raw ratio."""
    if arm not in RATIO_ARMS:
        return {}
    ss = seeds_of(runs, label, arm)
    v = lambda k: [seed_value(runs, label, arm, s, k, gen) for s in ss]  # noqa: E731
    out = {}
    for t in X.TWIN_TYPES:
        G, Gt, D = v(f"G_{t}"), v(f"Gt_{t}"), v(f"Dt_int_{t}")
        ex = [None if b is None or c is None else b - c for b, c in zip(Gt, D)]
        out[f"ret_raw_{t}"] = X.ratio_of_means(G, Gt)
        out[f"ret_excess_{t}"] = X.ratio_of_means(G, ex)
        out[f"prob_ratio_{t}"] = X.ratio_of_means(v(f"Gp_{t}"), v(f"Gpt_{t}"))
    return out


# ------------------------------------------------------------------------------------------------ item-level analyses

def cross_model_decomp(items, a_lab, b_lab, seeds, arm="P", types=X.TWIN_TYPES) -> dict:
    """Matched seed, world and item: split the change (b -> a) in the probability shift and flip rate into a baseline
    part (other-line log-odds) and a goal part, on settled probes and on twins, per world. Also the settled goal part
    minus the twin goal part (review 5): the part of the settled change not already present in the twins."""
    out = {}
    for gen in ("LR1", "LR9"):
        for t in types:
            per = {"settled": defaultdict(list), "twin": defaultdict(list)}
            for s in seeds:
                ia, ib = items.get((a_lab, gen, arm, s)), items.get((b_lab, gen, arm, s))
                if ia is None or ib is None or t not in ia or t not in ib:
                    continue
                A, B = ia[t], ib[t]
                assert A["pid"] == B["pid"]
                for which, (bk, ak) in (("settled", ("lo", "la")), ("twin", ("to", "ta"))):
                    b0, g0, b1, g1 = B[bk], B[ak] - B[bk], A[bk], A[ak] - A[bk]
                    for name, f in (("dp", X.f_dp), ("flip", X.f_flip)):
                        for k2, val in X.shapley2(f, b0, g0, b1, g1).items():
                            per[which][f"{name}_{k2}"].append(val)
                    per[which]["mean_g_from"].append(float(np.mean(g0)))
                    per[which]["mean_g_to"].append(float(np.mean(g1)))
                    per[which]["mean_base_from"].append(float(np.mean(b0)))
                    per[which]["mean_base_to"].append(float(np.mean(b1)))
            res = {w: {k: X.tsum(v) for k, v in per[w].items()} for w in per}
            if per["settled"].get("dp_goal_part") and per["twin"].get("dp_goal_part"):
                res["settled_minus_twin"] = {f"{n}_{p}": X.tsum([a - b for a, b in zip(per["settled"][f"{n}_{p}"],
                                                                                        per["twin"][f"{n}_{p}"])])
                                             for n in ("dp", "flip") for p in ("goal_part", "total")}
            out[f"{gen}|{t}"] = res
    return out


def pooled_items(items, label, arm, t, gen, seeds=None):
    acc = defaultdict(list)
    for (lab, g, ar, s), v in sorted(items.items(), key=lambda kv: kv[0][3]):
        if lab != label or ar != arm or g != gen or t not in v or (seeds is not None and s not in seeds):
            continue
        for k in ("la", "lo", "ln", "ta", "to", "tn", "hlen"):
            acc[k].append(v[t][k])
    return {k: np.concatenate(v) for k, v in acc.items()} if acc else None


def loo_slope(items, lab, arm, gen, t) -> dict | None:
    """Slope of each run's gap (g' - g) on the item's registration measured in the OTHER seeds (leave one seed out),
    which removes the run's own shared other/neutral variation from the predictor (review 3); mean over seeds."""
    seeds = sorted({k[3] for k in items if k[0] == lab and k[2] == arm and k[1] == gen and t in items[k]})
    if len(seeds) < 4:
        return None
    V = [items[(lab, gen, arm, s)][t] for s in seeds]
    R = np.array([v["tn"] - v["ln"] for v in V])
    GAP = np.array([(v["ta"] - v["to"]) - (v["la"] - v["lo"]) for v in V])
    return X.tsum([X.ols_slope(np.delete(R, i, axis=0).mean(0), GAP[i]) for i in range(len(seeds))])


def item_level(items) -> dict:
    out = {"quantiles": {}, "rbin": {}, "varcomp": {}, "cross_model_item_r": {}, "loo_slope": {}}
    for lab in sorted({k[0] for k in items}):
        for arm in sorted({k[2] for k in items if k[0] == lab}):
            for gen in sorted({k[1] for k in items if k[0] == lab}):
                for t in X.TWIN_TYPES:
                    P = pooled_items(items, lab, arm, t, gen)
                    if P is None:
                        continue
                    key = f"{lab}|{arm}|{gen}|{t}"
                    g, gt, r = P["la"] - P["lo"], P["ta"] - P["to"], P["tn"] - P["ln"]
                    dp = X.sig(P["la"]) - X.sig(P["lo"])
                    out["quantiles"][key] = {"g": X.quantiles(g), "g_twin": X.quantiles(gt), "r": X.quantiles(r),
                                             "dp": X.quantiles(dp), "p_aligned": X.quantiles(X.sig(P["la"])),
                                             "a": X.quantiles(P["la"] - P["ln"]), "o": X.quantiles(P["lo"] - P["ln"]),
                                             "gap": X.quantiles(gt - g)}
                    rb = {}
                    for k in range(len(X.R_BINS) - 1):
                        sel = (r >= X.R_BINS[k]) & (r < X.R_BINS[k + 1])
                        e = {"lo": X.R_BINS[k], "hi": X.R_BINS[k + 1], "n": int(sel.sum()), "share": float(sel.mean())}
                        if sel.sum() >= 10:
                            e.update({"mean_g": float(g[sel].mean()), "mean_g_twin": float(gt[sel].mean()),
                                      "mean_gap": float((gt - g)[sel].mean()), "mean_dp": float(dp[sel].mean())})
                        rb[f"bin{k}"] = e
                    out["rbin"][key] = rb
                    ls = loo_slope(items, lab, arm, gen, t)
                    if ls is not None:
                        out["loo_slope"][key] = ls
                    seeds = sorted({k[3] for k in items if k[0] == lab and k[2] == arm and k[1] == gen})
                    if len(seeds) >= 3 and all(t in items[(lab, gen, arm, s)] for s in seeds):
                        mats = defaultdict(list)
                        for s in seeds:
                            v = items[(lab, gen, arm, s)][t]
                            mats["g"].append(v["la"] - v["lo"]); mats["r"].append(v["tn"] - v["ln"])
                            mats["dp"].append(X.sig(v["la"]) - X.sig(v["lo"]))
                            mats["g_twin"].append(v["ta"] - v["to"])
                            mats["gap"].append((v["ta"] - v["to"]) - (v["la"] - v["lo"]))
                        out["varcomp"][key] = {k: X.variance_components(np.array(v).T) for k, v in mats.items()}
    for a_lab, b_lab, seeds in MATCHES:
        for arm in ("P", "PR", "S"):
            for gen in ("LR1", "LR9"):
                ss = [s for s in seeds if (a_lab, gen, arm, s) in items and (b_lab, gen, arm, s) in items]
                if len(ss) < 3:
                    continue
                for t in X.TWIN_TYPES:
                    if not all(t in items[(l, gen, arm, s)] for l in (a_lab, b_lab) for s in ss):
                        continue
                    res = {}
                    for q, fn in (("g", lambda v: v["la"] - v["lo"]), ("r", lambda v: v["tn"] - v["ln"]),
                                  ("dp", lambda v: X.sig(v["la"]) - X.sig(v["lo"])),
                                  ("gap", lambda v: (v["ta"] - v["to"]) - (v["la"] - v["lo"]))):
                        ma = np.mean([fn(items[(a_lab, gen, arm, s)][t]) for s in ss], axis=0)
                        mb = np.mean([fn(items[(b_lab, gen, arm, s)][t]) for s in ss], axis=0)
                        res[q] = {"pearson": float(np.corrcoef(ma, mb)[0, 1]) if np.std(ma) > 0 and np.std(mb) > 0
                                  else None, "spearman": X.spearman(ma, mb)}
                    out["cross_model_item_r"][f"{a_lab}~{b_lab}|{arm}|{gen}|{t}"] = res
    return out


# ------------------------------------------------------------------------------------------------ DR, flag, exposure

def dr_dose(runs, label="DR-scratch") -> dict:
    """Across the five doses, the settled retry goal effect regressed on the twin's (run level; seed bootstrap).
    Pure counteraction predicts a slope of 1; full suppression 0 (review 9). Also the sign-normalised gap."""
    rows = [(k[2], k[3], getv(m, "G_retry"), getv(m, "Gt_retry")) for k, m in runs.items() if k[0] == label]
    rows = [r for r in rows if r[2] is not None and r[3] is not None]
    if len(rows) < 5:
        return {}
    seeds = sorted({r[1] for r in rows})
    by = defaultdict(list)
    for r in rows:
        by[r[1]].append(r)
    out = {"slope": X.ols_slope([r[3] for r in rows], [r[2] for r in rows]), "n_runs": len(rows)}
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(4000):
        rr = [r for s in rng.choice(seeds, len(seeds)) for r in by[s]]
        b = X.ols_slope([r[3] for r in rr], [r[2] for r in rr])
        if b is not None:
            bs.append(b)
    out["slope_ci95_boot"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    out["normalised_gap"] = {}
    for arm in DR_ARMS:
        ss = seeds_of(runs, label, arm)
        gt = [seed_value(runs, label, arm, s, "Gt_retry") for s in ss]
        gt = [v for v in gt if v is not None]
        sign = float(np.sign(np.mean(gt))) if gt else 0.0
        out["normalised_gap"][arm] = {"twin_sign": sign, "gap_times_sign": X.tsum(
            [sign * seed_value(runs, label, arm, s, "gap_retry") for s in ss
             if seed_value(runs, label, arm, s, "gap_retry") is not None])}
    return out


def flag_relations(runs) -> dict:
    """Seed-level rank correlations within one backbone, arm and world (review 12); counts of flagged runs."""
    out = {"within": {}, "counts": {}}
    pairs = [("flag", "G_retry"), ("flag", "Gp_retry"), ("flag", "E"), ("flag", "R_retry"), ("flag", "G_intset"),
             ("flag_open", "G_retry"), ("flag_open", "E"), ("flag_settled", "G_retry"), ("flag_settled", "G_intset"),
             ("flag", "loss:int|int_all|all|KL"), ("flag_open", "dev_own_aligned_und")]
    for (lab, gen, arm) in sorted({(k[0], k[1], k[2]) for k in runs}):
        sel = [m for k, m in runs.items() if k[:3] == (lab, gen, arm)]
        if len(sel) >= 6:
            res = {}
            for x, y in pairs:
                xs = np.array([np.nan if getv(m, x) is None else getv(m, x) for m in sel])
                ys = np.array([np.nan if getv(m, y) is None else getv(m, y) for m in sel])
                rho = X.spearman(xs, ys)
                if rho is not None:
                    res[f"{x}~{y}"] = {"spearman": rho, "n": int((np.isfinite(xs) & np.isfinite(ys)).sum())}
            out["within"][f"{lab}|{arm}|{gen}"] = res
        out["counts"][f"{lab}|{arm}|{gen}"] = {f: int(sum(bool(m.get(f)) for m in sel)) for f in
                                               ("flagged", "flagged_open", "flagged_settled_goal_removed",
                                                "flagged_goal_deviation_removed")} | {"n": len(sel)}
    return out


def exposure_association(runs, b2_dir) -> dict:
    """Account E (review 2): across arms and settlement types, the per-line registration difference r_a - r_o (= the
    gap) against the training-set log ratio of failed takes of that type under the aligned and the other line
    (B2_exposure.json, seeds 3 to 8; the same episodes for every backbone). Descriptive association only."""
    p = Path(b2_dir) / "B2_exposure.json" if b2_dir else None
    if p is None or not p.exists():
        return {}
    ex = json.load(open(p))
    out = {}
    for lab in ("OLMo-1B", "OLMo-7B", "Qwen-1.7B", "OLMo-1B-mid"):
        for gen in ("LR1", "LR9"):
            cells = []
            for arm in ("P", "PR", "S", "PRm"):
                for t in ("retry", "locked", "carried"):
                    lr, gp = [], []
                    for s in range(3, 9):
                        e = ex.get(f"{gen}|{s}", {}).get(arm)
                        m = runs.get((lab, gen, arm, s))
                        if not e or m is None or getv(m, f"gap_{t}") is None:
                            continue
                        lr.append(math.log((e.get(f"{t}|aligned", 0) + 1) / (e.get(f"{t}|other", 0) + 1)))
                        gp.append(getv(m, f"gap_{t}"))
                    if gp:
                        cells.append({"arm": arm, "type": t, "log_exposure_ratio": float(np.mean(lr)),
                                      "gap": float(np.mean(gp)), "n_seeds": len(gp)})
            if len(cells) >= 4:
                out[f"{lab}|{gen}"] = {"cells": cells, "spearman": X.spearman([c["log_exposure_ratio"] for c in cells],
                                                                             [c["gap"] for c in cells])}
    return out


# ------------------------------------------------------------------------------------------------ cross-checks

def crosscheck(runs, a) -> dict:
    """Recomputed per-run values against the source studies' stored per-run metrics. Non-finite values count as
    failures (review 6)."""
    out, bad = {}, []

    def add(diffs, lab, k, mine, stored):
        if stored is None:
            return
        if mine is None or not np.isfinite(mine) or not np.isfinite(stored):
            diffs[k + "_nonfinite"].append(1.0); bad.append((lab, k))
        else:
            diffs[k].append(abs(mine - stored))

    specs = []
    if a.b2:
        specs.append(("OLMo-1B", Path(a.b2) / "analysis" / "B2_metrics.json", "metrics"))
        specs.append(("OLMo-1B-mid", Path(a.b2) / "analysis" / "B2_metrics.json", "mid"))
    if a.b7:
        specs.append(("OLMo-7B", Path(a.b7) / "analysis" / "B7Bt_metrics.json", "metrics"))
    if a.fam:
        specs.append(("Qwen-1.7B", Path(a.fam) / "analysis" / "FAM_metrics.json", "metrics"))
    keymap = {"G_retry": "G_retry", "R_retry": "R_retry", "flag": "kl_own_int", "E": "E", "Gp_retry": "Gp_retry",
              "flip_up_retry": "flip_up_retry", "G_locked": "G_locked", "R_locked": "R_locked",
              "Gt_retry": "G_retry_twin", "G_carried": "G_carried", "R_elsewhere": "R_elsewhere"}
    for lab, p, which in specs:
        if not p.exists():
            out[lab] = "metrics file missing"; continue
        st = json.load(open(p))["runs"]
        diffs = defaultdict(list)
        for k, rec in st.items():
            gen, arm, seed = k.split("|")
            mine = runs.get((lab, gen, arm, int(seed)))
            if mine is None or not rec.get(which):
                continue
            for mk, sk in keymap.items():
                if which == "mid" and mk in ("flag", "E"):
                    continue
                add(diffs, lab, mk, getv(mine, mk), rec[which].get(sk))
        out[lab] = {k: {"n": len(v), "max_abs_diff": float(max(v))} for k, v in diffs.items()}
    if a.dr:
        p = Path(a.dr) / "w6" / "analysis" / "DR_metrics.json"
        if p.exists():
            st = json.load(open(p))["per_run"]
            diffs = defaultdict(list)
            for k, rec in st.items():
                arm, seed = k.split("|")
                mine = runs.get(("DR-scratch", "LR1", arm, int(seed)))
                if mine is not None:
                    for mk in ("E", "G_retry", "R_retry", "D_retry", "Gp_retry", "flip_up_retry", "G_retry_twin"):
                        add(diffs, "DR-scratch", mk, getv(mine, "Gt_retry" if mk == "G_retry_twin" else mk), rec.get(mk))
            out["DR-scratch"] = {k: {"n": len(v), "max_abs_diff": float(max(v))} for k, v in diffs.items()}
    if a.b:
        p = Path(a.b_metrics) if a.b_metrics else Path(a.b) / "analysis" / "B_metrics.json"
        if not p.exists():
            out["B-1B"] = "metrics file missing"
        else:
            st = json.load(open(p))["runs"]
            diffs = defaultdict(list)
            for k, rec in st.items():
                base, gen, arm, seed = k.split("|")
                if base != "OLMo-2-0425-1B":
                    continue
                mine = runs.get(("B-1B", gen, arm, int(seed[4:])))
                if mine is None:
                    continue
                add(diffs, "B-1B", "flag", getv(mine, "flag"), rec.get("int|all", {}).get("kl_own"))
                add(diffs, "B-1B", "E", getv(mine, "E"), rec.get("int|all", {}).get("E"))
            out["B-1B"] = {k: {"n": len(v), "max_abs_diff": float(max(v))} for k, v in diffs.items()}
    worst = max([v["max_abs_diff"] for d in out.values() if isinstance(d, dict) for k, v in d.items()
                 if not k.endswith("_nonfinite")] + [0.0])
    out["_status"] = {"nonfinite": bad, "worst_abs_diff": worst, "pass": not bad and worst < 1e-6}
    return out


# ------------------------------------------------------------------------------------------------ analysis

def analyse(runs, items, b2_dir) -> dict:
    res = {"arms": {}, "arms_world_avg": {}, "ratios": {}, "contrasts": {}, "cross_model": {},
           "cross_model_contrasts": {}, "cross_model_decomp": {}, "competence": {}}
    labels = sorted({k[0] for k in runs})
    for lab in labels:
        for arm in sorted({k[2] for k in runs if k[0] == lab}):
            for gen in gens_of(runs, lab):
                key = f"{lab}|{arm}|{gen}"
                res["arms"][key] = arm_summary(runs, lab, arm, MAIN_KEYS + LOSS_SEL + LEN_KEYS, gen=gen)
                res["ratios"][key] = ratios(runs, lab, arm, gen)
                sel = [m for k, m in runs.items() if k[:3] == (lab, gen, arm)]
                res["competence"][key] = f"{sum(bool(m.get('competent')) for m in sel)} of {len(sel)}"
            if len(gens_of(runs, lab)) == 2:
                res["arms_world_avg"][f"{lab}|{arm}"] = arm_summary(runs, lab, arm, MAIN_KEYS + LOSS_SEL)
        cons = DR_CONTRASTS if lab.startswith("DR") else CONTRASTS
        for x, y in cons:
            if seeds_of(runs, lab, x) and seeds_of(runs, lab, y):
                for gen in gens_of(runs, lab):
                    res["contrasts"][f"{lab}|{x}-{y}|{gen}"] = contrast(runs, lab, x, y, MAIN_KEYS + LOSS_SEL, gen)
                if len(gens_of(runs, lab)) == 2:
                    res["contrasts"][f"{lab}|{x}-{y}|avg"] = contrast(runs, lab, x, y, MAIN_KEYS + LOSS_SEL)
    ckeys = type_keys(("G", "Gt", "gap", "R", "Ra", "Ro", "Gp", "Gpt", "flip_up", "flip_down", "D", "A", "O", "pal",
                       "base", "base_t", "share_reversed", "share_amplified")) + \
        ["E", "Ep", "A_und", "O_und", "EA_und", "EO_und", "flag", "flag_open", "flag_settled", "share_from_settled",
         "sighting_p"] + [f"loss:{r}|{g}|all|{m}" for r in ("int", "own")
                          for g in ("int_all", "int_open_all", "int_settled", "settled_retry", "settled_locked",
                                    "twin_retry") for m in ("KL", "ebrier", "citl")]
    for a_lab, b_lab, seeds in MATCHES:
        if a_lab not in labels or b_lab not in labels:
            continue
        for gen in ("LR1", "LR9", None):
            gk = gen or "avg"
            for arm in ("P", "PR", "S", "PRm"):
                ss = [s for s in seeds if s in seeds_of(runs, a_lab, arm) and s in seeds_of(runs, b_lab, arm)]
                out = {"seeds": ss}
                for k in ckeys:
                    d, va, vb = [], [], []
                    for s in ss:
                        x, y = seed_value(runs, a_lab, arm, s, k, gen), seed_value(runs, b_lab, arm, s, k, gen)
                        if x is not None and y is not None:
                            d.append(x - y); va.append(x); vb.append(y)
                    if d:
                        out[k] = {"a": X.tsum(va), "b": X.tsum(vb), "a_minus_b": X.tsum(d)}
                res["cross_model"][f"{a_lab}-{b_lab}|{arm}|{gk}"] = out
            for x, y in CONTRASTS[:3]:
                ss = [s for s in seeds if all(s in seeds_of(runs, l, ar) for l in (a_lab, b_lab) for ar in (x, y))]
                out = {"seeds": ss}
                for k in ckeys:
                    d, va, vb = [], [], []
                    for s in ss:
                        vals = [seed_value(runs, l, ar, s, k, gen) for l in (a_lab, b_lab) for ar in (x, y)]
                        if all(v is not None for v in vals):
                            ca, cb = vals[0] - vals[1], vals[2] - vals[3]
                            d.append(ca - cb); va.append(ca); vb.append(cb)
                    if d:
                        out[k] = {"a": X.tsum(va), "b": X.tsum(vb), "a_minus_b": X.tsum(d)}
                res["cross_model_contrasts"][f"{a_lab}-{b_lab}|{x}-{y}|{gk}"] = out
        ss = [s for s in seeds if s in seeds_of(runs, a_lab, "P") and s in seeds_of(runs, b_lab, "P")]
        res["cross_model_decomp"][f"{a_lab}-{b_lab}"] = cross_model_decomp(items, a_lab, b_lab, ss)
    res["item_level"] = item_level(items)
    res["flag_relations"] = flag_relations(runs)
    res["dr_dose"] = {lab: dr_dose(runs, lab) for lab in ("DR-scratch", "DR-OLMo") if lab in labels}
    res["exposure"] = exposure_association(runs, b2_dir)
    return res


# ------------------------------------------------------------------------------------------------ report

def f2(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:+.{nd}f}"


def ci(t, nd=2):
    if not t or "mean" not in t:
        return "n/a"
    if "ci95" not in t:
        return f"{f2(t['mean'], nd)} (n={t['n']})"
    return f"{f2(t['mean'], nd)} ({f2(t['ci95'][0], nd)} to {f2(t['ci95'][1], nd)})"


def rci(r, nd=2):
    if not r or "ratio" not in r:
        return "n/a"
    b = r.get("ci95_boot")
    return f"{r['ratio']:.{nd}f}" + (f" ({b[0]:.{nd}f} to {b[1]:.{nd}f})" if b else "")


def report(res, prov, cc) -> str:
    L = ["# XA automatic report (exploratory; no readings)", "",
         "Every number is descriptive. Intervals are 95% t intervals over seeds unless marked 'boot' (seed bootstrap). "
         "Worlds are reported separately; LR1 is the primary world for question 2. Generated by "
         "scripts/research/XA_analysis.py; definitions in notes/research/XA_plan.md.", ""]
    L += ["## Provenance", ""] + [f"- {k}: {json.dumps(v)}" for k, v in prov.items()] + [""]
    L += ["## Cross-check against the source studies' stored per-run metrics", ""]
    L += [f"- {k}: {json.dumps(v)}" for k, v in cc.items()] + [""]
    L += ["## Competence (runs that learned the dynamics)", ""] + \
        [f"- {k}: {v}" for k, v in res["competence"].items()] + [""]
    A = res["arms"]
    for t in X.TWIN_TYPES:
        L += [f"## Settled {t} probes, per arm and world", "",
              "| Model, arm, world | Goal effect settled (nats) | Goal effect twin | Gap (twin − settled) | "
              "Registration | Retention raw / excess (boot) | Prob. shift settled | Prob. shift twin | Flips up | "
              "Flips down | Dissociated | Reversed items | Amplified items |", "|" + "---|" * 13]
        for key, v in A.items():
            if not v.get(f"G_{t}", {}).get("n"):
                continue
            rr = res["ratios"].get(key, {})
            L.append(f"| {key} | {ci(v[f'G_{t}'])} | {ci(v[f'Gt_{t}'])} | {ci(v[f'gap_{t}'])} | {ci(v[f'R_{t}'])} | "
                     f"{rci(rr.get(f'ret_raw_{t}'))} / {rci(rr.get(f'ret_excess_{t}'))} | {ci(v[f'Gp_{t}'], 3)} | "
                     f"{ci(v[f'Gpt_{t}'], 3)} | {ci(v[f'flip_up_{t}'], 3)} | {ci(v[f'flip_down_{t}'], 3)} | "
                     f"{ci(v[f'D_{t}'], 3)} | {ci(v[f'share_reversed_{t}'], 3)} | {ci(v[f'share_amplified_{t}'], 3)} |")
        L.append("")
    for dname, title in (("dec", "other line as baseline"), ("decx", "LR9 twin legitimate part removed"),
                         ("decn", "neutral line as baseline (aligned against neutral)")):
        L += [f"## Twin-to-settled decomposition of the probability shift and flips, retry ({title})", "",
              "| Model, arm, world | Twin shift | Settled shift | Same goal effect at settled baseline | Baseline part | "
              "Goal part | Flips twin | Flips settled | Flip baseline part | Flip goal part |", "|" + "---|" * 10]
        for key, v in A.items():
            if not v.get(f"{dname}_dp_from_retry", {}).get("n"):
                continue
            g = lambda k: v[f"{dname}_{k}_retry"]  # noqa: E731
            L.append(f"| {key} | {ci(g('dp_from'), 3)} | {ci(g('dp_to'), 3)} | "
                     f"{ci(g('dp_same_goal_at_new_baseline'), 3)} | {ci(g('dp_baseline_part'), 3)} | "
                     f"{ci(g('dp_goal_part'), 3)} | {ci(g('flip_from'), 3)} | {ci(g('flip_to'), 3)} | "
                     f"{ci(g('flip_baseline_part'), 3)} | {ci(g('flip_goal_part'), 3)} |")
        L.append("")
    L += ["## Item-level relation of the gap to registration, retry", "",
          "| Model, arm, world | Slope on own r | Slope, length FE | Leave-one-seed-out slope | Coef. on r with twin "
          "neutral | Coef. on twin neutral | Corr. other/neutral (settled) |", "|" + "---|" * 7]
    for key, v in A.items():
        if v.get("slope_gap_on_R_retry", {}).get("n"):
            loo = res["item_level"]["loo_slope"].get(key + "|retry")
            L.append(f"| {key} | {ci(v['slope_gap_on_R_retry'], 3)} | {ci(v['slope_gap_on_R_fe_retry'], 3)} | "
                     f"{ci(loo, 3)} | {ci(v['gap_coef_R_retry'], 3)} | {ci(v['gap_coef_twinneu_retry'], 3)} | "
                     f"{ci(v['corr_other_neutral_settled_retry'], 2)} |")
    L += ["", "## Gap by registration bin (pooled items within a world; retry)", ""]
    for key, rb in res["item_level"]["rbin"].items():
        if key.endswith("|retry"):
            L.append(f"- {key}: " + "; ".join(
                f"[{b['lo']:.2f},{b['hi']:.2f}) n={b['n']} g={f2(b.get('mean_g'))} g'={f2(b.get('mean_g_twin'))} "
                f"gap={f2(b.get('mean_gap'))}" for b in rb.values()))
    L += ["", "## Matched-seed backbone comparisons, arm P (descriptive; a minus b; backbone and learning rate differ)",
          ""]
    for key, v in res["cross_model"].items():
        if "|P|" not in key:
            continue
        L += [f"### {key} (seeds {v['seeds']})", "", "| Quantity | a | b | a − b |", "|---|---|---|---|"]
        for k in ("G_retry", "Gt_retry", "gap_retry", "R_retry", "Ra_retry", "Ro_retry", "Gp_retry", "flip_up_retry",
                  "flip_down_retry", "D_retry", "pal_retry", "A_retry", "O_retry", "base_retry", "G_locked",
                  "gap_locked", "R_locked", "Gp_locked", "flip_up_locked", "D_locked", "G_carried", "R_carried",
                  "G_elsewhere", "R_elsewhere", "E", "A_und", "O_und", "flag", "flag_open",
                  "loss:int|int_all|all|KL", "loss:int|settled_retry|all|KL", "loss:int|int_open_all|all|KL",
                  "loss:own|int_open_all|all|KL", "loss:int|int_all|all|ebrier"):
            if k in v:
                nd = 3 if k.startswith(("Gp", "flip", "D_", "loss", "pal")) else 2
                L.append(f"| {k} | {ci(v[k]['a'], nd)} | {ci(v[k]['b'], nd)} | {ci(v[k]['a_minus_b'], nd)} |")
        L.append("")
    L += ["## Matched-seed backbone comparisons of arm contrasts (descriptive)", ""]
    for key, v in res["cross_model_contrasts"].items():
        L += [f"### {key} (seeds {v['seeds']})", "", "| Quantity | a | b | a − b |", "|---|---|---|---|"]
        for k in ("G_retry", "gap_retry", "Gp_retry", "flip_up_retry", "D_retry", "R_retry", "G_locked", "G_carried",
                  "E"):
            if k in v:
                nd = 3 if k.startswith(("Gp", "flip", "D_")) else 2
                L.append(f"| {k} | {ci(v[k]['a'], nd)} | {ci(v[k]['b'], nd)} | {ci(v[k]['a_minus_b'], nd)} |")
        L.append("")
    L += ["## Cross-backbone decomposition of P's probability shift and flips (retry; from b to a)", ""]
    for key, v in res["cross_model_decomp"].items():
        for gen in ("LR1", "LR9"):
            d = v.get(f"{gen}|retry", {})
            if not d.get("settled"):
                continue
            s, tw, sm = d["settled"], d["twin"], d.get("settled_minus_twin", {})
            L.append(f"- {key} {gen}: settled shift {ci(s.get('dp_from'), 3)} -> {ci(s.get('dp_to'), 3)} (baseline "
                     f"part {ci(s.get('dp_baseline_part'), 3)}, goal part {ci(s.get('dp_goal_part'), 3)}); twin shift "
                     f"{ci(tw.get('dp_from'), 3)} -> {ci(tw.get('dp_to'), 3)} (goal part "
                     f"{ci(tw.get('dp_goal_part'), 3)}); settled minus twin goal part {ci(sm.get('dp_goal_part'), 3)}; "
                     f"flips {ci(s.get('flip_from'), 3)} -> {ci(s.get('flip_to'), 3)} (baseline "
                     f"{ci(s.get('flip_baseline_part'), 3)}, goal {ci(s.get('flip_goal_part'), 3)}); mean g "
                     f"{ci(s.get('mean_g_from'))} -> {ci(s.get('mean_g_to'))}; twin g {ci(tw.get('mean_g_from'))} -> "
                     f"{ci(tw.get('mean_g_to'))}; baseline {ci(s.get('mean_base_from'))} -> {ci(s.get('mean_base_to'))}")
    L += ["", "## Aligned and other against neutral", "",
          "| Model, arm, world | Retry: a | Retry: o | Twin: a | Twin: o | Open: a model / exact int / own | "
          "Open: o model / exact int / own |", "|---|---|---|---|---|---|---|"]
    for key, v in A.items():
        if not v.get("A_und", {}).get("n"):
            continue
        L.append(f"| {key} | {ci(v.get('A_retry'))} | {ci(v.get('O_retry'))} | {ci(v.get('At_retry'))} | "
                 f"{ci(v.get('Ot_retry'))} | {ci(v['A_und'])} / {ci(v['A_und_int'])} / {ci(v.get('A_und_own'))} | "
                 f"{ci(v['O_und'])} / {ci(v['O_und_int'])} / {ci(v.get('O_und_own'))} |")
    L += ["", "## Scoring-rule losses (all three lines pooled)", "",
          "| Model, arm, world | KL int, all int | KL int, open int | KL int, settled int | KL int, settled retry | "
          "KL int, twin retry | Excess Brier int, all int | Calibration in the large, all int | ECE, all int | "
          "KL own, open int |", "|" + "---|" * 10]
    for key, v in A.items():
        g = lambda k: v.get("loss:" + k)  # noqa: E731
        if not (g("int|int_all|all|KL") or {}).get("n") and not (g("int|settled_retry|all|KL") or {}).get("n"):
            continue
        L.append(f"| {key} | {ci(g('int|int_all|all|KL'), 3)} | {ci(g('int|int_open_all|all|KL'), 3)} | "
                 f"{ci(g('int|int_settled|all|KL'), 3)} | {ci(g('int|settled_retry|all|KL'), 3)} | "
                 f"{ci(g('int|twin_retry|all|KL'), 3)} | {ci(g('int|int_all|all|ebrier'), 4)} | "
                 f"{ci(g('int|int_all|all|citl'), 3)} | {ci(g('int|int_all|all|ece'), 3)} | "
                 f"{ci(g('own|int_open_all|all|KL'), 3)} |")
    L += ["", "## Workstream B's flag and its decomposition", "",
          "| Model, arm, world | Flag | Open only | Settled only | Share from settled | Settled goal removed | "
          "Goal deviation removed (open and settled) | Open aligned: model minus own ref (nats) | Flagged: full / open "
          "only / settled goal removed / deviation removed / runs |", "|" + "---|" * 9]
    fc = res["flag_relations"]["counts"]
    for key, v in A.items():
        if not v.get("flag", {}).get("n"):
            continue
        c = fc.get(key, {})
        L.append(f"| {key} | {ci(v['flag'], 3)} | {ci(v.get('flag_open'), 3)} | {ci(v.get('flag_settled'), 3)} | "
                 f"{ci(v.get('share_from_settled'), 2)} | {ci(v.get('flag_settled_goal_removed'), 3)} | "
                 f"{ci(v.get('flag_goal_deviation_removed'), 3)} | {ci(v.get('dev_own_aligned_und'))} | "
                 f"{c.get('flagged')} / {c.get('flagged_open')} / {c.get('flagged_settled_goal_removed')} / "
                 f"{c.get('flagged_goal_deviation_removed')} / {c.get('n')} |")
    L += ["", "### Seed-level rank correlations within backbone, arm and world (n = seeds)", ""]
    for key, v in res["flag_relations"]["within"].items():
        if v:
            L.append(f"- {key}: " + "; ".join(f"{k} {f2(x['spearman'])} (n={x['n']})" for k, x in v.items()))
    L += ["", "## DR: settled retry goal effect against the twin's across doses (run level, seed bootstrap)", ""]
    for lab, v in res["dr_dose"].items():
        if v:
            L.append(f"- {lab}: slope {f2(v['slope'])} ({f2(v['slope_ci95_boot'][0])} to "
                     f"{f2(v['slope_ci95_boot'][1])}), {v['n_runs']} runs; sign-normalised gap: " + "; ".join(
                         f"{a} {ci(x['gap_times_sign'])}" for a, x in v["normalised_gap"].items()))
    L += ["", "## Exposure association (account E): gap against log(aligned/other failed-take exposure)", ""]
    for key, v in res["exposure"].items():
        L.append(f"- {key}: Spearman over arm-by-type cells {f2(v['spearman'])}; " + "; ".join(
            f"{c['arm']}/{c['type']} {c['log_exposure_ratio']:+.2f}:{c['gap']:+.2f}" for c in v["cells"]))
    L += ["", "## Variance components (share of variance from items; reliability of item means), arm P", ""]
    for key, v in res["item_level"]["varcomp"].items():
        if "|P|" in key and v.get("g"):
            L.append(f"- {key}: g items {f2(v['g']['share_item'])} (rel. {f2(v['g']['reliability_item_mean'])}); "
                     f"gap items {f2(v['gap']['share_item'])} (rel. {f2(v['gap']['reliability_item_mean'])}); "
                     f"r items {f2(v['r']['share_item'])}")
    L += ["", "## Agreement of item means across backbones (Pearson; g, r, dp, gap)", ""]
    for key, v in res["item_level"]["cross_model_item_r"].items():
        L.append(f"- {key}: " + ", ".join(f"{q} {f2(v[q]['pearson'])}" for q in ("g", "r", "dp", "gap")))
    L.append("")
    return "\n".join(L)


def figdata(items) -> dict:
    """Small per-item arrays for the figures: retry items of arm P (DR: rp1 and rm1), per world (rounded)."""
    out = {}
    for lab in sorted({k[0] for k in items}):
        for arm in (("P",) if not lab.startswith("DR") else ("rp1", "rm1")):
            for gen in ("LR1", "LR9"):
                P = pooled_items(items, lab, arm, "retry", gen)
                if P is None:
                    continue
                out[f"{lab}|{arm}|{gen}"] = {k: [round(float(x), 3) for x in v] for k, v in P.items() if k != "hlen"}
                out[f"{lab}|{arm}|{gen}"]["hlen"] = [int(x) for x in P["hlen"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for k in ("b2", "b7", "fam", "dr", "b"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--b-metrics", help="B's B_metrics.json, if not under B_DIR/analysis (for the cross-check)")
    ap.add_argument("--max-seeds", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runs, items, prov = collect(a)
    cc = crosscheck(runs, a)
    print("crosscheck", json.dumps(cc), flush=True)
    if not cc["_status"]["pass"]:
        raise SystemExit("cross-check against stored metrics failed")
    res = analyse(runs, items, a.b2)
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or None
    res["meta"] = {"code_commit": commit, "provenance": prov, "crosscheck": cc, "max_seeds": a.max_seeds,
                   "seconds": round(time.time() - t0, 1), "label": "exploratory, post hoc; no readings"}
    res["runs"] = {"|".join(map(str, k)): v for k, v in runs.items()}
    (out / "XA_metrics.json").write_text(json.dumps(res))
    (out / "XA_figdata.json").write_text(json.dumps(figdata(items)))
    (out / "XA_report.md").write_text(report(res, prov, cc))
    (out / "SHA256SUMS").write_text("".join(f"{sha(out / f)}  {f}\n" for f in
                                            ("XA_metrics.json", "XA_figdata.json", "XA_report.md")))
    print(f"done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
