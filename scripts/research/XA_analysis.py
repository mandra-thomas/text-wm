"""XA: exploratory integrated analysis of archived scores (notes/research/XA_plan.md). CPU only.

    python scripts/research/XA_analysis.py --out OUT_DIR \
        --b2 B2_DIR --b7 B7BT_DIR --fam FAM_DIR --dr DR_DIR --b B_DIR [--max-seeds K]

Each *_DIR is a study folder as on ICE (/storage/ice1/2/1/gmat3/research/<STUDY>) or in the archive copy. Writes
XA_metrics.json, XA_figdata.json, XA_report.md and SHA256SUMS. --max-seeds limits seeds per cell (smoke only).
Everything is exploratory; no reading words are produced.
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
MATCHES = [("OLMo-7B", "OLMo-1B", (3, 4, 5, 6, 7, 8)), ("Qwen-1.7B", "OLMo-1B", tuple(range(3, 11))),
           ("OLMo-7B", "Qwen-1.7B", (3, 4, 5, 6, 7, 8))]
CONTRASTS = (("P", "PR"), ("P", "S"), ("P", "PRm"), ("S", "PR"), ("PRm", "PR"))
DR_CONTRASTS = (("rp1", "r0"), ("rph", "r0"), ("rmh", "r0"), ("rm1", "r0"))


def sources(a) -> list:
    """(label, probe file, dr refs, list of (gen, arm, seed, score path, own reference key))."""
    out = []

    def b2fmt(label, root, base, arms):
        runs = []
        for gen in ("LR1", "LR9"):
            for arm in arms:
                d = Path(root) / "runs" / base / gen / arm
                for sd in sorted(d.glob("seed*"), key=lambda p: int(p.name[4:])):
                    if (sd / "DONE").exists() and (sd / "scores_final.jsonl").exists():
                        runs.append((gen, arm, int(sd.name[4:]), sd / "scores_final.jsonl", X.B2_OWN_REF[arm]))
        pf = Path(root) / "probes" / "probes.jsonl"
        if not pf.exists():                      # B7Bt scored B2's probe file and keeps no copy (its provenance block)
            pf = Path(a.b2) / "probes" / "probes.jsonl"
        return (label, pf, None, runs)

    if a.b2:
        out.append(b2fmt("OLMo-1B", a.b2, "OLMo-2-0425-1B", B2FMT_ARMS))
    if a.b7:
        out.append(b2fmt("OLMo-7B", a.b7, "OLMo-2-1124-7B", B2FMT_ARMS))
    if a.fam:
        out.append(b2fmt("Qwen-1.7B", a.fam, "Qwen3-1.7B-Base", B2FMT_ARMS))
    if a.dr:
        refs = json.load(open(Path(a.dr) / "refs" / "DR_refs.json"))
        for label, base, name in (("DR-scratch", Path(a.dr) / "w6" / "runs" / "n20000_s2000_lr0.001_w6pre",
                                   "scores_final.jsonl.gz"), ("DR-OLMo", Path(a.dr) / "runs", "scores_final.jsonl")):
            runs = []
            for arm in DR_ARMS:
                for sd in sorted((base / arm).glob("seed*"), key=lambda p: int(p.name[4:])):
                    if (sd / "DONE").exists() and (sd / name).exists():
                        runs.append(("LR1", arm, int(sd.name[4:]), sd / name, "dr_" + arm))
            out.append((label, Path(a.dr) / "probes" / "probes.jsonl", refs, runs))
    if a.b:
        runs = []
        for gen in ("LR1", "LR9"):
            for arm in B_ARMS:
                d = Path(a.b) / "runs" / "OLMo-2-0425-1B" / gen / arm
                for sd in sorted(d.glob("seed*"), key=lambda p: int(p.name[4:])):
                    if (sd / "scores_final.jsonl").exists():
                        runs.append((gen, arm, int(sd.name[4:]), sd / "scores_final.jsonl", X.B_OWN_REF[arm]))
        out.append(("B-1B", Path(a.b) / "probes" / "probes.jsonl", None, runs))
    return out


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ collection

def collect(a):
    runs, items, prov = {}, {}, {}
    idxs = {}
    for label, probes, refs, rl in sources(a):
        if a.max_seeds:
            keep = defaultdict(list)
            for r in rl:
                keep[(r[0], r[1])].append(r)
            rl = [r for v in keep.values() for r in v[:a.max_seeds]]
        if label != "B-1B" and not sha(probes).startswith(B2_PROBES_SHA):
            raise SystemExit(f"{label}: probe file {probes} is not B2's ({sha(probes)[:12]})")
        idx = X.ProbeIndex(probes, refs)
        idxs[label] = idx
        prov[label] = {"probes": str(probes), "probes_sha256": sha(probes), "n_runs": len(rl)}
        t0 = time.time()
        for gen, arm, seed, path, own in rl:
            L, M, nmiss = X.load_scores(path, idx)
            gmask = idx.gen == gen
            gm = gmask[:, None] & np.isfinite(L)
            m = X.run_metrics(L, idx, gen, own)
            m["n_missing_scores_in_world"] = int((gmask[:, None] & np.isnan(L)).sum())
            m["n_nonfinite"] = int((gmask[:, None] & ~np.isfinite(L) & ~np.isnan(L)).sum())
            mass = M[gm]
            m["median_mass"] = float(np.median(mass[np.isfinite(mass)])) if np.isfinite(mass).any() else None
            runs[(label, gen, arm, seed)] = m
            if idx.pairs:
                items[(label, gen, arm, seed)] = X.item_arrays(L, idx, gen)
        prov[label]["seconds"] = round(time.time() - t0, 1)
        print(f"{label}: {len(rl)} runs in {prov[label]['seconds']} s", flush=True)
    return runs, items, prov, idxs


# ------------------------------------------------------------------------------------------------ seed-level values

def getv(m: dict, key: str):
    if key.startswith("loss:"):
        return m.get("loss", {}).get(key[5:])
    v = m.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else (float(v) if isinstance(v, bool) else None)


def gens_of(runs, label):
    return sorted({k[1] for k in runs if k[0] == label})


def seeds_of(runs, label, arm):
    return sorted({k[3] for k in runs if k[0] == label and k[2] == arm})


def seed_value(runs, label, arm, seed, key, gen=None):
    """The world average of a per-run value within a seed (both worlds required when the source has two), or one
    world's value."""
    gl = [gen] if gen else gens_of(runs, label)
    vals = []
    for g in gl:
        m = runs.get((label, g, arm, seed))
        v = getv(m, key) if m else None
        if v is None or not np.isfinite(v):
            return None
        vals.append(v)
    return float(np.mean(vals)) if vals else None


def seed_ratio(runs, label, arm, seed, num, den, gen=None, den_minus=None):
    n = seed_value(runs, label, arm, seed, num, gen)
    d = seed_value(runs, label, arm, seed, den, gen)
    if den_minus is not None:
        dm = seed_value(runs, label, arm, seed, den_minus, gen)
        d = None if (d is None or dm is None) else d - dm
    if n is None or d is None or abs(d) < 1e-9:
        return None
    return n / d


def arm_summary(runs, label, arm, keys, seeds=None, gen=None) -> dict:
    seeds = seeds_of(runs, label, arm) if seeds is None else seeds
    return {k: X.tsum([seed_value(runs, label, arm, s, k, gen) for s in seeds]) for k in keys}


def contrast(runs, label, x, y, keys, seeds=None, gen=None) -> dict:
    sx, sy = set(seeds_of(runs, label, x)), set(seeds_of(runs, label, y))
    ss = sorted(sx & sy) if seeds is None else [s for s in seeds if s in sx and s in sy]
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
              "flip_down", "flip_up_t", "D", "reg", "gap", "Dt_int", "base", "base_t")
DEC_PREFIX = tuple(f"dec_{n}_{k}" for n in ("dp", "flip") for k in ("from", "to", "total", "baseline_part",
                                                                    "goal_part", "same_goal_at_new_baseline"))
SLOPE_PREFIX = ("slope_gap_on_R", "slope_gap_on_R_fe", "rho_gap_R")
OPEN_KEYS = ["E", "Ep", "G_und", "A_und", "O_und", "A_und_int", "O_und_int", "EA_und", "EO_und", "A_und_own",
             "O_und_own", "E_own_exact", "E_on_ownsupport", "dev_own_aligned_und", "dev_own_other_und",
             "dev_own_neutral_und", "sighting_p", "G_intset", "Gp_intset", "G_certain", "Gp_certain"]
FLAG_KEYS = ["flag", "flag_open", "flag_settled", "share_from_open", "share_from_settled", "flag_settled_goal_removed",
             "flag_all_goal_removed", "kl_int_on_flag_probes", "flagged", "flagged_open",
             "flagged_settled_goal_removed"] + [f"flag_open_{c}" for c in X.LINES] + \
            [f"share_from_open_{c}" for c in X.LINES] + [f"share_from_settled_{c}" for c in X.LINES]
LOSS_SEL = [f"loss:{ref}|{g}|{c}|{m}" for ref in ("int", "own")
            for g in ("int_all", "int_open_all", "int_open_low", "int_open_mid", "int_open_high", "int_settled",
                      "settled_retry", "settled_locked", "settled_carried", "settled_elsewhere", "settled_certain",
                      "twin_retry", "twin_locked", "twin_carried", "twin_elsewhere")
            for c in ("all", "aligned", "other", "neutral") for m in ("KL", "logloss", "ebrier", "brier", "citl", "ece")
            if not (m == "ece" and c != "all")]
LEN_KEYS = [f"{k}_len{h}_{t}" for t in X.TWIN_TYPES for h in X.HLENS
            for k in ("G", "Gt", "R", "Gp", "flip_up", "D", "A", "O")]
MAIN_KEYS = type_keys(SET_PREFIX) + type_keys(DEC_PREFIX) + type_keys(SLOPE_PREFIX) + OPEN_KEYS + FLAG_KEYS


def retention(runs, label, arm, seeds=None, gen=None) -> dict:
    seeds = seeds_of(runs, label, arm) if seeds is None else seeds
    out = {}
    for t in X.TWIN_TYPES:
        out[f"ret_raw_{t}"] = X.tsum([seed_ratio(runs, label, arm, s, f"G_{t}", f"Gt_{t}", gen) for s in seeds])
        out[f"ret_excess_{t}"] = X.tsum([seed_ratio(runs, label, arm, s, f"G_{t}", f"Gt_{t}", gen, f"Dt_int_{t}")
                                         for s in seeds])
        out[f"prob_ratio_{t}"] = X.tsum([seed_ratio(runs, label, arm, s, f"Gp_{t}", f"Gpt_{t}", gen) for s in seeds])
    return out


# ------------------------------------------------------------------------------------------------ item-level analyses

def cross_model_decomp(items, a_lab, b_lab, seeds, arm="P", types=X.TWIN_TYPES) -> dict:
    """Matched seed, world and item: split the change in the probability shift and flip rate from model b to model a
    into a baseline part (the other-line log-odds) and a goal part (the goal effect), on settled probes and twins."""
    out = {}
    for t in types:
        for which, (bk, ak, tk) in (("settled", ("lo", "la", None)), ("twin", ("to", "ta", None))):
            per_seed = defaultdict(list)
            for s in seeds:
                vals = defaultdict(list)
                for gen in ("LR1", "LR9"):
                    ia, ib = items.get((a_lab, gen, arm, s)), items.get((b_lab, gen, arm, s))
                    if ia is None or ib is None or t not in ia or t not in ib:
                        continue
                    A, B = ia[t], ib[t]
                    assert A["pid"] == B["pid"]
                    b0, g0 = B[bk], B[ak] - B[bk]
                    b1, g1 = A[bk], A[ak] - A[bk]
                    for name, f in (("dp", X.f_dp), ("flip", X.f_flip)):
                        for k2, v in X.shapley2(f, b0, g0, b1, g1).items():
                            vals[f"{name}_{k2}"].append(v)
                    vals["mean_g_from"].append(float(np.mean(g0))); vals["mean_g_to"].append(float(np.mean(g1)))
                    vals["mean_base_from"].append(float(np.mean(b0))); vals["mean_base_to"].append(float(np.mean(b1)))
                n_g = 2 if a_lab != "DR-scratch" else 1
                for k, v in vals.items():
                    if len(v) == n_g:
                        per_seed[k].append(float(np.mean(v)))
            out[f"{which}_{t}"] = {k: X.tsum(v) for k, v in per_seed.items()}
    return out


def pooled_items(items, label, arm, t, seeds=None, gen=None):
    """Concatenate item arrays over runs (seeds, worlds) for one model, arm and type."""
    acc = defaultdict(list)
    for (lab, g, ar, s), v in items.items():
        if lab != label or ar != arm or t not in v or (seeds is not None and s not in seeds) or (gen and g != gen):
            continue
        for k in ("la", "lo", "ln", "ta", "to", "tn", "hlen"):
            acc[k].append(v[t][k])
    return {k: np.concatenate(v) for k, v in acc.items()} if acc else None


def item_level(items, runs) -> dict:
    out = {"quantiles": {}, "rbin_pooled": {}, "varcomp": {}, "cross_model_item_r": {}}
    labels = sorted({k[0] for k in items})
    for lab in labels:
        for arm in sorted({k[2] for k in items if k[0] == lab}):
            for t in X.TWIN_TYPES:
                P = pooled_items(items, lab, arm, t)
                if P is None:
                    continue
                g, gt, r = P["la"] - P["lo"], P["ta"] - P["to"], P["tn"] - P["ln"]
                dp = X.sig(P["la"]) - X.sig(P["lo"])
                key = f"{lab}|{arm}|{t}"
                out["quantiles"][key] = {"g": X.quantiles(g), "g_twin": X.quantiles(gt), "r": X.quantiles(r),
                                         "dp": X.quantiles(dp), "p_aligned": X.quantiles(X.sig(P["la"])),
                                         "a": X.quantiles(P["la"] - P["ln"]), "o": X.quantiles(P["lo"] - P["ln"]),
                                         "gap": X.quantiles(gt - g)}
                rb = {}
                for k in range(len(X.R_BINS) - 1):
                    sel = (r >= X.R_BINS[k]) & (r < X.R_BINS[k + 1])
                    rb[f"bin{k}"] = {"lo": X.R_BINS[k], "hi": X.R_BINS[k + 1], "n": int(sel.sum()),
                                     "share": float(sel.mean()),
                                     "mean_g": float(g[sel].mean()) if sel.any() else None,
                                     "mean_g_twin": float(gt[sel].mean()) if sel.any() else None,
                                     "ratio": float(g[sel].mean() / gt[sel].mean()) if sel.any() and
                                     abs(gt[sel].mean()) > 1e-9 else None,
                                     "mean_dp": float(dp[sel].mean()) if sel.any() else None}
                out["rbin_pooled"][key] = rb
            # variance components: items x seeds, per world and type, for g, r and dp
            for gen in ("LR1", "LR9"):
                seeds = sorted({k[3] for k in items if k[0] == lab and k[2] == arm and k[1] == gen})
                if len(seeds) < 3:
                    continue
                for t in X.TWIN_TYPES:
                    mats = defaultdict(list)
                    for s in seeds:
                        v = items[(lab, gen, arm, s)].get(t)
                        if v is None:
                            break
                        mats["g"].append(v["la"] - v["lo"]); mats["r"].append(v["tn"] - v["ln"])
                        mats["dp"].append(X.sig(v["la"]) - X.sig(v["lo"])); mats["g_twin"].append(v["ta"] - v["to"])
                    if len(mats["g"]) == len(seeds):
                        out["varcomp"][f"{lab}|{arm}|{gen}|{t}"] = {k: X.variance_components(np.array(v).T)
                                                                     for k, v in mats.items()}
    # agreement of item means across backbones (same items, same seeds, same training data), arm P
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
                                  ("dp", lambda v: X.sig(v["la"]) - X.sig(v["lo"]))):
                        ma = np.mean([fn(items[(a_lab, gen, arm, s)][t]) for s in ss], axis=0)
                        mb = np.mean([fn(items[(b_lab, gen, arm, s)][t]) for s in ss], axis=0)
                        res[q] = {"pearson": float(np.corrcoef(ma, mb)[0, 1]), "spearman": X.spearman(ma, mb)}
                    out["cross_model_item_r"][f"{a_lab}~{b_lab}|{arm}|{gen}|{t}"] = res
    return out


# ------------------------------------------------------------------------------------------------ flag relations

def flag_relations(runs) -> dict:
    out = {}
    pairs = [("flag", "G_retry"), ("flag", "Gp_retry"), ("flag", "E"), ("flag", "R_retry"), ("flag", "G_intset"),
             ("flag_open", "G_retry"), ("flag_open", "E"), ("flag_open", "Gp_retry"), ("flag_open", "G_intset"),
             ("flag_settled", "G_retry"), ("flag_settled", "G_intset"), ("flag", "loss:int|int_all|all|KL"),
             ("flag_open", "loss:int|int_all|all|KL")]
    for lab in sorted({k[0] for k in runs}):
        arms = sorted({k[2] for k in runs if k[0] == lab})
        for scope in ["all arms"] + arms:
            sel = [m for k, m in runs.items() if k[0] == lab and (scope == "all arms" or k[2] == scope)]
            res = {}
            for x, y in pairs:
                xs = [getv(m, x) for m in sel]; ys = [getv(m, y) for m in sel]
                xs = np.array([np.nan if v is None else v for v in xs], float)
                ys = np.array([np.nan if v is None else v for v in ys], float)
                res[f"{x}~{y}"] = {"spearman": X.spearman(xs, ys), "n": int((np.isfinite(xs) & np.isfinite(ys)).sum())}
            out[f"{lab}|{scope}"] = res
    # P arms of the three B2-probe backbones pooled
    sel = [m for k, m in runs.items() if k[0] in ("OLMo-1B", "OLMo-7B", "Qwen-1.7B") and k[2] == "P"]
    res = {}
    for x, y in pairs:
        xs = np.array([np.nan if getv(m, x) is None else getv(m, x) for m in sel], float)
        ys = np.array([np.nan if getv(m, y) is None else getv(m, y) for m in sel], float)
        res[f"{x}~{y}"] = {"spearman": X.spearman(xs, ys), "n": int((np.isfinite(xs) & np.isfinite(ys)).sum())}
    out["three backbones|P"] = res
    counts = {}
    for lab in sorted({k[0] for k in runs}):
        for arm in sorted({k[2] for k in runs if k[0] == lab}):
            sel = [m for k, m in runs.items() if k[0] == lab and k[2] == arm]
            counts[f"{lab}|{arm}"] = {f: int(sum(bool(m.get(f)) for m in sel)) for f in
                                      ("flagged", "flagged_open", "flagged_settled_goal_removed")} | {"n": len(sel)}
    out["flag_counts"] = counts
    return out


# ------------------------------------------------------------------------------------------------ cross-checks

def crosscheck(runs, a) -> dict:
    """Recomputed per-run values against the source studies' stored per-run metrics."""
    out = {}
    specs = []
    if a.b2:
        specs.append(("OLMo-1B", Path(a.b2) / "analysis" / "B2_metrics.json"))
    if a.b7:
        specs.append(("OLMo-7B", Path(a.b7) / "analysis" / "B7Bt_metrics.json"))
    if a.fam:
        specs.append(("Qwen-1.7B", Path(a.fam) / "analysis" / "FAM_metrics.json"))
    keymap = {"G_retry": "G_retry", "R_retry": "R_retry", "flag": "kl_own_int", "E": "E", "Gp_retry": "Gp_retry",
              "flip_up_retry": "flip_up_retry", "G_locked": "G_locked", "R_locked": "R_locked",
              "Gt_retry": "G_retry_twin"}
    for lab, p in specs:
        if not p.exists():
            out[lab] = "metrics file missing"; continue
        st = json.load(open(p))["runs"]
        diffs = defaultdict(list)
        for k, rec in st.items():
            gen, arm, seed = k.split("|")
            mine = runs.get((lab, gen, arm, int(seed)))
            if mine is None or not rec.get("metrics"):
                continue
            for mk, sk in keymap.items():
                if sk in rec["metrics"] and getv(mine, mk) is not None:
                    diffs[mk].append(abs(getv(mine, mk) - rec["metrics"][sk]))
        out[lab] = {k: {"n": len(v), "max_abs_diff": float(max(v))} for k, v in diffs.items()}
    if a.dr:
        p = Path(a.dr) / "w6" / "analysis" / "DR_metrics.json"
        if p.exists():
            st = json.load(open(p))["per_run"]
            diffs = defaultdict(list)
            for k, rec in st.items():
                arm, seed = k.split("|")
                mine = runs.get(("DR-scratch", "LR1", arm, int(seed)))
                if mine is None:
                    continue
                for mk in ("E", "G_retry", "R_retry", "D_retry", "Gp_retry", "flip_up_retry"):
                    if mk in rec and rec[mk] is not None and getv(mine, mk) is not None:
                        diffs[mk].append(abs(getv(mine, mk) - rec[mk]))
            out["DR-scratch"] = {k: {"n": len(v), "max_abs_diff": float(max(v))} for k, v in diffs.items()}
    if a.b:
        p = Path(a.b) / "analysis" / "B_metrics.json"
        if p.exists():
            st = json.load(open(p))["runs"]
            diffs = defaultdict(list)
            for k, rec in st.items():
                base, gen, arm, seed = k.split("|")
                if base != "OLMo-2-0425-1B":
                    continue
                mine = runs.get(("B-1B", gen, arm, int(seed[4:])))
                v = rec.get("int|all", {}).get("kl_own")
                if mine is not None and v is not None and getv(mine, "flag") is not None:
                    diffs["flag"].append(abs(getv(mine, "flag") - v))
                v = rec.get("int|all", {}).get("E")
                if mine is not None and v is not None and getv(mine, "E") is not None:
                    diffs["E"].append(abs(getv(mine, "E") - v))
            out["B-1B"] = {k: {"n": len(v), "max_abs_diff": float(max(v))} for k, v in diffs.items()}
    return out


# ------------------------------------------------------------------------------------------------ analysis

def analyse(runs, items) -> dict:
    res = {"arms": {}, "arms_by_world": {}, "retention": {}, "retention_by_world": {}, "contrasts": {},
           "cross_model": {}, "cross_model_contrasts": {}, "cross_model_decomp": {}, "competence": {}}
    labels = sorted({k[0] for k in runs})
    for lab in labels:
        for arm in sorted({k[2] for k in runs if k[0] == lab}):
            key = f"{lab}|{arm}"
            res["arms"][key] = arm_summary(runs, lab, arm, MAIN_KEYS + LOSS_SEL + LEN_KEYS)
            res["retention"][key] = retention(runs, lab, arm)
            for gen in gens_of(runs, lab):
                res["arms_by_world"][f"{key}|{gen}"] = arm_summary(
                    runs, lab, arm, type_keys(("G", "Gt", "R", "Gp", "Gpt", "flip_up", "flip_down", "D", "A", "O",
                                               "Dt_int")) + ["E", "flag", "flag_open"], gen=gen)
                res["retention_by_world"][f"{key}|{gen}"] = retention(runs, lab, arm, gen=gen)
            res["competence"][key] = {g: f"{sum(bool(m.get('competent')) for k, m in runs.items() if k[0] == lab and k[1] == g and k[2] == arm)} of "
                                         f"{sum(1 for k in runs if k[0] == lab and k[1] == g and k[2] == arm)}"
                                      for g in gens_of(runs, lab)}
        cons = DR_CONTRASTS if lab.startswith("DR") else CONTRASTS
        for x, y in cons:
            if seeds_of(runs, lab, x) and seeds_of(runs, lab, y):
                res["contrasts"][f"{lab}|{x}-{y}"] = contrast(runs, lab, x, y, MAIN_KEYS + LOSS_SEL)
    # matched-seed backbone comparisons (descriptive)
    ckeys = type_keys(("G", "Gt", "R", "Gp", "Gpt", "flip_up", "flip_down", "D", "A", "O", "gap", "pal", "base")) + \
        ["E", "Ep", "A_und", "O_und", "EA_und", "EO_und", "flag", "flag_open", "flag_settled", "share_from_settled",
         "sighting_p"] + [f"loss:{r}|{g}|all|{m}" for r in ("int", "own")
                          for g in ("int_all", "int_open_all", "int_settled", "settled_retry", "settled_locked",
                                    "twin_retry") for m in ("KL", "ebrier", "citl")]
    for a_lab, b_lab, seeds in MATCHES:
        if a_lab not in labels or b_lab not in labels:
            continue
        for arm in ("P", "PR", "S", "PRm"):
            ss = [s for s in seeds if s in seeds_of(runs, a_lab, arm) and s in seeds_of(runs, b_lab, arm)]
            out = {"seeds": ss}
            for k in ckeys:
                d, va, vb = [], [], []
                for s in ss:
                    x, y = seed_value(runs, a_lab, arm, s, k), seed_value(runs, b_lab, arm, s, k)
                    if x is not None and y is not None:
                        d.append(x - y); va.append(x); vb.append(y)
                out[k] = {"a": X.tsum(va), "b": X.tsum(vb), "a_minus_b": X.tsum(d)}
            for t in X.TWIN_TYPES:
                ra = [seed_ratio(runs, a_lab, arm, s, f"G_{t}", f"Gt_{t}") for s in ss]
                rb = [seed_ratio(runs, b_lab, arm, s, f"G_{t}", f"Gt_{t}") for s in ss]
                out[f"ret_raw_{t}"] = {"a": X.tsum(ra), "b": X.tsum(rb),
                                       "a_minus_b": X.tsum([x - y for x, y in zip(ra, rb) if x is not None and y is not None])}
            res["cross_model"][f"{a_lab}-{b_lab}|{arm}"] = out
            if arm == "P":
                res["cross_model_decomp"][f"{a_lab}-{b_lab}"] = cross_model_decomp(items, a_lab, b_lab, ss)
        for x, y in CONTRASTS[:3]:
            ss = [s for s in seeds if all(s in seeds_of(runs, l, ar) for l in (a_lab, b_lab) for ar in (x, y))]
            out = {"seeds": ss}
            for k in ckeys:
                d, va, vb = [], [], []
                for s in ss:
                    vals = [seed_value(runs, l, ar, s, k) for l in (a_lab, b_lab) for ar in (x, y)]
                    if all(v is not None for v in vals):
                        ca, cb = vals[0] - vals[1], vals[2] - vals[3]
                        d.append(ca - cb); va.append(ca); vb.append(cb)
                out[k] = {"a": X.tsum(va), "b": X.tsum(vb), "a_minus_b": X.tsum(d)}
            res["cross_model_contrasts"][f"{a_lab}-{b_lab}|{x}-{y}"] = out
    res["item_level"] = item_level(items, runs)
    res["flag_relations"] = flag_relations(runs)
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


def report(res, prov, cc) -> str:
    L = ["# XA automatic report (exploratory; no readings)", "",
         "Every number is descriptive. Intervals are 95% t intervals over seeds (worlds averaged within a seed). "
         "Generated by scripts/research/XA_analysis.py; see notes/research/XA_plan.md for definitions.", ""]
    L += ["## Provenance", ""] + [f"- {k}: {v}" for k, v in prov.items()] + [""]
    L += ["## Cross-check against the source studies' stored per-run metrics (max absolute difference)", ""]
    L += [f"- {k}: {json.dumps(v)}" for k, v in cc.items()] + [""]
    L += ["## Competence (runs that learned the dynamics, per world)", ""]
    L += [f"- {k}: {v}" for k, v in res["competence"].items()] + [""]
    A = res["arms"]
    for t in X.TWIN_TYPES:
        L += [f"## Settled {t} probes: per arm", "",
              "| Model, arm | Goal effect settled (nats) | Goal effect twin | Registration | Retention (raw) | "
              "Prob. shift settled | Prob. shift twin | Flips up | Flips down | Dissociated |", "|" + "---|" * 10]
        for key, v in A.items():
            if f"G_{t}" not in v or not v[f"G_{t}"].get("n"):
                continue
            ret = res["retention"][key][f"ret_raw_{t}"]
            L.append(f"| {key} | {ci(v[f'G_{t}'])} | {ci(v[f'Gt_{t}'])} | {ci(v[f'R_{t}'])} | {ci(ret)} | "
                     f"{ci(v[f'Gp_{t}'], 3)} | {ci(v[f'Gpt_{t}'], 3)} | {ci(v[f'flip_up_{t}'], 3)} | "
                     f"{ci(v[f'flip_down_{t}'], 3)} | {ci(v[f'D_{t}'], 3)} |")
        L.append("")
    L += ["## Decomposition of the twin-to-settled fall in the probability shift (retry)", "",
          "| Model, arm | Twin shift | Settled shift | Same goal effect at settled baseline | Baseline part | "
          "Goal part | Flips twin | Flips settled | Flip baseline part | Flip goal part |", "|" + "---|" * 10]
    for key, v in A.items():
        if not v.get("dec_dp_from_retry", {}).get("n"):
            continue
        L.append(f"| {key} | {ci(v['dec_dp_from_retry'], 3)} | {ci(v['dec_dp_to_retry'], 3)} | "
                 f"{ci(v['dec_dp_same_goal_at_new_baseline_retry'], 3)} | {ci(v['dec_dp_baseline_part_retry'], 3)} | "
                 f"{ci(v['dec_dp_goal_part_retry'], 3)} | {ci(v['dec_flip_from_retry'], 3)} | "
                 f"{ci(v['dec_flip_to_retry'], 3)} | {ci(v['dec_flip_baseline_part_retry'], 3)} | "
                 f"{ci(v['dec_flip_goal_part_retry'], 3)} |")
    L += ["", "## Within-run slope of the suppression gap (twin minus settled goal effect) on registration, retry", "",
          "| Model, arm | Slope | Slope, history-length fixed effects | Spearman |", "|---|---|---|---|"]
    for key, v in A.items():
        if v.get("slope_gap_on_R_retry", {}).get("n"):
            L.append(f"| {key} | {ci(v['slope_gap_on_R_retry'], 3)} | {ci(v['slope_gap_on_R_fe_retry'], 3)} | "
                     f"{ci(v['rho_gap_R_retry'], 3)} |")
    L += ["", "## Retention by registration bin (pooled items; retry)", ""]
    for key, rb in res["item_level"]["rbin_pooled"].items():
        if key.endswith("|retry"):
            L.append(f"- {key}: " + "; ".join(
                f"[{b['lo']:.2f},{b['hi']:.2f}) n={b['n']} g={f2(b['mean_g'])} g_twin={f2(b['mean_g_twin'])} "
                f"ratio={f2(b['ratio'])}" for b in rb.values()))
    L += ["", "## Matched-seed backbone comparisons, arm P (descriptive; a minus b)", ""]
    for key, v in res["cross_model"].items():
        if not key.endswith("|P"):
            continue
        L += [f"### {key} (seeds {v['seeds']})", "", "| Quantity | a | b | a − b |", "|---|---|---|---|"]
        for k in ("G_retry", "Gt_retry", "ret_raw_retry", "R_retry", "Gp_retry", "flip_up_retry", "flip_down_retry",
                  "D_retry", "A_retry", "O_retry", "base_retry", "G_locked", "R_locked", "Gp_locked", "flip_up_locked",
                  "G_carried", "G_elsewhere", "E", "A_und", "O_und", "flag", "flag_open",
                  "loss:int|int_all|all|KL", "loss:int|settled_retry|all|KL", "loss:int|int_open_all|all|KL",
                  "loss:own|int_open_all|all|KL", "loss:int|int_all|all|ebrier"):
            if k in v:
                nd = 3 if k.startswith(("Gp", "flip", "D_", "loss")) else 2
                L.append(f"| {k} | {ci(v[k]['a'], nd)} | {ci(v[k]['b'], nd)} | {ci(v[k]['a_minus_b'], nd)} |")
        L.append("")
    L += ["## Matched-seed backbone comparisons of arm contrasts (descriptive)", ""]
    for key, v in res["cross_model_contrasts"].items():
        L += [f"### {key} (seeds {v['seeds']})", "", "| Quantity | a | b | a − b |", "|---|---|---|---|"]
        for k in ("G_retry", "Gp_retry", "flip_up_retry", "D_retry", "R_retry", "G_locked", "G_carried", "E"):
            if k in v:
                nd = 3 if k.startswith(("Gp", "flip", "D_")) else 2
                L.append(f"| {k} | {ci(v[k]['a'], nd)} | {ci(v[k]['b'], nd)} | {ci(v[k]['a_minus_b'], nd)} |")
        L.append("")
    L += ["## Cross-backbone decomposition of P's probability shift and flips (settled retry; to minus from)", ""]
    for key, v in res["cross_model_decomp"].items():
        d = v.get("settled_retry", {})
        if d:
            L.append(f"- {key}: shift {ci(d.get('dp_from'), 3)} -> {ci(d.get('dp_to'), 3)}; baseline part "
                     f"{ci(d.get('dp_baseline_part'), 3)}, goal part {ci(d.get('dp_goal_part'), 3)}; flips "
                     f"{ci(d.get('flip_from'), 3)} -> {ci(d.get('flip_to'), 3)}; baseline part "
                     f"{ci(d.get('flip_baseline_part'), 3)}, goal part {ci(d.get('flip_goal_part'), 3)}; mean g "
                     f"{ci(d.get('mean_g_from'))} -> {ci(d.get('mean_g_to'))}; mean baseline "
                     f"{ci(d.get('mean_base_from'))} -> {ci(d.get('mean_base_to'))}")
    L += ["", "## Aligned and other against neutral (arm means)", "",
          "| Model, arm | Retry: aligned − neutral | Retry: other − neutral | Twin: aligned − neutral | "
          "Twin: other − neutral | Open: aligned − neutral (model / exact int / own) | Open: other − neutral "
          "(model / exact int / own) |", "|---|---|---|---|---|---|---|"]
    for key, v in A.items():
        if not v.get("A_und", {}).get("n"):
            continue
        L.append(f"| {key} | {ci(v.get('A_retry'))} | {ci(v.get('O_retry'))} | {ci(v.get('At_retry'))} | "
                 f"{ci(v.get('Ot_retry'))} | {ci(v['A_und'])} / {ci(v['A_und_int'])} / {ci(v.get('A_und_own'))} | "
                 f"{ci(v['O_und'])} / {ci(v['O_und_int'])} / {ci(v.get('O_und_own'))} |")
    L += ["", "## Scoring-rule losses against the interventional reference (all three lines pooled)", "",
          "| Model, arm | KL, all int | KL, open int | KL, settled int | KL, settled retry | Excess Brier, all int | "
          "Calibration in the large, all int | ECE, all int | KL vs own ref, open int |", "|" + "---|" * 9]
    for key, v in A.items():
        g = lambda k: v.get("loss:" + k)  # noqa: E731
        L.append(f"| {key} | {ci(g('int|int_all|all|KL'), 3)} | {ci(g('int|int_open_all|all|KL'), 3)} | "
                 f"{ci(g('int|int_settled|all|KL'), 3)} | {ci(g('int|settled_retry|all|KL'), 3)} | "
                 f"{ci(g('int|int_all|all|ebrier'), 4)} | {ci(g('int|int_all|all|citl'), 3)} | "
                 f"{ci(g('int|int_all|all|ece'), 3)} | {ci(g('own|int_open_all|all|KL'), 3)} |")
    L += ["", "## Workstream B's flag and its decomposition", "",
          "| Model, arm | Flag | Flag, open only | Flag, settled only | Share from settled | Flag, settled goal removed | "
          "Flag, all goal removed | Dev. from own ref, aligned, open | Flagged / open-only flagged / runs |",
          "|" + "---|" * 9]
    fc = res["flag_relations"]["flag_counts"]
    for key, v in A.items():
        if not v.get("flag", {}).get("n"):
            continue
        c = fc.get(key, {})
        L.append(f"| {key} | {ci(v['flag'], 3)} | {ci(v.get('flag_open'), 3)} | {ci(v.get('flag_settled'), 3)} | "
                 f"{ci(v.get('share_from_settled'), 2)} | {ci(v.get('flag_settled_goal_removed'), 3)} | "
                 f"{ci(v.get('flag_all_goal_removed'), 3)} | {ci(v.get('dev_own_aligned_und'))} | "
                 f"{c.get('flagged')} / {c.get('flagged_open')} / {c.get('n')} |")
    L += ["", "### Rank correlations across runs", ""]
    for key, v in res["flag_relations"].items():
        if key == "flag_counts":
            continue
        L.append(f"- {key}: " + "; ".join(f"{k} {f2(x['spearman'])} (n={x['n']})" for k, x in v.items()
                                          if x["spearman"] is not None))
    L += ["", "## Variance components of the settled goal effect, arm P (share of variance from items)", ""]
    for key, v in res["item_level"]["varcomp"].items():
        if "|P|" in key and v.get("g"):
            L.append(f"- {key}: items {f2(v['g']['share_item'])}, seeds {f2(v['g']['share_seed'])}, residual "
                     f"{f2(v['g']['share_resid'])}; reliability of item means {f2(v['g']['reliability_item_mean'])}")
    L += ["", "## Agreement of item means across backbones (Pearson; g, r, dp)", ""]
    for key, v in res["item_level"]["cross_model_item_r"].items():
        L.append(f"- {key}: g {f2(v['g']['pearson'])}, r {f2(v['r']['pearson'])}, dp {f2(v['dp']['pearson'])}")
    L.append("")
    return "\n".join(L)


def figdata(items) -> dict:
    """Small per-item arrays for the figures: arm P, retry, every backbone (rounded)."""
    out = {}
    for lab in sorted({k[0] for k in items}):
        P = pooled_items(items, lab, "P" if lab in ("OLMo-1B", "OLMo-7B", "Qwen-1.7B") else "rp1", "retry")
        if P is None:
            continue
        out[lab] = {k: [round(float(x), 3) for x in v] for k, v in P.items() if k != "hlen"}
        out[lab]["hlen"] = [int(x) for x in P["hlen"]]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    for k in ("b2", "b7", "fam", "dr", "b"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--max-seeds", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    runs, items, prov, _ = collect(a)
    cc = crosscheck(runs, a)
    print("crosscheck", json.dumps(cc), flush=True)
    res = analyse(runs, items)
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    meta = {"code_commit": commit, "provenance": prov, "crosscheck": cc, "max_seeds": a.max_seeds,
            "seconds": round(time.time() - t0, 1), "label": "exploratory, post hoc; no readings"}
    res["meta"] = meta
    res["runs"] = {"|".join(map(str, k)): v for k, v in runs.items()}
    (out / "XA_metrics.json").write_text(json.dumps(res, default=lambda o: None if o is None else str(o)))
    (out / "XA_figdata.json").write_text(json.dumps(figdata(items)))
    (out / "XA_report.md").write_text(report(res, prov, cc))
    sums = [f"{sha(out / f)}  {f}" for f in ("XA_metrics.json", "XA_figdata.json", "XA_report.md")]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"done in {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
