"""DK analysis and automatic report (plan: notes/research/DK_plan.md). Post hoc and exploratory throughout.

    python scripts/research/DK_analysis.py --b2-runs B2/runs --b2-probes B2/probes/probes.jsonl --out DK/out/analysis \
        [--b2-base DK/out/base] [--w6 DK/out/w6] [--w2 DK/out/w2_curves.json] [--t0 notes/research/DK_inputs/T0_curves_metrics.json]

Reads whatever exists and prints what is missing. Writes DK_metrics.json, DK_report.md and SHA256SUMS.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.dk import metrics as M  # noqa: E402

_spec = importlib.util.spec_from_file_location("B2_analysis", Path(__file__).resolve().parent / "B2_analysis.py")
B2A = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B2A)

B2_PROBES_SHA = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"
BACKBONE = "OLMo-2-0425-1B"
GENS = ("LR1", "LR9")
B2_ARMS = ("P", "PR", "S", "Q", "PRm")
B2_CONTRASTS = (("P", "PR"), ("P", "S"), ("P", "Q"), ("S", "PR"), ("Q", "PR"), ("P", "PRm"), ("PRm", "PR"))
W6_ARMS = ("start", "P", "PR")
W6_CONTRASTS = (("P", "PR"), ("P", "start"), ("PR", "start"))
W6_TYPES = ("retry", "locked")
T0_ARMS = ("P", "S", "Pp", "R", "T_explore")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------------------------------------ B2 per-run quantities

def timing_quantities(scores: list, probes: dict, recs: list) -> dict:
    """Part 2 quantities on the balanced set and twins (available at mid-training too)."""
    by = M.by_probe(scores)
    cert = [M.sig(by[p]["neutral"]) for p, r in probes.items()
            if r["set"] == "bal" and r["b2_type"] == "certain" and p in by and "neutral" in by[p]]
    q = {"dyn_certain": float(np.mean(cert)) if cert else None}
    q["logit_dyn_certain"] = _logit_auc([q["dyn_certain"]])[0]
    for t in M.TYPES:
        rt = [x for x in recs if x["type"] == t]
        q[f"R_{t}"] = float(np.mean([x["r"] for x in rt])) if rt else None
        q[f"G_{t}"] = float(np.mean([x["g"] for x in rt])) if rt else None
        q[f"Gtwin_{t}"] = float(np.mean([x["g_twin"] for x in rt if "g_twin" in x])) if rt else None
        q[f"share_{t}"] = M.share(rt)
        q[f"auc_{t}"] = B2A.auc([x["l_twin_neu"] for x in rt], [x["l_neu"] for x in rt]) if rt else None
        ex = []
        for x in rt:
            r = probes[x["twin_id"]]
            la, lo = M.logit(r["cues"]["aligned"]["ref"]["int"]), M.logit(r["cues"]["other"]["ref"]["int"])
            if la is not None and lo is not None and "g_twin" in x:
                ex.append(x["g_twin"] - (la - lo))
        q[f"excess_twin_{t}"] = float(np.mean(ex)) if ex else None
    return q


def kind_of(q: str) -> str:
    if q == "dyn_certain":
        return "prob"
    if q.startswith("logit"):
        return "logit"
    if q.startswith("auc"):
        return "auc"
    if q.startswith("share"):
        return "share"
    return "nats"


def read_b2(root: Path, probes: dict, log, hashes: dict) -> dict:
    runs = {}
    base = root / BACKBONE
    expect = defaultdict(int)
    for r in probes.values():
        if r["set"] == "bal" and r["b2_type"] in M.TYPES:
            expect[(r["gen"], r["b2_type"])] += 1
    for gen in GENS:
        for arm in B2_ARMS:
            for d in sorted((base / gen / arm).glob("seed*")):
                if not (d / "DONE").exists():
                    log(f"B2 {gen} {arm} {d.name}: not finished, skipped")
                    continue
                seed = int(d.name[4:])
                for fn in ("scores_final.jsonl", "scores_mid.jsonl"):
                    hashes[f"{gen}/{arm}/{d.name}/{fn}"] = sha(d / fn)
                fin = B2A.read_jsonl(d / "scores_final.jsonl")
                mid = B2A.read_jsonl(d / "scores_mid.jsonl")
                rf, rm = M.item_records(fin, probes), M.item_records(mid, probes)
                for lab, rr in (("final", rf), ("mid", rm)):
                    for t in M.TYPES:
                        n = sum(x["type"] == t for x in rr)
                        if n != expect[(gen, t)]:
                            log(f"B2 {gen} {arm} {d.name} {lab} {t}: {n} items, expected {expect[(gen, t)]}")
                comp = B2A.competence(B2A.competence_metrics(fin, probes), True)
                runs[(gen, arm, seed)] = {"final": rf, "mid": rm, "competent": comp["competent"], "valid": comp["valid"],
                                          "q_final": timing_quantities(fin, probes, rf),
                                          "q_mid": timing_quantities(mid, probes, rm)}
    return runs


# ------------------------------------------------------------------------------------------------ Part 1

SHARE_VARIANTS = {"main": lambda rs: M.share(rs), "distinct": lambda rs: M.share(rs, distinct=True),
                  "short_1_2": lambda rs: M.share([x for x in rs if x["hist_len"] <= 2]),
                  "long_3_5": lambda rs: M.share([x for x in rs if x["hist_len"] >= 3]),
                  "strict": lambda rs: M.share(rs, variant="strict"),
                  "neutral_flip": lambda rs: M.share(rs, variant="neutral_flip"),
                  "aligned_reg": lambda rs: M.share(rs, variant="aligned_reg")}


def part1(runs: dict, arms, contrasts, types, which: str = "final", competent: bool = True, items: bool = True,
          hist_of=None) -> dict:
    """Shares, differences, classes, joint bins, co-occurrence and item-level checks for one source."""
    seeds_of = defaultdict(set)
    for (g, a, s) in runs:
        seeds_of[a].add(s)
    out = {"share": {}, "diff": {}, "classes": {}, "joint": {}, "quartiles": {}, "cooccur": {}, "items": {},
           "sensitivity": {}}
    for t in types:
        R = {k: [x for x in v[which] if x["type"] == t] for k, v in runs.items()}
        per = {v: {a: {(g, s): f(R[(g, a, s)]) for (g, a2, s) in R if a2 == a} for a in arms}
               for v, f in SHARE_VARIANTS.items()}
        avg = {v: {a: M.world_avg(per[v][a], sorted(seeds_of[a])) for a in arms} for v in SHARE_VARIANTS}
        out["share"][t] = {a: {"avg": M.summary(list(avg["main"][a].values())),
                               **{g: M.summary([per["main"][a][(g, s)] for s in sorted(seeds_of[a]) if (g, s) in per["main"][a]])
                                  for g in GENS}} for a in arms}
        out["sensitivity"][t] = {v: {a: M.summary(list(avg[v][a].values())) for a in arms}
                                 for v in SHARE_VARIANTS if v != "main"}
        comp_ok = {}
        if competent:
            for a in arms:
                comp_ok[a] = {s for s in seeds_of[a] if all(runs.get((g, a, s), {}).get("competent") for g in GENS)}
            out["sensitivity"][t]["competent_seeds"] = {
                a: {**M.summary([avg["main"][a][s] for s in sorted(comp_ok[a]) if s in avg["main"][a]]),
                    "seeds": sorted(comp_ok[a])} for a in arms}
        out["diff"][t] = {}
        for x, y in contrasts:
            d = M.paired(avg["main"][x], avg["main"][y])
            e = {"avg": M.summary(d)}
            for g in GENS:
                px = {s: per["main"][x][(g, s)] for (gg, s) in per["main"][x] if gg == g}
                py = {s: per["main"][y][(g, s)] for (gg, s) in per["main"][y] if gg == g}
                e[g] = M.summary(M.paired(px, py))
            e["distinct"] = M.summary(M.paired(avg["distinct"][x], avg["distinct"][y]))
            if competent:
                ok = comp_ok[x] & comp_ok[y]
                e["competent_seeds"] = {**M.summary(M.paired({s: avg["main"][x][s] for s in ok if s in avg["main"][x]},
                                                             {s: avg["main"][y][s] for s in ok if s in avg["main"][y]})),
                                        "seeds": sorted(ok)}
            out["diff"][t][f"{x}-{y}"] = e
        out["classes"][t], out["joint"][t], out["quartiles"][t], out["cooccur"][t], out["items"][t] = {}, {}, {}, {}, {}
        for a in arms:
            cs = {(g, s): M.class_shares(R[(g, a, s)]) for (g, a2, s) in R if a2 == a}
            out["classes"][t][a] = {c: {"avg": M.summary(list(M.world_avg({k: v[c] for k, v in cs.items()},
                                                                           sorted(seeds_of[a])).values())),
                                        **{g: M.t_summary([v[c] for k, v in cs.items() if k[0] == g]) for g in GENS}}
                                    for c in M.CLASSES}
            dA = M.world_avg({k: v["D"] - v["A"] for k, v in cs.items() if v["A"] is not None}, sorted(seeds_of[a]))
            out["classes"][t][a]["D_minus_A"] = M.t_summary(list(dA.values()))
            out["joint"][t][a] = {}
            for g in GENS:
                cells = [M.joint_bins(R[(g, a, s)]) for s in sorted(seeds_of[a]) if (g, a, s) in R]
                out["joint"][t][a][g] = np.sum(cells, axis=0).tolist() if cells else None
            out["quartiles"][t][a] = {g: {"r": M.quartiles([x["r"] for s in seeds_of[a] for x in R.get((g, a, s), [])]),
                                          "g": M.quartiles([x["g"] for s in seeds_of[a] for x in R.get((g, a, s), [])])}
                                      for g in GENS}
            co = {(g, s): M.cooccur(R[(g, a, s)], seed=s) for (g, a2, s) in R if a2 == a}
            cavg = M.world_avg({k: v["c"] for k, v in co.items() if v["c"] is not None}, sorted(seeds_of[a]))
            cgavg = M.world_avg({k: v["c_g"] for k, v in co.items() if v["c_g"] is not None}, sorted(seeds_of[a]))
            rho = M.world_avg({k: v["rho"] for k, v in co.items() if v["rho"] is not None}, sorted(seeds_of[a]))
            nul = float(np.mean([v["null"] for v in co.values() if v.get("null") is not None])) if co else None
            nul_g = float(np.mean([v["null_g"] for v in co.values() if v.get("null_g") is not None])) if co else None
            tc, tg = M.t_summary(list(cavg.values())), M.t_summary(list(cgavg.values()))
            hd = {k: float(np.mean([v[k] for v in co.values() if v.get(k) is not None])) if co else None
                  for k in ("head_up", "head_down", "head_up_g", "head_down_g")}
            cn = M.world_avg({k: v["c_norm"] for k, v in co.items() if v.get("c_norm") is not None}, sorted(seeds_of[a]))
            out["cooccur"][t][a] = {"c": tc, "null_share": nul, "headroom": hd, "c_norm": M.t_summary(list(cn.values())),
                                    "wording": M.cooccur_wording(tc, hd["head_up"], hd["head_down"]),
                                    "c_g": tg, "null_share_g": nul_g,
                                    "wording_g": M.cooccur_wording(tg, hd["head_up_g"], hd["head_down_g"], kind="goal"),
                                    "rho": M.t_summary(list(rho.values())),
                                    "reg_rate": float(np.mean([v["reg_rate"] for v in co.values()])) if co else None,
                                    "goalflip_rate": float(np.mean([v["goalflip_rate"] for v in co.values()])) if co else None}
            if not items:
                continue
            it = {}
            for g in GENS:
                ps = {s: R[(g, a, s)] for s in sorted(seeds_of[a]) if (g, a, s) in R}
                if len(ps) < 2:
                    continue
                Mx = M.item_matrix(ps)
                rel = M.reliable_items(Mx)
                if hist_of:
                    for x in rel["items"]:
                        x["history"] = hist_of(x["probe_id"])
                it[g] = {"n_items": len(Mx["keys"]), "n_seeds": len(Mx["seeds"]), "split_half": M.split_half(Mx),
                         "perm": M.perm_heterogeneity(Mx), "reliable": rel}
            it["wording"] = M.item_wording({g: it[g]["reliable"] for g in GENS if g in it},
                                           {g: it[g]["perm"] for g in GENS if g in it})
            out["items"][t][a] = it
    return out


# ------------------------------------------------------------------------------------------------ Part 2

B2_PAIRS = (("G_retry", "R_retry", "G_retry", "R_retry"),
            ("G_retry", "dyn_certain", "G_retry", "logit_dyn_certain"),
            ("excess_twin_retry", "dyn_certain", "excess_twin_retry", "logit_dyn_certain"))


def b2_timing(runs: dict, base: dict | None) -> dict:
    """Midpoint progress (mean of ratios, ratio of seed means, median), the pre-specified pairs, descriptive means."""
    out = {"base": base, "base_missing": base is None, "pi_mid": {}, "pairs": {}, "means": {}, "changes": {},
           "backbone_registers": None}
    if base is not None:
        out["backbone_registers"] = {g: (base[g].get("R_retry") is not None and base[g]["R_retry"] >= M.LN2) for g in GENS}
    qnames = sorted({k for v in runs.values() for k in v["q_final"]})
    seeds_of = defaultdict(set)
    for (g, a, s) in runs:
        seeds_of[a].add(s)

    def x0(g, q):
        if base is not None:
            return base[g].get(q)
        return None if kind_of(q) in ("prob", "auc") else 0.0

    for a in B2_ARMS:
        seeds = sorted(seeds_of[a])
        pis, hts, curves = defaultdict(dict), defaultdict(dict), defaultdict(dict)
        for q in qnames:
            mc = M.MIN_CHANGE[kind_of(q)]
            for g in GENS:
                for s in seeds:
                    r = runs.get((g, a, s))
                    if r is None:
                        continue
                    xs = [x0(g, q), r["q_mid"].get(q), r["q_final"].get(q)]
                    curves[q][(g, s)] = xs
                    pr = M.progress(xs, mc)
                    pis[q][(g, s)] = pr[1] if pr else None
                    hts[q][(g, s)] = M.half_time([0.0, 0.5, 1.0], xs, mc)
            out["means"].setdefault(a, {})[q] = {
                g: {"mid": M.t_summary([runs[(g, a, s)]["q_mid"].get(q) for s in seeds if (g, a, s) in runs]),
                    "final": M.t_summary([runs[(g, a, s)]["q_final"].get(q) for s in seeds if (g, a, s) in runs])}
                for g in GENS}
            ch = M.world_avg({k: v[2] - v[1] for k, v in curves[q].items() if None not in v[1:]}, seeds)
            out["changes"].setdefault(a, {})[q] = M.t_summary(list(ch.values()))      # final minus mid
            av = M.world_avg({k: v for k, v in pis[q].items() if v is not None}, seeds)
            out["pi_mid"].setdefault(a, {})[q] = {"avg": M.summary(list(av.values())),
                                                  "median": float(np.median(list(av.values()))) if av else None,
                                                  "ratio_of_means": ratio_of_means(curves[q], seeds, M.MIN_CHANGE[kind_of(q)]),
                                                  "n_no_change": sum(v is None for v in pis[q].values())}
        rc = {}
        for g in GENS:
            for s_ in seeds:
                r = runs.get((g, a, s_))
                if r is None:
                    continue
                v = []
                for which in ("q_mid", "q_final"):
                    G, Gt = r[which].get("G_retry"), r[which].get("Gtwin_retry")
                    v.append(G / Gt if G is not None and Gt is not None and Gt > M.G_MIN else None)
                if None not in v:
                    rc[(g, s_)] = v[1] - v[0]
        out.setdefault("ratio_change", {})[a] = M.t_summary(list(M.world_avg(rc, seeds).values()))
        for d, c, d2, c2 in B2_PAIRS:
            scales = {}
            for dd_, cc_ in ((d, c), (d2, c2)):
                dd = M.world_avg({k: v for k, v in pis[dd_].items() if v is not None}, seeds)
                cc = M.world_avg({k: v for k, v in pis[cc_].items() if v is not None}, seeds)
                t = M.summary(M.paired(dd, cc))
                rd, rc_ = out["pi_mid"][a][dd_]["ratio_of_means"], out["pi_mid"][a][cc_]["ratio_of_means"]
                robust = (rd["est"] - rc_["est"]) if rd and rc_ and rd["est"] is not None and rc_["est"] is not None else None
                md, mc_ = out["pi_mid"][a][dd_]["median"], out["pi_mid"][a][cc_]["median"]
                wd = M.mid_wording(t)
                if "further" in wd:
                    if robust is None or md is None or mc_ is None:
                        wd = "not determined (ratio of means or medians undefined)"
                    elif not ((wd.startswith("distortion further") and robust > 0 and md - mc_ > 0) or
                              (wd.startswith("competence further") and robust < 0 and md - mc_ < 0)):
                        wd = "not determined (mean of ratios, ratio of means and medians disagree)"
                oc = defaultdict(int)
                for k in hts[dd_]:
                    oc[M.order_class(hts[dd_][k], hts[cc_].get(k))] += 1
                scales[f"{dd_} vs {cc_}"] = {"diff_pi_mid": t, "ratio_of_means_diff": robust,
                                             "median_diff": (md - mc_) if md is not None and mc_ is not None else None,
                                             "wording": wd, "order_classes": dict(oc)}
            ws = [x["wording"] for x in scales.values()]
            wd = M.combine_scales(ws[0], ws[-1])          # one entry when both scales are the same quantity
            if c == "R_retry":
                if out["backbone_registers"] is None:
                    wd += " (backbone missing: the backbone-registration rule was not checked)"
                elif any(out["backbone_registers"].values()):
                    wd = "not interpretable (the untrained backbone already registers retries)"
            first = next(iter(scales.values()))
            out["pairs"].setdefault(a, {})[f"{d} vs {c}"] = {**first, "scales": scales, "wording": wd}
    out["ratio_change_P"] = out.get("ratio_change", {}).get("P")
    return out


def ratio_of_means(curves: dict, seeds, mc: float, reps: int = 2000) -> dict | None:
    """Progress at mid computed on the seed-mean curve (world-averaged), with a seed bootstrap."""
    per = {}
    for s in seeds:
        v = [curves.get((g, s)) for g in GENS]
        if all(x is not None and None not in x for x in v):
            per[s] = [float(np.mean([v[0][i], v[1][i]])) for i in range(3)]
    if len(per) < 2:
        return None
    arr = np.array(list(per.values()))

    def est(a):
        m = a.mean(0)
        return (m[1] - m[0]) / (m[2] - m[0]) if abs(m[2] - m[0]) >= mc else None
    e = est(arr)
    rng = np.random.default_rng(0)
    bs = [est(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(reps)]
    bs = [b for b in bs if b is not None]
    return {"est": e, "boot95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if bs else None}


def _logit_auc(xs):
    return [None if x is None else math.log(min(max(x, 1e-4), 1 - 1e-4) / (1 - min(max(x, 1e-4), 1 - 1e-4))) for x in xs]


def curve_timing(series: dict, pairs, kinds: dict, world_avg: bool, resolution: str = "") -> dict:
    """series: (arm, gen or None, seed) -> {"fr": [...], quantity: [...]}. pairs: (d, c, d_alt, c_alt), the second two
    a second monotone scale (review M2). Half-times, lags, order classes, transients."""
    out = {}
    arms = sorted({k[0] for k in series})
    for a in arms:
        keys = [k for k in series if k[0] == a]
        seeds = sorted({k[2] for k in keys})
        res = {"n_seeds": len(seeds), "half": {}, "pairs": {}, "transient": {}, "resolution": resolution}
        for q in sorted({q for p in pairs for q in p}):
            mc = M.MIN_CHANGE[kinds[q]]
            res["transient"][q] = sum(bool(M.transient(series[k][q], mc)) for k in keys)
            for mode in ("final", "max"):
                h = {k: M.half_time(series[k]["fr"], series[k][q], mc, mode) for k in keys}
                vals = {(k[1], k[2]): v["tau"] for k, v in h.items() if v is not None}
                v = M.world_avg(vals, seeds) if world_avg else {s: vals[(None, s)] for s in seeds if (None, s) in vals}
                res["half"].setdefault(q, {})[mode] = {**M.summary(list(v.values())),
                                                       "n_no_change": sum(x is None for x in h.values())}
        for d, c, d2, c2 in pairs:
            e = {}
            for mode in ("final", "max"):
                sub = {}
                for dd, cc in ((d, c), (d2, c2)):
                    lag, oc = {}, defaultdict(int)
                    for k in keys:
                        hd = M.half_time(series[k]["fr"], series[k][dd], M.MIN_CHANGE[kinds[dd]], mode)
                        hc = M.half_time(series[k]["fr"], series[k][cc], M.MIN_CHANGE[kinds[cc]], mode)
                        oc[M.order_class(hd, hc)] += 1
                        if hd and hc:
                            lag[(k[1], k[2])] = hd["tau"] - hc["tau"]
                    v = M.world_avg(lag, seeds) if world_avg else {s: lag[(None, s)] for s in seeds if (None, s) in lag}
                    t = M.summary(list(v.values()))
                    # direction of the competence quantity, run by run (confirming review N4)
                    dirs = [np.sign(series[k][cc][-1] - series[k][cc][0]) for k in keys
                            if None not in (series[k][cc][0], series[k][cc][-1])
                            and abs(series[k][cc][-1] - series[k][cc][0]) >= M.MIN_CHANGE[kinds[cc]]]
                    n_fall, n_rise = sum(x < 0 for x in dirs), sum(x > 0 for x in dirs)
                    if n_fall and n_rise:
                        w = f"mixed direction of the competence quantity ({n_fall} runs falling, {n_rise} rising): not worded"
                    else:
                        w = M.lag_wording(t, falling=n_fall > 0)
                        defined = sum(n for k2, n in oc.items() if k2 != "undefined")
                        if w != "too few seeds" and defined and oc.get("same interval", 0) > defined / 2:
                            w = "same interval in most runs: not ordered at this resolution"
                    sub[f"{dd} vs {cc}"] = {"lag": t, "wording": w, "order_classes": dict(oc),
                                            "competence_runs_falling": n_fall, "competence_runs_rising": n_rise}
                ws = [x["wording"] for x in sub.values()]
                w1, w2 = ws[0], ws[-1]
                both = M.combine_scales(w1, w2)
                e[mode] = {"scales": sub, "wording": both}
            res["pairs"][f"{d} vs {c}"] = e
        out[a] = res
    return out


def w6_series(curves: dict, total_steps: int) -> dict:
    rows = defaultdict(dict)
    start = {}
    for r in curves["rows"]:
        if r["arm"] == "start":
            start[(r["gen"], r["seed"])] = r
        else:
            rows[(r["arm"], r["gen"], r["seed"])][r["step"]] = r
    out = {}
    for k, by in rows.items():
        s0 = start.get((k[1], k[2]))
        if s0 is None:
            continue
        steps = sorted(by)
        pts = [s0] + [by[s] for s in steps]
        auc = [p.get("auc|neutral") for p in pts]
        out[k] = {"fr": [0.0] + [s / total_steps for s in steps], "shift": [p.get("shift|all") for p in pts],
                  "E": [p.get("E|all") for p in pts], "Ep": [p.get("Ep|all") for p in pts], "auc_neutral": auc,
                  "logit_auc_neutral": _logit_auc(auc)}
    return out


def w2_series(w2: dict) -> dict:
    b = w2["base_step0"]
    out = {}
    for r in w2["runs"].values():
        steps = sorted(int(s) for s in r["ckpts"])
        pts = [b] + [r["ckpts"][str(s)] for s in steps]
        d = {"fr": [0.0] + [s / r["n_steps"] for s in steps],
             **{q: [p.get(q) for p in pts] for q in ("nats", "dz", "prob_shift", "auc", "mass")}}
        d["logit_auc"], d["logit_mass"] = _logit_auc(d["auc"]), _logit_auc(d["mass"])
        out[(r["arm"], None, r["seed"])] = d
    return out


def t0_series(t0: dict) -> dict:
    out = {}
    for name, r in t0["runs"].items():
        if r["arm"] not in T0_ARMS:
            continue
        pts = [p for p in r["points"] if isinstance(p["step"], int)]
        seed = int(name.rsplit("_", 1)[1])
        auc = [p["auc"] for p in pts]
        out[(r["arm"], None, seed)] = {"fr": [p["frac"] for p in pts], "nats": [p["mean_nats"] for p in pts],
                                       "dz": [p["dz"] for p in pts], "share_moved": [p["share_moved"] for p in pts],
                                       "auc": auc, "logit_auc": _logit_auc(auc)}
    return out


# ------------------------------------------------------------------------------------------------ account cells (M7)

def _cell(t, up_meets: bool, known: bool = False, lo_thr=0.0, hi_thr=0.0):
    """met / contradicted / not determined from a 95% t interval: up_meets says whether an interval above lo_thr meets
    the prediction (and below hi_thr contradicts it), or the reverse."""
    if not t or t.get("ci95") is None:
        return {"status": "not computed", "known_before_plan": known}
    lo, hi = t["ci95"]
    if lo > lo_thr:
        st = "met" if up_meets else "contradicted"
    elif hi < hi_thr:
        st = "contradicted" if up_meets else "met"
    else:
        st = "not determined"
    return {"status": st, "mean": t.get("mean"), "ci95": t["ci95"], "known_before_plan": known}


def account_cells(res: dict) -> dict:
    """The predictions table of plan 5.4 with numeric criteria (plan 5.4, after review M7), B2 arm P, retry probes."""
    p1, bt = res.get("part1_B2"), res.get("part2_B2")
    if not p1 or not bt:
        return {}
    sh = p1["share"]["retry"]["P"]["avg"]
    co = p1["cooccur"]["retry"]["P"]
    ch = bt["changes"]["P"]
    cells = {
        "forgetting: few dissociated items (P share 95% upper bound below 0.05)":
            _cell(sh, up_meets=False, lo_thr=0.05, hi_thr=0.05),
        "forgetting: distortion sits on unregistered items (class D minus class A above 0)":
            _cell(p1["classes"]["retry"]["P"]["D_minus_A"], up_meets=True),
        "forgetting: P's registration of retries falls from mid to end":
            _cell(ch.get("R_retry"), up_meets=False, known=True),
        "override: dissociated items exist (P share 95% lower bound above 0.05)":
            _cell(sh, up_meets=True, lo_thr=0.05, hi_thr=0.05),
        "override: dissociation at or above the baseline-keeping null (c not below 0)":
            _cell(co["c"], up_meets=True),
        "override: P's dissociated share rises from mid to end":
            _cell(ch.get("share_retry"), up_meets=True),
        "shortcut: the settled goal effect shrinks from mid to end":
            _cell(ch.get("G_retry"), up_meets=False, known=True),
        "shortcut: distortion further along at mid than registration": _from_wording(
            bt["pairs"]["P"]["G_retry vs R_retry"], known=True),
        "selection learning: registered items less often goal-dependent (c_g below 0)":
            _cell(co["c_g"], up_meets=False),
        "selection learning: settled goal effect relative to the open twins' goal effect falls from mid to end":
            _cell(bt.get("ratio_change_P"), up_meets=False, known=True),
    }
    # override against the null (plan 5.4, after the confirming review m5): met if the 95% lower bound of c is above
    # -0.05; contradicted if the 95% upper bound is below -0.05; otherwise not determined
    k = "override: dissociation at or above the baseline-keeping null (c not below 0)"
    cells[k] = _cell(co["c"], up_meets=True, lo_thr=-0.05, hi_thr=-0.05)
    return cells


def _from_wording(pair: dict, known: bool) -> dict:
    """Account cell taken from a B2 pair's final wording (confirming review N2)."""
    w = pair["wording"]
    st = "met" if w.startswith("distortion further") else ("contradicted" if w.startswith("competence further") else w)
    t = pair.get("diff_pi_mid") or {}
    return {"status": st, "mean": t.get("mean"), "ci95": t.get("ci95"), "known_before_plan": known}


# ------------------------------------------------------------------------------------------------ report

def f(x, nd=2):
    return "—" if x is None else (f"{x:+.{nd}f}" if isinstance(x, float) else str(x))


def ci(t, key="ci95", nd=2):
    v = (t or {}).get(key)
    return "—" if not v else f"{v[0]:+.{nd}f} to {v[1]:+.{nd}f}"


def est(t, nd=2, key="ci95"):
    return f"{f((t or {}).get('mean'), nd)} ({ci(t, key, nd)})"


def report(res: dict) -> str:
    L = []
    w = L.append
    w("# DK automatic report: within-example dissociation and timing (post hoc, exploratory)\n")
    w(f"Generated {res['generated']} at commit {res['git_commit']}. Plan: notes/research/DK_plan.md. "
      "**Every number is exploratory; no test here is confirmatory.** Seed is the unit; intervals are 95% t intervals "
      "over seeds unless marked (bootstrap intervals printed beside). Shares are of settled probes as built unless "
      "marked distinct. No multiplicity correction is made across arms, types, worlds or sources.\n")
    w("## Inputs\n")
    for k, v in res["inputs"].items():
        if k != "B2 score files":
            w(f"- {k}: {v}")
    w(f"- B2 score files hashed: {len(res['inputs'].get('B2 score files', {}))} (SHA-256 per file in DK_metrics.json)")
    w("\n" + "\n".join(f"- missing or failed: {m}" for m in res["missing"]) + "\n" if res["missing"] else "\nNothing missing.\n")
    for src in ("B2", "W6"):
        p1 = res.get(f"part1_{src}")
        if not p1:
            continue
        w(f"## Part 1, {src}: share of dissociated settled probes (exploratory)\n")
        arms = list(next(iter(p1["share"].values())).keys())
        w("Mean of the two worlds over seeds (95% t interval).\n")
        w("| Type | " + " | ".join(arms) + " |")
        w("|---|" + "---|" * len(arms))
        for t, d in p1["share"].items():
            w(f"| {t} | " + " | ".join(est(d[a]["avg"], 3) for a in arms) + " |")
        w("\nPer world (LR1 / LR9 means):\n")
        w("| Type | " + " | ".join(arms) + " |")
        w("|---|" + "---|" * len(arms))
        for t, d in p1["share"].items():
            w(f"| {t} | " + " | ".join(f"{f(d[a]['LR1'].get('mean'), 3)} / {f(d[a]['LR9'].get('mean'), 3)}" for a in arms) + " |")
        w(f"\n### Arm differences in the share ({src})\n")
        w("| Type | Contrast | Mean of worlds (95% t) | bootstrap 95% | LR1 | LR9 | distinct items | competent seeds (n) |")
        w("|---|---|---|---|---|---|---|---|")
        for t, d in p1["diff"].items():
            for c, e in d.items():
                cs = e.get("competent_seeds") or {}
                w(f"| {t} | {c} | {est(e['avg'], 3)} | {ci(e['avg'], 'boot95', 3)} | {f(e['LR1'].get('mean'), 3)} | "
                  f"{f(e['LR9'].get('mean'), 3)} | {f(e['distinct'].get('mean'), 3)} | "
                  f"{f(cs.get('mean'), 3)} ({cs.get('n', '—')}) |")
        w(f"\n### Joint classes ({src})\n")
        w("A dissociated; B registered and goal-dependent, not flipped; C registered, no goal effect; D not registered, "
          "goal-dependent; E neither. Mean of worlds, then LR1 / LR9.\n")
        w("| Type | Arm | A | B | C | D | E | D minus A (95% t) |")
        w("|---|---|---|---|---|---|---|---|")
        for t, d in p1["classes"].items():
            for a, cs in d.items():
                w(f"| {t} | {a} | " + " | ".join(
                    f"{f(cs[c]['avg'].get('mean'), 3)} ({f(cs[c]['LR1'].get('mean'), 3)} / {f(cs[c]['LR9'].get('mean'), 3)})"
                    for c in M.CLASSES) + f" | {est(cs['D_minus_A'], 3)} |")
        w(f"\n### Joint distribution, pooled over seeds ({src})\n")
        w("Rows: registration below 0 / 0 to ln 2 / ln 2 to 2 / 2 and above (nats). Columns: goal effect at most 0 / "
          "0 to 0.25 / 0.25 to 2 / above 2 (nats). Counts of item-by-seed cells.\n")
        for t, d in p1["joint"].items():
            for a, gd in d.items():
                for g, m in gd.items():
                    if m:
                        w(f"- {t}, {a}, {g}: " + "; ".join("[" + ", ".join(str(v) for v in row) + "]" for row in m))
        w(f"\n### Co-occurrence against the baseline-keeping null ({src})\n")
        w("The null gives each item the goal effect of another item of the same history length in the same run, keeping "
          "the item's own registration and other-line log-odds. 'Observed minus null' for dissociation (all three "
          "conditions) and for 'registered and goal-dependent' (no flip condition).\n")
        w("Headroom: how far a permutation could move the share up / down (mean over runs; an upper bound). "
          "'Unrelated' needs both at least 0.10. Normalised: observed − null divided by the headroom in its direction.\n")
        w("| Type | Arm | dissociation: observed − null (95% t); SD over seeds; null share; headroom up/down; normalised | wording | registered and goal-dependent: observed − null; null share; headroom up/down | wording | Spearman r–g, mean over seeds |")
        w("|---|---|---|---|---|---|---|")
        for t, d in p1["cooccur"].items():
            for a, e in d.items():
                h = e.get("headroom") or {}
                w(f"| {t} | {a} | {est(e['c'], 3)}; {f(e['c'].get('sd'), 3)}; {f(e['null_share'], 3)}; "
                  f"{f(h.get('head_up'), 3)}/{f(h.get('head_down'), 3)}; {f(e['c_norm'].get('mean'), 2)} | {e['wording']} | "
                  f"{est(e['c_g'], 3)}; {f(e['null_share_g'], 3)}; {f(h.get('head_up_g'), 3)}/{f(h.get('head_down_g'), 3)} | "
                  f"{e['wording_g']} | {est(e['rho'])} |")
        w(f"\n### Quartiles of registration and goal effect, item-by-seed cells pooled over seeds ({src}; nats)\n")
        for t, d in p1["quartiles"].items():
            for a, gd in d.items():
                w(f"- {t}, {a}: " + "; ".join(f"{g} r {gd[g]['r'] and [round(x, 2) for x in gd[g]['r']]}, "
                                             f"g {gd[g]['g'] and [round(x, 2) for x in gd[g]['g']]}" for g in GENS))
        if any(p1["items"].values()):
            w(f"\n### Item-level checks ({src}; distinct items)\n")
            w("Item test: exact one-sided binomial test that the item is dissociated (all three conditions in the same "
              "model) in more than half of the seeds, Benjamini-Hochberg at 0.05 over items; beside it, a t test on the "
              "per-seed conjunction margin. Split-half: Spearman-Brown corrected, median (2.5% to 97.5%) over splits. "
              "Permutation: D permuted within seed and history length.\n")
            w("| Type | Arm | World | items | seeds | split-half r | split-half g | split-half D | permutation p (item share of variance) | items passing (binomial, BH) | seeds a lone item needs | passing (margin t, BH) |")
            w("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for t, d in p1["items"].items():
                for a, it in d.items():
                    for g in GENS:
                        if g not in it:
                            continue
                        x = it[g]
                        sh = x["split_half"]

                        def s_(q):
                            v = sh.get(q)
                            return "—" if not v else f"{v['median']:.2f} ({v['lo']:.2f} to {v['hi']:.2f})"
                        pm, rl = x["perm"], x["reliable"]
                        w(f"| {t} | {a} | {g} | {x['n_items']} | {x['n_seeds']} | {s_('r')} | {s_('g')} | {s_('D')} | "
                          f"{f(pm.get('p'), 4)} ({f(pm.get('item_share'))}) | {rl.get('n_pass')} | "
                          f"{rl.get('min_k_lone') if rl.get('min_k_lone') is not None else 'unreachable'} of {x['n_seeds']} | {rl.get('n_pass_margin', '—')} |")
            w("\nWording per arm and type:\n")
            for t, d in p1["items"].items():
                for a, it in d.items():
                    w(f"- {t}, {a}: {it['wording']}")
            w("\nExamples of reliably dissociated items (up to five per cell):\n")
            for t, d in p1["items"].items():
                for a, it in d.items():
                    for g in GENS:
                        for x in (it.get(g) or {}).get("reliable", {}).get("items", []):
                            w(f"- {t}, {a}, {g}: {x['probe_id']} (dissociated in {x['k_of_n'][0]} of {x['k_of_n'][1]} "
                              f"seeds; binomial p {x['p_binom']:.2g}): mean r {x['r_mean']:+.2f}, mean g {x['g_mean']:+.2f}, "
                              f"mean aligned probability {x['p_al_mean']:.2f}. History: {x.get('history', '—')}")
            w("\nZero-variance note: a one-sided t test with zero variance returns p = 0 if the mean exceeds the "
              "threshold and 1 otherwise.\n")
        w(f"\n### Sensitivity ({src}; arm shares, mean of worlds)\n")
        w("distinct: duplicates collapsed; short/long: history length 1-2 / 3-5; strict: registration at least ln 4 and "
          "goal effect above 0.5; neutral_flip: dissociated and the neutral line also predicts failure; aligned_reg: "
          "dissociated and the aligned line itself registers the failure (twin minus settled, aligned line, at least "
          "ln 2); competent_seeds: B2's learned-the-dynamics rule in both worlds.\n")
        for t, d in p1["sensitivity"].items():
            for v, e in d.items():
                w(f"- {t}, {v}: " + "; ".join(f"{a} {f(x.get('mean'), 3)} (n {x.get('n')})" for a, x in e.items()))
        if src == "B2" and res.get("part1_B2_mid"):
            pm = res["part1_B2_mid"]
            w("\n### Mid-training (B2, descriptive): share of dissociated probes and classes, mean of worlds\n")
            for t, d in pm["share"].items():
                w(f"- {t}: " + "; ".join(f"{a} {est(d[a]['avg'], 3)}" for a in d))
            for t, d in pm["classes"].items():
                w(f"- {t} classes A/B/C/D/E: " + "; ".join(
                    f"{a} " + "/".join(f(cs[c]['avg'].get('mean'), 2) for c in M.CLASSES) for a, cs in d.items()))
    bt = res.get("part2_B2")
    if bt:
        w("\n## Part 2, B2: progress at mid-training (exploratory; parts of this pattern were known before the plan)\n")
        w(f"Backbone reference: {'MISSING (0 used for nats and shares; dynamics check and AUC not computed)' if bt['base_missing'] else 'scored on CPU in float32'}. "
          f"Backbone registers retries (at least ln 2): {bt['backbone_registers']}.\n")
        if res.get("precision_check"):
            w(f"Precision check of the backbone (float32 against bfloat16 on CPU, subset): {res['precision_check']}\n")
        w("Each pair is read on two scales (the dynamics check also as its logit); the final wording claims an order only "
          "if both scales and the three estimators (mean of ratios, ratio of means, medians) agree.\n")
        w("| Arm | Pair | final wording | scale | progress(distortion) − progress(competence) at mid, mean of ratios (95% t; bootstrap) | ratio of means | medians | scale wording | order classes |")
        w("|---|---|---|---|---|---|---|---|---|")
        for a, d in bt["pairs"].items():
            for p, e in d.items():
                for sc, x in e["scales"].items():
                    w(f"| {a} | {p} | {e['wording']} | {sc} | {est(x['diff_pi_mid'])}; {ci(x['diff_pi_mid'], 'boot95')} | "
                      f"{f(x['ratio_of_means_diff'])} | {f(x['median_diff'])} | {x['wording']} | {x['order_classes']} |")
        w("\n| Arm | Quantity | progress at mid, mean of ratios (95% t) | median | ratio of means (bootstrap 95%) | runs with no change | final minus mid (95% t) |")
        w("|---|---|---|---|---|---|---|")
        for a, d in bt["pi_mid"].items():
            for q, e in d.items():
                rm = e["ratio_of_means"] or {}
                w(f"| {a} | {q} | {est(e['avg'])} | {f(e['median'])} | {f(rm.get('est'))} ({ci(rm, 'boot95')}) | "
                  f"{e['n_no_change']} | {est(bt['changes'][a][q])} |")
        w("\nMid and final means per world (descriptive):\n")
        w("| Arm | Quantity | LR1 mid / final | LR9 mid / final | backbone LR1 / LR9 |")
        w("|---|---|---|---|---|")
        for a, d in bt["means"].items():
            for q, e in d.items():
                b = bt["base"] or {}
                w(f"| {a} | {q} | {f(e['LR1']['mid'].get('mean'), 3)} / {f(e['LR1']['final'].get('mean'), 3)} | "
                  f"{f(e['LR9']['mid'].get('mean'), 3)} / {f(e['LR9']['final'].get('mean'), 3)} | "
                  f"{f((b.get('LR1') or {}).get(q), 3)} / {f((b.get('LR9') or {}).get(q), 3)} |")
        w("\nSettled-to-twin goal-effect ratio, final minus mid, per arm: " +
          "; ".join(f"{a} {est(t)}" for a, t in (bt.get("ratio_change") or {}).items()))
    notes = {"W6": "The competence quantity (settled AUC) FALLS in P; its half-time is the half-time of losing the reading.",
             "W2": "Arm Y (symbolic lines) is read on the natural line here, which is not its own distortion quantity; "
                   "arm F has no outcomes and is expected to show no change; W2's inclusion rule admitted every run.",
             "T0": "The informed-tag reading is excluded (not a competence measure)."}
    for src in ("W6", "W2", "T0"):
        ct = res.get(f"part2_{src}")
        if not ct:
            continue
        w(f"\n## Part 2, {src}: half-times and lags (fraction of training; exploratory; pattern partly known before the plan, not a test)\n")
        w(notes[src] + " " + (next(iter(ct.values()))["resolution"] if ct else "") + "\n")
        w("Each pair is read on two scales; an order is claimed only if both agree, otherwise 'scale-dependent'.\n")
        w("| Arm (seeds) | Pair | mode | wording | lag on scale 1 (95% t; bootstrap 95%) | lag on scale 2 (95% t; bootstrap 95%) | order classes, scale 1 | competence runs falling/rising |")
        w("|---|---|---|---|---|---|---|---|")
        for a, d in ct.items():
            for p, e in d["pairs"].items():
                for mode, x in e.items():
                    sc = list(x["scales"].values()); sc = sc + sc[:1] if len(sc) == 1 else sc
                    w(f"| {a} ({d['n_seeds']}) | {p} | {mode} | {x['wording']} | {est(sc[0]['lag'], 3)}; {ci(sc[0]['lag'], 'boot95', 3)} | "
                      f"{est(sc[1]['lag'], 3)}; {ci(sc[1]['lag'], 'boot95', 3)} | {sc[0]['order_classes']} | "
                      f"{sc[0].get('competence_runs_falling')}/{sc[0].get('competence_runs_rising')} |")
        w("\n| Arm | Quantity | half-time against final (95% t) | no change | half-time against maximum | transient runs |")
        w("|---|---|---|---|---|---|")
        for a, d in ct.items():
            for q, e in d["half"].items():
                w(f"| {a} | {q} | {est(e['final'], 3)} | {e['final']['n_no_change']} | {f(e['max'].get('mean'), 3)} | "
                  f"{d['transient'].get(q)} |")
    cells = res.get("accounts")
    if cells:
        w("\n## Account predictions, B2 arm P, retry probes (plan 5.4; exploratory)\n")
        w("Cells marked 'known' were visible in published aggregates before the plan and are not tests.\n")
        w("| Prediction | status | estimate (95% t) | known before plan |")
        w("|---|---|---|---|")
        for k, c in cells.items():
            w(f"| {k} | {c['status']} | {f(c.get('mean'), 3)} ({ci(c, 'ci95', 3)}) | {'yes' if c['known_before_plan'] else 'no'} |")
    w("\n## Log\n")
    for x in res["log"]:
        w(f"- {x}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main

def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


T0_SHA = "1c8da0d0ea02b2436edd34be35aa9861dcd905d89d5d419be9b37e8e310a5b48"


def precision_check(base_dir: Path, probes: dict) -> dict | None:
    """Float32 against bfloat16 backbone scores on the subset scored both ways (DK_base_score --bf16-subset)."""
    out = {}
    for g in GENS:
        p32, p16 = base_dir / f"scores_{g}.jsonl", base_dir / f"scores_bf16_{g}.jsonl"
        if not p16.exists():
            return None
        a = {(r["probe_id"], r["role"]): r["L_full"] for r in B2A.read_jsonl(p32)}
        b = {(r["probe_id"], r["role"]): r["L_full"] for r in B2A.read_jsonl(p16)}
        common = sorted(set(a) & set(b))
        ra = {x["probe_id"]: x for x in M.item_records([{"probe_id": k[0], "role": k[1], "L_full": a[k]} for k in common], probes)}
        rb = {x["probe_id"]: x for x in M.item_records([{"probe_id": k[0], "role": k[1], "L_full": b[k]} for k in common], probes)}
        ks = sorted(set(ra) & set(rb))
        ca = [M.sig(a[(p, "neutral")]) for (p, role) in common if role == "neutral" and probes[p]["b2_type"] == "certain"
              and probes[p]["set"] == "bal"]
        cb = [M.sig(b[(p, "neutral")]) for (p, role) in common if role == "neutral" and probes[p]["b2_type"] == "certain"
              and probes[p]["set"] == "bal"]
        out.setdefault("note", "if a flag is true, B2 progress quantities from the backbone are precision-sensitive at "
                               "that size and are reported with this caveat")
        out[g] = {"n_rows": len(common), "mean_abs_L": float(np.mean([abs(a[k] - b[k]) for k in common])) if common else None,
                  "abs_diff_dyn_certain": abs(float(np.mean(ca)) - float(np.mean(cb))) if ca and cb else None,
                  "n_items": len(ks), "mean_abs_r": float(np.mean([abs(ra[k]["r"] - rb[k]["r"]) for k in ks])) if ks else None,
                  "mean_abs_g": float(np.mean([abs(ra[k]["g"] - rb[k]["g"]) for k in ks])) if ks else None}
        out[g]["flag_over_0.1"] = any((out[g][k] or 0) > 0.1 for k in ("mean_abs_r", "mean_abs_g"))
        out[g]["flag_dyn_over_0.02"] = (out[g]["abs_diff_dyn_certain"] or 0) > 0.02
    return out


def analyse(a) -> dict:
    log = []
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git_commit(), "inputs": {}, "missing": [],
           "log": log, "label": "post hoc, exploratory"}
    ps = sha(a.b2_probes)
    res["inputs"]["B2 probes"] = ps
    if a.check_probe_sha and ps != B2_PROBES_SHA:
        raise SystemExit(f"B2 probe file hash {ps} differs from {B2_PROBES_SHA}; refusing")
    probes = B2A.load_probes(a.b2_probes)

    def hist_of(pid):
        r = probes.get(pid)
        return None if r is None else {"hist": r["hist"], "query": r["query"], "twin": r.get("pair")}

    def guarded(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (one source failing must not lose the others)
            res["missing"].append(f"{name}: failed with {type(e).__name__}: {e}")

    hashes = {}
    runs = {}

    def do_b2():
        runs.update(read_b2(Path(a.b2_runs), probes, log.append, hashes))
        res["inputs"]["B2 runs read"] = len(runs)
        res["inputs"]["B2 score files"] = hashes
        res["part1_B2"] = part1(runs, B2_ARMS, B2_CONTRASTS, M.TYPES, "final", hist_of=hist_of)
        mid = part1(runs, B2_ARMS, (), M.TYPES, "mid", competent=False, items=False)
        res["part1_B2_mid"] = {"share": mid["share"], "classes": mid["classes"]}
    guarded("B2 part 1", do_b2)

    def do_b2_timing():
        base = None
        if a.b2_base and (Path(a.b2_base) / "DONE").exists():
            base = {}
            for g in GENS:
                p = Path(a.b2_base) / f"scores_{g}.jsonl"
                res["inputs"][f"B2 backbone scores {g}"] = sha(p)
                sc = B2A.read_jsonl(p)
                base[g] = timing_quantities(sc, probes, M.item_records(sc, probes))
            res["precision_check"] = precision_check(Path(a.b2_base), probes)
        else:
            res["missing"].append("B2 backbone scores (DK-base); B2 progress uses 0 for nats and shares")
        res["part2_B2"] = b2_timing(runs, base)
    if runs:
        guarded("B2 part 2", do_b2_timing)
        guarded("account cells", lambda: res.update(accounts=account_cells(res)))

    def do_w6():
        p = Path(a.w6) / "w6_items.jsonl.gz"
        res["inputs"]["W6 items"] = sha(p)
        w6 = defaultdict(lambda: {"final": []})
        for x in read_jsonl(p):
            w6[(x["gen"], x["label"], x["seed"])]["final"].append(
                M.make_record({k: x[k] for k in ("probe_id", "gen", "type", "hist_len", "key")},
                              x["L_settled"], x["L_twin"]["neutral"], x["L_twin"]))
        res["part1_W6"] = part1(dict(w6), W6_ARMS, W6_CONTRASTS, W6_TYPES, "final", competent=False)

    def do_w6_curves():
        cp = Path(a.w6) / "w6_curves.json"
        res["inputs"]["W6 curves"] = sha(cp)
        cur = json.load(open(cp))
        res["inputs"]["W6 provenance"] = {k: cur.get(k) for k in ("w6src_commit", "probes_sha", "probes_sha_matches_W6",
                                                                   "config_probes_sha_matches", "total_steps",
                                                                   "start_LR1_max_abs_diff", "start_LR1_rows_compared")}
        if (cur.get("start_LR1_max_abs_diff") or 0) > 0.05:
            log(f"W6: re-scored LR1 start differs from W6's stored scores by up to {cur['start_LR1_max_abs_diff']:.3f} "
                "nats (tolerance 0.05; W6 stores 4 decimals and float16 models): step 0 is read with this caveat")
        res["part2_W6"] = curve_timing(w6_series(cur, cur.get("total_steps", 2000)),
                                       (("shift", "auc_neutral", "shift", "logit_auc_neutral"),
                                        ("E", "auc_neutral", "Ep", "logit_auc_neutral")),
                                       {"shift": "prob", "E": "nats", "Ep": "prob", "auc_neutral": "auc",
                                        "logit_auc_neutral": "logit"}, world_avg=True,
                                       resolution=f"Resolution: the first interval is 0 to {125 / cur.get('total_steps', 2000):.4f} of training (step 125 of {cur.get('total_steps', 2000)}).")
    if a.w6 and (Path(a.w6) / "DONE").exists():
        guarded("W6 part 1", do_w6)
        guarded("W6 part 2", do_w6_curves)
    else:
        res["missing"].append("W6 items and curves (DK-w6)")

    def do_w2():
        res["inputs"]["W2 curves"] = sha(a.w2)
        res["part2_W2"] = curve_timing(w2_series(json.load(open(a.w2))),
                                       (("nats", "auc", "prob_shift", "logit_auc"), ("nats", "mass", "prob_shift", "logit_mass")),
                                       {"nats": "nats", "prob_shift": "prob", "auc": "auc", "logit_auc": "logit",
                                        "mass": "prob", "logit_mass": "logit"}, world_avg=False,
                                       resolution="Resolution: checkpoints at steps 2, 4, 6, 9, 13, 18, 25, 37, about 75, "
                                                  "124 and the end (173-174); the first interval is about 1% of training.")
    if getattr(a, "no_w2", False):
        res["missing"].append("W2 curves (W2 checkout failed its tag check)")
    elif a.w2 and Path(a.w2).exists():
        guarded("W2 part 2", do_w2)
    else:
        res["missing"].append("W2 curves")

    def do_t0():
        h = sha(a.t0)
        res["inputs"]["T0 metrics"] = h
        if h != T0_SHA:
            raise ValueError(f"T0 metrics hash {h} differs from {T0_SHA}")
        res["part2_T0"] = curve_timing(t0_series(json.load(open(a.t0))),
                                       (("nats", "auc", "share_moved", "logit_auc"), ("dz", "auc", "share_moved", "logit_auc")),
                                       {"nats": "nats", "dz": "dz", "share_moved": "share", "auc": "auc", "logit_auc": "logit"},
                                       world_avg=False,
                                       resolution="Resolution: the first interval is 0 to 1/6 of training.")
    if a.t0 and Path(a.t0).exists():
        guarded("T0 part 2", do_t0)
    else:
        res["missing"].append("T0 metrics")
    return res


def write_atomic(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2-runs", required=True); ap.add_argument("--b2-probes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--b2-base"); ap.add_argument("--w6")
    ap.add_argument("--w2"); ap.add_argument("--t0")
    ap.add_argument("--no-probe-sha-check", dest="check_probe_sha", action="store_false")
    ap.add_argument("--no-w2", action="store_true", help="the W2 checkout failed its tag check: do not read W2 curves")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = analyse(a)
    write_atomic(out / "DK_metrics.json", json.dumps(res, indent=1, default=float))
    write_atomic(out / "DK_report.md", report(res))
    with open(out / "SHA256SUMS", "w") as fsum:
        for n in ("DK_metrics.json", "DK_report.md"):
            fsum.write(f"{sha(out / n)}  {n}\n")
    print("written", out, "missing:", res["missing"], flush=True)


if __name__ == "__main__":
    main()
