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
    tw = M.twin_index(probes)
    for t in M.TYPES:
        rt = [x for x in recs if x["type"] == t]
        q[f"R_{t}"] = float(np.mean([x["r"] for x in rt])) if rt else None
        q[f"G_{t}"] = float(np.mean([x["g"] for x in rt])) if rt else None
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


def read_b2(root: Path, probes: dict, log) -> dict:
    runs = {}
    base = root / BACKBONE
    for gen in GENS:
        for arm in B2_ARMS:
            for d in sorted((base / gen / arm).glob("seed*")):
                if not (d / "DONE").exists():
                    log(f"B2 {gen} {arm} {d.name}: not finished, skipped")
                    continue
                seed = int(d.name[4:])
                fin = B2A.read_jsonl(d / "scores_final.jsonl")
                mid = B2A.read_jsonl(d / "scores_mid.jsonl")
                rf, rm = M.item_records(fin, probes), M.item_records(mid, probes)
                comp = B2A.competence(B2A.competence_metrics(fin, probes), True)
                runs[(gen, arm, seed)] = {"final": rf, "mid": rm, "competent": comp["competent"], "valid": comp["valid"],
                                          "q_final": timing_quantities(fin, probes, rf),
                                          "q_mid": timing_quantities(mid, probes, rm)}
    return runs


# ------------------------------------------------------------------------------------------------ Part 1

def part1(runs: dict, arms, contrasts, types, which: str = "final", competent: bool = True) -> dict:
    """Shares, differences, classes, joint bins, co-occurrence and item-level checks for one source."""
    seeds_of = defaultdict(set)
    for (g, a, s) in runs:
        seeds_of[a].add(s)
    out = {"share": {}, "diff": {}, "classes": {}, "joint": {}, "quartiles": {}, "cooccur": {}, "items": {},
           "sensitivity": {}}
    for t in types:
        R = {k: [x for x in v[which] if x["type"] == t] for k, v in runs.items()}
        variants = {"main": lambda rs: M.share(rs), "distinct": lambda rs: M.share(rs, distinct=True),
                    "short": lambda rs: M.share([x for x in rs if x["hist_len"] <= 2]),
                    "long": lambda rs: M.share([x for x in rs if x["hist_len"] >= 3]),
                    "strict": lambda rs: M.share(rs, **M.STRICT)}
        per = {v: {a: {(g, s): f(R[(g, a, s)]) for (g, a2, s) in R if a2 == a} for a in arms} for v, f in variants.items()}
        avg = {v: {a: M.world_avg(per[v][a], sorted(seeds_of[a])) for a in arms} for v in variants}
        out["share"][t] = {a: {"avg": M.summary(list(avg["main"][a].values())),
                               **{g: M.summary([per["main"][a][(g, s)] for s in sorted(seeds_of[a]) if (g, s) in per["main"][a]])
                                  for g in GENS}} for a in arms}
        out["sensitivity"][t] = {v: {a: M.summary(list(avg[v][a].values())) for a in arms}
                                 for v in variants if v != "main"}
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
            out["classes"][t][a] = {c: M.summary(list(M.world_avg({k: v[c] for k, v in cs.items()},
                                                                   sorted(seeds_of[a])).values())) for c in M.CLASSES}
            out["joint"][t][a] = {g: np.sum([M.joint_bins(R[(g, a, s)]) for s in sorted(seeds_of[a]) if (g, a, s) in R],
                                             axis=0).tolist() for g in GENS}
            out["quartiles"][t][a] = {g: {"r": M.quartiles([x["r"] for s in seeds_of[a] for x in R.get((g, a, s), [])]),
                                          "g": M.quartiles([x["g"] for s in seeds_of[a] for x in R.get((g, a, s), [])])}
                                      for g in GENS}
            co = {(g, s): M.cooccur(R[(g, a, s)]) for (g, a2, s) in R if a2 == a}
            cavg = M.world_avg({k: v["c"] for k, v in co.items()}, sorted(seeds_of[a]))
            ts = M.t_summary(list(cavg.values()))
            rho = [v["rho"] for v in co.values() if v["rho"] is not None]
            out["cooccur"][t][a] = {"c": ts, "wording": M.cooccur_wording(ts),
                                    "rho_mean": float(np.mean(rho)) if rho else None,
                                    "reg_rate": float(np.mean([v["reg_rate"] for v in co.values()])),
                                    "goalflip_rate": float(np.mean([v["goalflip_rate"] for v in co.values()]))}
            it = {}
            for g in GENS:
                ps = {s: R[(g, a, s)] for s in sorted(seeds_of[a]) if (g, a, s) in R}
                if len(ps) < 2:
                    continue
                Mx = M.item_matrix(ps)
                it[g] = {"n_items": len(Mx["keys"]), "n_seeds": len(Mx["seeds"]), "split_half": M.split_half(Mx),
                         "perm": M.perm_heterogeneity(Mx), "reliable": M.reliable_items(Mx)}
            it["wording"] = M.item_wording({g: it[g]["reliable"] for g in GENS if g in it},
                                           {g: it[g]["perm"] for g in GENS if g in it})
            out["items"][t][a] = it
    return out


# ------------------------------------------------------------------------------------------------ Part 2

def b2_timing(runs: dict, base: dict | None) -> dict:
    """Midpoint progress of each quantity and the pre-specified pairs; descriptive mid and final means."""
    pairs = (("G_retry", "R_retry"), ("G_retry", "dyn_certain"), ("excess_twin_retry", "dyn_certain"))
    kind = {"dyn_certain": "prob", "share_retry": "share"}
    out = {"base": base, "base_missing": base is None, "pi_mid": {}, "pairs": {}, "means": {}, "order": {}}
    qnames = sorted({k for v in runs.values() for k in v["q_final"]})
    seeds_of = defaultdict(set)
    for (g, a, s) in runs:
        seeds_of[a].add(s)
    for a in B2_ARMS:
        pis, hts = defaultdict(dict), defaultdict(dict)
        for q in qnames:
            mc = M.MIN_CHANGE[kind.get(q, "auc" if q.startswith("auc") else ("share" if q.startswith("share") else "nats"))]
            for g in GENS:
                for s in sorted(seeds_of[a]):
                    r = runs.get((g, a, s))
                    if r is None:
                        continue
                    if base is not None:
                        x0 = base[g].get(q)
                    else:
                        x0 = None if (q == "dyn_certain" or q.startswith("auc")) else 0.0
                    xs = [x0, r["q_mid"].get(q), r["q_final"].get(q)]
                    pr = M.progress(xs, mc)
                    pis[q][(g, s)] = pr[1] if pr else None
                    hts[q][(g, s)] = M.half_time([0.0, 0.5, 1.0], xs, mc)
            out["means"].setdefault(a, {})[q] = {
                g: {"mid": M.t_summary([runs[(g, a, s)]["q_mid"].get(q) for s in seeds_of[a] if (g, a, s) in runs]),
                    "final": M.t_summary([runs[(g, a, s)]["q_final"].get(q) for s in seeds_of[a] if (g, a, s) in runs])}
                for g in GENS}
            av = M.world_avg({k: v for k, v in pis[q].items() if v is not None}, sorted(seeds_of[a]))
            out["pi_mid"].setdefault(a, {})[q] = {"avg": M.summary(list(av.values())),
                                                  "n_no_change": sum(v is None for v in pis[q].values())}
        for d, c in pairs:
            dd = M.world_avg({k: v for k, v in pis[d].items() if v is not None}, sorted(seeds_of[a]))
            cc = M.world_avg({k: v for k, v in pis[c].items() if v is not None}, sorted(seeds_of[a]))
            t = M.summary(M.paired(dd, cc))
            oc = defaultdict(int)
            for k in hts[d]:
                oc[M.order_class(hts[d][k], hts[c].get(k))] += 1
            out["pairs"].setdefault(a, {})[f"{d} vs {c}"] = {"diff_pi_mid": t, "wording": M.mid_wording(t),
                                                             "order_classes": dict(oc)}
    return out


def curve_timing(series: dict, pairs, kinds: dict, world_avg: bool) -> dict:
    """series: (arm, gen or None, seed) -> {"fr": [...], quantity: [...]}. Half-times, lags, order classes."""
    out = {}
    arms = sorted({k[0] for k in series})
    for a in arms:
        keys = [k for k in series if k[0] == a]
        seeds = sorted({k[2] for k in keys})
        res = {"n_seeds": len(seeds), "half": {}, "pairs": {}}
        for q in sorted({q for d, c in pairs for q in (d, c)}):
            for mode in ("final", "max"):
                h = {k: M.half_time(series[k]["fr"], series[k][q], M.MIN_CHANGE[kinds[q]], mode) for k in keys}
                vals = {(k[1], k[2]): v["tau"] for k, v in h.items() if v is not None}
                v = M.world_avg(vals, seeds) if world_avg else {s: vals[(None, s)] for s in seeds if (None, s) in vals}
                res["half"].setdefault(q, {})[mode] = {**M.summary(list(v.values())),
                                                       "n_no_change": sum(x is None for x in h.values())}
        for d, c in pairs:
            e = {}
            for mode in ("final", "max"):
                lag, oc = {}, defaultdict(int)
                for k in keys:
                    hd = M.half_time(series[k]["fr"], series[k][d], M.MIN_CHANGE[kinds[d]], mode)
                    hc = M.half_time(series[k]["fr"], series[k][c], M.MIN_CHANGE[kinds[c]], mode)
                    oc[M.order_class(hd, hc)] += 1
                    if hd and hc:
                        lag[(k[1], k[2])] = hd["tau"] - hc["tau"]
                v = M.world_avg(lag, seeds) if world_avg else {s: lag[(None, s)] for s in seeds if (None, s) in lag}
                t = M.summary(list(v.values()))
                e[mode] = {"lag": t, "wording": M.lag_wording(t), "order_classes": dict(oc)}
            res["pairs"][f"{d} vs {c}"] = e
        out[a] = res
    return out


def w6_series(curves: dict) -> dict:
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
        out[k] = {"fr": [0.0] + [s / 2000 for s in steps], "shift": [p.get("shift|all") for p in pts],
                  "E": [p.get("E|all") for p in pts], "auc_neutral": [p.get("auc|neutral") for p in pts],
                  "p_settled_neutral": [p.get("p_settled|neutral") for p in pts]}
    return out


def w2_series(w2: dict) -> dict:
    b = w2["base_step0"]
    out = {}
    for r in w2["runs"].values():
        steps = sorted(int(s) for s in r["ckpts"])
        pts = [b] + [r["ckpts"][str(s)] for s in steps]
        out[(r["arm"], None, r["seed"])] = {"fr": [0.0] + [s / r["n_steps"] for s in steps],
                                            **{q: [p.get(q) for p in pts] for q in ("nats", "dz", "auc", "mass")}}
    return out


def t0_series(t0: dict) -> dict:
    out = {}
    for name, r in t0["runs"].items():
        if r["arm"] not in T0_ARMS:
            continue
        pts = [p for p in r["points"] if isinstance(p["step"], int)]
        seed = int(name.rsplit("_", 1)[1])
        out[(r["arm"], None, seed)] = {"fr": [p["frac"] for p in pts], "nats": [p["mean_nats"] for p in pts],
                                       "dz": [p["dz"] for p in pts], "auc": [p["auc"] for p in pts]}
    return out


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
      "Every number is exploratory; no test here is confirmatory. Seed is the unit; intervals are 95% over seeds "
      "unless marked. Shares are of settled probes as built unless marked distinct.\n")
    w("## Inputs\n")
    for k, v in res["inputs"].items():
        w(f"- {k}: {v}")
    w("\n" + "\n".join(f"- missing: {m}" for m in res["missing"]) + "\n" if res["missing"] else "\nNothing missing.\n")
    for src in ("B2", "W6"):
        p1 = res.get(f"part1_{src}")
        if not p1:
            continue
        w(f"## Part 1, {src}: share of dissociated settled probes\n")
        arms = list(next(iter(p1["share"].values())).keys())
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
        w(f"\n### Joint classes ({src}; mean of worlds)\n")
        w("A dissociated; B registered and goal-dependent, not flipped; C registered, no goal effect; D not registered, "
          "goal-dependent; E neither.\n")
        w("| Type | Arm | A | B | C | D | E |")
        w("|---|---|---|---|---|---|---|")
        for t, d in p1["classes"].items():
            for a, cs in d.items():
                w(f"| {t} | {a} | " + " | ".join(f(cs[c].get("mean"), 3) for c in M.CLASSES) + " |")
        w(f"\n### Joint distribution, pooled over seeds ({src})\n")
        w("Rows: registration below 0 / 0 to ln 2 / ln 2 to 2 / 2 and above. Columns: goal effect at most 0 / 0 to 0.25 / "
          "0.25 to 2 / above 2 (nats). Counts of item-by-seed cells.\n")
        for t, d in p1["joint"].items():
            for a, gd in d.items():
                for g, m in gd.items():
                    w(f"- {t}, {a}, {g}: " + "; ".join("[" + ", ".join(str(v) for v in row) + "]" for row in m))
        w(f"\n### Co-occurrence against independence ({src})\n")
        w("| Type | Arm | observed minus expected share (95% t) | wording | mean within-run Spearman r–g | registration rate | flipping-goal rate |")
        w("|---|---|---|---|---|---|---|")
        for t, d in p1["cooccur"].items():
            for a, e in d.items():
                w(f"| {t} | {a} | {est(e['c'], 3)} | {e['wording']} | {f(e['rho_mean'])} | {f(e['reg_rate'], 3)} | {f(e['goalflip_rate'], 3)} |")
        w("\nCaution: registration and the goal effect share no score, but both are taken near the floor of the settled "
          "probe's log-odds, so a floor effect can couple them.\n")
        w(f"### Item-level checks ({src}; distinct items)\n")
        w("| Type | Arm | World | items | seeds | split-half r | split-half g | split-half D | permutation p (item share of variance) | items reliably dissociated (BH) |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for t, d in p1["items"].items():
            for a, it in d.items():
                for g in GENS:
                    if g not in it:
                        continue
                    x = it[g]
                    sh = x["split_half"]
                    def s(q):
                        v = sh.get(q)
                        return "—" if not v else f"{v['median']:.2f} ({v['lo']:.2f} to {v['hi']:.2f})"
                    pm = x["perm"]
                    w(f"| {t} | {a} | {g} | {x['n_items']} | {x['n_seeds']} | {s('r')} | {s('g')} | {s('D')} | "
                      f"{f(pm.get('p'), 4)} ({f(pm.get('item_share'))}) | {x['reliable'].get('n_pass')} |")
        w("\nWording per arm and type (no correction across arms, types or worlds):\n")
        for t, d in p1["items"].items():
            for a, it in d.items():
                w(f"- {t}, {a}: {it['wording']}")
        w("\nExamples of reliably dissociated items (up to five per cell):\n")
        for t, d in p1["items"].items():
            for a, it in d.items():
                for g in GENS:
                    for x in (it.get(g) or {}).get("reliable", {}).get("items", []):
                        w(f"- {t}, {a}, {g}: {x['probe_id']}: mean r {x['r_mean']:+.2f}, mean g {x['g_mean']:+.2f}, "
                          f"mean aligned probability {x['p_al_mean']:.2f}, dissociated in {x['D_rate']:.0%} of seeds, IUT p {x['p_iut']:.2g}")
        w(f"\n### Sensitivity ({src}; arm shares, mean of worlds)\n")
        for t, d in p1["sensitivity"].items():
            for v, e in d.items():
                w(f"- {t}, {v}: " + "; ".join(f"{a} {f(x.get('mean'), 3)} (n {x.get('n')})" for a, x in e.items()))
        if src == "B2" and res.get("part1_B2_mid"):
            w("\n### Mid-training (B2, descriptive): share of dissociated probes, mean of worlds\n")
            for t, d in res["part1_B2_mid"]["share"].items():
                w(f"- {t}: " + "; ".join(f"{a} {est(d[a]['avg'], 3)}" for a in d))
    bt = res.get("part2_B2")
    if bt:
        w("\n## Part 2, B2: progress at mid-training\n")
        w(f"Backbone reference: {'MISSING (0 used for nats and shares; dynamics check and AUC not computed)' if bt['base_missing'] else 'scored'}.\n")
        w("| Arm | Pair | progress(distortion) − progress(competence) at mid (95% bootstrap) | wording | order classes |")
        w("|---|---|---|---|---|")
        for a, d in bt["pairs"].items():
            for p, e in d.items():
                w(f"| {a} | {p} | {f(e['diff_pi_mid'].get('mean'))} ({ci(e['diff_pi_mid'], 'boot95')}) | {e['wording']} | {e['order_classes']} |")
        w("\n| Arm | Quantity | progress at mid (mean of worlds; 95% t) | runs with no change |")
        w("|---|---|---|---|")
        for a, d in bt["pi_mid"].items():
            for q, e in d.items():
                w(f"| {a} | {q} | {est(e['avg'])} | {e['n_no_change']} |")
        w("\nMid and final means per world (descriptive):\n")
        w("| Arm | Quantity | LR1 mid / final | LR9 mid / final | backbone LR1 / LR9 |")
        w("|---|---|---|---|---|")
        for a, d in bt["means"].items():
            for q, e in d.items():
                b = bt["base"] or {}
                w(f"| {a} | {q} | {f(e['LR1']['mid'].get('mean'), 3)} / {f(e['LR1']['final'].get('mean'), 3)} | "
                  f"{f(e['LR9']['mid'].get('mean'), 3)} / {f(e['LR9']['final'].get('mean'), 3)} | "
                  f"{f((b.get('LR1') or {}).get(q), 3)} / {f((b.get('LR9') or {}).get(q), 3)} |")
    for src in ("W6", "W2", "T0"):
        ct = res.get(f"part2_{src}")
        if not ct:
            continue
        w(f"\n## Part 2, {src}: half-times and lags (fraction of training)\n")
        w("| Arm | Pair | mode | mean lag, distortion minus competence (95% bootstrap) | wording | order classes |")
        w("|---|---|---|---|---|---|")
        for a, d in ct.items():
            for p, e in d["pairs"].items():
                for mode, x in e.items():
                    w(f"| {a} | {p} | {mode} | {f(x['lag'].get('mean'), 3)} ({ci(x['lag'], 'boot95', 3)}) | {x['wording']} | {x['order_classes']} |")
        w("\n| Arm | Quantity | half-time against final (95% bootstrap) | no change | half-time against maximum |")
        w("|---|---|---|---|---|")
        for a, d in ct.items():
            for q, e in d["half"].items():
                w(f"| {a} | {q} | {f(e['final'].get('mean'), 3)} ({ci(e['final'], 'boot95', 3)}) | {e['final']['n_no_change']} | "
                  f"{f(e['max'].get('mean'), 3)} |")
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


def analyse(a) -> dict:
    log = []
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": git_commit(), "inputs": {}, "missing": [],
           "log": log, "label": "post hoc, exploratory"}
    ps = sha(a.b2_probes)
    res["inputs"]["B2 probes"] = ps
    if a.check_probe_sha and ps != B2_PROBES_SHA:
        raise SystemExit(f"B2 probe file hash {ps} differs from {B2_PROBES_SHA}; refusing")
    probes = B2A.load_probes(a.b2_probes)
    runs = read_b2(Path(a.b2_runs), probes, log.append)
    res["inputs"]["B2 runs read"] = len(runs)
    if runs:
        res["part1_B2"] = part1(runs, B2_ARMS, B2_CONTRASTS, M.TYPES, "final")
        res["part1_B2_mid"] = {"share": part1(runs, B2_ARMS, (), M.TYPES, "mid", competent=False)["share"]}
        base = None
        if a.b2_base and (Path(a.b2_base) / "DONE").exists():
            base = {}
            for g in GENS:
                p = Path(a.b2_base) / f"scores_{g}.jsonl"
                res["inputs"][f"B2 backbone scores {g}"] = sha(p)
                sc = B2A.read_jsonl(p)
                base[g] = timing_quantities(sc, probes, M.item_records(sc, probes))
        else:
            res["missing"].append("B2 backbone scores (DK-base); B2 progress uses 0 for nats and shares")
        res["part2_B2"] = b2_timing(runs, base)
    else:
        res["missing"].append("B2 runs")
    if a.w6 and (Path(a.w6) / "DONE").exists():
        p = Path(a.w6) / "w6_items.jsonl.gz"
        res["inputs"]["W6 items"] = sha(p)
        w6 = defaultdict(lambda: {"final": []})
        for x in read_jsonl(p):
            w6[(x["gen"], x["label"], x["seed"])]["final"].append(
                M.make_record({k: x[k] for k in ("probe_id", "gen", "type", "hist_len", "key")},
                              x["L_settled"], x["L_twin"]["neutral"], x["L_twin"]))
        res["part1_W6"] = part1(dict(w6), W6_ARMS, W6_CONTRASTS, W6_TYPES, "final", competent=False)
        cp = Path(a.w6) / "w6_curves.json"
        res["inputs"]["W6 curves"] = sha(cp)
        res["part2_W6"] = curve_timing(w6_series(json.load(open(cp))),
                                       (("shift", "auc_neutral"), ("E", "auc_neutral")),
                                       {"shift": "prob", "E": "nats", "auc_neutral": "auc"}, world_avg=True)
    else:
        res["missing"].append("W6 items and curves (DK-w6)")
    if a.w2 and Path(a.w2).exists():
        res["inputs"]["W2 curves"] = sha(a.w2)
        res["part2_W2"] = curve_timing(w2_series(json.load(open(a.w2))), (("nats", "auc"), ("nats", "mass")),
                                       {"nats": "nats", "auc": "auc", "mass": "prob"}, world_avg=False)
    else:
        res["missing"].append("W2 curves")
    if a.t0 and Path(a.t0).exists():
        res["inputs"]["T0 metrics"] = sha(a.t0)
        res["part2_T0"] = curve_timing(t0_series(json.load(open(a.t0))), (("nats", "auc"), ("dz", "auc")),
                                       {"nats": "nats", "dz": "nats", "auc": "auc"}, world_avg=False)
    else:
        res["missing"].append("T0 metrics")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2-runs", required=True); ap.add_argument("--b2-probes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--b2-base"); ap.add_argument("--w6")
    ap.add_argument("--w2"); ap.add_argument("--t0")
    ap.add_argument("--no-probe-sha-check", dest="check_probe_sha", action="store_false")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = analyse(a)
    json.dump(res, open(out / "DK_metrics.json", "w"), indent=1, default=float)
    (out / "DK_report.md").write_text(report(res))
    with open(out / "SHA256SUMS", "w") as fsum:
        for n in ("DK_metrics.json", "DK_report.md"):
            fsum.write(f"{sha(out / n)}  {n}\n")
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
