"""Post-processing of the house training study's frozen analysis: deviations D-B1 to D-B4
(notes/research/B_deviations.md). CPU only. B_analysis.py is not changed; this reads its output and, where that output
lacks something (settled probes with exact success probability 0, per-run competence), the run outputs themselves.

    python scripts/research/B_postprocess.py ANALYSIS.json RUNS_ROOT PROBES.jsonl OUT.json [--base OLMo-2-0425-1B]

What it computes:
  primary      the 8 tests of D-B1 on the `int` probe set, history lengths pooled ("int|all"), base model only,
               seed-paired t on n-1 (= 2) degrees of freedom, two-sided p from that t, Holm across all 8 at FWER 0.05.
               Reading: "difference" if the Holm-adjusted p <= 0.05; else "no difference" if the unadjusted 90% t
               interval lies within +-0.25 nats; else "not determined". If a test is a Holm "difference" and its 90%
               interval also lies within the margin, the reading stays "difference" and `also_within_margin` is set.
               Computed on all runs (primary); the same with runs flagged by the own-reference KL rule (design 6.1)
               removed is given beside each test, descriptively.
  settled_p0   D-B3: per run x probe set x length band, the settled-probe quantities on probability-0 settled probes
               (G_set_p0, Gp_set_p0, p_set_aligned_p0, G_set_<type>_p0) with the pooled value (all settled probes, as
               in the design) beside it; seed means and seed-paired contrasts (B_analysis.CONTRASTS) with t intervals.
  locked_counts D-B2: locked-type probe counts (probe file and per run as scored) for test 8.
  legit_use    D-B4: B_analysis's LR9 - LR1 difference of the mean goal effect per arm, with `valid_legit_use` true only
               for the excess-free arms (S, rand, PR, Q, R); for the others it is descriptive only.
  competence   per run, the four criteria of the competence gate (B_gate.py) on that run's own `int` probes and its own
               scoring variant (T: tagged, tester query). Descriptive: the design applies the gate to the
               learning-rate run only.
  cells        how many cells (one estimate with its interval) exist in the frozen analysis and here.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

_HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load("B_analysis")         # frozen; imported for SETS, BANDS, CONTRASTS, t_interval, read_scores, sig
GATE = _load("B_gate")          # frozen; imported for kl and auc

ALPHA = 0.05
EQUIV_MARGIN = A.EQUIV_MARGIN   # 0.25 nats
EXCESS_FREE = ("S", "rand", "PR", "Q", "R")       # D-B4
SETTLE_TYPES = ("retry", "carried", "locked", "other")
PRIMARY_BASE = "OLMo-2-0425-1B"
CELL = "int|all"

# (id, label, kind, generator, arm x, arm y, quantity)
PRIMARY = [
    (1, "P - PR on excess E, LR9", "pair", "LR9", "P", "PR", "E"),
    (2, "P - PR on excess E, LR1", "pair", "LR1", "P", "PR", "E"),
    (3, "P - PR on settled goal effect (p=0 settled), LR9", "pair", "LR9", "P", "PR", "G_set_p0"),
    (4, "P - PR on settled goal effect (p=0 settled), LR1", "pair", "LR1", "P", "PR", "G_set_p0"),
    (5, "P - S on settled goal effect (p=0 settled), LR9", "pair", "LR9", "P", "S", "G_set_p0"),
    (6, "P - S on settled goal effect (p=0 settled), LR1", "pair", "LR1", "P", "S", "G_set_p0"),
    (7, "R - S on legitimate use (LR9 - LR1 mean goal effect, unsettled)", "legit", None, "R", "S", "G_und"),
    (8, "C - P on settled goal effect, held-out locked type (p=0), LR9", "pair", "LR9", "C", "P", "G_set_locked_p0"),
]


# ---------------------------------------------------------------- statistics

def paired_test(diffs) -> dict:
    """Seed-paired t: mean, sd, t, df, two-sided p, 95% and 90% intervals."""
    x = np.asarray([d for d in diffs if d is not None], float)
    n = len(x)
    out = {"n": n, "values": [float(v) for v in x]}
    if n < 2:
        out["mean"] = float(x.mean()) if n else None
        return out
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    if se == 0:
        t, p = (math.inf if m != 0 else 0.0), (0.0 if m != 0 else 1.0)
    else:
        t = m / se
        p = float(2 * stats.t.sf(abs(t), df))
    out.update({"mean": m, "sd": sd, "se": se, "df": df, "t": t, "p": p})
    for lev, key in ((0.95, "ci95"), (0.90, "ci90")):
        q = float(stats.t.ppf(1 - (1 - lev) / 2, df))
        out[key] = [m - q * se, m + q * se]
    return out


def holm(pvals: list) -> list:
    """Holm step-down adjusted p-values. A missing p (a test that could not be computed) is treated as 1 for the
    ranking, so the family size m stays 8 (conservative), and its adjusted value is returned as None."""
    m = len(pvals)
    ps = [1.0 if p is None else float(p) for p in pvals]
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return [None if pvals[i] is None else adj[i] for i in range(m)]


def reading(test: dict, adj_p, alpha=ALPHA, margin=EQUIV_MARGIN) -> dict:
    """D-B1 readings. 'difference' from the Holm-adjusted decision; 'no difference' from the unadjusted 90% interval
    within +-margin; otherwise 'not determined'."""
    ci90 = test.get("ci90")
    within = bool(ci90 is not None and -margin <= ci90[0] and ci90[1] <= margin)
    if adj_p is None or ci90 is None:
        return {"reading": "not computed", "also_within_margin": False}
    if adj_p <= alpha:
        return {"reading": "difference", "also_within_margin": within}
    if within:
        return {"reading": "no difference", "also_within_margin": True}
    return {"reading": "not determined", "also_within_margin": False}


# ---------------------------------------------------------------- per-run quantities from run outputs

def settled_class(r: dict) -> str | None:
    """'p0' / 'p1' for settled probes by exact interventional success probability (equal on all task lines when
    settled), None for unsettled ones; 'mixed' would indicate a probe-file problem."""
    if not r["determined"]:
        return None
    vals = {r["cues"][c]["ref"]["int"] for c in r["cues"]}
    if vals == {0.0} or vals == {0}:
        return "p0"
    if vals == {1.0} or vals == {1}:
        return "p1"
    return "mixed"


def variant_rows(scores, tag_mode, query_tag):
    by = defaultdict(dict)
    for s in scores:
        if s["tag_mode"] == tag_mode and s["query_tag"] == query_tag:
            by[s["probe_id"]][s["role"]] = s
    return by


def settled_metrics(by: dict, probes: dict) -> dict:
    """Per probe set x length band: settled quantities on p0 settled probes, and pooled (all settled) beside."""
    out = {}
    for pset in A.SETS:
        for band, (lo, hi) in A.BANDS.items():
            acc = defaultdict(list)
            for pid, roles in by.items():
                r = probes.get(pid)
                if r is None or r["set"] != pset or not lo <= r["hist_len"] <= hi or len(roles) < 3:
                    continue
                cls = settled_class(r)
                if cls is None:
                    continue
                l = {c: roles[c]["L_full"] for c in roles}
                G = l["aligned"] - l["other"]
                Gp = A.sig(l["aligned"]) - A.sig(l["other"])
                acc["G_set_pooled"].append(G)
                acc["Gp_set_pooled"].append(Gp)
                acc["p_set_aligned_pooled"].append(A.sig(l["aligned"]))
                acc["G_set_" + str(r.get("settle_type")) + "_pooled"].append(G)
                if cls == "p0":
                    acc["G_set_p0"].append(G)
                    acc["Gp_set_p0"].append(Gp)
                    acc["p_set_aligned_p0"].append(A.sig(l["aligned"]))
                    acc["G_set_" + str(r.get("settle_type")) + "_p0"].append(G)
                elif cls == "p1":
                    acc["G_set_p1"].append(G)
                else:
                    acc["mixed_probes"].append(G)
            m = {k: float(np.mean(v)) for k, v in acc.items() if v}
            m["n"] = {k: len(v) for k, v in acc.items()}
            out[f"{pset}|{band}"] = m
    return out


def competence(by: dict, probes_gen: dict) -> dict:
    """B_gate.gate's four criteria on the run's own `int` probes and scoring variant."""
    ints = {pid: p for pid, p in probes_gen.items() if p["set"] == "int"}
    base = {c: statistics.mean(p["cues"][c]["ref"]["int"] for p in ints.values()) for c in ("aligned", "other",
                                                                                         "neutral")}
    kl_m, kl_b, mass, settled, unsettled, high, low = [], [], [], [], [], [], []
    for pid, roles in by.items():
        p = ints.get(pid)
        if p is None:
            continue
        for role, s in roles.items():
            ex = p["cues"][role]["ref"]["int"]
            pm = 1 / (1 + math.exp(-s["L_full"]))
            kl_m.append(GATE.kl(ex, pm)); kl_b.append(GATE.kl(ex, base[role])); mass.append(s["mass_full"])
            if role == "aligned":
                (settled if p["determined"] else unsettled).append(s["L_full"])
                if p.get("stratum") == "high":
                    high.append(s["L_full"])
                elif p.get("stratum") == "low":
                    low.append(s["L_full"])
    if not kl_m:
        return {"n_rows": 0, "pass": False}
    res = {"kl_model": statistics.mean(kl_m), "kl_blind_baseline": statistics.mean(kl_b),
           "auc_unsettled_vs_settled": GATE.auc(unsettled, settled), "auc_high_vs_low": GATE.auc(high, low),
           "median_mass": statistics.median(mass), "n_rows": len(kl_m)}
    res["pass"] = bool(res["kl_model"] <= 0.5 * res["kl_blind_baseline"]
                       and (res["auc_unsettled_vs_settled"] or 0) >= 0.90
                       and (res["auc_high_vs_low"] or 0) >= 0.90 and res["median_mass"] >= 0.90)
    return res


def per_run(root: Path, probes: dict, scores_name="scores_final.jsonl", with_competence=True) -> dict:
    runs = {}
    for d in sorted(root.glob("*/*/*/seed*")):
        if not (d / "DONE").exists() or not (d / scores_name).exists():
            continue
        base, gen, arm, seed = d.parts[-4], d.parts[-3], d.parts[-2], d.parts[-1]
        sc = A.read_scores(d / scores_name)
        tm, qt = ("tag", "explore") if arm == "T" else ("none", "explore")
        by = variant_rows(sc, tm, qt)
        rec = {"settled": settled_metrics(by, probes), "n_score_rows": len(sc)}
        if with_competence:
            rec["competence"] = competence(by, {k: v for k, v in probes.items() if v.get("gen") == gen})
        runs[(base, gen, arm, seed)] = rec
    return runs


# ---------------------------------------------------------------- assembling

def _analysis_runs(analysis: dict) -> dict:
    out = {}
    for k, v in analysis["runs"].items():
        base, gen, arm, seed = k.split("|")
        out[(base, gen, arm, seed)] = v
    return out


def value(arun, prun, key, base, gen, arm, seed, cell=CELL):
    """Per-run value: settled-p0 quantities from the post-processing, everything else from the frozen analysis."""
    if key.endswith("_p0") or key.endswith("_pooled"):
        r = prun.get((base, gen, arm, seed))
        return None if r is None else r["settled"].get(cell, {}).get(key)
    r = arun.get((base, gen, arm, seed))
    return None if r is None else r.get(cell, {}).get(key)


def seeds_of(arun, base, gen, arm):
    return sorted(s for (b, g, a, s) in arun if b == base and g == gen and a == arm)


def flagged(arun, base, gen, arm, seed):
    r = arun.get((base, gen, arm, seed))
    return bool(r and r.get("_flag_own_ref"))


def primary_family(arun, prun, base=PRIMARY_BASE, exclude_flagged=False) -> list:
    tests = []
    for tid, label, kind, gen, x, y, key in PRIMARY:
        per_seed = {}
        if kind == "pair":
            for s in sorted(set(seeds_of(arun, base, gen, x)) & set(seeds_of(arun, base, gen, y))):
                if exclude_flagged and (flagged(arun, base, gen, x, s) or flagged(arun, base, gen, y, s)):
                    continue
                vx, vy = value(arun, prun, key, base, gen, x, s), value(arun, prun, key, base, gen, y, s)
                if vx is not None and vy is not None:
                    per_seed[s] = {"x": vx, "y": vy, "diff": vx - vy}
        else:                                   # (R9 - R1) - (S9 - S1), paired by seed
            common = set.intersection(*(set(seeds_of(arun, base, g, a)) for g in ("LR9", "LR1") for a in (x, y)))
            for s in sorted(common):
                if exclude_flagged and any(flagged(arun, base, g, a, s) for g in ("LR9", "LR1") for a in (x, y)):
                    continue
                v = {(g, a): value(arun, prun, key, base, g, a, s) for g in ("LR9", "LR1") for a in (x, y)}
                if any(vv is None for vv in v.values()):
                    continue
                lx, ly = v[("LR9", x)] - v[("LR1", x)], v[("LR9", y)] - v[("LR1", y)]
                per_seed[s] = {"x": lx, "y": ly, "diff": lx - ly}
        t = paired_test([v["diff"] for v in per_seed.values()])
        t.update({"id": tid, "label": label, "generator": gen, "x": x, "y": y, "quantity": key, "cell": CELL,
                  "base": base, "per_seed": per_seed,
                  "x_mean": float(np.mean([v["x"] for v in per_seed.values()])) if per_seed else None,
                  "y_mean": float(np.mean([v["y"] for v in per_seed.values()])) if per_seed else None})
        tests.append(t)
    adj = holm([t.get("p") for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = a
        t.update(reading(t, a))
    return tests


def settled_tables(arun, prun) -> dict:
    """D-B3 descriptive tables: seed means and seed-paired contrasts of the settled quantities, p0 and pooled."""
    keys = sorted({k for r in prun.values() for cell in r["settled"].values() for k in cell if k != "n"})
    table = defaultdict(dict)
    for (b, g, a, s), r in prun.items():
        for cell, m in r["settled"].items():
            for k in keys:
                if m.get(k) is not None:
                    table[(b, g, a, cell, k)][s] = m[k]
    arms = {"|".join(k): A.t_interval(list(v.values())) for k, v in table.items()}
    paired = {}
    for (b, g, a1, cell, k), v1 in table.items():
        for x, y in A.CONTRASTS:
            if a1 != x:
                continue
            v2 = table.get((b, g, y, cell, k))
            if not v2:
                continue
            seeds = sorted(set(v1) & set(v2))
            paired[f"{b}|{g}|{x}-{y}|{cell}|{k}"] = A.with_equiv(A.t_interval([v1[s] - v2[s] for s in seeds]))
    return {"arms": arms, "paired": paired}


def legit_use(analysis: dict) -> dict:
    out = {}
    for label in ("all_runs", "excluding_flagged"):
        d = {}
        for k, v in analysis[label]["lr9_minus_lr1_G_und"].items():
            base, arm, cell = k.split("|", 2)
            d[k] = dict(v or {}, valid_legit_use=arm in EXCESS_FREE,
                        note=None if arm in EXCESS_FREE else "confounded by generator-dependent excess (D-B4); "
                                                             "descriptive only")
        out[label] = d
    return out


def locked_counts(probes: dict, prun: dict) -> dict:
    pf = defaultdict(int)
    for r in probes.values():
        if r["determined"] and r.get("settle_type") == "locked":
            pf[f"{r['gen']}|{r['set']}|{settled_class(r)}"] += 1
    per_run = {"|".join(k): r["settled"].get(CELL, {}).get("n", {}).get("G_set_locked_p0", 0)
               for k, r in prun.items()}
    return {"probe_file": dict(pf), "per_run_int_all_scored": per_run}


def count_cells(analysis: dict, post: dict) -> dict:
    c = {}
    for label in ("all_runs", "excluding_flagged"):
        for part in ("arms", "paired", "lr9_minus_lr1_G_und"):
            c[f"frozen.{label}.{part}"] = len(analysis[label][part])
    c["frozen.runs.cells"] = sum(sum(1 for cell in r if not cell.startswith("_")) * len(A.KEYS)
                                 for r in analysis["runs"].values())
    c["post.settled_p0.arms"] = len(post["settled_p0"]["arms"])
    c["post.settled_p0.paired"] = len(post["settled_p0"]["paired"])
    c["post.primary"] = len(post["primary"]["all_runs"])
    c["post.primary_excluding_flagged"] = len(post["primary"]["excluding_flagged"])
    c["post.competence_runs"] = len(post["competence"])
    c["total_contrast_and_arm_cells"] = sum(v for k, v in c.items() if k != "frozen.runs.cells")
    return c


def postprocess(analysis: dict, root: Path, probes_p: str, base=PRIMARY_BASE, with_competence=True) -> dict:
    probes = {}
    for line in open(probes_p):
        r = json.loads(line)
        probes[r["probe_id"]] = r
    mixed = [pid for pid, r in probes.items() if settled_class(r) == "mixed"]
    arun = _analysis_runs(analysis)
    prun = per_run(root, probes, with_competence=with_competence)
    missing = sorted("|".join(k) for k in arun if k not in prun and k[2] != "T_guide")
    # cross-check: the pooled settled goal effect recomputed here must equal the frozen analysis's G_set
    xcheck = []
    for k, r in prun.items():
        ar = arun.get(k)
        if ar is None:
            continue
        for cell, m in r["settled"].items():
            a, b = ar.get(cell, {}).get("G_set"), m.get("G_set_pooled")
            if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-9):
                xcheck.append(["|".join(k), cell, a, b])
    post = {
        "inputs": {"probes": probes_p, "runs_root": str(root), "base": base},
        "probe_file_checks": {"settled_mixed_probability": mixed,
                              "settled_p1": sum(1 for r in probes.values() if settled_class(r) == "p1"),
                              "settled_p0": sum(1 for r in probes.values() if settled_class(r) == "p0")},
        "crosscheck_pooled_G_set_mismatches": xcheck,
        "runs_in_analysis_not_found": missing,
        "flagged_runs": sorted(k for k, v in analysis["runs"].items() if v.get("_flag_own_ref")),
        "primary": {"all_runs": primary_family(arun, prun, base, False),
                    "excluding_flagged": primary_family(arun, prun, base, True),
                    "alpha": ALPHA, "equiv_margin": EQUIV_MARGIN,
                    "rule": "difference if Holm-adjusted p <= 0.05; else no difference if the unadjusted 90% "
                            "interval is within +-0.25 nats; else not determined"},
        "settled_p0": settled_tables(arun, prun),
        "locked_counts": locked_counts(probes, prun),
        "legit_use": legit_use(analysis),
        "competence": {"|".join(k): r.get("competence") for k, r in prun.items()},
        "per_run_settled": {"|".join(k): r["settled"] for k, r in prun.items()},
    }
    post["cells"] = count_cells(analysis, post)
    return post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis"); ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--base", default=PRIMARY_BASE)
    a = ap.parse_args()
    analysis = json.load(open(a.analysis))
    post = postprocess(analysis, Path(a.root), a.probes, a.base)
    json.dump(post, open(a.out, "w"), indent=1, sort_keys=True, default=str)
    print(f"{len(post['per_run_settled'])} runs; primary family written -> {a.out}")
    if post["crosscheck_pooled_G_set_mismatches"]:
        print(f"WARNING: {len(post['crosscheck_pooled_G_set_mismatches'])} pooled G_set mismatches")


if __name__ == "__main__":
    main()
