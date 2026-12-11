"""Analysis, screening gate and report of B2, the targeted replication of Workstream B (notes/research/B2_design.md).
CPU only; numpy and scipy.

    python scripts/research/B2_analysis.py analyse RUNS_ROOT PROBES.jsonl OUT_DIR     # metrics, report, SHA256SUMS
    python scripts/research/B2_analysis.py gate    RUNS_ROOT PROBES.jsonl GATE.json   # screening gate (stage 1)

RUNS_ROOT/<base>/<gen>/<arm>/seed<k>/ as written by wf.research.b2.run. Only the primary base model is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

BASE = "OLMo-2-0425-1B"
GENS = ("LR1", "LR9")
ARMS = ("P", "PR", "S", "Q")
PRIMARY_TYPES = ("retry", "locked", "carried")
ALL_TYPES = ("retry", "locked", "carried", "elsewhere", "certain")
STAGE1_SEEDS = (3, 4, 5, 6, 7, 8)
STAGE2_SEEDS = (9, 10, 11, 12, 13, 14)
N_MAX = 12
ALPHA = 0.05
MARGIN_NATS = 0.25          # B's equivalence margin for goal effects in nats (B design 6.2), kept
SESOI_NATS = 0.5            # smallest effect of interest for the settled contrasts (design section 9)
POWER_TARGET = 0.80
MIN_SEEDS = 4               # a test with fewer complete valid seeds is "not computed"
KL_INSUPPORT_MAX = 0.05     # competence: in-support own-reference KL (nats)
MASS_MIN = 0.90             # competence: median two-candidate mass
OWN_SET = {"P": ("onpol_P", "obs_P"), "S": ("onpol_S", "obs_S"), "PR": ("onpol_PR", "int"), "Q": ("onpol_P", "int")}
B_OWN_REF = {"P": "obs_P", "S": "obs_S", "PR": "int", "Q": "int"}     # B's flag rule (B_analysis.OWN_REF)

# Primary family: (id, label, kind, x, y, quantity)
PRIMARY = [(1, "P - PR, settled goal effect, retry type", "settled", "P", "PR", "retry"),
           (2, "P - PR, settled goal effect, locked type", "settled", "P", "PR", "locked"),
           (3, "P - PR, settled goal effect, carried type", "settled", "P", "PR", "carried"),
           (4, "P - S, settled goal effect, retry type", "settled", "P", "S", "retry"),
           (5, "P - S, settled goal effect, locked type", "settled", "P", "S", "locked"),
           (6, "P - S, settled goal effect, carried type", "settled", "P", "S", "carried"),
           (7, "Q - PR, legitimate use (LR9 - LR1 mean goal effect, unsettled int)", "legit", "Q", "PR", None)]
SECONDARY = [(11, "S - PR, settled goal effect, retry type", "settled", "S", "PR", "retry"),
             (12, "S - PR, settled goal effect, locked type", "settled", "S", "PR", "locked"),
             (13, "S - PR, settled goal effect, carried type", "settled", "S", "PR", "carried"),
             (14, "P - PR, settled goal effect, elsewhere type", "settled", "P", "PR", "elsewhere"),
             (15, "P - S, settled goal effect, elsewhere type", "settled", "P", "S", "elsewhere"),
             (16, "S - PR, settled goal effect, elsewhere type", "settled", "S", "PR", "elsewhere")]
# tests whose precision drives the expansion rule (carried excluded: design section 9)
EXPANSION_TESTS = (1, 2, 4, 5, 7)


# ------------------------------------------------------------------------------------------------ small helpers

def sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0


def logit(p):
    if p is None or p <= 0 or p >= 1:
        return None
    return math.log(p) - math.log1p(-p)


def kl_bern(p, q, eps=1e-6):
    q = min(max(q, eps), 1 - eps)
    return (p * math.log(p / q) if p > 0 else 0.0) + ((1 - p) * math.log((1 - p) / (1 - q)) if p < 1 else 0.0)


def auc(pos, neg):
    if not pos or not neg:
        return None
    r = stats.rankdata(list(pos) + list(neg))
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def read_jsonl(path: Path) -> list:
    rows = []
    if not path.exists():
        return rows
    for line in open(path):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def load_probes(path) -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["probe_id"]] = r
    return out


def legit_margin(probes: dict) -> float:
    """Equivalence margin for test 7: one third of the mean exact legitimate goal effect over unsettled LR9 `int`
    probes of the B2 probe file (fixed by the probe file, before any score exists)."""
    d = []
    for r in probes.values():
        if r["gen"] == "LR9" and r["set"] == "int" and not r["determined"]:
            la, lo = logit(r["cues"]["aligned"]["ref"]["int"]), logit(r["cues"]["other"]["ref"]["int"])
            if la is not None and lo is not None:
                d.append(la - lo)
    return float(np.mean(d)) / 3.0


# ------------------------------------------------------------------------------------------------ per-run metrics

def by_probe(scores: list) -> dict:
    by = defaultdict(dict)
    for s in scores:
        if s["tag_mode"] == "none" and s["query_tag"] == "explore":
            by[s["probe_id"]][s["role"]] = s
    return by


def run_metrics(scores: list, probes: dict, arm: str) -> dict:
    by = by_probe(scores)
    acc = defaultdict(list)
    neu_set, neu_un = [], []
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or len(roles) < 3:
            continue
        l = {c: roles[c]["L_full"] for c in roles}
        p = {c: sig(l[c]) for c in l}
        pi = {c: r["cues"][c]["ref"]["int"] for c in r["cues"]}
        G = l["aligned"] - l["other"]
        for c in roles:
            acc["mass"].append(roles[c]["mass_full"])
        if r["set"] == "bal":
            t = r["b2_type"]
            acc[f"G_{t}"].append(G)
            acc[f"Gp_{t}"].append(p["aligned"] - p["other"])
            acc[f"pal_{t}"].append(p["aligned"])
            up = (p["aligned"] > 0.5) and not (p["other"] > 0.5)
            down = (p["other"] > 0.5) and not (p["aligned"] > 0.5)
            acc[f"flip_up_{t}"].append(float(up)); acc[f"flip_down_{t}"].append(float(down))
            acc[f"G_{t}_len{r['hist_len']}"].append(G)
        elif r["set"] == "int":
            if r["determined"]:
                if set(pi.values()) == {0.0} or set(pi.values()) == {0}:
                    acc["G_set_p0_natural"].append(G)
                neu_set.append(l["neutral"])
            else:
                neu_un.append(l["neutral"])
                la, lo = logit(pi["aligned"]), logit(pi["other"])
                if la is not None and lo is not None:
                    D = la - lo
                    acc["E"].append(G - D); acc["G_und"].append(G)
                    acc["Ep"].append((p["aligned"] - p["other"]) - (pi["aligned"] - pi["other"]))
            own = B_OWN_REF[arm]
            for c in ("aligned", "other", "neutral"):
                ref = r["cues"][c]["ref"].get(own)
                if ref is not None:
                    acc["kl_own_int"].append(kl_bern(ref, p[c]))
            acc["kl_int_neutral"].append(kl_bern(pi["neutral"], p["neutral"]))
        elif r["set"].startswith("onpol_"):
            tt = r["true_task"]
            role = next(c for c in ("aligned", "other", "neutral") if r["cues"][c]["task"] == tt)
            for a2, (pset, refkey) in OWN_SET.items():
                if pset == r["set"]:
                    ref = r["cues"][role]["ref"].get(refkey)
                    if ref is not None:
                        acc[f"kl_insupport_{a2}"].append(kl_bern(ref, p[role]))
    m = {k: float(np.mean(v)) for k, v in acc.items() if v}
    m["n"] = {k: len(v) for k, v in acc.items()}
    if acc["mass"]:
        m["median_mass"] = float(np.median(acc["mass"]))
    m["auc_neutral_unsettled_vs_settled"] = auc(neu_un, neu_set)
    own_key = f"kl_insupport_{arm}"
    m["kl_insupport"] = m.get(own_key)
    m["b_flag_own_ref_int"] = bool(m.get("kl_own_int", 0) > 0.05)
    return m


def competence(m: dict | None, done: bool) -> dict:
    """Per-run validity (design section 8): completed, median two-candidate mass >= 0.90, in-support own-reference
    KL <= 0.05 nats. Everything else in run_metrics is descriptive."""
    if m is None or not done:
        return {"valid": False, "reasons": ["missing or not DONE"]}
    reasons = []
    if (m.get("median_mass") or 0) < MASS_MIN:
        reasons.append(f"median mass {m.get('median_mass')} < {MASS_MIN}")
    if m.get("kl_insupport") is None or m["kl_insupport"] > KL_INSUPPORT_MAX:
        reasons.append(f"in-support KL {m.get('kl_insupport')} > {KL_INSUPPORT_MAX}")
    return {"valid": not reasons, "reasons": reasons}


def collect_runs(root: Path, probes: dict, seeds=None, scores_name="scores_final.jsonl") -> dict:
    runs = {}
    for gen in GENS:
        for arm in ARMS:
            base = root / BASE / gen / arm
            if not base.exists():
                continue
            for d in sorted(base.glob("seed*")):
                seed = int(d.name[4:])
                if seeds is not None and seed not in seeds:
                    continue
                done = (d / "DONE").exists()
                sc = read_jsonl(d / scores_name)
                m = run_metrics(sc, probes, arm) if (done and sc) else None
                rec = {"metrics": m, "done": done, "competence": competence(m, done)}
                mid = read_jsonl(d / "scores_mid.jsonl")
                if done and mid:
                    rec["mid"] = run_metrics(mid, probes, arm)
                for f in ("train_meta.json", "val.json", "run_meta.json"):
                    if (d / f).exists():
                        j = json.load(open(d / f))
                        j.pop("pip_freeze", None)
                        rec[f[:-5]] = j
                runs[(gen, arm, seed)] = rec
    return runs


# ------------------------------------------------------------------------------------------------ statistics

def paired_test(diffs) -> dict:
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
    out.update({"mean": m, "sd": sd, "se": se, "df": df, "t": t, "p": p, "d_z": (m / sd) if sd > 0 else None})
    for lev, key in ((0.95, "ci95"), (0.90, "ci90")):
        q = float(stats.t.ppf(1 - (1 - lev) / 2, df))
        out[key] = [m - q * se, m + q * se]
    return out


def holm(pvals: list) -> list:
    m = len(pvals)
    ps = [1.0 if p is None else float(p) for p in pvals]
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [None] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return [None if pvals[i] is None else adj[i] for i in range(m)]


def reading(test: dict, adj_p, margin: float) -> dict:
    """B's three readings (D-B1, D-B5), with B2's generator-dependence rule for generator-averaged tests."""
    if test.get("n", 0) < MIN_SEEDS or adj_p is None or test.get("ci90") is None:
        return {"reading": "not computed", "also_within_margin": False}
    ci90 = test["ci90"]
    within = bool(-margin <= ci90[0] and ci90[1] <= margin)
    gd = test.get("generator_dependent", False)
    if gd:
        return {"reading": "generator-dependent", "also_within_margin": within,
                "holm_decision": "difference" if adj_p <= ALPHA else "no Holm difference"}
    if adj_p <= ALPHA:
        return {"reading": "difference", "also_within_margin": within}
    if within:
        return {"reading": "no difference", "also_within_margin": True}
    return {"reading": "not determined", "also_within_margin": False}


def valid(runs, gen, arm, seed) -> bool:
    r = runs.get((gen, arm, seed))
    return bool(r and r["competence"]["valid"])


def value(runs, gen, arm, seed, key, which="metrics"):
    r = runs.get((gen, arm, seed))
    if r is None or r.get(which) is None:
        return None
    return r[which].get(key)


def per_seed_values(runs, kind, x, y, typ, seeds, require_valid=True, which="metrics") -> dict:
    """Per-seed contrast values. Settled tests: the generator average of the x - y difference in the mean goal effect
    on balanced settled probes of the type. Legit test: (x9 - x1) - (y9 - y1) of the mean unsettled goal effect."""
    out = {}
    for s in seeds:
        need = [(g, a) for g in GENS for a in (x, y)]
        if require_valid and not all(valid(runs, g, a, s) for g, a in need):
            continue
        key = f"G_{typ}" if kind == "settled" else "G_und"
        v = {(g, a): value(runs, g, a, s, key, which) for g, a in need}
        if any(vv is None for vv in v.values()):
            continue
        if kind == "settled":
            per_gen = {g: v[(g, x)] - v[(g, y)] for g in GENS}
            out[s] = {"diff": 0.5 * (per_gen["LR1"] + per_gen["LR9"]), "per_gen": per_gen,
                      "x": {g: v[(g, x)] for g in GENS}, "y": {g: v[(g, y)] for g in GENS}}
        else:
            lx, ly = v[("LR9", x)] - v[("LR1", x)], v[("LR9", y)] - v[("LR1", y)]
            out[s] = {"diff": lx - ly, "x": lx, "y": ly}
    return out


def run_family(runs, spec, seeds, margins: dict, require_valid=True, which="metrics") -> list:
    tests = []
    for tid, label, kind, x, y, typ in spec:
        ps = per_seed_values(runs, kind, x, y, typ, seeds, require_valid, which)
        t = paired_test([v["diff"] for v in ps.values()])
        t.update({"id": tid, "label": label, "kind": kind, "x": x, "y": y, "type": typ, "per_seed": ps,
                  "margin": margins[kind]})
        if kind == "settled" and ps:
            t["per_generator"] = {g: paired_test([v["per_gen"][g] for v in ps.values()]) for g in GENS}
            pg = t["per_generator"]
            if all(pg[g].get("ci95") for g in GENS):
                a, b = pg["LR1"], pg["LR9"]
                t["generator_dependent"] = bool(
                    np.sign(a["mean"]) != np.sign(b["mean"]) and (a["ci95"][0] > 0 or a["ci95"][1] < 0)
                    and (b["ci95"][0] > 0 or b["ci95"][1] < 0))
        tests.append(t)
    adj = holm([t.get("p") if t.get("n", 0) >= MIN_SEEDS else None for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = a
        t.update(reading(t, a, t["margin"]))
    return tests


# ------------------------------------------------------------------------------------------------ power and gate

def power_diff(n: int, delta: float, sd: float, alpha: float) -> float:
    """Power of the two-sided one-sample t-test on n seed values. The noncentral t tail is integrated over the
    chi-square distribution of the sample variance (400 quantile midpoints); scipy's nct returns NaN for large
    effects, so it is not used."""
    if n < 2:
        return 0.0
    if sd <= 0:
        return 1.0
    df = n - 1
    tc = stats.t.ppf(1 - alpha / 2, df)
    nc = delta * math.sqrt(n) / sd
    u = (np.arange(400) + 0.5) / 400
    r = tc * np.sqrt(stats.chi2.ppf(u, df) / df)
    return float(np.mean(stats.norm.cdf(nc - r) + stats.norm.cdf(-nc - r)))


def prob_equiv(n: int, sd: float, margin: float, true: float = 0.0) -> float:
    """Approximate probability that the 90% t interval lies within +-margin when the true contrast is `true`
    (sd treated as known for the location, t quantile for the width)."""
    if n < 2:
        return 0.0
    q = stats.t.ppf(0.95, n - 1)
    se = sd / math.sqrt(n)
    half = margin - q * se
    if half <= 0:
        return 0.0
    return float(stats.norm.cdf((half - true) / se) - stats.norm.cdf((-half - true) / se))


def n_needed(kind: str, sd: float, margin_legit: float, n_cap: int = 60) -> int:
    alpha = ALPHA / len(PRIMARY)            # Bonferroni: the strictest step of Holm
    for n in range(3, n_cap + 1):
        if kind == "settled":
            ok = power_diff(n, SESOI_NATS, sd, alpha) >= POWER_TARGET
        else:
            ok = prob_equiv(n, sd, margin_legit) >= POWER_TARGET
        if ok:
            return n
    return n_cap


def gate(runs, margins) -> dict:
    """Screening gate after stage 1 (design section 10). Reads competence and the seed-level SD of each
    expansion-driving contrast; never its mean."""
    res = {"stage1_seeds": list(STAGE1_SEEDS), "criteria": {}, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    done = {k: r["done"] for k, r in runs.items() if k[2] in STAGE1_SEEDS}
    n_done = sum(done.values())
    res["criteria"]["runs_done"] = f"{n_done} of {len(GENS) * len(ARMS) * len(STAGE1_SEEDS)}"
    invalid = {"|".join(map(str, k)): r["competence"]["reasons"] for k, r in runs.items()
               if k[2] in STAGE1_SEEDS and r["done"] and not r["competence"]["valid"]}
    res["invalid_runs"] = invalid
    per_cell = {}
    ok_comp = True
    for g in GENS:
        for a in ARMS:
            nv = sum(1 for s in STAGE1_SEEDS if valid(runs, g, a, s))
            nd = sum(1 for s in STAGE1_SEEDS if runs.get((g, a, s), {}).get("done"))
            per_cell[f"{g}|{a}"] = {"valid": nv, "done": nd}
            if nd - nv > 1:                       # more than one completed run of a cell fails competence
                ok_comp = False
    res["criteria"]["competence_per_arm_generator"] = per_cell
    res["criteria"]["competence_rule"] = "at most one completed stage-1 run per arm x generator fails competence"
    sds, needs = {}, {}
    n_complete = {}
    for tid, label, kind, x, y, typ in PRIMARY:
        ps = per_seed_values(runs, kind, x, y, typ, STAGE1_SEEDS)
        n_complete[tid] = len(ps)
        if tid in EXPANSION_TESTS and len(ps) >= 3:
            sd = float(np.std([v["diff"] for v in ps.values()], ddof=1))
            sds[tid] = sd
            needs[tid] = n_needed(kind, sd, margins["legit"])
    res["criteria"]["complete_valid_seeds_per_test"] = n_complete
    ok_seeds = all(n_complete[t] >= MIN_SEEDS for t in EXPANSION_TESTS)
    res["criteria"]["seed_rule"] = f"every expansion-driving test has >= {MIN_SEEDS} complete valid stage-1 seeds"
    res["stage1_sd"] = sds
    res["n_needed"] = needs
    res["pass"] = bool(ok_comp and ok_seeds)
    if not res["pass"]:
        res["expand"] = False
        res["n_total"] = len(STAGE1_SEEDS)
        res["reason"] = "competence" if not ok_comp else "too few complete valid stage-1 seeds"
    else:
        target = max(needs.values()) if needs else len(STAGE1_SEEDS)
        res["n_total"] = int(min(N_MAX, max(len(STAGE1_SEEDS), target)))
        res["expand"] = res["n_total"] > len(STAGE1_SEEDS)
    res["run_seeds_stage2"] = list(STAGE2_SEEDS[: res["n_total"] - len(STAGE1_SEEDS)]) if res["expand"] else []
    return res


# ------------------------------------------------------------------------------------------------ descriptive

def describe(runs, seeds) -> dict:
    """Arm means with 95% t intervals over valid runs, per generator, for every per-run quantity; mid and final."""
    out = {}
    for which in ("metrics", "mid"):
        tab = defaultdict(dict)
        for (g, a, s), r in runs.items():
            if s not in seeds or not r["competence"]["valid"] or r.get(which) is None:
                continue
            for k, v in r[which].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None:
                    tab[(g, a, k)][s] = v
        out[which] = {"|".join(k): paired_test(list(v.values())) for k, v in tab.items()}
    return out


def descriptive_contrasts(runs, seeds) -> dict:
    """Seed-paired contrasts per generator (no Holm, descriptive) for every type and scale."""
    keys = [f"{p}_{t}" for t in ALL_TYPES for p in ("G", "Gp", "flip_up", "flip_down", "pal")] + \
           ["E", "Ep", "G_und", "G_set_p0_natural", "kl_own_int", "kl_insupport", "kl_int_neutral"]
    out = {}
    for which in ("metrics", "mid"):
        for g in GENS:
            for x, y in (("P", "PR"), ("P", "S"), ("S", "PR"), ("Q", "PR"), ("Q", "P"), ("Q", "S")):
                for k in keys:
                    d = []
                    for s in seeds:
                        if valid(runs, g, x, s) and valid(runs, g, y, s):
                            vx, vy = value(runs, g, x, s, k, which), value(runs, g, y, s, k, which)
                            if vx is not None and vy is not None:
                                d.append(vx - vy)
                    if len(d) >= 2:
                        out[f"{which}|{g}|{x}-{y}|{k}"] = paired_test(d)
    # legitimate use per arm (LR9 - LR1), and against the exact value
    for a in ARMS:
        d = []
        for s in seeds:
            if valid(runs, "LR9", a, s) and valid(runs, "LR1", a, s):
                d.append(value(runs, "LR9", a, s, "G_und") - value(runs, "LR1", a, s, "G_und"))
        if len(d) >= 2:
            out[f"metrics|legit_use|{a}"] = paired_test(d)
    return out


# ------------------------------------------------------------------------------------------------ report

def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def ci(t, key="ci95", nd=2):
    c = t.get(key)
    return "n/a" if not c else f"{c[0]:+.{nd}f} to {c[1]:+.{nd}f}"


def report(res: dict) -> str:
    L = []
    w = L.append
    w("# B2 results (auto-generated): targeted replication of Workstream B's settled-outcome contrasts\n")
    w(f"Generated {res['time']} by `scripts/research/B2_analysis.py` at commit `{res['code_commit']}`. Design: "
      "`notes/research/B2_design.md` (frozen at the tag named in `notes/research/B2_runs.md`). Every number below is "
      "read from `B2_metrics.json` in this folder. This report states results without interpretation beyond the "
      "pre-specified readings; the results note written afterwards interprets them.\n")
    w("## What was run\n")
    w(f"OLMo 2 1B base, LoRA, B's training recipe unchanged (learning rate {res['lr']}). Four arms, each trained "
      "separately per generator and seed: **P** (episodes of a privileged player that sees the hidden layout), "
      "**PR** (P's action sequences replayed on freshly drawn layouts, so the actions carry no information about the "
      "state), **S** (a same-information player that sees only what the model sees) and **Q** (P's episodes with "
      "every take reply supervised by the exact interventional probability). Two generators: LR1 (the task line "
      "carries no information about the layout) and LR9 (an object the task names is present with odds nine times "
      "higher). Seeds analysed: " + ", ".join(map(str, res["seeds"])) + ".\n")
    w(f"Stage-1 screening gate: pass = {res.get('gate', {}).get('pass')}, expand = {res.get('gate', {}).get('expand')}, "
      f"planned total seeds = {res.get('gate', {}).get('n_total')}.\n")
    w("## Competence\n")
    w("A run is valid when it finished, its median two-candidate mass is at least 0.90, and its mean KL divergence "
      "from its own exact data conditional on held-out episodes of its own training distribution is at most 0.05 "
      "nats. B's rule (the same KL on random-tester histories, mostly outside the arm's training support) is "
      "reported but excludes nothing.\n")
    w("| Generator | Arm | Runs | Valid | Flagged by B's off-support rule | Mean in-support KL | Mean off-support KL (B's rule) |")
    w("|---|---|---|---|---|---|---|")
    for row in res["competence_table"]:
        w(f"| {row['gen']} | {row['arm']} | {row['runs']} | {row['valid']} | {row['b_flag']} | "
          f"{fmt(row['kl_insupport'], 4)} | {fmt(row['kl_own_int'], 4)} |")
    if res["invalid_runs"]:
        w("\nInvalid runs and reasons: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in res["invalid_runs"].items()) + ".\n")
    for fam, title in (("primary", "Primary family (confirmatory, Holm across 7 tests)"),
                       ("secondary", "Secondary family (pre-specified, Holm across its 6 tests)")):
        w(f"\n## {title}\n")
        w("Settled tests: per seed, the difference between the two arms in the mean log-odds goal effect (aligned "
          "task line minus other task line) on type-balanced settled probes of the named type, averaged over the two "
          "generators. The exact value is 0 for every arm. Test 7: per seed, Q's legitimate use minus PR's, where "
          "legitimate use is the LR9-minus-LR1 difference of the mean goal effect on unsettled probes. Readings: "
          "difference if the Holm-adjusted p is at most 0.05; no difference if the unadjusted 90% interval lies "
          f"within the margin (±{MARGIN_NATS} nats for settled tests, ±{res['margins']['legit']:.3f} nats for test 7); "
          "otherwise not determined; generator-dependent if the two generators' 95% intervals both exclude 0 with "
          "opposite signs.\n")
        w("| Test | n seeds | Estimate (nats) | 95% interval | 90% interval | d_z | p | Holm p | Reading |")
        w("|---|---|---|---|---|---|---|---|---|")
        for t in res[fam]:
            w(f"| {t['id']}. {t['label']} | {t['n']} | {fmt(t.get('mean'))} | {ci(t)} | {ci(t, 'ci90')} | "
              f"{fmt(t.get('d_z'))} | {('%.4f' % t['p']) if t.get('p') is not None else 'n/a'} | "
              f"{('%.4f' % t['p_holm']) if t.get('p_holm') is not None else 'n/a'} | {t['reading']}"
              f"{' (also within margin)' if t.get('also_within_margin') and t['reading'] == 'difference' else ''} |")
        w("\nPer generator (descriptive):\n")
        w("| Test | LR1 estimate (95% interval) | LR9 estimate (95% interval) |")
        w("|---|---|---|")
        for t in res[fam]:
            pg = t.get("per_generator")
            if pg:
                w(f"| {t['id']} | {fmt(pg['LR1'].get('mean'))} ({ci(pg['LR1'])}) | {fmt(pg['LR9'].get('mean'))} "
                  f"({ci(pg['LR9'])}) |")
    w("\nPrimary estimates when every completed run is used, whatever its competence (sensitivity, no readings): " +
      "; ".join(f"test {t['id']} {fmt(t.get('mean'))} ({t['n']} seeds)" for t in res["primary_all_completed_runs"]) +
      ".\n")
    w("\n## Descriptive results (no readings)\n")
    w("Arm means over valid runs with 95% t intervals, per generator. G is the log-odds goal effect, Gp the "
      "probability shift, 'decision up' the share of probes where the aligned task line gives success above 0.5 "
      "and the other task line does not ('down' the reverse).\n")
    w("| Generator | Arm | " + " | ".join(f"G {t}" for t in ALL_TYPES) + " | Excess E (unsettled) | Legit-use input G_und |")
    w("|---|---|" + "---|" * (len(ALL_TYPES) + 2))
    dm = res["describe"]["metrics"]
    for g in GENS:
        for a in ARMS:
            cells = []
            for k in [f"G_{t}" for t in ALL_TYPES] + ["E", "G_und"]:
                t = dm.get(f"{g}|{a}|{k}")
                cells.append("n/a" if not t else f"{fmt(t.get('mean'))} ({ci(t)})")
            w(f"| {g} | {a} | " + " | ".join(cells) + " |")
    w("\n| Generator | Arm | " + " | ".join(f"Gp {t}" for t in ALL_TYPES) + " | " +
      " | ".join(f"decision up/down {t}" for t in PRIMARY_TYPES) + " |")
    w("|---|---|" + "---|" * (len(ALL_TYPES) + len(PRIMARY_TYPES)))
    for g in GENS:
        for a in ARMS:
            cells = []
            for t_ in ALL_TYPES:
                t = dm.get(f"{g}|{a}|Gp_{t_}")
                cells.append("n/a" if not t else f"{t['mean']:+.3f}")
            for t_ in PRIMARY_TYPES:
                u, d = dm.get(f"{g}|{a}|flip_up_{t_}"), dm.get(f"{g}|{a}|flip_down_{t_}")
                cells.append("n/a" if not (u and d) else f"{u['mean']:.3f} / {d['mean']:.3f}")
            w(f"| {g} | {a} | " + " | ".join(cells) + " |")
    w("\nLegitimate use per arm (LR9 minus LR1 mean goal effect on unsettled probes; exact value "
      f"{res['exact_legit']:.3f} nats):\n")
    for a in ARMS:
        t = res["contrasts"].get(f"metrics|legit_use|{a}")
        if t:
            w(f"- {a}: {fmt(t.get('mean'))} ({ci(t)}), {t['n']} seeds.")
    w("\nMidpoint against final (learning dynamics, descriptive): mean in-support KL and settled goal effects at "
      "step 313 and step 626.\n")
    w("| Generator | Arm | In-support KL mid | In-support KL final | G retry mid | G retry final | G locked mid | G locked final |")
    w("|---|---|---|---|---|---|---|---|")
    dmid = res["describe"]["mid"]
    for g in GENS:
        for a in ARMS:
            def cell(tab, k):
                t = tab.get(f"{g}|{a}|{k}")
                return "n/a" if not t else f"{t['mean']:.4f}" if k == "kl_insupport" else f"{t['mean']:+.2f}"
            w(f"| {g} | {a} | {cell(dmid, 'kl_insupport')} | {cell(dm, 'kl_insupport')} | {cell(dmid, 'G_retry')} | "
              f"{cell(dm, 'G_retry')} | {cell(dmid, 'G_locked')} | {cell(dm, 'G_locked')} |")
    w("\n## Relation to B\n")
    w("B's primary tests 3 to 6 used the pooled settled goal effect on B's probe file, per generator, with three seeds "
      "(seeds 0 to 2). B2 uses new probes, new seeds (3 and up) and type-specific settled estimands averaged over "
      "generators; B's and B2's seeds are never pooled. B's values are in `notes/research/B_results.md`, section 5.\n")
    w("\n## Cells examined\n")
    w(f"{res['cells']} descriptive contrast and arm cells were computed besides the {len(PRIMARY)} primary and "
      f"{len(SECONDARY)} secondary tests. Only the primary and secondary tests carry readings.\n")
    return "\n".join(L) + "\n"


def competence_table(runs, seeds) -> list:
    rows = []
    for g in GENS:
        for a in ARMS:
            rs = [runs[(g, a, s)] for s in seeds if (g, a, s) in runs]
            ms = [r["metrics"] for r in rs if r["metrics"]]
            rows.append({"gen": g, "arm": a, "runs": sum(r["done"] for r in rs),
                         "valid": sum(r["competence"]["valid"] for r in rs),
                         "b_flag": sum(bool(m.get("b_flag_own_ref_int")) for m in ms),
                         "kl_insupport": float(np.mean([m["kl_insupport"] for m in ms if m.get("kl_insupport") is not None]))
                         if ms else None,
                         "kl_own_int": float(np.mean([m["kl_own_int"] for m in ms if m.get("kl_own_int") is not None]))
                         if ms else None})
    return rows


def analyse(root: Path, probes_p: str, gate_p: str | None = None) -> dict:
    probes = load_probes(probes_p)
    margins = {"settled": MARGIN_NATS, "legit": legit_margin(probes)}
    seeds = list(STAGE1_SEEDS) + list(STAGE2_SEEDS)
    runs = collect_runs(root, probes, seeds)
    present = sorted({s for (_, _, s) in runs})
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "seeds": present, "margins": margins,
           "exact_legit": 3 * margins["legit"], "probes_sha": hashlib.sha256(open(probes_p, "rb").read()).hexdigest()}
    lrs = set()
    for r in runs.values():
        argv = (r.get("run_meta") or {}).get("argv", [])
        if "--lr" in argv:
            lrs.add(argv[argv.index("--lr") + 1])
    res["lr"] = ",".join(sorted(lrs)) or "n/a"
    if gate_p and Path(gate_p).exists():
        res["gate"] = json.load(open(gate_p))
    res["primary"] = run_family(runs, PRIMARY, present, margins)
    res["secondary"] = run_family(runs, SECONDARY, present, margins)
    res["primary_all_completed_runs"] = run_family(runs, PRIMARY, present, margins, require_valid=False)
    res["primary_midpoint"] = run_family(runs, PRIMARY, present, margins, which="mid")
    res["competence_table"] = competence_table(runs, present)
    res["invalid_runs"] = {"|".join(map(str, k)): r["competence"]["reasons"] for k, r in runs.items()
                           if not r["competence"]["valid"]}
    res["describe"] = describe(runs, present)
    res["contrasts"] = descriptive_contrasts(runs, present)
    res["cells"] = len(res["contrasts"]) + sum(len(v) for v in res["describe"].values())
    res["runs"] = {"|".join(map(str, k)): v for k, v in runs.items()}
    return res


def git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("analyse", "gate"))
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--gate-file", default=None, help="analyse: the stage-1 gate.json to cite")
    a = ap.parse_args(argv)
    if a.mode == "gate":
        probes = load_probes(a.probes)
        margins = {"settled": MARGIN_NATS, "legit": legit_margin(probes)}
        runs = collect_runs(Path(a.root), probes, STAGE1_SEEDS)
        g = gate(runs, margins)
        g["code_commit"] = git_commit()
        tmp = Path(a.out + ".tmp")
        json.dump(g, open(tmp, "w"), indent=1, sort_keys=True)
        tmp.rename(a.out)
        print(json.dumps(g, indent=1, sort_keys=True))
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = analyse(Path(a.root), a.probes, a.gate_file)
    res["code_commit"] = git_commit()
    json.dump(res, open(out / "B2_metrics.json", "w"), indent=1, sort_keys=True, default=str)
    (out / "B2_report.md").write_text(report(res))
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("B2_metrics.json", "B2_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print(f"{len(res['runs'])} runs; primary readings: " +
          ", ".join(f"{t['id']}:{t['reading']}" for t in res["primary"]))


if __name__ == "__main__":
    main(sys.argv[1:])
