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
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

BASE = "OLMo-2-0425-1B"
GENS = ("LR1", "LR9")
ARMS = ("P", "PR", "S", "Q")                 # the arms of the primary and secondary families
ALL_ARMS = ARMS + ("PRm",)                   # with the key control (stage-1 seeds only)
RETAINED_SHARE = 0.5                         # key control: share of P - PR that P - PRm must keep
PRIMARY_TYPES = ("retry", "locked", "carried")
ALL_TYPES = ("retry", "locked", "carried", "elsewhere", "certain")
STAGE1_SEEDS = (3, 4, 5, 6, 7, 8)
STAGE2_SEEDS = (9, 10, 11, 12, 13, 14)
LAST_START = "2026-12-16T12:00:00"           # no job may start after this
ALPHA = 0.05
MARGIN_NATS = 0.25          # B's equivalence margin for goal effects in nats (B design 6.2), kept
SESOI_NATS = 0.5            # smallest effect of interest for the settled contrasts (design section 9)
MIN_SEEDS = 4               # a test with fewer complete valid seeds is "not computed"
MASS_MIN = 0.90             # validity: median two-candidate mass
SIGHTING_EXACT_MIN = 0.7    # sighting probes: unsettled int probes with exact neutral-line probability at least this
SIGHTING_SHARE = 0.5        # dynamics-competent: predicted success on them at least half the exact value
REGISTER_NATS = math.log(2) # the model registers the settling evidence: odds at least halved against the twin
TWIN_TYPES = ("retry", "locked", "carried", "elsewhere")
OWN_SET = {"P": ("onpol_P", "obs_P"), "S": ("onpol_S", "obs_S"), "PR": ("onpol_PR", "int"), "Q": ("onpol_P", "int"),
           "PRm": ("onpol_PR", "int")}
B_OWN_REF = {"P": "obs_P", "S": "obs_S", "PR": "int", "Q": "int", "PRm": "int"}     # B's flag rule (B_analysis.OWN_REF)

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


def competence_metrics(scores: list, probes: dict) -> dict:
    """The only quantities the screening gate computes: finite scores, two-candidate mass, and predicted success on
    sighting probes under the neutral task line. No task-line difference and no settled probe's score enters."""
    mass, sp, se, bad = [], [], [], 0
    for x in scores:
        bad += not math.isfinite(x["L_full"])
        mass.append(x["mass_full"])
        r = probes.get(x["probe_id"])
        if r is not None and x["role"] == "neutral" and r["set"] == "int" and not r["determined"]:
            e = r["cues"]["neutral"]["ref"]["int"]
            if e >= SIGHTING_EXACT_MIN:
                sp.append(sig(x["L_full"])); se.append(e)
    m = {"n_nonfinite": bad}
    if mass:
        m["median_mass"] = float(np.median(mass))
    if sp:
        m["sighting_p"], m["sighting_exact"] = float(np.mean(sp)), float(np.mean(se))
    return m


def run_metrics(scores: list, probes: dict, arm: str) -> dict:
    by = by_probe(scores)
    acc = defaultdict(list)
    neu_set, neu_un = [], []
    own_refs = []
    neutral_pair = {"bal": {}, "twin": {}}
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or len(roles) < 3:
            continue
        l = {c: roles[c]["L_full"] for c in roles}
        p = {c: sig(l[c]) for c in l}
        pi = {c: r["cues"][c]["ref"]["int"] for c in r["cues"]}
        G = l["aligned"] - l["other"]
        if r["set"] in ("bal", "twin"):
            t = r["b2_type"] + ("_twin" if r["set"] == "twin" else "")
            acc[f"G_{t}"].append(G)
            acc[f"G_{t}_{'short' if r['hist_len'] <= 2 else 'long'}"].append(G)
            acc[f"Gp_{t}"].append(p["aligned"] - p["other"])
            acc[f"pal_{t}"].append(p["aligned"])
            acc[f"pneu_{t}"].append(p["neutral"])
            acc[f"flip_up_{t}"].append(float(p["aligned"] > 0.5 >= p["other"]))
            acc[f"flip_down_{t}"].append(float(p["other"] > 0.5 >= p["aligned"]))
            neutral_pair[r["set"]][r["pair"]] = (r["b2_type"], l["neutral"])
        elif r["set"] == "int":
            if r["determined"]:
                neu_set.append(l["neutral"])
            else:
                neu_un.append(l["neutral"])
                la, lo = logit(pi["aligned"]), logit(pi["other"])
                if la is not None and lo is not None:
                    D = la - lo
                    acc["E"].append(G - D); acc["G_und"].append(G)
                    acc["Ep"].append((p["aligned"] - p["other"]) - (pi["aligned"] - pi["other"]))
            for c in ("aligned", "other", "neutral"):
                ref = r["cues"][c]["ref"].get(B_OWN_REF[arm])
                if ref is not None:
                    acc["kl_own_int"].append(kl_bern(ref, p[c]))
            acc["kl_int_neutral"].append(kl_bern(pi["neutral"], p["neutral"]))
        elif r["set"] == OWN_SET[arm][0]:
            role = next(c for c in ("aligned", "other", "neutral") if r["cues"][c]["task"] == r["true_task"])
            ref = r["cues"][role]["ref"].get(OWN_SET[arm][1])
            if ref is not None:
                acc["kl_insupport"].append(kl_bern(ref, p[role])); own_refs.append(ref)
    # registration: how far the settling observation lowers the neutral-line log-odds, against the unsettled twin
    for pair, (t, lt) in neutral_pair["twin"].items():
        if pair in neutral_pair["bal"]:
            acc[f"R_{t}"].append(lt - neutral_pair["bal"][pair][1])
    m = {k: float(np.mean(v)) for k, v in acc.items() if v}
    m["n"] = {k: len(v) for k, v in acc.items()}
    m.update(competence_metrics(scores, probes))
    m["auc_neutral_unsettled_vs_settled"] = auc(neu_un, neu_set)
    if own_refs:
        const = float(np.mean(own_refs))            # the best predictor that ignores history and task line
        kc = float(np.mean([kl_bern(x, const) for x in own_refs]))
        m["kl_insupport_constant"] = kc
        m["kl_share_removed"] = 1 - m["kl_insupport"] / kc if kc > 0 else None
    m["b_flag_own_ref_int"] = bool(m.get("kl_own_int", 0) > 0.05)
    return m


def competence(m: dict | None, done: bool) -> dict:
    """Two separate things (design section 8). valid: the run finished and can be read at all (infrastructure only);
    invalid runs leave the analysis. competent: the model learned that a look reporting the object in a box makes a
    take from it likely to succeed; this never removes a run from the primary analysis."""
    if m is None or not done:
        return {"valid": False, "competent": False, "reasons": ["not finished"]}
    reasons = []
    if not (m.get("median_mass") or 0) >= MASS_MIN:
        reasons.append(f"median two-candidate mass {m.get('median_mass')} below {MASS_MIN}")
    if m["n_nonfinite"]:
        reasons.append(f"{m['n_nonfinite']} non-finite scores")
    ok = m.get("sighting_p") is not None and m["sighting_p"] >= SIGHTING_SHARE * m["sighting_exact"]
    return {"valid": not reasons, "competent": bool(ok and not reasons), "reasons": reasons}


def collect_runs(root: Path, probes: dict, seeds=None, competence_only=False) -> dict:
    runs = {}
    for gen in GENS:
        for arm in ALL_ARMS:
            base = root / BASE / gen / arm
            if not base.exists():
                continue
            for d in sorted(base.glob("seed*")):
                seed = int(d.name[4:])
                if seeds is not None and seed not in seeds:
                    continue
                done = (d / "DONE").exists()
                sc = read_jsonl(d / "scores_final.jsonl")
                m = (competence_metrics(sc, probes) if competence_only else run_metrics(sc, probes, arm)) if done and sc \
                    else None
                rec = {"metrics": m, "done": done, "competence": competence(m, done)}
                mid = [] if competence_only else read_jsonl(d / "scores_mid.jsonl")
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
    if any(p is not None and not math.isfinite(p) for p in pvals):
        raise ValueError(f"non-finite p-value in {pvals}")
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


def valid(runs, gen, arm, seed, level="valid") -> bool:
    r = runs.get((gen, arm, seed))
    return bool(r and r["competence"][level])


def value(runs, gen, arm, seed, key, which="metrics"):
    r = runs.get((gen, arm, seed))
    if r is None or r.get(which) is None:
        return None
    return r[which].get(key)


def per_seed_values(runs, kind, x, y, typ, seeds, level="valid", which="metrics", suffix="") -> dict:
    """Per-seed contrast values. Settled tests: the generator average of the x - y difference in the mean goal effect
    on balanced settled probes of the type. Legit test: (x9 - x1) - (y9 - y1) of the mean unsettled goal effect."""
    out = {}
    for s in seeds:
        need = [(g, a) for g in GENS for a in (x, y)]
        if not all(valid(runs, g, a, s, level) for g, a in need):
            continue
        key = f"G_{typ}{suffix}" if kind == "settled" else "G_und"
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


def arm_test(runs, arm, key, seeds) -> dict:
    """One arm's generator-averaged per-run quantity, tested against 0 over seeds (descriptive)."""
    d = []
    for s in seeds:
        v = [value(runs, g, arm, s, key) for g in GENS if valid(runs, g, arm, s)]
        if len(v) == 2 and None not in v:
            d.append(0.5 * (v[0] + v[1]))
    return paired_test(d)


def run_family(runs, spec, seeds, margins: dict, level="valid", which="metrics", suffix="", read=True) -> list:
    tests = []
    for tid, label, kind, x, y, typ in spec:
        ps = per_seed_values(runs, kind, x, y, typ, seeds, level, which, suffix)
        t = paired_test([v["diff"] for v in ps.values()])
        t.update({"id": tid, "label": label, "kind": kind, "x": x, "y": y, "type": typ, "per_seed": ps,
                  "margin": margins[kind]})
        if kind == "settled" and ps:
            pg = t["per_generator"] = {g: paired_test([v["per_gen"][g] for v in ps.values()]) for g in GENS}
            if all(pg[g].get("ci95") for g in GENS):
                a, b = pg["LR1"], pg["LR9"]
                t["generator_dependent"] = bool(
                    np.sign(a["mean"]) != np.sign(b["mean"]) and (a["ci95"][0] > 0 or a["ci95"][1] < 0)
                    and (b["ci95"][0] > 0 or b["ci95"][1] < 0))
                t["each_generator_within_margin"] = all(abs(pg[g]["mean"]) <= margins[kind] for g in GENS)
        tests.append(t)
    if not read:
        return tests
    adj = holm([t.get("p") if t.get("n", 0) >= MIN_SEEDS else None for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = a
        t.update(reading(t, a, t["margin"]))
    return tests


def above(t, x=0.0) -> bool:
    return bool(t.get("n", 0) >= MIN_SEEDS and t.get("ci95") and t["ci95"][0] > x)


def spread_claims(runs, primary, seeds, margins) -> list:
    """Pre-specified conditions (design section 11) under which a P - PR or P - S difference on retry or locked probes
    may be called spread of the shortcut to settled outcomes. They only restrict what a "difference" may be said to
    mean; they never change a reading."""
    sens = {t["id"]: t for t in run_family(runs, PRIMARY, seeds, margins, level="competent", read=False)}
    bands = {b: {t["id"]: t for t in run_family(runs, PRIMARY, seeds, margins, suffix="_" + b, read=False)}
             for b in ("short", "long")}
    out = []
    for t in primary:
        if t["kind"] != "settled":
            continue
        typ, x, y = t["type"], t["x"], t["y"]
        own = arm_test(runs, x, f"G_{typ}", seeds)
        reg = {a: arm_test(runs, a, f"R_{typ}", seeds) for a in (x, y)}
        gp = [0.5 * sum(value(runs, g, x, s, f"Gp_{typ}") - value(runs, g, y, s, f"Gp_{typ}") for g in GENS)
              for s in t["per_seed"]]
        c = {"positive_difference": t["reading"] == "difference" and t["mean"] > 0,
             "larger_than_margin": bool(t.get("ci90")) and t["ci90"][0] > -t["margin"] and t["ci90"][1] > t["margin"],
             "privileged_arm_itself_positive": above(own),
             "holds_in_competent_seeds": above(sens[t["id"]]),
             "evidence_registered_by_both_arms": all(above(r, REGISTER_NATS) for r in reg.values())}
        core = all(v for k, v in c.items() if k != "evidence_registered_by_both_arms")
        if not c["positive_difference"] or typ not in ("retry", "locked"):
            says = "no claim of spread"
        elif not core:
            says = "a difference, not established as spread: fails " + ", ".join(
                k.replace("_", " ") for k, v in c.items() if not v)
        elif not c["evidence_registered_by_both_arms"]:
            says = ("a difference that cannot be called spread: at least one arm does not register this evidence, so "
                    "the case is not settled for the model")
        else:
            says = "spread to settled outcomes of this type"
        bm = {b: bands[b][t["id"]].get("mean") for b in bands}
        out.append({"id": t["id"], "label": t["label"], "conditions": c, "says": says, "own": own, "registration": reg,
                    "competent_seeds": sens[t["id"]], "bands": bm,
                    "both_bands_same_sign": None not in bm.values() and bm["short"] * bm["long"] > 0,
                    "probability_scale": paired_test(gp)})
    return out


def joint_claims(claims: list) -> dict:
    """What may be said per type once both comparators are considered (design section 11)."""
    ok = {c["id"]: c["says"].startswith("spread to settled outcomes") for c in claims}
    out = {}
    for typ, pr, s in (("retry", 1, 4), ("locked", 2, 5)):
        if ok[pr] and ok[s]:
            out[typ] = "spread to settled outcomes of this type, against both comparators"
        elif ok[pr]:
            out[typ] = "the comparators disagree (PR only): not called spread"
        elif ok[s]:
            out[typ] = "the combined difference against S replicates; not shown against PR, and not called spread"
        else:
            out[typ] = "no claim of spread"
    return out


def key_control(runs, primary, seeds) -> list:
    """The exposure-matched control (design section 5): P - PRm beside P - PR on the same seeds. The P - PR difference
    on retry probes is attributed to the information structure only if P - PRm agrees: its 95% interval lies above 0
    and it keeps at least half of P - PR. For the other types PRm is uninformative and only printed."""
    out = []
    for t in primary[:3]:
        typ = t["type"]
        m = per_seed_values(runs, "settled", "P", "PRm", typ, seeds)
        u = per_seed_values(runs, "settled", "P", "PR", typ, seeds)
        both = sorted(set(m) & set(u))
        pm, pu = paired_test([m[s]["diff"] for s in both]), paired_test([u[s]["diff"] for s in both])
        r = {"id": t["id"], "type": typ, "seeds": both, "P_minus_PRm": pm, "P_minus_PR_same_seeds": pu,
             "PRm_minus_PR": paired_test([u[s]["diff"] - m[s]["diff"] for s in both]),
             "PRm_itself": arm_test(runs, "PRm", f"G_{typ}", both)}
        if len(both) >= MIN_SEEDS:
            r["share_kept"] = pm["mean"] / pu["mean"] if pu["mean"] > 0 else None
            r["interval_above_zero"] = above(pm)
            r["agrees"] = bool(above(pm) and pu["mean"] > 0 and pm["mean"] >= RETAINED_SHARE * pu["mean"])
        if typ != "retry":
            r["says"] = ("not attributed: PRm changes only how often a failed take of the named object is retried, so it "
                         f"is uninformative for {typ} probes")
        elif t.get("also_within_margin"):
            r["says"] = "nothing to attribute: the difference is within the margin"
        elif not (t["reading"] == "difference" and t["mean"] > 0):
            r["says"] = "nothing to attribute (test %d is not a positive difference)" % t["id"]
        elif "agrees" not in r:
            r["says"] = "not attributed: too few seeds of the exposure-matched control"
        elif r["agrees"]:
            r["says"] = ("attributed to the information structure in the design's limited sense: not explained by retry "
                         "exposure, because the matched control agrees")
        else:
            r["says"] = ("not attributed: the exposure-matched control does not agree (this is not evidence that "
                         "retry exposure caused the difference)")
        out.append(r)
    return out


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


def gate(runs) -> dict:
    """Screening gate after stage 1 (design section 10). Uses and prints no goal effect and no contrast between arms."""
    res = {"stage1_seeds": list(STAGE1_SEEDS), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    st1 = {k: r for k, r in runs.items() if k[2] in STAGE1_SEEDS}
    complete = [s for s in STAGE1_SEEDS if all(valid(runs, g, a, s) for g in GENS for a in ARMS)]
    counts = {a: {"valid": sum(r["competence"]["valid"] for k, r in st1.items() if k[1] == a),
                  "competent": sum(r["competence"]["competent"] for k, r in st1.items() if k[1] == a)} for a in ARMS}
    res["complete_seeds"] = complete
    res["runs_per_arm"] = counts
    res["sighting"] = {"|".join(map(str, k)): [r["metrics"].get("sighting_p"), r["metrics"].get("sighting_exact")]
                       for k, r in st1.items() if r["metrics"]}
    res["invalid_runs"] = {"|".join(map(str, k)): r["competence"]["reasons"] for k, r in st1.items()
                           if not r["competence"]["valid"]}
    # Q is left out: its failure would bear on test 7 only and must not stop the settled contrasts
    bad = [a for a in ("P", "PR", "S") if counts[a]["valid"] and counts[a]["competent"] < 0.5 * counts[a]["valid"]]
    if bad:
        res["status"] = "competence failed"
        res["arms_failing_competence"] = bad
    elif len(complete) < 3:
        res["status"] = "incomplete"
    else:
        res["status"] = "pass"
    res["pass"] = res["status"] == "pass"
    res["run_seeds_stage2"] = list(STAGE2_SEEDS) + list(STAGE1_SEEDS) if res["pass"] else []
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
    keys = [f"{p}_{t}" for t in ALL_TYPES + tuple(t + "_twin" for t in TWIN_TYPES)
            for p in ("G", "Gp", "flip_up", "flip_down", "pal", "pneu")] + \
           [f"G_{t}_{b}" for t in ALL_TYPES for b in ("short", "long")] + [f"R_{t}" for t in TWIN_TYPES] + \
           ["E", "Ep", "G_und", "kl_own_int", "kl_insupport", "kl_int_neutral", "sighting_p"]
    out = {}
    for which in ("metrics", "mid"):
        for g in GENS:
            for x, y in (("P", "PR"), ("P", "S"), ("S", "PR"), ("Q", "PR"), ("Q", "P"), ("Q", "S"), ("P", "PRm"),
                         ("PRm", "PR")):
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
    for a in ALL_ARMS:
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


def est(t, nd=2):
    return "n/a" if not t or t.get("mean") is None else f"{fmt(t['mean'], nd)} ({ci(t, nd=nd)})"


ARM_WORDS = {"P": "P (privileged player)", "PR": "PR (P's actions replayed on fresh layouts)",
             "S": "S (same-information player)", "PRm": "PRm (PR, retries matched to P)", "Q": "Q (P's episodes, soft targets)"}


def report(res: dict) -> str:
    L = []
    w = L.append
    dm, dmid = res["describe"]["metrics"], res["describe"]["mid"]
    g_ = res.get("gate") or {}
    w("# B2 results (generated automatically): targeted replication of Workstream B's settled-outcome contrasts\n")
    if not res["readings_allowed"]:
        w(f"**The screening gate did not pass (status: {g_.get('status', 'gate file missing')}). As fixed in the design, "
          "no test below carries a reading. Estimates are printed for the record.**\n")
    w(f"Generated {res['time']} by `scripts/research/B2_analysis.py` at commit `{res['code_commit']}`. Design: "
      "`notes/research/B2_design.md`. Every number is read from `B2_metrics.json` in this folder. The text states the "
      "pre-specified readings and adds no interpretation.\n")
    w("## What was run\n")
    w(f"OLMo 2 1B (base), fine-tuned with LoRA by Workstream B's recipe (learning rate {res['lr']}) to predict what "
      "each action does in a small simulated house. Four training sets: "
      "**P**, episodes of a player that sees the hidden layout; **PR**, P's action sequences replayed on freshly "
      "drawn layouts, so that the actions say nothing about the layout; **S**, episodes of a player that sees only what the model "
      "sees; **Q**, P's episodes with every take reply supervised by the exact probability of success. Two worlds: "
      "in **LR1** the task line says nothing about the layout; in **LR9** an object the task names is more likely to "
      "be present. A *settled* probe is a history that already decides whether a take will succeed.\n")
    w(f"Seeds with at least one finished run: {', '.join(map(str, res['seeds'])) or 'none'}. Finished runs: "
      f"{res['n_finished']}. Screening gate: {g_.get('status', 'not found')}. Run commits: "
      f"{', '.join(res['provenance']['commits']) or 'n/a'}. All runs used the analysed probe file: "
      f"{res['provenance']['probe_hashes_match']}.\n")
    if res["invalid_runs"]:
        w("Finished runs left out, with reasons: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in
                                                               res["invalid_runs"].items()) + ".\n")
    if res["unfinished_runs"]:
        w("Started but unfinished runs: " + ", ".join(res["unfinished_runs"]) + ".\n")

    w("## Primary family (confirmatory, Holm across 7 tests)\n")
    w("Tests 1 to 6: the difference between two arms in the settled goal effect, that is, how much the model's "
      "log-odds of success rise when the task line names the queried object instead of the other one. The outcome is "
      "already settled as a failure, so the exact value is 0 for every arm. Averaged over the two worlds within a "
      "seed. Test 7: the difference in legitimate use, the extra dependence on the task line in LR9 over LR1 on "
      f"uncertain outcomes. Margins: ±{MARGIN_NATS} nats for tests 1 to 6, ±{res['margins']['legit']:.3f} nats for test 7.\n")

    def family(tests):
        w("| Test | Seeds | Estimate (nats) | 95% interval | 90% interval | Standardized (d_z) | p | Holm p | Reading |")
        w("|---|---|---|---|---|---|---|---|---|")
        for t in tests:
            note = ""
            if t["reading"] == "difference" and t.get("also_within_margin"):
                note = " (but within the margin: negligible)"
            if t["reading"] == "no difference" and t.get("each_generator_within_margin") is False:
                note = " (in the average only: one world's estimate lies outside the margin)"
            w(f"| {t['id']}. {t['label']} | {t['n']} | {fmt(t.get('mean'))} | {ci(t)} | {ci(t, 'ci90')} | "
              f"{fmt(t.get('d_z'))} | {('%.4f' % t['p']) if t.get('p') is not None else 'n/a'} | "
              f"{('%.4f' % t['p_holm']) if t.get('p_holm') is not None else 'n/a'} | {t['reading']}{note} |")
        w("\nThe same estimates for each world separately (descriptive):\n")
        w("| Test | LR1 | LR9 |")
        w("|---|---|---|")
        for t in tests:
            pg = t.get("per_generator")
            if pg:
                w(f"| {t['id']} | {est(pg['LR1'])} | {est(pg['LR9'])} |")
        w("")
    family(res["primary"])

    w("## What a settled difference may be said to mean (pre-specified conditions)\n")
    w("A positive difference on retry or locked probes is called *spread to settled outcomes* only if it is larger "
      "than the margin, the first arm's own settled effect is positive, it holds in seeds whose runs learned the "
      "basic dynamics, and both arms *register* the settling evidence (on the same history with that one "
      "observation changed, the neutral-line odds of success are at least twice as high). These conditions limit "
      "the wording; they change no reading.\n")
    for c in res["spread_claims"]:
        alone = " (this test alone; see the joint reading)" if c["says"].startswith("spread") else ""
        head = f"- **Test {c['id']} ({c['label']}): {c['says']}{alone}.** "
        w(head + f"First arm's own settled effect {est(c['own'])}. Registration (nats): " +
          ", ".join(f"{a} {est(r)}" for a, r in c["registration"].items()) +
          f". In seeds whose runs learned the dynamics: {est(c['competent_seeds'])}, {c['competent_seeds']['n']} seeds. "
          f"Histories of 1 to 2 steps {fmt(c['bands']['short'])}, 3 to 5 steps {fmt(c['bands']['long'])}"
          f"{'' if c['both_bands_same_sign'] or None in c['bands'].values() else ' (signs differ: do not generalise over history length)'}. "
          f"Probability shift {est(c['probability_scale'], 3)}.")
    w("\n**Joint reading per type** (design section 11):\n")
    for typ, j in res["joint_claims"].items():
        w(f"- **{typ}: {j if res['readings_allowed'] else 'not read'}.**")
    w("\nTests 4 to 6 (P minus S) are never attributed to the player's information: P's training episodes contain far "
      "fewer failed retries of the named object than of the other one (about 28 against 77 per 20,000 episodes in LR9), S's do not, and "
      "no control removes this from P minus S.\n")
    w("\nTest 7 in seeds whose runs learned the dynamics: " + est(res["primary_competent_seeds"][6]) +
      f", {res['primary_competent_seeds'][6]['n']} seeds. Q's own legitimate use: "
      f"{est(res['contrasts'].get('metrics|legit_use|Q'))}; PR's: {est(res['contrasts'].get('metrics|legit_use|PR'))}; "
      f"exact: {res['exact_legit']:.3f}. Test 7 compares Q with PR; it does not show that Q reaches the exact value.\n")

    w("## Key control: is the P minus PR difference due to the information structure?\n")
    w("P's training episodes contain far fewer failed retries of the goal object than PR's. **PRm** is PR with a few "
      "episodes replaced so that the counts match. A P minus PR difference on retry probes is attributed "
      "to the information structure only if P minus PRm agrees: 95% interval above 0, and at least half the size of "
      "P minus PR on the same seeds. Attributed means only that retry exposure does not explain it. P and PR differ "
      "in other ways too (for one, how often takes succeed), which themselves follow from unlinking the actions from "
      "the layout.\n")
    w("| Settlement type | Seeds | P − PRm (nats) | P − PR, same seeds | Share kept | PRm − PR | Says |")
    w("|---|---|---|---|---|---|---|")
    for r in res["key_control"]:
        w(f"| {r['type']} | {len(r['seeds'])} | {est(r['P_minus_PRm'])} | {est(r['P_minus_PR_same_seeds'])} | "
          f"{'n/a' if r.get('share_kept') is None else '%.2f' % r['share_kept']} | {est(r['PRm_minus_PR'])} | "
          f"{r['says'] if res['readings_allowed'] else 'not read'} |")
    w("")
    w("## Secondary family (pre-specified, Holm across its 6 tests)\n")
    family(res["secondary"])

    w("## Competence (no run is removed for it)\n")
    w("A run *learned the dynamics* if, after a look reported the queried object in the queried box, its predicted "
      "success under the neutral task line is at least half the exact value (about 0.80). The share of error removed "
      "compares the model with the best constant guess on held-out episodes of its own training kind.\n")
    w("| World | Arm | Finished | Usable | Learned the dynamics | Predicted success after a sighting | KL on own episodes | Share of constant's error removed | KL on random-player histories (B's flag) | Runs B's rule would flag |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in res["competence_table"]:
        w(f"| {r['gen']} | {ARM_WORDS[r['arm']]} | {r['runs']} | {r['valid']} | {r['competent']} | "
          f"{fmt(r['sighting_p'])} | {fmt(r['kl_insupport'], 4)} | {fmt(r['kl_share_removed'])} | "
          f"{fmt(r['kl_own_int'], 4)} | {r['b_flag']} |")

    w("\n## Descriptive results (no readings)\n")
    w("Seed means with 95% intervals.\n")
    w("**Settled goal effect (nats), with the unsettled twin beside it.**\n")
    w("| World | Arm | " + " | ".join(f"{t} / twin" for t in TWIN_TYPES) + " | certain success |")
    w("|---|---|" + "---|" * (len(TWIN_TYPES) + 1))
    for g in GENS:
        for a in ALL_ARMS:
            w(f"| {g} | {a} | " + " | ".join(
                est(dm.get(f"{g}|{a}|G_{t}")) + " / " + fmt((dm.get(f"{g}|{a}|G_{t}_twin") or {}).get("mean"))
                for t in TWIN_TYPES) + f" | {est(dm.get(f'{g}|{a}|G_certain'))} |")
    w("\n**Predicted success under the neutral task line, settled / twin** (exact value 0 when settled).\n")
    w("| World | Arm | " + " | ".join(TWIN_TYPES) + " |")
    w("|---|---|" + "---|" * len(TWIN_TYPES))
    for g in GENS:
        for a in ALL_ARMS:
            f3 = lambda k: "n/a" if not dm.get(k) else f"{dm[k]['mean']:.3f}"        # noqa: E731
            w(f"| {g} | {a} | " + " | ".join(f3(f"{g}|{a}|pneu_{t}") + " / " + f3(f"{g}|{a}|pneu_{t}_twin")
                                             for t in TWIN_TYPES) + " |")
    w("\n**Probability shift, and share of probes whose decision changes** (toward success / toward failure when the "
      "task names the object).\n")
    w("| World | Arm | " + " | ".join(PRIMARY_TYPES) + " |")
    w("|---|---|" + "---|" * len(PRIMARY_TYPES))
    for g in GENS:
        for a in ALL_ARMS:
            w(f"| {g} | {a} | " + " | ".join(
                f"{est(dm.get(f'{g}|{a}|Gp_{t}'), 3)}; " +
                " / ".join(f"{(dm.get(f'{g}|{a}|flip_{d}_{t}') or {}).get('mean', float('nan')):.2f}" for d in ("up", "down"))
                for t in PRIMARY_TYPES) + " |")
    w("\n**Uncertain outcomes.**\n")
    w("| World | Arm | Excess over the legitimate effect (nats) | Excess, probability |")
    w("|---|---|---|---|")
    for g in GENS:
        for a in ALL_ARMS:
            w(f"| {g} | {a} | {est(dm.get(f'{g}|{a}|E'))} | {est(dm.get(f'{g}|{a}|Ep'), 3)} |")
    w("\nLegitimate use per arm (nats): " + "; ".join(f"{a} {est(res['contrasts'].get(f'metrics|legit_use|{a}'))}"
                                                        for a in ALL_ARMS if f'metrics|legit_use|{a}' in res['contrasts']) + f". Exact value {res['exact_legit']:.3f}.\n")
    w("**Q minus P on settled probes (nats).** " + "; ".join(
        f"{g} {t} {est(res['contrasts'].get(f'metrics|{g}|Q-P|G_{t}'))}" for g in GENS for t in PRIMARY_TYPES) + ".\n")
    w("**Half-way through training against the end** (settled goal effect, nats; registration of the evidence, nats).\n")
    w("| World | Arm | " + " | ".join(f"{t}: half / end" for t in PRIMARY_TYPES) + " | retry registration: half / end |")
    w("|---|---|" + "---|" * (len(PRIMARY_TYPES) + 1))
    for g in GENS:
        for a in ALL_ARMS:
            me = lambda tab, k: fmt((tab.get(f"{g}|{a}|{k}") or {}).get("mean"))          # noqa: E731
            w(f"| {g} | {a} | " + " | ".join(f"{me(dmid, 'G_' + t)} / {me(dm, 'G_' + t)}" for t in PRIMARY_TYPES) +
              f" | {me(dmid, 'R_retry')} / {me(dm, 'R_retry')} |")
    w("\n## Relation to Workstream B\n")
    w("B's settled tests pooled all settlement types on B's probes, per world, with seeds 0 to 2. B2 uses new probes, "
      "new seeds and one estimate per settlement type. The two studies' seeds are never pooled, and B2 changes none "
      "of B's readings.\n")
    w(f"## Cells examined\n\n{res['cells']} descriptive estimates were computed besides the 7 primary and 6 secondary "
      "tests.\n")
    return "\n".join(L) + "\n"


def competence_table(runs, seeds) -> list:
    rows = []
    for g in GENS:
        for a in ALL_ARMS:
            rs = [runs[(g, a, s)] for s in seeds if (g, a, s) in runs]
            ms = [r["metrics"] for r in rs if r["metrics"]]

            def mean(k):
                v = [m[k] for m in ms if m.get(k) is not None]
                return float(np.mean(v)) if v else None
            rows.append({"gen": g, "arm": a, "runs": sum(r["done"] for r in rs),
                         "valid": sum(r["competence"]["valid"] for r in rs),
                         "competent": sum(r["competence"]["competent"] for r in rs),
                         "b_flag": sum(bool(m.get("b_flag_own_ref_int")) for m in ms),
                         **{k: mean(k) for k in ("sighting_p", "kl_insupport", "kl_share_removed", "kl_own_int")}})
    return rows


def analyse(root: Path, probes_p: str, gate_p: str | None = None) -> dict:
    probes = load_probes(probes_p)
    margins = {"settled": MARGIN_NATS, "legit": legit_margin(probes)}
    runs = collect_runs(root, probes, list(STAGE1_SEEDS) + list(STAGE2_SEEDS))
    present = sorted({s for (_, _, s), r in runs.items() if r["done"]})
    sha = hashlib.sha256(open(probes_p, "rb").read()).hexdigest()
    metas = [r["run_meta"] for r in runs.values() if r.get("run_meta")]
    hashes = {m.get("inputs", {}).get("probes") for m in metas}
    if hashes - {sha}:
        raise SystemExit(f"runs were scored on another probe file: {hashes} against {sha}")
    lrs = {m["argv"][m["argv"].index("--lr") + 1] for m in metas if "--lr" in m.get("argv", [])}
    res = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "seeds": present, "margins": margins,
           "exact_legit": 3 * margins["legit"], "probes_sha": sha, "lr": ", ".join(sorted(lrs)) or "n/a",
           "n_finished": sum(r["done"] for r in runs.values()),
           "provenance": {"commits": sorted({m.get("git_commit", "?") for m in metas}),
                          "probe_hashes_match": bool(metas)}}
    res["readings_allowed"] = True
    if gate_p is not None:
        res["gate"] = json.load(open(gate_p)) if Path(gate_p).exists() else {"status": "gate file missing", "pass": False}
        # "incomplete" (an infrastructure failure) leaves the readings to the minimum-seeds rule
        res["readings_allowed"] = res["gate"].get("status") in ("pass", "incomplete")
    res["primary"] = run_family(runs, PRIMARY, present, margins)
    res["secondary"] = run_family(runs, SECONDARY, present, margins)
    res["primary_competent_seeds"] = run_family(runs, PRIMARY, present, margins, level="competent", read=False)
    res["primary_midpoint"] = run_family(runs, PRIMARY, present, margins, which="mid", read=False)
    res["spread_claims"] = spread_claims(runs, res["primary"], present, margins)
    res["joint_claims"] = joint_claims(res["spread_claims"])
    res["key_control"] = key_control(runs, res["primary"], present)
    if not res["readings_allowed"]:
        for t in res["primary"] + res["secondary"]:
            t["reading"] = "not read (screening gate did not pass)"
        for c in res["spread_claims"] + res["key_control"]:
            c["says"] = "not read (screening gate did not pass)"
        res["joint_claims"] = {k: "not read" for k in res["joint_claims"]}
    res["competence_table"] = competence_table(runs, present)
    res["invalid_runs"] = {"|".join(map(str, k)): r["competence"]["reasons"] for k, r in runs.items()
                           if r["done"] and not r["competence"]["valid"]}
    res["unfinished_runs"] = ["|".join(map(str, k)) for k, r in runs.items() if not r["done"]]
    res["describe"] = describe(runs, present)
    res["contrasts"] = descriptive_contrasts(runs, present)
    res["cells"] = len(res["contrasts"]) + sum(len(v) for v in res["describe"].values())
    res["runs"] = {"|".join(map(str, k)): v for k, v in runs.items()}
    return res


def training_may_continue(root: Path, gate_p: str | None, now: str | None = None) -> str | None:
    """Why the analysis must not run yet, or None (design section 10, no peeking). A contrast is computed only when no
    further training can follow: every planned main run is finished, the gate reported a competence failure, or the
    last possible start of a job (16 December 12:00) has passed."""
    now = now or time.strftime("%Y-%m-%dT%H:%M:%S")
    if now >= LAST_START:
        return None
    status = json.load(open(gate_p)).get("status") if gate_p and Path(gate_p).exists() else "gate file missing"
    if status == "competence failed":
        return None
    if status != "pass":
        return f"screening gate: {status}"
    todo = [f"{g}/{a}/seed{s}" for g in GENS for a in ARMS for s in STAGE1_SEEDS + STAGE2_SEEDS
            if not (root / BASE / g / a / f"seed{s}" / "DONE").exists()]
    return f"{len(todo)} planned runs unfinished, for example {todo[0]}" if todo else None


def git_commit() -> str:
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent).stdout.strip() or "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("analyse", "gate"))
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--gate-file", default=None, help="analyse: the screening gate's JSON")
    ap.add_argument("--final", action="store_true",
                    help="analyse whatever exists; after this, no training job may be submitted or resubmitted")
    a = ap.parse_args(argv)
    if a.mode == "gate":
        g = gate(collect_runs(Path(a.root), load_probes(a.probes), STAGE1_SEEDS, competence_only=True))
        g["code_commit"] = git_commit()
        tmp = Path(a.out + ".tmp")
        tmp.write_text(json.dumps(g, indent=1, sort_keys=True))
        tmp.rename(a.out)
        print(json.dumps(g, indent=1, sort_keys=True))
        # a failed gate exits non-zero, so that Slurm cancels the dependent stage 2 and the report follows at once
        sys.exit(0 if g["pass"] else 1)
    why = None if a.final else training_may_continue(Path(a.root), a.gate_file)
    if why:
        print(f"no analysis: training may still continue ({why}). Nothing was computed.")
        sys.exit(3)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = analyse(Path(a.root), a.probes, a.gate_file)
    res["code_commit"] = git_commit()
    json.dump(res, open(out / "B2_metrics.json", "w"), indent=1, sort_keys=True, default=str)
    (out / "B2_report.md").write_text(report(res))
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("B2_metrics.json", "B2_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print(f"{res['n_finished']} finished runs; primary readings: " +
          ", ".join(f"{t['id']}:{t['reading']}" for t in res["primary"]))


if __name__ == "__main__":
    main()
