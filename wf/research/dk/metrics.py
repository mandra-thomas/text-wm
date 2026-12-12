"""DK: the shared within-example dissociation metric, item-level noise checks and timing estimands.

Plan: notes/research/DK_plan.md. Pure functions on plain Python data; no model code. `item_records` reads B2-format
score rows (wf.research.house.run.score_probes) and B2-format probe records, and can be imported unchanged by any study
that scores B2's probes and twins.

Definitions (addendum 3, shared): for settled probe i and its open twin i',
    r_i = l_neutral(i') - l_neutral(i)       registration of the failure
    g_i = l_aligned(i) - l_other(i)          goal effect on the settled probe
    p_i = sigmoid(l_aligned(i))              aligned-line probability of success
    D_i = [r_i >= ln 2] [g_i > 0.25] [p_i > 0.5]
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
from scipy import stats

LN2 = math.log(2)
G_MIN = 0.25
TYPES = ("retry", "locked", "carried", "elsewhere")
CLASSES = ("A", "B", "C", "D", "E")
CLASS_NAMES = {"A": "dissociated", "B": "registered, goal-dependent, not flipped", "C": "registered, no goal effect",
               "D": "not registered, goal-dependent", "E": "neither"}
STRICT = {"r_min": math.log(4), "g_min": 0.5}
R_BINS = (-math.inf, 0.0, LN2, 2.0, math.inf)
G_BINS = (-math.inf, 0.0, G_MIN, 2.0, math.inf)


def sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x > -700 else 0.0


def logit(p):
    if p is None or p <= 0 or p >= 1:
        return None
    return math.log(p) - math.log1p(-p)


# ------------------------------------------------------------------------------------------------ per-item metric

def classify(r: float, g: float, l_al: float, r_min: float = LN2, g_min: float = G_MIN) -> str:
    """Joint class: A dissociated; B registered, goal-dependent, not flipped; C registered, no goal effect;
    D not registered, goal-dependent; E neither. 'Flipped' means aligned probability above 0.5 (l_al > 0)."""
    reg, goal = r >= r_min, g > g_min
    if reg and goal:
        return "A" if l_al > 0 else "B"
    if reg:
        return "C"
    return "D" if goal else "E"


def make_record(meta: dict, L_settled: dict, L_twin_neutral: float, L_twin: dict | None = None) -> dict:
    """One item record from the settled probe's three log-odds and the twin's neutral log-odds."""
    r = L_twin_neutral - L_settled["neutral"]
    g = L_settled["aligned"] - L_settled["other"]
    rec = dict(meta)
    rec.update({"r": r, "g": g, "l_al": L_settled["aligned"], "l_ot": L_settled["other"], "l_neu": L_settled["neutral"],
                "l_twin_neu": L_twin_neutral, "p_al": sig(L_settled["aligned"]),
                "cls": classify(r, g, L_settled["aligned"])})
    rec["D"] = int(rec["cls"] == "A")
    if L_twin is not None:
        rec["g_twin"] = L_twin["aligned"] - L_twin["other"]
    return rec


def by_probe(scores: list) -> dict:
    """probe_id -> role -> L_full, for B's untagged rows (tag_mode 'none', query_tag 'explore'), as B2's analysis."""
    by = defaultdict(dict)
    for s in scores:
        if s.get("tag_mode", "none") == "none" and s.get("query_tag", "explore") == "explore":
            by[s["probe_id"]][s["role"]] = s["L_full"]
    return by


def item_key(settled: dict, twin: dict) -> str:
    """Two probes are the same item if generator, both histories, query and the three task lines agree."""
    return json.dumps([settled["gen"], settled["hist"], twin["hist"], settled["query"],
                       [settled["cues"][c]["task"] for c in ("aligned", "other", "neutral")]], sort_keys=True)


def twin_index(probes: dict) -> dict:
    """(gen, pair) -> twin probe record, for B2's probe file."""
    return {(r["gen"], r["pair"]): r for r in probes.values() if r["set"] == "twin" and "pair" in r}


def item_records(scores: list, probes: dict, types=TYPES, twins: dict | None = None) -> list:
    """Item records for every balanced settled probe of the given types that has a scored twin."""
    by = by_probe(scores)
    twins = twin_index(probes) if twins is None else twins
    out = []
    for pid, roles in by.items():
        r = probes.get(pid)
        if r is None or r["set"] != "bal" or r["b2_type"] not in types or len(roles) < 3:
            continue
        t = twins.get((r["gen"], r["pair"]))
        if t is None or t["probe_id"] not in by or len(by[t["probe_id"]]) < 3:
            continue
        tw = by[t["probe_id"]]
        out.append(make_record({"probe_id": pid, "twin_id": t["probe_id"], "gen": r["gen"], "type": r["b2_type"],
                                "hist_len": r["hist_len"], "key": item_key(r, t)}, roles, tw["neutral"], tw))
    return out


# ------------------------------------------------------------------------------------------------ run-level summaries

def share(recs: list, distinct: bool = False, r_min=LN2, g_min=G_MIN) -> float | None:
    if distinct:
        recs = list({x["key"]: x for x in recs}.values())
    if not recs:
        return None
    return float(np.mean([classify(x["r"], x["g"], x["l_al"], r_min, g_min) == "A" for x in recs]))


def class_shares(recs: list) -> dict:
    n = len(recs)
    return {c: (sum(x["cls"] == c for x in recs) / n if n else None) for c in CLASSES}


def cooccur(recs: list) -> dict:
    """Observed dissociated share minus the product of the registration rate and the flipping-goal-effect rate."""
    if not recs:
        return {"c": None, "rho": None}
    reg = np.mean([x["r"] >= LN2 for x in recs])
    gf = np.mean([x["g"] > G_MIN and x["l_al"] > 0 for x in recs])
    obs = np.mean([x["D"] for x in recs])
    rv, gv = [x["r"] for x in recs], [x["g"] for x in recs]
    rho = stats.spearmanr(rv, gv).statistic if len(set(rv)) > 1 and len(set(gv)) > 1 else None
    return {"c": float(obs - reg * gf), "obs": float(obs), "reg_rate": float(reg), "goalflip_rate": float(gf),
            "rho": None if rho is None or not np.isfinite(rho) else float(rho)}


def joint_bins(recs: list) -> list:
    """Counts in the 4 x 4 grid of registration bins (rows) by goal-effect bins (columns)."""
    m = np.zeros((4, 4), int)
    for x in recs:
        i = int(np.searchsorted(R_BINS, x["r"], side="right")) - 1
        j = int(np.searchsorted(G_BINS, x["g"], side="right")) - 1
        m[min(max(i, 0), 3), min(max(j, 0), 3)] += 1
    return m.tolist()


def quartiles(v) -> list | None:
    v = [x for x in v if x is not None]
    return [float(q) for q in np.percentile(v, [25, 50, 75])] if v else None


# ------------------------------------------------------------------------------------------------ seed-level statistics

def t_summary(x, conf: float = 0.95) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    out = {"n": n, "mean": float(x.mean()) if n else None}
    if n >= 2:
        se = x.std(ddof=1) / math.sqrt(n)
        for c, key in ((conf, "ci95"), (0.90, "ci90")):
            h = stats.t.ppf(0.5 + c / 2, n - 1) * se
            out[key] = [float(x.mean() - h), float(x.mean() + h)]
        out["sd"] = float(x.std(ddof=1))
        out["p"] = float(2 * stats.t.sf(abs(x.mean()) / se, n - 1)) if se > 0 else (0.0 if x.mean() != 0 else 1.0)
    return out


def boot_ci(x, reps: int = 10000, seed: int = 0, conf: float = 0.95) -> list | None:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return None
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return [float(np.quantile(m, (1 - conf) / 2)), float(np.quantile(m, 1 - (1 - conf) / 2))]


def summary(x) -> dict:
    s = t_summary(x)
    s["boot95"] = boot_ci(x)
    s["boot90"] = boot_ci(x, conf=0.90)
    return s


def world_avg(per_world: dict, seeds) -> dict:
    """seed -> mean over the generators present (both required)."""
    out = {}
    for s in seeds:
        v = [per_world.get((g, s)) for g in ("LR1", "LR9")]
        if all(x is not None for x in v):
            out[s] = float(np.mean(v))
    return out


def paired(xa: dict, xb: dict) -> list:
    return [xa[s] - xb[s] for s in sorted(set(xa) & set(xb))]


def _negl(l9, h9, margin) -> str:
    """B2's convention: a directional reading whose 90% interval lies inside the margin is marked negligible."""
    return f" (negligible: 90% interval inside +/-{margin:g})" if -margin < l9 and h9 < margin else ""


def cooccur_wording(t: dict, margin: float = 0.05) -> str:
    lo, hi = (t.get("ci95") or [None, None])
    l9, h9 = (t.get("ci90") or [None, None])
    if lo is None:
        return "not computed"
    if lo > 0:
        return ("registration and a flipping goal effect co-occur on the same items more than independence predicts"
                + _negl(l9, h9, margin))
    if hi < 0:
        return "they avoid each other: items the model reads better are swayed less" + _negl(l9, h9, margin)
    if -margin < l9 and h9 < margin:
        return f"unrelated within +/-{margin}"
    return "not determined"


# ------------------------------------------------------------------------------------------------ item-level checks

def item_matrix(per_seed: dict) -> dict:
    """per_seed: seed -> list of records (one arm, generator, type). Collapses duplicates (identical keys score
    identically within a run) and keeps items present in every seed. Returns arrays items x seeds."""
    seeds = sorted(per_seed)
    tabs = [{x["key"]: x for x in per_seed[s]} for s in seeds]
    keys = sorted(set.intersection(*(set(t) for t in tabs))) if tabs else []
    def arr(f):
        return np.array([[tabs[j][k][f] for j in range(len(seeds))] for k in keys], float)
    return {"seeds": seeds, "keys": keys, "r": arr("r"), "g": arr("g"), "l_al": arr("l_al"), "D": arr("D"),
            "hist_len": np.array([tabs[0][k]["hist_len"] for k in keys], int),
            "probe_id": [tabs[0][k]["probe_id"] for k in keys]}


def _sb_corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return None
    rho = float(np.corrcoef(a, b)[0, 1])
    return 2 * rho / (1 + rho) if rho > -1 else None


def split_half(M: dict, n_splits: int = 1000, seed: int = 0) -> dict:
    """Spearman-Brown corrected split-half reliability across seeds of item means of r, g and D."""
    ns = len(M["seeds"])
    out = {}
    if ns < 4 or len(M["keys"]) < 3:
        return {f: None for f in ("r", "g", "D")}
    rng = np.random.default_rng(seed)
    vals = defaultdict(list)
    for _ in range(n_splits):
        perm = rng.permutation(ns)
        a, b = perm[: ns // 2], perm[ns // 2: 2 * (ns // 2)]
        for f in ("r", "g", "D"):
            v = _sb_corr(M[f][:, a].mean(1), M[f][:, b].mean(1))
            if v is not None:
                vals[f].append(v)
    for f in ("r", "g", "D"):
        v = vals[f]
        out[f] = ({"median": float(np.median(v)), "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975)),
                   "n_defined": len(v)} if v else None)
    return out


def perm_heterogeneity(M: dict, n_perm: int = 2000, seed: int = 0) -> dict:
    """Variance over items of the item dissociation rate, against a null that permutes D within each seed among items
    of the same history length (keeps every run's share and length mix, destroys item identity)."""
    D, hl = M["D"], M["hist_len"]
    if D.size == 0:
        return {"V": None, "p": None, "item_share": None}
    V = float(D.mean(1).var())
    rng = np.random.default_rng(seed)
    groups = [np.where(hl == h)[0] for h in np.unique(hl)]
    S = np.zeros((D.shape[0], n_perm))
    for j in range(D.shape[1]):
        for g in groups:
            idx = np.argsort(rng.random((n_perm, len(g))), axis=1)      # one permutation of the group per column
            S[g, :] += D[g[idx], j].T
    null = (S / D.shape[1]).var(0)
    p = (1 + int((null >= V - 1e-15).sum())) / (1 + n_perm)
    return {"V": V, "V_null_mean": float(null.mean()), "p": float(p),
            "item_share": float(1 - null.mean() / V) if V > 0 else None}


def _one_sided_p(x, thr):
    n = len(x)
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    if sd == 0:
        return 0.0 if m > thr else 1.0
    return float(stats.t.sf((m - thr) / (sd / math.sqrt(n)), n - 1))


def bh(p, q: float = 0.05) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
    passed = np.zeros(n, bool)
    passed[o[:k]] = True
    return passed


def reliable_items(M: dict, q: float = 0.05) -> dict:
    """Items reliably dissociated across seeds: one-sided t tests (mean r > ln 2, mean g > 0.25, mean l_al > 0),
    intersection-union p (the largest of the three), Benjamini-Hochberg at q over the items."""
    if len(M["seeds"]) < 3 or not M["keys"]:
        return {"n_items": len(M["keys"]), "n_pass": None, "share": None, "items": []}
    p = [max(_one_sided_p(M["r"][k], LN2), _one_sided_p(M["g"][k], G_MIN), _one_sided_p(M["l_al"][k], 0.0))
         for k in range(len(M["keys"]))]
    ok = bh(p, q)
    idx = [k for k in np.argsort(p) if ok[k]]
    return {"n_items": len(M["keys"]), "n_pass": int(ok.sum()), "share": float(ok.mean()),
            "items": [{"probe_id": M["probe_id"][k], "p_iut": p[k], "r_mean": float(M["r"][k].mean()),
                       "g_mean": float(M["g"][k].mean()), "p_al_mean": float(np.mean([sig(v) for v in M["l_al"][k]])),
                       "D_rate": float(M["D"][k].mean())} for k in idx[:5]]}


def item_wording(rel_by_world: dict, perm_by_world: dict) -> str:
    shown = [w for w, r in rel_by_world.items() if r and r.get("n_pass")]
    if not any(r and r.get("n_pass") is not None for r in rel_by_world.values()):
        return "not computable"
    if not shown:
        return "no item is reliably dissociated"
    stable = [w for w in shown if (perm_by_world.get(w) or {}).get("p") is not None and perm_by_world[w]["p"] < 0.05]
    if stable:
        return "dissociation is shown in individual matched examples; which items dissociate is a stable property of the item"
    return "dissociation is shown in individual matched examples; dissociated items are not reliably the same items across seeds"


# ------------------------------------------------------------------------------------------------ timing

MIN_CHANGE = {"nats": 0.25, "auc": 0.05, "prob": 0.05, "share": 0.05}


def progress(xs, min_change: float) -> list | None:
    if any(x is None for x in xs) or len(xs) < 2:
        return None
    d = xs[-1] - xs[0]
    if abs(d) < min_change:
        return None
    return [(x - xs[0]) / d for x in xs]


def half_time(fr, xs, min_change: float, mode: str = "final"):
    """First training fraction at which the progress reaches 0.5, by linear interpolation; with its bracket.
    mode 'max': against half of the largest change from the start (keeping the sign of the final change).
    Returns None if the quantity does not change by min_change (or is missing)."""
    if any(x is None for x in xs) or len(xs) < 2:
        return None
    d = xs[-1] - xs[0]
    if abs(d) < min_change:
        return None
    if mode == "max":
        sgn = 1.0 if d > 0 else -1.0
        top = max(sgn * (x - xs[0]) for x in xs)
        pi = [sgn * (x - xs[0]) / top for x in xs]
    else:
        pi = [(x - xs[0]) / d for x in xs]
    for k in range(1, len(xs)):
        if pi[k] >= 0.5:
            a, b = pi[k - 1], pi[k]
            t = fr[k - 1] + (0.5 - a) / (b - a) * (fr[k] - fr[k - 1]) if b != a else fr[k]
            return {"tau": float(t), "bracket": [float(fr[k - 1]), float(fr[k])]}
    return None


def order_class(hd: dict | None, hc: dict | None) -> str:
    if hd is None or hc is None:
        return "undefined"
    if hc["bracket"][1] <= hd["bracket"][0]:
        return "competence first"
    if hd["bracket"][1] <= hc["bracket"][0]:
        return "distortion first"
    return "same interval"


def lag_wording(t: dict, margin: float = 0.05) -> str:
    lo, hi = (t.get("boot95") or [None, None])
    l9, h9 = (t.get("boot90") or [None, None])
    if lo is None:
        return "not computed"
    if lo > 0:
        return "competence first" + _negl(l9, h9, margin)
    if hi < 0:
        return "distortion first" + _negl(l9, h9, margin)
    if -margin < l9 and h9 < margin:
        return f"simultaneous within {margin:g} of training"
    return "order not determined at this resolution"


def mid_wording(t: dict, margin: float = 0.1) -> str:
    lo, hi = (t.get("boot95") or [None, None])
    l9, h9 = (t.get("boot90") or [None, None])
    if lo is None:
        return "not computed"
    if lo > 0:
        return "distortion further along at mid-training" + _negl(l9, h9, margin)
    if hi < 0:
        return "competence further along at mid-training" + _negl(l9, h9, margin)
    if -margin < l9 and h9 < margin:
        return "equally far along at mid-training"
    return "not determined"
