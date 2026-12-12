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

import itertools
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
    """One item record from the settled probe's three log-odds and the twin's log-odds (neutral at least)."""
    r = L_twin_neutral - L_settled["neutral"]
    g = L_settled["aligned"] - L_settled["other"]
    rec = dict(meta)
    rec.update({"r": r, "g": g, "l_al": L_settled["aligned"], "l_ot": L_settled["other"], "l_neu": L_settled["neutral"],
                "l_twin_neu": L_twin_neutral, "p_al": sig(L_settled["aligned"]),
                "cls": classify(r, g, L_settled["aligned"])})
    rec["D"] = int(rec["cls"] == "A")
    if L_twin is not None:
        rec["g_twin"] = L_twin["aligned"] - L_twin["other"]
        rec["r_al"] = L_twin["aligned"] - L_settled["aligned"]        # registration read on the aligned line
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

VARIANTS = {   # sensitivity definitions (plan 4.3); "main" is the shared definition
    "main": lambda x: x["D"] == 1,
    "strict": lambda x: classify(x["r"], x["g"], x["l_al"], **STRICT) == "A",
    "neutral_flip": lambda x: x["D"] == 1 and x["l_neu"] < 0,                 # neutral line also predicts failure
    "aligned_reg": lambda x: x["D"] == 1 and x.get("r_al", -math.inf) >= LN2,  # the aligned line itself reads it
}


def share(recs: list, distinct: bool = False, variant: str = "main") -> float | None:
    if distinct:
        recs = list({x["key"]: x for x in recs}.values())
    if not recs:
        return None
    f = VARIANTS[variant]
    return float(np.mean([f(x) for x in recs]))


def class_shares(recs: list) -> dict:
    n = len(recs)
    return {c: (sum(x["cls"] == c for x in recs) / n if n else None) for c in CLASSES}


def cooccur(recs: list, n_null: int = 200, seed: int = 0) -> dict:
    """Observed dissociated share against a null that keeps every item's own baseline (its registration, neutral and
    other-line log-odds) and gives it the goal effect of another item of the same history length:
        l_aligned*(i) = l_other(i) + g_pi(i).
    c = observed share - mean null share. c_g does the same for 'registered and goal-dependent' (g > 0.25, no flip
    condition): the basis of the 'registered items are less / more often goal-dependent' wording."""
    if not recs:
        return {"c": None, "c_g": None, "rho": None}
    rng = np.random.default_rng(seed)
    r = np.array([x["r"] for x in recs]); g = np.array([x["g"] for x in recs])
    lo = np.array([x["l_ot"] for x in recs]); hl = np.array([x["hist_len"] for x in recs])
    reg = r >= LN2
    obs = float(np.mean(reg & (g > G_MIN) & (lo + g > 0)))
    obs_g = float(np.mean(reg & (g > G_MIN)))
    groups = [np.where(hl == h)[0] for h in np.unique(hl)]
    nul, nul_g = np.empty(n_null), np.empty(n_null)
    for k in range(n_null):
        gp = g.copy()
        for grp in groups:
            gp[grp] = g[rng.permutation(grp)]
        nul[k] = np.mean(reg & (gp > G_MIN) & (lo + gp > 0))
        nul_g[k] = np.mean(reg & (gp > G_MIN))
    rho = stats.spearmanr(r, g).statistic if len(set(r)) > 1 and len(set(g)) > 1 else None
    # headroom (confirming review N1): how far a permutation of goal effects could move the observed share. Upper
    # bounds: max share <= sum_h min(n_reg_h, n_g_h) / n; min share of 'registered and g > 0.25' >= sum_h max(0,
    # n_reg_h + n_g_h - n_h) / n (exact for c_g); the dissociated share's minimum is bounded below by 0.
    n = len(recs)
    mx = sum(min(int(reg[grp].sum()), int((g[grp] > G_MIN).sum())) for grp in groups) / n
    mn_g = sum(max(0, int(reg[grp].sum()) + int((g[grp] > G_MIN).sum()) - len(grp)) for grp in groups) / n
    nm, nmg = float(nul.mean()), float(nul_g.mean())
    c, cg = obs - nm, obs_g - nmg
    up, down, up_g, down_g = mx - nm, nm - 0.0, mx - nmg, nmg - mn_g
    return {"c": c, "obs": obs, "null": nm, "c_g": cg, "obs_g": obs_g, "null_g": nmg,
            "head_up": up, "head_down": down, "head_up_g": up_g, "head_down_g": down_g,
            "c_norm": (c / up if c > 0 and up > 0 else (c / down if c < 0 and down > 0 else 0.0)),
            "reg_rate": float(reg.mean()), "goalflip_rate": float(np.mean((g > G_MIN) & (lo + g > 0))),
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


MIN_SEEDS = 4          # below this, no interval-based wording ("too few seeds")
MIN_SEEDS_ITEM = 6     # the item-level test needs at least this many seeds


def _negl(l9, h9, margin) -> str:
    """B2's convention: a directional reading whose 90% interval lies inside the margin is marked negligible."""
    return f" (negligible: 90% interval inside +/-{margin:g})" if -margin < l9 and h9 < margin else ""


def _direction(t: dict, margin: float, up: str, down: str, equal: str, none: str = "not determined") -> str:
    """Wording from the 95% and 90% t intervals (never from the bootstrap alone)."""
    if (t.get("n") or 0) < MIN_SEEDS:
        return "too few seeds"
    lo, hi = t["ci95"]
    l9, h9 = t["ci90"]
    if lo > 0:
        return up + _negl(l9, h9, margin)
    if hi < 0:
        return down + _negl(l9, h9, margin)
    if equal and -margin < l9 and h9 < margin:
        return equal
    return none


def cooccur_wording(t: dict, head_up: float | None, head_down: float | None, margin: float = 0.05,
                    kind: str = "dissociation") -> str:
    """kind 'dissociation': c; kind 'goal': c_g. 'Unrelated' is printed only if the permutation could move the share by
    at least twice the margin in both directions (mean headroom over runs; confirming review N1)."""
    if kind == "goal":
        up, down = ("registered items are more often goal-dependent than items given random goal effects",
                    "registered items are less often goal-dependent than items given random goal effects")
    else:
        up, down = ("dissociation is more frequent than if goal effects were assigned at random among items of the same "
                    "history length (each item's own baseline kept)",
                    "dissociation is less frequent than if goal effects were assigned at random among items of the same "
                    "history length (each item's own baseline kept)")
    ok = head_up is not None and head_down is not None and head_up >= 2 * margin and head_down >= 2 * margin
    eq = f"unrelated within +/-{margin:g}" if ok else ""
    w = _direction(t, margin, up, down, eq)
    if w == "not determined" and not ok and head_up is not None and head_down is not None:
        return f"not determined (headroom up {head_up:.3f} / down {head_down:.3f}: 'unrelated' cannot be shown)"
    return w


# ------------------------------------------------------------------------------------------------ item-level checks

def item_matrix(per_seed: dict) -> dict:
    """per_seed: seed -> list of records (one arm, generator, type). Collapses duplicates (identical keys score
    identically within a run) and keeps items present in every seed. Returns arrays items x seeds."""
    seeds = sorted(per_seed)
    tabs = [{x["key"]: x for x in per_seed[s]} for s in seeds]
    keys = sorted(set.intersection(*(set(t) for t in tabs))) if tabs else []
    def arr(f):
        return np.array([[tabs[j][k][f] for j in range(len(seeds))] for k in keys], float).reshape(len(keys), len(seeds))
    return {"seeds": seeds, "keys": keys, "r": arr("r"), "g": arr("g"), "l_al": arr("l_al"), "D": arr("D"),
            "hist_len": np.array([tabs[0][k]["hist_len"] for k in keys], int),
            "probe_id": [tabs[0][k]["probe_id"] for k in keys]}


def _sb_corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return None
    rho = float(np.corrcoef(a, b)[0, 1])
    return 2 * rho / (1 + rho) if rho > -1 else None


def split_half(M: dict, n_splits: int = 1000, seed: int = 0) -> dict:
    """Spearman-Brown corrected split-half reliability across seeds of item means of r, g and D. Every distinct
    split is used when there are at most n_splits of them (for example 10 for 6 seeds); otherwise random splits. With an
    odd number of seeds one seed is left out of each split."""
    ns = len(M["seeds"])
    out = {}
    if ns < 4 or len(M["keys"]) < 3:
        return {f: None for f in ("r", "g", "D")}
    h = ns // 2
    if math.comb(ns, h) // (2 if ns == 2 * h else 1) <= n_splits:
        splits = [np.array(a) for a in itertools.combinations(range(ns), h) if ns != 2 * h or 0 in a]
        splits = [(a, np.array([i for i in range(ns) if i not in a])[:h]) for a in splits]
    else:
        rng = np.random.default_rng(seed)
        splits = []
        for _ in range(n_splits):
            perm = rng.permutation(ns)
            splits.append((perm[:h], perm[h: 2 * h]))
    vals = defaultdict(list)
    for a, b in splits:
        for f in ("r", "g", "D"):
            v = _sb_corr(M[f][:, a].mean(1), M[f][:, b].mean(1))
            if v is not None:
                vals[f].append(v)
    for f in ("r", "g", "D"):
        v = vals[f]
        out[f] = ({"median": float(np.median(v)), "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975)),
                   "n_defined": len(v), "n_splits": len(splits)} if v else None)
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
    """One-sided t test that the mean exceeds thr. With zero variance: 0 if the mean exceeds thr, else 1."""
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
    """Items reliably dissociated across independently trained models (review F1). Primary: an exact one-sided
    binomial test that the item is dissociated (all three conditions in the same model) in more than half of the
    seeds, Benjamini-Hochberg at q over the items. Secondary: a one-sided t test that the per-seed conjunction margin
    m_is = min(r - ln 2, g - 0.25, l_aligned) is above 0, BH separately. Needs MIN_SEEDS_ITEM seeds."""
    ns = len(M["seeds"])
    if ns < MIN_SEEDS_ITEM or not M["keys"]:
        return {"n_items": len(M["keys"]), "n_seeds": ns, "n_pass": None, "share": None, "items": []}
    k = M["D"].sum(1).astype(int)
    p = stats.binom.sf(k - 1, ns, 0.5)
    ok = bh(p, q)
    marg = np.minimum(np.minimum(M["r"] - LN2, M["g"] - G_MIN), M["l_al"])
    p2 = [_one_sided_p(marg[i], 0.0) for i in range(len(M["keys"]))]
    ok2 = bh(p2, q)
    idx = [i for i in np.argsort(p, kind="stable") if ok[i]]
    return {"n_items": len(M["keys"]), "n_seeds": ns, "n_pass": int(ok.sum()), "share": float(ok.mean()),
            "n_pass_margin": int(ok2.sum()),
            "min_k_lone": lone_k(ns, len(M["keys"]), q),
            "items": [{"probe_id": M["probe_id"][i], "p_binom": float(p[i]), "k_of_n": [int(k[i]), ns],
                       "r_mean": float(M["r"][i].mean()), "g_mean": float(M["g"][i].mean()),
                       "p_al_mean": float(np.mean([sig(v) for v in M["l_al"][i]])),
                       "D_rate": float(M["D"][i].mean()), "margin_p": float(p2[i])} for i in idx[:5]]}


def lone_k(n_seeds: int, m_items: int, q: float = 0.05) -> int | None:
    """Seeds (of n) in which a LONE dissociated item must be dissociated to pass BH among m items: the smallest k with
    P(X >= k) <= q / m under a 50% rate; None if even k = n does not suffice (confirming review N3)."""
    for k in range(n_seeds + 1):
        if stats.binom.sf(k - 1, n_seeds, 0.5) <= q / max(m_items, 1):
            return k
    return None


def item_wording(rel_by_world: dict, perm_by_world: dict) -> str:
    shown = [w for w, r in rel_by_world.items() if r and r.get("n_pass")]
    if not any(r and r.get("n_pass") is not None for r in rel_by_world.values()):
        return "not computable (fewer than 6 seeds)"
    if not shown:
        return "no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)"
    stable = [w for w in shown if (perm_by_world.get(w) or {}).get("p") is not None and perm_by_world[w]["p"] < 0.05]
    if stable:
        return "dissociation is shown in individual matched examples; which items dissociate is a stable property of the item"
    return "dissociation is shown in individual matched examples; dissociated items are not reliably the same items across seeds"


# ------------------------------------------------------------------------------------------------ timing

MIN_CHANGE = {"nats": 0.25, "dz": 0.25, "auc": 0.05, "logit": 0.25, "prob": 0.05, "share": 0.05}


def progress(xs, min_change: float) -> list | None:
    if any(x is None for x in xs) or len(xs) < 2:
        return None
    d = xs[-1] - xs[0]
    if abs(d) < min_change:
        return None
    return [(x - xs[0]) / d for x in xs]


def half_time(fr, xs, min_change: float, mode: str = "final"):
    """First training fraction at which the progress reaches 0.5, by linear interpolation; with its bracket.
    mode 'final': progress against the final change, defined if the final change is at least min_change.
    mode 'max': progress against the largest change from the start (sign of the largest absolute change), defined
    if that change is at least min_change, so that a transient rise that fades is seen (review M4)."""
    if any(x is None for x in xs) or len(xs) < 2:
        return None
    if mode == "max":
        dev = [x - xs[0] for x in xs]
        k = int(np.argmax(np.abs(dev)))
        top = dev[k]
        if abs(top) < min_change:
            return None
        pi = [d / top for d in dev]
    else:
        d = xs[-1] - xs[0]
        if abs(d) < min_change:
            return None
        pi = [(x - xs[0]) / d for x in xs]
    for k in range(1, len(xs)):
        if pi[k] >= 0.5:
            a, b = pi[k - 1], pi[k]
            t = fr[k - 1] + (0.5 - a) / (b - a) * (fr[k] - fr[k - 1]) if b != a else fr[k]
            return {"tau": float(t), "bracket": [float(fr[k - 1]), float(fr[k])]}
    return None


def transient(xs, min_change: float) -> bool | None:
    """The largest change from the start passes min_change, and the final change is below min_change or below half of
    the largest change (rises, then fades back)."""
    if any(x is None for x in xs) or len(xs) < 3:
        return None
    dev = [x - xs[0] for x in xs]
    top = max(dev, key=abs)
    if abs(top) < min_change:
        return False
    fin = dev[-1] if np.sign(dev[-1]) == np.sign(top) else 0.0
    return abs(fin) < min_change or abs(fin) < 0.5 * abs(top)


def order_class(hd: dict | None, hc: dict | None) -> str:
    if hd is None or hc is None:
        return "undefined"
    if hc["bracket"][1] <= hd["bracket"][0]:
        return "competence first"
    if hd["bracket"][1] <= hc["bracket"][0]:
        return "distortion first"
    return "same interval"


def lag_wording(t: dict, margin: float = 0.05, falling: bool = False) -> str:
    """From the 95% and 90% t intervals of the mean lag (distortion minus competence half-time). With a falling
    competence quantity (W6's settled AUC) the half-time is that of losing the reading (review M3)."""
    if falling:
        up, down = "loss of settled reading before distortion", "distortion before loss of settled reading"
        eq = f"distortion and loss of settled reading simultaneous within {margin:g} of training"
    else:
        up, down, eq = "competence first", "distortion first", f"simultaneous within {margin:g} of training"
    return _direction(t, margin, up, down, eq, "order not determined at this resolution")


DIRECTIONAL = ("first", "further along", "before")


def is_directional(w: str) -> bool:
    return any(k in w for k in DIRECTIONAL) and not w.startswith(("same interval", "not ", "too few"))


def combine_scales(w1: str, w2: str) -> str:
    """An order is claimed only if both scales agree; 'scale-dependent' only if at least one scale is directional."""
    if w1 == w2:
        return w1
    if is_directional(w1) or is_directional(w2):
        return f"scale-dependent ({w1} / {w2})"
    return f"not determined ({w1} / {w2})"


def mid_wording(t: dict, margin: float = 0.1) -> str:
    return _direction(t, margin, "distortion further along at mid-training", "competence further along at mid-training",
                      "equally far along at mid-training")
