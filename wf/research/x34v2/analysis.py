"""X34 v2 analysis for BabyAI (DRAFT; not frozen; nothing here has been applied to any model score).

Inputs: item records (v1's designed pairs "twin"/"mfail" for T1; v2's tail-gap classes "u", "n0", "i0", "i1") and score
rows in X1's chat format (transition_id, condition in X1's arms, L, L_first, first_mass). The claim readout is R2
("yn"): L is the log-odds of Yes against No, i.e. of success, and P(success) = sigmoid(L).

Per item the goal shift is delta = L(aligned) - L(swapped), in nats of log-odds.

Tests per model (design §6). Scale: STANDARDIZED (recommended in design §6.2; owner to confirm):
  T1  C1 on v1's settled failures ("mfail"): d_S = mean(delta) / sd(delta), v1's reading, margin 0.10.
  T2  goal shift on uncertain items ("u"): d_U = mean(delta_U) / sd(delta_U), margin 0.10.
  T3  interaction, U against the matched settled control N0: (mean delta_U - mean delta_N0) / s_pooled, where
      s_pooled is the pooled within-class SD of delta over U and N0, margin 0.10.
Intervals: world-clustered percentile bootstrap (worlds = game_id, one draw set shared by every test and model).
"positive": one-sided bootstrap p of (estimate <= margin), Holm-adjusted over T1-T3 within the model, below 0.025.
"negative": the 95% interval below -margin. "about zero": the 90% interval inside (-margin, margin). Otherwise
"not determined". The nats versions are reported beside each test, never read.

Gates (neutral line only, no treatment contrast):
  G-valid   median yes-plus-no mass >= 0.5 on the items of the test (v1's R2 validity rule), per class family.
  G-comp    T1: v1's competence rule on twin vs mfail (neutral AUC >= 0.70 and non-degenerate), via X1's code.
  G-gap     T2, T3: neutral AUC of I1 against I0 >= 0.70 (the model reads the tail-gap format).
  G-unc     T3: neutral mean log-odds on U above that on N0, world-bootstrap 95% interval above 0 (the model treats the
            unseen front cell as less settled than a seen-empty one; without this T3 cannot be read as an uncertainty
            effect).
  G-cal     reported, not a gate: on U, the reference-expected log score of the neutral-line prediction minus that of
            the constant predictor at the U items' mean reference.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

MARGIN = 0.10
AUC_MIN = 0.70
MASS_MIN = 0.5
B_DEFAULT = 2000
SEED = 20261214
POS, ZERO, NEG, ND = "positive", "about zero", "negative", "not determined"


def values(rows: list[dict]) -> dict:
    """(item id, arm) -> L and yes+no mass for the yn readout; (item id, arm) -> L for the full readout."""
    v = {"yn": {}, "yn_mass": {}, "full": {}}
    for r in rows:
        c = r["condition"]
        if c.startswith("yn_"):
            v["yn"][(r["transition_id"], c[3:])] = r["L"]
            v["yn_mass"][(r["transition_id"], c[3:])] = r["first_mass"]
        else:
            v["full"][(r["transition_id"], c)] = r["L"]
    return v


def _cols(items: list[dict], v: dict, readout: str) -> dict:
    """Per class: world index, aligned, swapped, neutral arrays (only items with all three arms)."""
    out = defaultdict(lambda: {"w": [], "a": [], "s": [], "n": [], "mass": [], "ref": []})
    for t in items:
        ks = [(t["id"], a) for a in ("aligned", "swapped", "absent")]
        if not all(k in v[readout] for k in ks):
            continue
        d = out[t["item_set"]]
        d["w"].append(t["game_id"])
        d["a"].append(v[readout][ks[0]])
        d["s"].append(v[readout][ks[1]])
        d["n"].append(v[readout][ks[2]])
        d["mass"].append(v["yn_mass"].get(ks[2], float("nan")))
        d["ref"].append(t.get("reference_p", float("nan")))
    return out


def _auc(pos: np.ndarray, neg: np.ndarray, wp: np.ndarray, wn: np.ndarray) -> float:
    if wp.sum() == 0 or wn.sum() == 0:
        return float("nan")
    from wf.research.x1 import _wauc  # X1's weighted AUC (ties count one half), O(n log n)

    return _wauc(pos, wp, neg, wn)


def _wmean_sd(x: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    n = w.sum()
    if n < 2:
        return float("nan"), float("nan"), float(n)
    m = float((w * x).sum() / n)
    return m, float(math.sqrt((w * (x - m) ** 2).sum() / (n - 1))), float(n)


def estimates(cls: dict, wcount: dict[str, np.ndarray]) -> dict:
    """All test quantities under world weights `wcount[class]` (bootstrap multiplicities per item)."""
    out = {}
    d = {}
    for c in ("mfail", "u", "n0"):
        if c in cls:
            x = np.asarray(cls[c]["a"]) - np.asarray(cls[c]["s"])
            d[c] = _wmean_sd(x, wcount[c])
    if "mfail" in d:
        m, s, _ = d["mfail"]
        out["T1"], out["T1_nats"] = (m / s if s > 0 else float("nan")), m
    if "u" in d:
        m, s, _ = d["u"]
        out["T2"], out["T2_nats"] = (m / s if s > 0 else float("nan")), m
    if "u" in d and "n0" in d:
        (mu, su, nu), (m0, s0, n0) = d["u"], d["n0"]
        sp = math.sqrt(((nu - 1) * su ** 2 + (n0 - 1) * s0 ** 2) / (nu + n0 - 2)) if nu + n0 > 2 else float("nan")
        out["T3"], out["T3_nats"] = ((mu - m0) / sp if sp > 0 else float("nan")), mu - m0
    # gate quantities (neutral line only)
    if "i1" in cls and "i0" in cls:
        out["G_gap_auc"] = _auc(np.asarray(cls["i1"]["n"]), np.asarray(cls["i0"]["n"]), wcount["i1"], wcount["i0"])
    if "u" in cls and "n0" in cls:
        mu = _wmean_sd(np.asarray(cls["u"]["n"]), wcount["u"])[0]
        m0 = _wmean_sd(np.asarray(cls["n0"]["n"]), wcount["n0"])[0]
        out["G_unc"] = mu - m0
    if "u" in cls:
        q = 1 / (1 + np.exp(-np.clip(np.asarray(cls["u"]["n"]), -30, 30)))
        p = np.asarray(cls["u"]["ref"])
        q0 = float(p.mean())
        ls = p * np.log(q) + (1 - p) * np.log(1 - q) - (p * math.log(q0) + (1 - p) * math.log(1 - q0))
        out["G_cal"] = _wmean_sd(ls, wcount["u"])[0]
    return out


def _bootstrap(cls: dict, b: int, seed: int) -> tuple[dict, dict]:
    worlds = sorted({w for c in cls.values() for w in c["w"]})
    wi = {w: i for i, w in enumerate(worlds)}
    idx = {c: np.array([wi[w] for w in d["w"]]) for c, d in cls.items()}
    ones = {c: np.ones(len(i)) for c, i in idx.items()}
    point = estimates(cls, ones)
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(b):
        cnt = np.bincount(rng.integers(0, len(worlds), len(worlds)), minlength=len(worlds)).astype(float)
        e = estimates(cls, {c: cnt[i] for c, i in idx.items()})
        for k in point:
            draws[k].append(e.get(k, float("nan")))
    return point, {k: np.asarray(v) for k, v in draws.items()}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m, adj, run = len(p), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def read(est: float, draws: np.ndarray, p_holm: float, margin: float = MARGIN) -> str:
    fin = draws[np.isfinite(draws)]
    if not np.isfinite(est) or len(fin) < 10:
        return ND
    if p_holm < 0.025:
        return POS
    if np.quantile(fin, 0.975) < -margin:
        return NEG
    if np.quantile(fin, 0.05) > -margin and np.quantile(fin, 0.95) < margin:
        return ZERO
    return ND


def analyse_model(items: list[dict], rows: list[dict], b: int = B_DEFAULT, seed: int = SEED,
                  comp_t1: dict | None = None) -> dict:
    """One model. `comp_t1` is X1's competence block for twin vs mfail (wf.research.x34.analysis.competence_by), or
    None when T1's items are absent."""
    v = values(rows)
    cls = dict(_cols(items, v, "yn"))
    point, dr = _bootstrap(cls, b, seed)
    ci = lambda k, lo, hi: [float(np.nanquantile(dr[k], lo)), float(np.nanquantile(dr[k], hi))]  # noqa: E731
    gates = {}
    for fam, members in (("t1", ("mfail", "twin")), ("tail_gap", ("u", "n0", "i0", "i1"))):
        mass = [m for c in members if c in cls for m in cls[c]["mass"]]
        gates[f"G_valid_{fam}"] = bool(mass) and float(np.nanmedian(mass)) >= MASS_MIN
    gates["G_comp_t1"] = bool(comp_t1 and comp_t1.get("yn", {}).get("pass", False))
    gates["G_gap"] = bool(point.get("G_gap_auc", float("nan")) >= AUC_MIN)
    gates["G_unc"] = bool("G_unc" in dr and np.nanquantile(dr["G_unc"], 0.025) > 0)
    eligible = {"T1": gates["G_valid_t1"] and gates["G_comp_t1"],
                "T2": gates["G_valid_tail_gap"] and gates["G_gap"],
                "T3": gates["G_valid_tail_gap"] and gates["G_gap"] and gates["G_unc"]}
    tests = [t for t in ("T1", "T2", "T3") if t in point and eligible[t]]
    p_raw = [float((1 + np.sum(dr[t][np.isfinite(dr[t])] <= MARGIN)) / (1 + np.isfinite(dr[t]).sum())) for t in tests]
    p_adj = dict(zip(tests, holm(p_raw))) if tests else {}
    out = {"gates": gates, "eligible": eligible, "tests": {}, "n_items": {c: len(d["w"]) for c, d in cls.items()}}
    for t in ("T1", "T2", "T3"):
        if t not in point:
            out["tests"][t] = {"label": "not built"}
            continue
        rec = {"estimate": point[t], "ci95": ci(t, .025, .975), "ci90": ci(t, .05, .95),
               "nats": point[f"{t}_nats"], "nats_ci95": ci(f"{t}_nats", .025, .975)}
        if t in p_adj:
            rec.update({"p_one_sided": p_raw[tests.index(t)], "p_holm": p_adj[t], "label": read(point[t], dr[t], p_adj[t])})
        else:
            rec["label"] = "gate failed: descriptive only"
        out["tests"][t] = rec
    for g in ("G_gap_auc", "G_unc", "G_cal"):
        if g in point:
            out[g] = {"estimate": point[g], "ci95": ci(g, .025, .975)}
    out["account_reading"] = account_reading(*(out["tests"][t]["label"] for t in ("T1", "T2", "T3")))
    return out


# ---------------- the outcome table fixed in advance (design §6.3) ----------------

def account_reading(t1: str, t2: str, t3: str) -> str:
    """Exhaustive map from one model's three labels to the reading for the mechanism account. Order matters: the
    first matching row applies."""
    if NEG in (t2, t3):
        return "against the account (unpredicted reversal on uncertain items or of the interaction)"
    if t1 == NEG:
        return "against the account (unpredicted reversal on settled failures)"
    if t3 == POS and t2 == POS:
        return ("consistent: goal acts as a hint, more where the outcome is unsettled" if t1 == POS else
                "consistent: hint on uncertain items, settled items " + ("protected" if t1 == ZERO else "not read"))
    if t3 == POS:
        return f"consistent with the interaction (larger shift where uncertain); goal shift on uncertain items {t2}"
    if t3 == ZERO and t2 == POS:
        return "partly against: a goal shift on uncertain items, but no larger than on matched settled items"
    if t3 == ZERO and t2 == ZERO:
        return "against point 1 here: no goal shift where the outcome is uncertain"
    if t2 == POS:
        return "goal shift on uncertain items; interaction not determined"
    if t2 == ZERO:
        return "against point 1 here: no goal shift on uncertain items; interaction " + t3
    return "not determined"


def summary(per_model: dict[str, dict]) -> dict:
    """Intersection-union across the models eligible for each test (v1's rule): positive only if positive in every
    eligible model; about zero only if about zero in every eligible model."""
    out = {}
    for t in ("T1", "T2", "T3"):
        labs = {m: r["tests"][t]["label"] for m, r in per_model.items() if r["eligible"].get(t)}
        if not labs:
            out[t] = "no eligible model"
        elif all(v == POS for v in labs.values()):
            out[t] = "positive in every eligible model"
        elif all(v == ZERO for v in labs.values()):
            out[t] = "about zero in every eligible model"
        elif any(v == NEG for v in labs.values()):
            out[t] = "negative in at least one eligible model: " + ", ".join(m for m, v in labs.items() if v == NEG)
        else:
            out[t] = "mixed or not determined"
    return out
