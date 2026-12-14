"""X34 v2 analysis for BabyAI (DRAFT; not frozen; nothing here has been applied to any model score).

Inputs: item records (v1's designed "mfail" items for T1's descriptive estimate; v2's tail-gap classes "u", "n0",
"i0", "i1") and score rows in X1's chat format (transition_id, condition in X1's arms, L, first_mass). The claim
readout is R2 ("yn"): L is the log-odds of Yes against No, i.e. of success.

Per item the goal shift is delta = L(aligned) - L(swapped), in nats.

Readings per model (design §6), standardized scale (owner to confirm), margin 0.10 on each test's own scale:
  T1   v1's C1 on BabyAI's designed settled failures. Its LABEL is v1's frozen reading, passed in (method review M9);
       here only the estimate mean/sd is recomputed, descriptively.
  T2   d_U = mean(delta_U) / sd(delta_U), all U items.
  T3   (mean delta_U - mean delta_N0) / pooled sd, U items matched to an N0 item only (`n0_matched`; review M5).
  DN0  d_N0 = mean(delta_N0) / sd(delta_N0): the sign of the shift on matched settled failures (review M7); read with
       the same rules, outside Holm.
  T3a  baseline-adjusted interaction (review M4): weighted least squares of delta on [1, neutral L, 1{U}] over matched
       U and N0; the U coefficient divided by T3's pooled sd. Read with the same rules, outside Holm, and used only by
       the outcome table: a positive T3 whose T3a is not positive is "not separable from baseline log-odds".
Intervals: one world-clustered percentile bootstrap (worlds = game_id; the same draws for every quantity).
"positive": the Holm-adjusted one-sided bootstrap p for exceeding the margin below 0.025; Holm over the fixed family
{T2, T3} within the model, m = 2 even when T3 is gated (T1 keeps v1's family). "negative": the 95% interval below -0.10. "about zero": the 90% interval inside
(-0.10, 0.10). Otherwise "not determined". Nats values are reported, never read.

Gates (no treatment contrast is read by any gate):
  G-complete  every class has at least 95% of its items scored under the lines the class requires (U, N0: all three;
              I0, I1: neutral only; review M17, implementation review I1).
  G-valid     v2's validity gate, the frozen v1 rule applied to the tail-gap family: median yes-plus-no mass at least
              0.5 under the aligned line and under the neutral line (review M8). The masses are the readout's own
              normalizer, not a contrast.
  G-gap       T2, T3: neutral AUC of I1 against I0 at least max(0.70, cue AUC + 0.05), the cue AUC being the builder's
              out-of-fold surface-cue AUC for I1 against I0 (review M6); fails if the cue AUC is missing.
  G-unc       T3: neutral mean log-odds on matched U above that on N0, world-bootstrap 95% interval above 0.
  G-balance   T3: the builder's out-of-fold surface-cue AUC of U against N0, over all items, at most 0.75 (review M5).
  G-cal       reported, not a gate.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

MARGIN = 0.10
AUC_MIN = 0.70
CUE_GAP = 0.05
BALANCE_MAX = 0.75
MASS_MIN = 0.5
COMPLETE_MIN = 0.95
B_DEFAULT = 2000
SEED = 20261214
POS, ZERO, NEG, ND = "positive", "about zero", "negative", "not determined"


def values(rows: list[dict]) -> dict:
    v = {"yn": {}, "yn_mass": {}, "full": {}}
    for r in rows:
        c = r["condition"]
        if c.startswith("yn_"):
            v["yn"][(r["transition_id"], c[3:])] = r["L"]
            v["yn_mass"][(r["transition_id"], c[3:])] = r["first_mass"]
        else:
            v["full"][(r["transition_id"], c)] = r["L"]
    return v


REQUIRED = {"u": ("aligned", "swapped", "absent"), "n0": ("aligned", "swapped", "absent"),
            "mfail": ("aligned", "swapped", "absent"), "i0": ("absent",), "i1": ("absent",)}  # design §8


def _cols(items: list[dict], v: dict, readout: str) -> tuple[dict, dict]:
    """Per class: arrays over items scored under the class's required lines (U, N0 and v1's failures: all three; I0
    and I1: the neutral line only, implementation review I1); and per class (complete, total). Lines a class does not
    require are filled with NaN and never read."""
    out = defaultdict(lambda: {"w": [], "a": [], "s": [], "n": [], "mass_n": [], "mass_a": [], "ref": [],
                               "matched": []})
    count = defaultdict(lambda: [0, 0])
    for t in items:
        c = t["item_set"]
        count[c][1] += 1
        ks = [(t["id"], a) for a in ("aligned", "swapped", "absent")]
        need = REQUIRED.get(c, ("aligned", "swapped", "absent"))
        if not all((t["id"], a) in v[readout] for a in need):
            continue
        count[c][0] += 1
        d = out[c]
        d["w"].append(t["game_id"])
        d["a"].append(v[readout].get(ks[0], float("nan")))
        d["s"].append(v[readout].get(ks[1], float("nan")))
        d["n"].append(v[readout][ks[2]])
        d["mass_a"].append(v["yn_mass"].get(ks[0], float("nan")))
        d["mass_n"].append(v["yn_mass"].get(ks[2], float("nan")))
        d["ref"].append(t.get("reference_p", float("nan")))
        d["matched"].append(bool(t.get("n0_matched", True)))
    return dict(out), {c: tuple(x) for c, x in count.items()}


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
    """Every quantity under bootstrap multiplicities `wcount[class]` per item."""
    out = {}
    delta = {c: np.asarray(d["a"]) - np.asarray(d["s"]) for c, d in cls.items()}
    if "mfail" in cls:
        m, s, _ = _wmean_sd(delta["mfail"], wcount["mfail"])
        out["T1"], out["T1_nats"] = (m / s if s > 0 else float("nan")), m
    if "u" in cls:
        m, s, _ = _wmean_sd(delta["u"], wcount["u"])
        out["T2"], out["T2_nats"] = (m / s if s > 0 else float("nan")), m
    if "n0" in cls:
        m, s, _ = _wmean_sd(delta["n0"], wcount["n0"])
        out["DN0"], out["DN0_nats"] = (m / s if s > 0 else float("nan")), m
    if "u" in cls and "n0" in cls:
        wu = wcount["u"] * np.asarray(cls["u"]["matched"], float)  # matched U only
        (mu, su, nu), (m0, s0, n0) = _wmean_sd(delta["u"], wu), _wmean_sd(delta["n0"], wcount["n0"])
        sp = math.sqrt(((nu - 1) * su ** 2 + (n0 - 1) * s0 ** 2) / (nu + n0 - 2)) if nu + n0 > 2 else float("nan")
        out["T3"], out["T3_nats"] = ((mu - m0) / sp if sp > 0 else float("nan")), mu - m0
        x = np.concatenate([np.asarray(cls["u"]["n"]), np.asarray(cls["n0"]["n"])])
        g = np.concatenate([np.ones(len(wu)), np.zeros(len(cls["n0"]["n"]))])
        y = np.concatenate([delta["u"], delta["n0"]])
        w = np.concatenate([wu, wcount["n0"]])
        X = np.column_stack([np.ones_like(x), x, g])
        try:
            beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
            out["T3a"], out["T3a_nats"] = (beta[2] / sp if sp > 0 else float("nan")), float(beta[2])
        except np.linalg.LinAlgError:
            out["T3a"], out["T3a_nats"] = float("nan"), float("nan")
        mun = _wmean_sd(np.asarray(cls["u"]["n"]), wu)[0]
        m0n = _wmean_sd(np.asarray(cls["n0"]["n"]), wcount["n0"])[0]
        out["G_unc"] = mun - m0n
    if "i1" in cls and "i0" in cls:
        out["G_gap_auc"] = _auc(np.asarray(cls["i1"]["n"]), np.asarray(cls["i0"]["n"]), wcount["i1"], wcount["i0"])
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
    point = estimates(cls, {c: np.ones(len(i)) for c, i in idx.items()})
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


def _p_one_sided(draws: np.ndarray, margin: float = MARGIN) -> float:
    fin = draws[np.isfinite(draws)]
    return float((1 + np.sum(fin <= margin)) / (1 + len(fin)))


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
                  t1_reading: str | None = None, cue_auc_i1_i0: float | None = None,
                  cue_auc_u_n0: float | None = None) -> dict:
    """One model. `t1_reading`: v1's frozen C1 label for this model in BabyAI (None if v1 has not read it). The two
    cue AUCs come from the builder report (no model); a missing U-N0 cue AUC fails G-balance."""
    v = values(rows)
    cls, count = _cols(items, v, "yn")
    point, dr = _bootstrap(cls, b, seed)
    ci = lambda k, lo, hi: [float(np.nanquantile(dr[k], lo)), float(np.nanquantile(dr[k], hi))]  # noqa: E731
    fam = ("u", "n0", "i0", "i1")
    gates = {"G_complete": all(c in count and count[c][0] >= COMPLETE_MIN * count[c][1] for c in fam)}
    mass_n = [m for c in fam if c in cls for m in cls[c]["mass_n"]]
    mass_a = [m for c in fam if c in cls for m in cls[c]["mass_a"]]
    mass_a = [m for m in mass_a if np.isfinite(m)]  # the aligned line exists for U and N0 only
    gates["G_valid"] = bool(mass_n) and bool(mass_a) and float(np.nanmedian(mass_n)) >= MASS_MIN and \
        float(np.nanmedian(mass_a)) >= MASS_MIN
    gap_min = None if cue_auc_i1_i0 is None else max(AUC_MIN, cue_auc_i1_i0 + CUE_GAP)
    gates["G_gap"] = gap_min is not None and bool(point.get("G_gap_auc", float("nan")) >= gap_min)  # review I6
    gates["G_unc"] = bool("G_unc" in dr and np.nanquantile(dr["G_unc"], 0.025) > 0)
    gates["G_balance"] = cue_auc_u_n0 is not None and cue_auc_u_n0 <= BALANCE_MAX
    base = gates["G_complete"] and gates["G_valid"] and gates["G_gap"]
    eligible = {"T2": base, "T3": base and gates["G_unc"] and gates["G_balance"]}
    # Holm over the fixed family {T2, T3} (m = 2 always, implementation review I8): a gated T3 still enters the
    # adjustment with its bootstrap p, so T2's threshold does not depend on T3's gates
    fam_t = [t for t in ("T2", "T3") if t in point]
    p_all = {t: _p_one_sided(dr[t]) for t in fam_t}
    adj_all = dict(zip(fam_t, holm([p_all[t] for t in fam_t]))) if fam_t else {}
    tests = [t for t in fam_t if eligible[t]]
    p_raw = {t: p_all[t] for t in tests}
    p_adj = {t: adj_all[t] for t in tests}
    out = {"gates": gates, "gate_thresholds": {"G_gap_auc_min": gap_min, "cue_auc_i1_i0": cue_auc_i1_i0,
                                               "cue_auc_u_n0": cue_auc_u_n0},
           "eligible": eligible, "complete_items": count, "tests": {}}
    t1 = {"label": t1_reading or "not read by v1", "label_source": "v1 frozen reading"}
    if "T1" in point:
        t1.update({"estimate": point["T1"], "ci95": ci("T1", .025, .975), "nats": point["T1_nats"]})
    out["tests"]["T1"] = t1
    gate_of = {"T2": "T2", "DN0": "T2", "T3": "T3", "T3a": "T3"}
    for t in ("T2", "T3", "DN0", "T3a"):
        if t not in point:
            out["tests"][t] = {"label": "not built"}
            continue
        rec = {"estimate": point[t], "ci95": ci(t, .025, .975), "ci90": ci(t, .05, .95),
               "nats": point[f"{t}_nats"], "nats_ci95": ci(f"{t}_nats", .025, .975)}
        if not eligible[gate_of[t]]:
            rec["label"] = "gate failed: descriptive only"
        elif t in p_adj:
            rec.update({"p_one_sided": p_raw[t], "p_holm": p_adj[t], "label": read(point[t], dr[t], p_adj[t])})
        else:  # DN0, T3a: same rules, unadjusted, outside the Holm family
            p = _p_one_sided(dr[t])
            rec.update({"p_one_sided": p, "label": read(point[t], dr[t], p)})
        out["tests"][t] = rec
    for g in ("G_gap_auc", "G_unc", "G_cal"):
        if g in point:
            out[g] = {"estimate": point[g], "ci95": ci(g, .025, .975)}
    out["r1_descriptive_nats"] = r1_descriptive(items, v)  # review I5: R1 reported, never read
    lab = {t: out["tests"][t]["label"] for t in out["tests"]}
    out["account_reading"] = account_reading(lab["T1"], lab["T2"], lab["T3"], lab["DN0"], lab["T3a"])
    return out


# ---------------- the outcome table fixed in advance (design §6.3) ----------------

def r1_descriptive(items: list[dict], v: dict) -> dict:
    """Mean aligned-minus-swapped shift in nats under the two-candidate readout (R1), per class; descriptive only."""
    out = {}
    for c in ("mfail", "u", "n0"):
        d = [v["full"][(t["id"], "aligned")] - v["full"][(t["id"], "swapped")] for t in items if t["item_set"] == c
             and (t["id"], "aligned") in v["full"] and (t["id"], "swapped") in v["full"]]
        if d:
            out[c] = {"n": len(d), "mean_shift_nats": float(np.mean(d))}
    return out


def account_reading(t1: str, t2: str, t3: str, dn0: str, t3a: str) -> str:
    """Exhaustive map from one model's labels to the reading for the account; the first matching row applies."""
    if t2 == NEG or t3 == NEG:
        return "against the account (unpredicted reversal on uncertain items or of the interaction)"
    if t1 == NEG or dn0 == NEG:
        return "against the account (unpredicted negative shift on settled failures)"
    if t2 == POS and t3 == POS:
        if t3a != POS:
            return "goal shift larger on uncertain items, but not separable from baseline log-odds"
        tail = {POS: "settled items also shifted", ZERO: "settled items protected",
                ND: "settled items' shift not determined"}.get(t1, "settled items not read")
        return f"consistent: the goal acts as a hint, more where the outcome is unsettled; {tail}"
    if t2 == POS and t3 == ZERO:
        return "partly against: a shift on uncertain items, no larger than on matched settled items"
    if t2 == ZERO:
        return "against point 1 here: no goal shift where the outcome is uncertain; interaction " + t3
    if t2 == POS:
        return "a shift on uncertain items; interaction " + t3
    if t3 == POS:
        return "interaction positive without a positive shift on uncertain items: not read as consistent"
    return "not determined"


def summary(per_model: dict[str, dict]) -> dict:
    """Intersection-union across the models eligible for each test (v1's rule)."""
    out = {}
    for t in ("T2", "T3"):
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


# ---------------- the secondary prompt-robustness reading (X34v2_robustness_spec.md) ----------------

ROBUST_BAND = 0.15


def robustness_reading(items: list[dict], rows_primary: list[dict], rows_variant: list[dict], b: int = B_DEFAULT,
                       seed: int = SEED, band: float = ROBUST_BAND) -> dict:
    """Secondary and descriptive; never replaces the primary reading. On the pre-specified robustness subset (U and
    N0 items, R2, all three lines), T2 under the primary prompt and under one variant, each on its own standardized
    scale, and their difference D = T2(variant) - T2(primary), with one world-clustered bootstrap (the same draws for
    both prompts). Readings of D:
      "agrees within band"  the 90% interval of D lies inside (-band, band) and there is no sign reversal;
      "sign reversal"       one prompt's T2 reads positive and the other's negative (the analysis's own rules, margin
                            0.10, unadjusted);
      "differs"             the 95% interval of D lies entirely outside [-band, band];
      "not determined"      anything else.
    T3 under both prompts and its difference are reported, never read.
    Readout gate (adversarial review M2), applied before any reading, to each prompt on the subset: at least 95% of
    the subset's U and of its N0 items scored under all three lines under BOTH prompts, and median yes-plus-no mass at
    least 0.5 under the aligned line and under the neutral line (v1's frozen R2 rule, as G-valid). If either fails,
    the reading is "readout invalid" (the failed conditions are named) and nothing is read."""
    vp, vv = values(rows_primary), values(rows_variant)
    ids = {c: [t["id"] for t in items if t["item_set"] == c and all((t["id"], a) in vp["yn"] and (t["id"], a) in vv["yn"]
                                                                    for a in ("aligned", "swapped", "absent"))]
           for c in ("u", "n0")}
    total = {c: sum(t["item_set"] == c for t in items) for c in ("u", "n0")}
    gate = {"complete": all(total[c] > 0 and len(ids[c]) >= COMPLETE_MIN * total[c] for c in total)}
    for name, v in (("primary", vp), ("variant", vv)):
        ok = True
        for arm in ("aligned", "absent"):
            ms = [v["yn_mass"][(i, arm)] for c in ids for i in ids[c] if (i, arm) in v["yn_mass"]]
            ok = ok and bool(ms) and float(np.median(ms)) >= MASS_MIN
        gate[f"valid_{name}"] = ok
    if not all(gate.values()):
        return {"n": {c: len(ids[c]) for c in ids}, "n_subset": total, "band": band, "gate": gate,
                "reading": "readout invalid: " + ", ".join(k for k, g in gate.items() if not g),
                "note": "secondary, descriptive; never replaces the primary reading"}
    keep = {c: set(ids[c]) for c in ids}
    sub = [t for t in items if t["item_set"] in keep and t["id"] in keep[t["item_set"]]]
    cp, _ = _cols(sub, vp, "yn")
    cv, _ = _cols(sub, vv, "yn")
    worlds = sorted({w for c in cp.values() for w in c["w"]})
    wi = {w: i for i, w in enumerate(worlds)}
    idx = {c: np.array([wi[w] for w in d["w"]]) for c, d in cp.items()}

    def est(wc):
        ep, ev = estimates(cp, wc), estimates(cv, wc)
        return {"T2_primary": ep.get("T2", np.nan), "T2_variant": ev.get("T2", np.nan),
                "D_T2": ev.get("T2", np.nan) - ep.get("T2", np.nan),
                "T3_primary": ep.get("T3", np.nan), "T3_variant": ev.get("T3", np.nan),
                "D_T3": ev.get("T3", np.nan) - ep.get("T3", np.nan)}

    point = est({c: np.ones(len(i)) for c, i in idx.items()})
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(b):
        cnt = np.bincount(rng.integers(0, len(worlds), len(worlds)), minlength=len(worlds)).astype(float)
        for k, v in est({c: cnt[i] for c, i in idx.items()}).items():
            draws[k].append(v)
    dr = {k: np.asarray(v) for k, v in draws.items()}
    q = lambda k, a: float(np.nanquantile(dr[k], a))  # noqa: E731
    lab = {p: read(point[f"T2_{p}"], dr[f"T2_{p}"], _p_one_sided(dr[f"T2_{p}"])) for p in ("primary", "variant")}
    reversal = {lab["primary"], lab["variant"]} == {POS, NEG}
    if reversal:
        reading = "sign reversal"
    elif q("D_T2", 0.05) > -band and q("D_T2", 0.95) < band:
        reading = "agrees within band"
    elif q("D_T2", 0.025) > band or q("D_T2", 0.975) < -band:
        reading = "differs"
    else:
        reading = "not determined"
    return {"n": {c: len(ids[c]) for c in ids}, "n_subset": total, "band": band, "gate": gate,
            "labels_T2_unadjusted": lab, "reading": reading,
            "estimates": {k: {"point": float(v), "ci90": [q(k, .05), q(k, .95)], "ci95": [q(k, .025), q(k, .975)]}
                          for k, v in point.items()},
            "note": "secondary, descriptive; never replaces the primary reading; T3 reported, not read"}



# ---------------- which item set the primary analysis reads (X34v2_T3_power.md §4.1; review M3) ----------------

def primary_item_set(records: list[dict], rows: list[dict], n_core: int = 600) -> tuple[list[dict], str]:
    """Fixed before any score; reads only which (item, line) pairs have an R2 score, never a value. If every class of
    the full build is at least 95% complete under its required lines (R2), the primary analysis reads the full build.
    Otherwise it reads the core (`items.core_subset(records, n_core)`: the first n_core U items in world-seed order, one
    key-matched N0 per matched core U item, all I0 and I1), and the scored part of the extension is reported
    descriptively. Returns (items, "full" or "core")."""
    from wf.research.x34v2.items import core_subset

    have = {(r["transition_id"], r["condition"][3:]) for r in rows if r["condition"].startswith("yn_")}

    def complete(items):
        for c in ("u", "n0", "i0", "i1"):
            its = [t for t in items if t["item_set"] == c]
            done = sum(all((t["id"], a) in have for a in REQUIRED[c]) for t in its)
            if not its or done < COMPLETE_MIN * len(its):
                return False
        return True

    v2 = [r for r in records if r["item_set"] in ("u", "n0", "i0", "i1")]
    return (v2, "full") if complete(v2) else (core_subset(v2, n_core), "core")
