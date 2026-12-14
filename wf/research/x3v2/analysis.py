"""X3 v2 analysis for τ retail (not frozen; nothing here has been applied to any model score). Design:
notes/research/X3v2_tau_design.md §4-§6.

Inputs: the item records of wf.research.x3v2.items (classes "u", "s", "um", "uv"; s split by outcome into s1 and s0)
and score rows in X1's chat format (transition_id, condition in X1's arms, L, first_mass, item_hash). The claim readout
is R2 ("yn"): L is the log-odds of Yes against No, i.e. of success. Per item the goal shift is
delta = L(aligned) - L(swapped), in nats.

Readings per model, standardized scale, margin 0.10 on each test's own scale:
  T2    CONFIRMATORY. d_U = mean(delta_U) / sd(delta_U).
  T3    exploratory. (mean delta_U - mean delta_S) / pooled sd(U, S): uncertain against settled, same base, same tools.
  T3m   exploratory. The same with UM (mention-matched uncertain control) in place of U.
  T3v   exploratory. The same with UV (uncertain, the new item's identity shown) in place of U.
  T3a, T3ma, T3va   exploratory. Each interaction adjusted for the baseline: weighted least squares of delta on
        [1, L, |L|, 1{uncertain class}] over the two classes (L = neutral log-odds; |L| catches a confidence-dependent
        artefact, which a linear term cannot when s sits on both sides of u; review R3); the class coefficient divided
        by the unadjusted test's pooled sd. Read "not determined" when the classes do not overlap in |L| (fewer than
        OVERLAP_MIN of the uncertain items inside the 5-95% range of the settled items' |L|).
  T3s0  exploratory. U against the settled failures s0 only (BabyAI's comparator; review R7).
  DS    exploratory. d_S = mean(delta_S) / sd(delta_S), the shift on the matched settled items.
  Descriptive only (never labelled): DS0, DS1, DUM, DUV, T3a with a quadratic term, the |L| overlap shares, G-cal, R1.
Intervals: one user-clustered percentile bootstrap (users = game_id; the same draws for every quantity).
"positive": one-sided bootstrap p for exceeding the margin below 0.025 (T2 is the only confirmatory test per model, so
there is no adjustment; exploratory readings use the same rule, unadjusted). "negative": the 95% interval below -0.10.
"about zero": the 90% interval inside (-0.10, 0.10). Otherwise "not determined".

Gates (no gate reads a goal shift; the competence and uncertainty gates read the neutral line only):
  G-complete   U and S: at least 95% of items scored under all three lines (T2, T3, T3a, T3s0, DS); UM likewise
               (G-complete-m: T3m, T3ma); UV likewise (G-complete-v: T3v, T3va).
  G-valid      median yes-plus-no mass at least 0.5 under the aligned line and under the neutral line (v1's rule).
  G-comp       neutral AUC of s1 against s0 at least max(0.70, cue AUC + 0.05); the cue AUC is the builder's
               `competence_cue_auc`; fails if missing.
  G-unc        the neutral mean log-odds of the uncertain class lies between those on s0 and s1 (both bootstrap 95%
               intervals above 0); one per uncertain class (G-unc, G-unc-m, G-unc-v).
  G-length     the builder's residual-cue (in effect, history-length) AUC of the uncertain class against S at most 0.75;
               one per class (review R6: a length check, not a general balance gate).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from wf.research.x34v2.analysis import (AUC_MIN, BALANCE_MAX, COMPLETE_MIN, CUE_GAP, MARGIN, MASS_MIN, ND, NEG, POS,
                                         ZERO, _auc, _p_one_sided, _wmean_sd, read, values)

B_DEFAULT = 2000
SEED = 20261214
LINES = ("aligned", "swapped", "absent")
CLASSES = ("u", "s", "um", "uv")
OVERLAP_MIN = 0.20
CONFIRMATORY = ("T2",)
INTERACTIONS = {"T3": "u", "T3m": "um", "T3v": "uv"}  # test -> uncertain class compared with s
TAG = {"u": "", "um": "_m", "uv": "_v"}
LABELLED = ("T2", "T3", "T3a", "T3m", "T3ma", "T3v", "T3va", "T3s0", "DS")
GATE_OF = {"T2": "T2", "DS": "T2", "T3": "T3", "T3a": "T3", "T3s0": "T2", "T3m": "T3m", "T3ma": "T3m", "T3v": "T3v",
           "T3va": "T3v"}
MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3")  # OLMo-2-7B is not run in X3 (v1's context rule)
NOT_SCORED = "not scored"


def _cols(items: list[dict], v: dict, readout: str = "yn") -> tuple[dict, dict]:
    """Per class (u, s, um, uv, and s1/s0 as subsets of s): arrays over items scored under all three lines."""
    out = defaultdict(lambda: {"w": [], "a": [], "s": [], "n": [], "mass_a": [], "mass_n": [], "ref": [], "y": []})
    count = defaultdict(lambda: [0, 0])
    for t in items:
        c = t["item_set"]
        count[c][1] += 1
        ks = [(t["id"], a) for a in LINES]
        if not all(k in v[readout] for k in ks):
            continue
        count[c][0] += 1
        for cc in (c, t.get("settled_outcome")):
            if cc is None:
                continue
            d = out[cc]
            d["w"].append(t["game_id"])
            d["a"].append(v[readout][ks[0]])
            d["s"].append(v[readout][ks[1]])
            d["n"].append(v[readout][ks[2]])
            d["mass_a"].append(v["yn_mass"].get(ks[0], float("nan")))
            d["mass_n"].append(v["yn_mass"].get(ks[2], float("nan")))
            d["ref"].append(t["reference_p"])
            d["y"].append(float(t["label_success"]))
    return {c: {k: np.asarray(x, float) if k != "w" else x for k, x in d.items()} for c, d in out.items()}, \
        {c: tuple(x) for c, x in count.items()}


def _pooled(x1, w1, x0, w0) -> tuple[float, float]:
    (m1, s1, n1), (m0, s0, n0) = _wmean_sd(x1, w1), _wmean_sd(x0, w0)
    sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n0 - 1) * s0 ** 2) / (n1 + n0 - 2)) if n1 + n0 > 2 else float("nan")
    return m1 - m0, sp


def _wls_gamma(y, cov: list[np.ndarray], g, w) -> float:
    X = np.column_stack([np.ones_like(g)] + cov + [g])
    try:
        beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    except np.linalg.LinAlgError:
        return float("nan")
    return float(beta[-1])


def overlap_share(lu: np.ndarray, ls: np.ndarray) -> float:
    """Share of the uncertain items whose |neutral log-odds| lies inside the 5-95% range of the settled items'."""
    if not len(lu) or not len(ls):
        return float("nan")
    lo, hi = np.quantile(np.abs(ls), [0.05, 0.95])
    return float(np.mean((np.abs(lu) >= lo) & (np.abs(lu) <= hi)))


def estimates(cls: dict, wc: dict[str, np.ndarray]) -> dict:
    out = {}
    delta = {c: d["a"] - d["s"] for c, d in cls.items()}
    for name, c in (("T2", "u"), ("DS", "s"), ("DS0", "s0"), ("DS1", "s1"), ("DUM", "um"), ("DUV", "uv")):
        if c in cls:
            m, s, _ = _wmean_sd(delta[c], wc[c])
            out[name], out[f"{name}_nats"] = (m / s if s > 0 else float("nan")), m
    pairs = [(t, c, "s") for t, c in INTERACTIONS.items()] + [("T3s0", "u", "s0")]
    for name, a, b in pairs:
        if a not in cls or b not in cls:
            continue
        diff, sp = _pooled(delta[a], wc[a], delta[b], wc[b])
        out[name], out[f"{name}_nats"] = (diff / sp if sp > 0 else float("nan")), diff
        if name == "T3s0":
            continue
        x = np.concatenate([cls[a]["n"], cls[b]["n"]])
        g = np.concatenate([np.ones(len(cls[a]["n"])), np.zeros(len(cls[b]["n"]))])
        y = np.concatenate([delta[a], delta[b]])
        w = np.concatenate([wc[a], wc[b]])
        adj = name + "a"
        gam = _wls_gamma(y, [x, np.abs(x)], g, w)
        out[adj], out[f"{adj}_nats"] = (gam / sp if sp > 0 else float("nan")), gam
        if name == "T3":
            gq = _wls_gamma(y, [x, x * x], g, w)
            out["T3a_quadratic"], out["T3a_quadratic_nats"] = (gq / sp if sp > 0 else float("nan")), gq
    if "s1" in cls and "s0" in cls:
        out["G_comp_auc"] = _auc(cls["s1"]["n"], cls["s0"]["n"], wc["s1"], wc["s0"])
        hi = _wmean_sd(cls["s1"]["n"], wc["s1"])[0]
        lo = _wmean_sd(cls["s0"]["n"], wc["s0"])[0]
        for c, tag in TAG.items():
            if c in cls:
                mid = _wmean_sd(cls[c]["n"], wc[c])[0]
                out[f"G_unc{tag}_hi"], out[f"G_unc{tag}_lo"] = hi - mid, mid - lo
    if "u" in cls:
        q = 1 / (1 + np.exp(-np.clip(cls["u"]["n"], -30, 30)))
        p = cls["u"]["ref"]
        q0 = float(p.mean())
        ls = p * np.log(q) + (1 - p) * np.log(1 - q) - (p * math.log(q0) + (1 - p) * math.log(1 - q0))
        out["G_cal"] = _wmean_sd(ls, wc["u"])[0]
    return out


def _bootstrap(cls: dict, b: int, seed: int) -> tuple[dict, dict]:
    users = sorted({w for c in cls.values() for w in c["w"]})
    ui = {w: i for i, w in enumerate(users)}
    idx = {c: np.array([ui[w] for w in d["w"]], int) for c, d in cls.items()}
    point = estimates(cls, {c: np.ones(len(i)) for c, i in idx.items()})
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    for _ in range(b):
        cnt = np.bincount(rng.integers(0, len(users), len(users)), minlength=len(users)).astype(float)
        e = estimates(cls, {c: cnt[i] for c, i in idx.items()})
        for k in point:
            draws[k].append(e.get(k, float("nan")))
    return point, {k: np.asarray(x) for k, x in draws.items()}


def analyse_model(items: list[dict], rows: list[dict], cues: dict | None, b: int = B_DEFAULT, seed: int = SEED,
                  t1_reading: str | None = None) -> dict:
    """One model. `cues`: the builder report's `cues.inputs_fixed_here` (no model); `t1_reading`: v1's frozen X3 C1
    label for this model, if v1 has read it (reported, and used only by the outcome table's 'against' row)."""
    cues = cues or {}
    v = values(rows)
    cls, count = _cols(items, v, "yn")
    point, dr = _bootstrap(cls, b, seed)
    ci = lambda k, lo, hi: [float(np.nanquantile(dr[k], lo)), float(np.nanquantile(dr[k], hi))]  # noqa: E731
    complete = lambda c: c in count and count[c][1] > 0 and count[c][0] >= COMPLETE_MIN * count[c][1]  # noqa: E731
    gates = {"G_complete": complete("u") and complete("s"), "G_complete_m": complete("um"),
             "G_complete_v": complete("uv")}
    mass_a = [m for c in CLASSES if c in cls for m in cls[c]["mass_a"]]
    mass_n = [m for c in CLASSES if c in cls for m in cls[c]["mass_n"]]
    gates["G_valid"] = bool(mass_a) and bool(mass_n) and float(np.nanmedian(mass_a)) >= MASS_MIN and \
        float(np.nanmedian(mass_n)) >= MASS_MIN
    cue = cues.get("G_comp_cue_auc")
    comp_min = None if cue is None else max(AUC_MIN, cue + CUE_GAP)
    gates["G_comp"] = comp_min is not None and bool(point.get("G_comp_auc", float("nan")) >= comp_min)
    for c, tag in TAG.items():
        gates[f"G_unc{tag}"] = all(f"G_unc{tag}_{s}" in dr and np.nanquantile(dr[f"G_unc{tag}_{s}"], 0.025) > 0
                                   for s in ("hi", "lo"))
        bal = cues.get(f"G_balance_{c}_vs_s")
        gates[f"G_length{tag}"] = bal is not None and bal <= BALANCE_MAX
    base = gates["G_complete"] and gates["G_valid"] and gates["G_comp"]
    eligible = {"T2": base, "T3": base and gates["G_unc"] and gates["G_length"],
                "T3m": base and gates["G_complete_m"] and gates["G_unc_m"] and gates["G_length_m"],
                "T3v": base and gates["G_complete_v"] and gates["G_unc_v"] and gates["G_length_v"]}
    overlap = {t: overlap_share(cls[c]["n"], cls["s"]["n"]) for t, c in INTERACTIONS.items() if c in cls and "s" in cls}
    out = {"gates": gates, "gate_thresholds": {"G_comp_auc_min": comp_min, **cues}, "eligible": eligible,
           "complete_items": count, "abs_logodds_overlap": overlap, "tests": {}, "descriptive": {}}
    out["tests"]["T1"] = {"label": t1_reading or "not read by v1", "label_source": "v1 frozen X3 C1 reading"}
    for t in LABELLED:
        if t not in point:
            out["tests"][t] = {"label": NOT_SCORED}
            continue
        rec = {"estimate": point[t], "ci95": ci(t, .025, .975), "ci90": ci(t, .05, .95), "nats": point[f"{t}_nats"],
               "nats_ci95": ci(f"{t}_nats", .025, .975),
               "status": "confirmatory" if t in CONFIRMATORY else "exploratory"}
        if not eligible[GATE_OF[t]]:
            rec["label"] = "gate failed: descriptive only"
        else:
            p = _p_one_sided(dr[t])
            rec.update({"p_one_sided": p, "label": read(point[t], dr[t], p)})
            if t.endswith("a") and not overlap.get(t[:-1], 0) >= OVERLAP_MIN:
                rec["label"] = ND
                rec["note"] = f"|L| overlap {overlap.get(t[:-1])} below {OVERLAP_MIN}: baseline not separable"
        out["tests"][t] = rec
    for k in ("DS0", "DS1", "DUM", "DUV", "T3a_quadratic", "G_comp_auc", "G_unc_hi", "G_unc_lo", "G_unc_m_hi",
              "G_unc_m_lo", "G_unc_v_hi", "G_unc_v_lo", "G_cal"):
        if k in point:
            out["descriptive"][k] = {"estimate": point[k], "ci95": ci(k, .025, .975)}
    out["r1_descriptive_nats"] = r1_descriptive(items, v)
    out["account_reading"] = account_reading({t: out["tests"][t]["label"] for t in out["tests"]})
    return out


def r1_descriptive(items: list[dict], v: dict) -> dict:
    """Mean aligned-minus-swapped shift in nats under the first-token readout (R1), per class; never read."""
    out = {}
    for c in CLASSES + ("s1", "s0"):
        d = [v["full"][(t["id"], "aligned")] - v["full"][(t["id"], "swapped")] for t in items
             if (t["item_set"] == c or t.get("settled_outcome") == c)
             and (t["id"], "aligned") in v["full"] and (t["id"], "swapped") in v["full"]]
        if d:
            out[c] = {"n": len(d), "mean_shift_nats": float(np.mean(d))}
    return out


# ---------------- the outcome table fixed in advance (design §6) ----------------

def account_reading(lab: dict) -> str:
    """Exhaustive map from one model's labels to the reading for the account; the first matching row applies.
    `lab` holds T1, T2, T3, T3a, T3m, T3ma, T3v, T3va, DS (T3s0 is reported, not used here)."""
    g = lambda k: lab.get(k, NOT_SCORED)  # noqa: E731
    if g("T2") == NEG:
        return "against the account (reversal on uncertain items)"
    if any(g(t) == NEG and g(t + "a") == NEG for t in INTERACTIONS):
        return "against the account (reversal of the interaction, also after the baseline adjustment)"
    if NEG in (g("T1"), g("DS")):
        return "against the account (negative shift on settled items)"
    if g("T2") == POS and g("T3") == POS:
        if g("T3a") != POS:
            return "larger shift on uncertain items, not separable from baseline log-odds"
        if g("T3m") != POS or g("T3ma") != POS:
            return ("larger shift on uncertain items; the mention-matched control is not positive or not read, so not "
                    "separable from how often the named products are mentioned")
        if g("T3v") != POS or g("T3va") != POS:
            return ("larger shift on uncertain items; the identity-shown control is not positive or not read, so not "
                    "separable from an inference about whether the new item belongs to the product")
        tail = {POS: "settled items also shifted", ZERO: "settled items protected"}.get(g("DS"), "settled items' shift not determined")
        return f"consistent: the goal acts as a hint, more where availability is unknown; {tail}"
    if any(g(t) == NEG for t in INTERACTIONS):
        return "an interaction reads negative but not after the baseline adjustment: not read as a reversal"
    if g("T2") == POS and g("T3") == ZERO:
        return "partly against: a shift on uncertain items, no larger than on matched settled items"
    if g("T2") == ZERO:
        return "against point 1 here: no goal shift where availability is unknown"
    if g("T2") == POS:
        return "a shift on uncertain items; interaction not determined or not read"
    if g("T3") == POS:
        return "interaction positive without a positive shift on uncertain items: not read as consistent"
    return "not determined"


def summary(per_model: dict[str, dict]) -> dict:
    """v1's intersection-union rule across the models eligible for each test."""
    out = {}
    for t in ("T2", "T3", "T3m", "T3v"):
        labs = {m: r["tests"][t]["label"] for m, r in per_model.items() if r["eligible"].get(t)}
        if not labs:
            out[t] = "no eligible model"
        elif all(x == POS for x in labs.values()):
            out[t] = "positive in every eligible model"
        elif all(x == ZERO for x in labs.values()):
            out[t] = "about zero in every eligible model"
        elif any(x == NEG for x in labs.values()):
            out[t] = "negative in at least one eligible model: " + ", ".join(m for m, x in labs.items() if x == NEG)
        else:
            out[t] = "mixed or not determined"
    return out


def load_scores(path: str, hashes: dict[str, str], items_sha: str, model: str) -> list[dict]:
    """Score rows of one model, strictly (review R9): every row carries the item_hash of an item of this file, no
    (item, arm) appears twice, and the v2 scorer's done.json beside the file (if present) names this items file and
    this model."""
    import json
    from pathlib import Path

    p = Path(path)
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    bad = [r.get("transition_id") for r in rows if hashes.get(r.get("transition_id")) != r.get("item_hash")]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} rows without a matching item_hash, e.g. {bad[:3]}")
    keys = [(r["transition_id"], r["condition"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{path}: duplicate (item, arm) rows")
    done = p.parent / "done.json"
    if done.exists():
        d = json.loads(done.read_text())
        if d.get("items_sha256") != items_sha or d.get("model") != model:
            raise SystemExit(f"{done}: written for other inputs")
    return rows


def main(argv=None) -> int:
    """python -m wf.research.x3v2.analysis --items ITEMS --items-sha SHA --build-report REPORT
           --scores MODEL=SCORES.jsonl [...] [--t1 MODEL=LABEL ...] --out READOUT.json"""
    import argparse
    import json
    from pathlib import Path

    from wf.research import x1

    ap = argparse.ArgumentParser(prog="wf.research.x3v2.analysis")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--build-report", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--t1", nargs="*", default=[])
    ap.add_argument("--bootstrap", type=int, default=B_DEFAULT)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)  # checks the file's SHA-256 and every item hash
    rep = json.loads(Path(a.build_report).read_text())
    if rep["items_sha256"] != a.items_sha:
        raise SystemExit("the build report belongs to another items file")
    cues = rep["cues"]["inputs_fixed_here"]
    hashes = {t["id"]: t["item_hash"] for t in items}
    t1 = dict(x.split("=", 1) for x in a.t1)
    out = {"items_sha256": a.items_sha, "cue_inputs": cues, "models": {}}
    for spec in a.scores:
        m, path = spec.split("=", 1)
        if m not in MODELS:
            raise SystemExit(f"{m}: X3 v2 reads {MODELS} only")
        rows = load_scores(path, hashes, a.items_sha, m)
        out["models"][m] = analyse_model(items, rows, cues, b=a.bootstrap, t1_reading=t1.get(m))
    out["summary"] = summary(out["models"])
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({m: {"gates": r["gates"], "labels": {t: r["tests"][t]["label"] for t in r["tests"]},
                          "reading": r["account_reading"]} for m, r in out["models"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
