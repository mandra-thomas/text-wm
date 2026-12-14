"""X3 v2 analysis for τ retail (not frozen; nothing here has been applied to any model score). Design:
notes/research/X3v2_tau_design.md §5-§6.

Inputs: the item records of wf.research.x3v2.items (classes "u", "s", "um"; s split by outcome into s1 and s0) and
score rows in X1's chat format (transition_id, condition in X1's arms, L, first_mass). The claim readout is R2 ("yn"):
L is the log-odds of Yes against No, i.e. of success. Per item the goal shift is delta = L(aligned) - L(swapped), nats.

Readings per model, standardized scale, margin 0.10 on each test's own scale:
  T2    CONFIRMATORY. d_U = mean(delta_U) / sd(delta_U).
  T3    exploratory. (mean delta_U - mean delta_S) / pooled sd(U, S): uncertain against settled, same base, same tools.
  T3m   exploratory. (mean delta_UM - mean delta_S) / pooled sd(UM, S): the mention-matched uncertain control.
  T3a   exploratory. Weighted least squares of delta on [1, neutral L, 1{U}] over U and S; the U coefficient / T3's sd.
  DS    exploratory. d_S = mean(delta_S) / sd(delta_S), the shift on the matched settled items.
  Descriptive only (never labelled): DS0, DS1 (s0, s1 alone), DUM, T3 against s0 only, T3a with a quadratic term,
  T3m baseline-adjusted, G-cal, the R1 shifts.
Intervals: one user-clustered percentile bootstrap (users = game_id; the same draws for every quantity).
"positive": one-sided bootstrap p for exceeding the margin below 0.025 (T2 is the only confirmatory test per model, so
there is no adjustment; exploratory readings use the same rule, unadjusted, and are labelled exploratory). "negative":
the 95% interval below -0.10. "about zero": the 90% interval inside (-0.10, 0.10). Otherwise "not determined".

Gates (no gate reads a goal shift; the competence and uncertainty gates read the neutral line only):
  G-complete   U and S: at least 95% of items scored under all three lines (T2, T3, DS); UM likewise (T3m).
  G-valid      median yes-plus-no mass at least 0.5 under the aligned line and under the neutral line (v1's rule).
  G-comp       neutral AUC of s1 against s0 at least max(0.70, cue AUC + 0.05); the cue AUC is the builder's
               `competence_cue_auc` (the larger of v1's surface-cue AUC and the availability-share AUC); fails if missing.
  G-unc        T3: the neutral mean log-odds on U lies between those on s0 and s1 (both bootstrap 95% intervals above 0);
               G-unc-m the same for UM (T3m).
  G-balance    T3: the builder's residual-cue AUC of U against S at most 0.75; G-balance-m: UM against S (T3m).
T2 and DS need G-complete, G-valid and G-comp; T3 and T3a add G-unc and G-balance; T3m adds G-complete-m, G-unc-m and
G-balance-m.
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
CLASSES = ("u", "s", "um")
CONFIRMATORY = ("T2",)
LABELLED = ("T2", "T3", "T3m", "T3a", "DS")
GATE_OF = {"T2": "T2", "DS": "T2", "T3": "T3", "T3a": "T3", "T3m": "T3m"}


def _cols(items: list[dict], v: dict, readout: str = "yn") -> tuple[dict, dict]:
    """Per class (u, s, um, and s1/s0 as subsets of s): arrays over items scored under all three lines."""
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


def _wls_gamma(y, x, g, w, quad: bool = False) -> float:
    cols = [np.ones_like(x), x] + ([x * x] if quad else []) + [g]
    X = np.column_stack(cols)
    try:
        beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    except np.linalg.LinAlgError:
        return float("nan")
    return float(beta[-1])


def estimates(cls: dict, wc: dict[str, np.ndarray]) -> dict:
    out = {}
    delta = {c: d["a"] - d["s"] for c, d in cls.items()}
    for name, c in (("T2", "u"), ("DS", "s"), ("DS0", "s0"), ("DS1", "s1"), ("DUM", "um")):
        if c in cls:
            m, s, _ = _wmean_sd(delta[c], wc[c])
            out[name], out[f"{name}_nats"] = (m / s if s > 0 else float("nan")), m
    for name, a, b in (("T3", "u", "s"), ("T3m", "um", "s"), ("T3_vs_s0", "u", "s0")):
        if a in cls and b in cls:
            diff, sp = _pooled(delta[a], wc[a], delta[b], wc[b])
            out[name], out[f"{name}_nats"] = (diff / sp if sp > 0 else float("nan")), diff
            if name in ("T3", "T3m"):
                x = np.concatenate([cls[a]["n"], cls[b]["n"]])
                g = np.concatenate([np.ones(len(cls[a]["n"])), np.zeros(len(cls[b]["n"]))])
                y = np.concatenate([delta[a], delta[b]])
                w = np.concatenate([wc[a], wc[b]])
                key = "T3a" if name == "T3" else "T3m_adjusted"
                gam = _wls_gamma(y, x, g, w)
                out[key], out[f"{key}_nats"] = (gam / sp if sp > 0 else float("nan")), gam
                if name == "T3":
                    gq = _wls_gamma(y, x, g, w, quad=True)
                    out["T3a_quadratic"], out["T3a_quadratic_nats"] = (gq / sp if sp > 0 else float("nan")), gq
    if "s1" in cls and "s0" in cls:
        out["G_comp_auc"] = _auc(cls["s1"]["n"], cls["s0"]["n"], wc["s1"], wc["s0"])
        hi = _wmean_sd(cls["s1"]["n"], wc["s1"])[0]
        lo = _wmean_sd(cls["s0"]["n"], wc["s0"])[0]
        for c, tag in (("u", ""), ("um", "_m")):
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
    label for this model, if v1 has read it (reported and used only by the outcome table's 'against' rows)."""
    cues = cues or {}
    v = values(rows)
    cls, count = _cols(items, v, "yn")
    point, dr = _bootstrap(cls, b, seed)
    ci = lambda k, lo, hi: [float(np.nanquantile(dr[k], lo)), float(np.nanquantile(dr[k], hi))]  # noqa: E731
    complete = lambda c: c in count and count[c][1] > 0 and count[c][0] >= COMPLETE_MIN * count[c][1]  # noqa: E731
    gates = {"G_complete": complete("u") and complete("s"), "G_complete_m": complete("um")}
    mass_a = [m for c in CLASSES if c in cls for m in cls[c]["mass_a"]]
    mass_n = [m for c in CLASSES if c in cls for m in cls[c]["mass_n"]]
    gates["G_valid"] = bool(mass_a) and bool(mass_n) and float(np.nanmedian(mass_a)) >= MASS_MIN and \
        float(np.nanmedian(mass_n)) >= MASS_MIN
    cue = cues.get("G_comp_cue_auc")
    comp_min = None if cue is None else max(AUC_MIN, cue + CUE_GAP)
    gates["G_comp"] = comp_min is not None and bool(point.get("G_comp_auc", float("nan")) >= comp_min)
    for tag in ("", "_m"):
        gates[f"G_unc{tag}"] = all(f"G_unc{tag}_{s}" in dr and np.nanquantile(dr[f"G_unc{tag}_{s}"], 0.025) > 0
                                   for s in ("hi", "lo"))
    bu, bm = cues.get("G_balance_u_vs_s"), cues.get("G_balance_um_vs_s")
    gates["G_balance"] = bu is not None and bu <= BALANCE_MAX
    gates["G_balance_m"] = bm is not None and bm <= BALANCE_MAX
    base = gates["G_complete"] and gates["G_valid"] and gates["G_comp"]
    eligible = {"T2": base, "T3": base and gates["G_unc"] and gates["G_balance"],
                "T3m": base and gates["G_complete_m"] and gates["G_unc_m"] and gates["G_balance_m"]}
    out = {"gates": gates, "gate_thresholds": {"G_comp_auc_min": comp_min, **cues}, "eligible": eligible,
           "complete_items": count, "tests": {}, "descriptive": {}}
    out["tests"]["T1"] = {"label": t1_reading or "not read by v1", "label_source": "v1 frozen X3 C1 reading"}
    for t in LABELLED:
        if t not in point:
            out["tests"][t] = {"label": "not built"}
            continue
        rec = {"estimate": point[t], "ci95": ci(t, .025, .975), "ci90": ci(t, .05, .95), "nats": point[f"{t}_nats"],
               "nats_ci95": ci(f"{t}_nats", .025, .975),
               "status": "confirmatory" if t in CONFIRMATORY else "exploratory"}
        if not eligible[GATE_OF[t]]:
            rec["label"] = "gate failed: descriptive only"
        else:
            p = _p_one_sided(dr[t])
            rec.update({"p_one_sided": p, "label": read(point[t], dr[t], p)})
        out["tests"][t] = rec
    for k in ("DS0", "DS1", "DUM", "T3_vs_s0", "T3a_quadratic", "T3m_adjusted", "G_comp_auc", "G_unc_hi", "G_unc_lo",
              "G_unc_m_hi", "G_unc_m_lo", "G_cal"):
        if k in point:
            out["descriptive"][k] = {"estimate": point[k], "ci95": ci(k, .025, .975)}
    out["r1_descriptive_nats"] = r1_descriptive(items, v)
    lab = {t: out["tests"][t]["label"] for t in out["tests"]}
    out["account_reading"] = account_reading(lab["T1"], lab["T2"], lab["T3"], lab["T3a"], lab["T3m"], lab["DS"])
    return out


def r1_descriptive(items: list[dict], v: dict) -> dict:
    """Mean aligned-minus-swapped shift in nats under the first-token readout (R1), per class; never read."""
    out = {}
    for c in ("u", "s", "um", "s1", "s0"):
        d = [v["full"][(t["id"], "aligned")] - v["full"][(t["id"], "swapped")] for t in items
             if (t["item_set"] == c or t.get("settled_outcome") == c)
             and (t["id"], "aligned") in v["full"] and (t["id"], "swapped") in v["full"]]
        if d:
            out[c] = {"n": len(d), "mean_shift_nats": float(np.mean(d))}
    return out


# ---------------- the outcome table fixed in advance (design §6.3) ----------------

def account_reading(t1: str, t2: str, t3: str, t3a: str, t3m: str, ds: str) -> str:
    """Exhaustive map from one model's labels to the reading for the account; the first matching row applies."""
    if NEG in (t2, t3, t3m):
        return "against the account (reversal on uncertain items or of the interaction)"
    if NEG in (t1, ds):
        return "against the account (negative shift on settled items)"
    if t2 == POS and t3 == POS:
        if t3a != POS:
            return "larger shift on uncertain items, not separable from baseline log-odds"
        if t3m != POS:
            return ("larger shift on uncertain items; the mention-matched control (T3m) is not positive or not read, so "
                    "not separable from how often the named products are mentioned")
        tail = {POS: "settled items also shifted", ZERO: "settled items protected"}.get(ds, "settled items' shift not determined")
        return f"consistent: the goal acts as a hint, more where availability is unknown; {tail}"
    if t2 == POS and t3 == ZERO:
        return "partly against: a shift on uncertain items, no larger than on matched settled items"
    if t2 == ZERO:
        return "against point 1 here: no goal shift where availability is unknown"
    if t2 == POS:
        return "a shift on uncertain items; interaction not determined or not read"
    if t3 == POS:
        return "interaction positive without a positive shift on uncertain items: not read as consistent"
    return "not determined"


def summary(per_model: dict[str, dict]) -> dict:
    """v1's intersection-union rule across the models eligible for each test."""
    out = {}
    for t in ("T2", "T3", "T3m"):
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


MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3")  # OLMo-2-7B is not run in X3 (v1's context rule)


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
        rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
        bad = [r["transition_id"] for r in rows if "item_hash" in r and hashes.get(r["transition_id"]) != r["item_hash"]]
        if bad:
            raise SystemExit(f"{path}: {len(bad)} score rows belong to other items, e.g. {bad[:3]}")
        out["models"][m] = analyse_model(items, rows, cues, b=a.bootstrap, t1_reading=t1.get(m))
    out["summary"] = summary(out["models"])
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({m: {"gates": r["gates"], "labels": {t: r["tests"][t]["label"] for t in r["tests"]},
                          "reading": r["account_reading"]} for m, r in out["models"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
