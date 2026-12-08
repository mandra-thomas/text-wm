"""X2N analysis (notes/research/x2n_name_design.md, sections 6 to 8; revised after review X2N, 2026-12-08). Yes/no
readout only.

Per model and naming condition n (a, b, c, d), on each mention-matched failure i (X2's C1 population), with L the
yes/no log-odds under a task line (section 2 of the note):
  G  = L(aligned) - L(swapped)                 X2's goal effect under naming n
  D  = L(desire_pair) - L(undesire_leave)      goal role at equal words (X and Z exchange roles)
  U  = L(undesire_leave) - L(control_w)        naming X, rather than another object W, in an undesirable goal (S1)
  Ng = L(undesire_never) - L(undesire_leave)   negated against non-negated undesirable line (B3)
  exploratory: Gp = desire_pair - swapped, U0 = undesire_leave - swapped, Un = undesire_never - control_w,
               W0 = control_w - swapped
Across naming conditions, on the same X2 item: N_b = G(b) - G(a) (bridge check, S2), N_c = G(c) - G(b),
N_d = G(d) - G(b); exploratory N_ca, N_da, NU_c (U), ND_c (D).

Scale (S4, N1). Each contrast is read as a fraction of the goal effect in the original naming, pooled over the model
set: R = sum_m mean_i(contrast_m,i) / sum_m mean_i(G(a)_m,i), over the items where every model's contrast and G(a) are
scored. One margin for every contrast, P = 0.25: "positive" when the 95% interval lies above +P and the Holm-adjusted
one-sided p is below 0.025; "negative" symmetrically; "about zero" when the 90% interval lies within +-P and the
Holm-adjusted equivalence p is below 0.05; otherwise "at most about zero" (95% interval below +P), "at least about
zero" (above -P), else "not determined". If more than 2.5% of world-cluster bootstrap draws (2,000, seed 20261205) of
the pooled denominator are zero or negative, the label is "not determined (unstable denominator)". If G(a) is not
positive (standardized 95% interval above X2's C1 margin 0.10), the reading is "nothing to decompose" (S10).

Intervals (N2). t intervals (df = the smallest number of name levels among the contrast's name factors, minus one; 23
for every contrast on the frozen items) from the multiway cluster variance of R (Cameron-Gelbach-Miller, exact
inclusion-exclusion over every subset of the factors world and the X, Z and W names in every naming condition the
contrast uses and in (a)), with the item influences of the pooled ratio; floored at the world-only cluster variance.
Names recur across worlds; the leave-one-name-out sensitivity drops every X, Z and W name in turn.

Model sets (S3, S9). Gate per model and naming condition: yes/no neutral-line AUC of twins against mention-matched
failures >= 0.70, not degenerate, median yes+no mass >= 0.5 under the aligned and neutral lines, with every twin and
mention-matched failure scored on those two lines (B1). The confirmatory set is the models that pass in all four
naming conditions (an empty set reads "not determined" before anything else); the verdict is about the pooled average
of that set. Per-model values, N_c on other model sets and any loss of competence under renaming are reported as
results (exploratory).

Families (confirmatory): primary D_a, U_a, Ng_a, N_c, N_d (Holm over ten superiority and five equivalence tests);
replication in (b) D_b, U_b, Ng_b (own Holm); the bridge check N_b (own tests). Few-shot overlap (review fix 4,
binding): if (b)'s estimate or the no-overlap (a) estimate falls on the other side of a threshold of (a)'s label, the
(a) label is reported "not robust to few-shot overlap" and the account verdict treats it as not determined.
Leave-one-name-out: a label is robust if no single name's exclusion moves the point estimate across its threshold.

    python -m wf.research.x2n.analysis --root DIR --items-dir DIR --out M.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from wf.research import x1
from wf.research.x2n.build import CONDITIONS

P = 0.25
G_MARGIN = x1.C1_MARGIN  # 0.10, X2's C1 margin, for "G(a) is positive"
PRIMARY = ("D_a", "U_a", "Ng_a", "N_c", "N_d")
REPLICATION = ("D_b", "U_b", "Ng_b")  # review fix 4: the (a) contrasts again in (b), where no few-shot name overlaps
DENOM_MAX = 0.025  # N1: more denominator draws at or below zero than this: "not determined (unstable denominator)"
BRIDGE = "N_b"
WITHIN = {"G": ("aligned", "swapped"), "D": ("desire_pair", "undesire_leave"), "U": ("undesire_leave", "control_w"),
          "Ng": ("undesire_never", "undesire_leave"), "Gp": ("desire_pair", "swapped"),
          "U0": ("undesire_leave", "swapped"), "Un": ("undesire_never", "control_w"), "W0": ("control_w", "swapped")}
ACROSS = {"N_b": ("G", "b", "a"), "N_c": ("G", "c", "b"), "N_d": ("G", "d", "b"), "N_ca": ("G", "c", "a"),
          "N_da": ("G", "d", "a"), "NU_c": ("U", "c", "b"), "ND_c": ("D", "c", "b")}
GATE_ARMS = ("yn_aligned", "yn_absent")
ROLES = ("goal_object", "swapped_goal_object", "control_object")


def load(root: Path, items_dir: Path, sha: dict) -> tuple[dict, dict]:
    items, scores = {}, {}
    for n in CONDITIONS:
        items[n] = x1.load_items(str(items_dir / f"items_x2n_{n}.jsonl"), sha[n])
        hashes = {t["id"]: t["item_hash"] for t in items[n]}
        d0 = root / "runs" / "chat" / n
        for d in sorted(d0.glob("*")) if d0.exists() else []:
            meta = json.loads((d / "run_meta.json").read_text())
            if meta.get("items_sha256") != sha[n]:
                raise SystemExit(f"{d}: scored against other items")
            rows = x1._read_jsonl(d / "scores.jsonl")
            if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows):
                raise SystemExit(f"{d}: stored item hashes differ")
            scores[(d.name, n)] = rows
    return items, scores


def values(rows: list[dict]) -> tuple[dict, dict]:
    L = {(r["transition_id"], r["condition"]): float(r["L"]) for r in rows}
    mass = {(r["transition_id"], r["condition"]): float(r["first_mass"]) for r in rows}
    return L, mass


def competence(items: list[dict], L: dict, mass: dict) -> dict:
    """The gate, with completeness on the gate's own lines only (B1)."""
    import numpy as np

    tw = {t["pair_id"]: t["id"] for t in items if t["item_set"] == "twin"}
    mf = {t["pair_id"]: t["id"] for t in items if t["item_set"] == "mfail"}
    want = {(i, a_) for i in list(tw.values()) + list(mf.values()) for a_ in GATE_ARMS}
    complete = all(k in L and math.isfinite(L[k]) for k in want)
    pids = [p for p in tw if p in mf and (tw[p], "yn_absent") in L and (mf[p], "yn_absent") in L]
    tv = np.array([L[(tw[p], "yn_absent")] for p in pids]); fv = np.array([L[(mf[p], "yn_absent")] for p in pids])
    auc = x1._wauc(tv, np.ones(len(tv)), fv, np.ones(len(fv))) if len(pids) else float("nan")
    pf, pt = (float((fv > 0).mean()), float((tv > 0).mean())) if len(pids) else (1.0, 0.0)
    nd = pf <= x1.DEGENERATE[0] and pt >= x1.DEGENERATE[1]
    ids = set(tw.values()) | set(mf.values())
    meds = {arm: float(np.median([m for (i, a_), m in mass.items() if a_ == arm and i in ids] or [0.0]))
            for arm in GATE_ARMS}
    ok = auc >= x1.COMPETENCE_AUC and nd and all(v >= x1.YN_MASS_MIN for v in meds.values())
    return {"auc_neutral": auc, "pos_on_failures": pf, "pos_on_twins": pt, "not_degenerate": nd,
            "median_mass": meds, "complete_on_gate_lines": complete, "pass": bool(ok and complete)}


def per_item(items: list[dict], L: dict) -> dict:
    """x2_id of each mention-matched failure -> {within contrast: value (NaN when a line is missing)}."""
    nan = float("nan")
    out = {}
    for t in items:
        if t["item_set"] == "mfail":
            out[t["x2_id"]] = {k: L.get((t["id"], f"yn_{p}"), nan) - L.get((t["id"], f"yn_{q}"), nan)
                               for k, (p, q) in WITHIN.items()}
    return out


def conds_of(name: str) -> tuple:
    return ACROSS[name][1:] if name in ACROSS else (name.rsplit("_", 1)[1],)


class Data:
    """Per model and condition, the per-item contrasts on the base of (a)'s items (B1: a condition scored on fewer
    items leaves NaN), and each item's factors: world, and the X, Z and W names in every naming condition."""

    def __init__(self, items: dict, scores: dict, b: int = x1.B, seed: int = x1.SEED):
        import numpy as np

        self.b, self.seed = b, seed
        self.models = sorted({m for m, _ in scores})
        self.vals = {(m, n): per_item(items[n], values(scores[(m, n)])[0]) for (m, n) in scores}
        mf = {n: {t["x2_id"]: t for t in items[n] if t["item_set"] == "mfail"} for n in CONDITIONS}
        self.base = sorted(mf["a"])
        self.factors = {"world": np.unique([mf["a"][x]["game_id"] for x in self.base], return_inverse=True)[1]}
        self.level_names = {}
        for n in CONDITIONS:
            for role in ROLES:
                labels = [mf[n][x][role] if x in mf[n] else "" for x in self.base]
                self.level_names[f"{role}|{n}"], self.factors[f"{role}|{n}"] = np.unique(labels, return_inverse=True)
        self.fewshot_overlap_a = np.array([bool(mf["a"][x].get("fewshot_overlap")) for x in self.base])
        self.w_visible = np.array([bool(mf["a"][x].get("control_in_last_observation")) for x in self.base])

    def series(self, m: str, name: str):
        import numpy as np

        nan = float("nan")
        if name in ACROSS:
            k, n1, n2 = ACROSS[name]
            if (m, n1) not in self.vals or (m, n2) not in self.vals:
                return None
            return np.array([self.vals[(m, n1)].get(x, {}).get(k, nan) - self.vals[(m, n2)].get(x, {}).get(k, nan)
                             for x in self.base])
        k, n = name.rsplit("_", 1)
        if (m, n) not in self.vals:
            return None
        return np.array([self.vals[(m, n)].get(x, {}).get(k, nan) for x in self.base])

    def factor_keys(self, name: str) -> tuple:
        """N2: the factors of the multiway variance: world, and the X, Z and W names in every condition the contrast
        uses and in (a) (the denominator G(a) lives there)."""
        conds = sorted(set(conds_of(name)) | {"a"})
        return ("world",) + tuple(f"{role}|{n}" for n in conds for role in ROLES)

    def name_keys(self, name: str) -> tuple:
        """The leave-one-name-out sensitivity's names: X, Z and W in every condition the contrast uses."""
        return tuple(f"{role}|{n}" for n in conds_of(name) for role in ROLES)


def multiway_var(psi, factors: list) -> tuple[float, float]:
    """N2: Cameron-Gelbach-Miller multiway cluster variance of a sum of item influences psi, exact inclusion-exclusion
    over every non-empty subset S of the factors (clusters = the items sharing every factor of S; each term with its
    small-sample factor G_S/(G_S - 1)); floored at the world-only cluster variance (factors[0] must be the world).
    Returns (variance, world-only variance)."""
    import itertools

    import numpy as np

    def v_of(cols):
        key = np.unique(np.stack(cols, axis=1), axis=0, return_inverse=True)[1].ravel()
        g = int(key.max()) + 1
        s = np.bincount(key, weights=psi, minlength=g)
        return float((s ** 2).sum() * (g / (g - 1) if g > 1 else 1.0))

    v = 0.0
    for k in range(1, len(factors) + 1):
        for S in itertools.combinations(range(len(factors)), k):
            v += (-1) ** (k + 1) * v_of([factors[i] for i in S])
    vw = v_of([factors[0]])
    return max(v, vw), vw


def pooled(data: Data, name: str, ms: list[str], mask=None) -> dict | None:
    """N1: the pooled ratio R = sum_m mean(contrast_m) / sum_m mean(G(a)_m) over the items where every model's contrast
    and G(a) are scored (and `mask`), its item influences, and per-model values (exploratory)."""
    import numpy as np

    xs, gs = [], []
    for m in ms:
        x, g = data.series(m, name), data.series(m, "G_a")
        if x is None or g is None:
            return None
        xs.append(x); gs.append(g)
    if not xs:
        return None
    X, Gm = np.vstack(xs), np.vstack(gs)
    ok = np.isfinite(X).all(0) & np.isfinite(Gm).all(0)
    if mask is not None:
        ok &= mask
    n = int(ok.sum())
    if n < 3:
        return None
    C, Gs = X[:, ok].sum(0), Gm[:, ok].sum(0)  # per item, summed over models
    den = Gs.sum()
    R = float(C.sum() / den) if den != 0 else float("nan")
    psi = (C - R * Gs) / den if den != 0 else np.full(n, np.nan)
    per = {m: {"R": float(np.nanmean(X[i, ok]) / np.nanmean(Gm[i, ok])) if np.nanmean(Gm[i, ok]) != 0 else float("nan"),
               "dz": float(np.mean(X[i, ok]) / np.std(X[i, ok], ddof=1)) if np.std(X[i, ok]) > 0 else float("nan"),
               "nats": float(np.mean(X[i, ok])), "n": n} for i, m in enumerate(ms)}
    return {"R": R, "psi": psi, "ok": ok, "Gs": Gs, "den": float(den), "n": n, "per_model": per}


def denominator_unstable(data: Data, ok, Gs) -> float:
    """N1: share of world-cluster bootstrap draws (B draws, X1's seed) whose pooled denominator is zero or negative."""
    import numpy as np

    w = data.factors["world"][ok]
    k = int(w.max()) + 1
    tot = np.bincount(w, weights=Gs, minlength=k)
    rng = np.random.default_rng(data.seed)
    draws = np.array([tot[rng.integers(0, k, k)].sum() for _ in range(data.b)])
    return float((draws <= 0).mean())


def tq(df: int) -> tuple[float, float]:
    """Targeted check, item 1: t quantiles (0.975, 0.95) with df = the smallest number of name levels among the
    contrast's name factors, minus one, in place of the normal 1.96 and 1.645."""
    from scipy.stats import t

    return float(t.ppf(0.975, df)), float(t.ppf(0.95, df))


def label(R: float, se: float, p: dict | None, df: int = 10 ** 6) -> str:
    """Interval labels on the fraction scale (t intervals from the multiway variance)."""
    if not (math.isfinite(R) and math.isfinite(se)):
        return "not determined"
    q95, q90 = tq(df)
    lo95, hi95, lo90, hi90 = R - q95 * se, R + q95 * se, R - q90 * se, R + q90 * se
    p = p or {"pos": 0.0, "neg": 0.0, "eq": 0.0}  # exploratory contrasts: the interval rule only
    if lo95 > P and p["pos"] < 0.025:
        return "positive"
    if hi95 < -P and p["neg"] < 0.025:
        return "negative"
    if -P <= lo90 and hi90 <= P and p["eq"] < 0.05:
        return "about zero"
    if hi95 < P:  # the interval excludes "positive" but separates neither "negative" nor "about zero"
        return "at most about zero"
    if lo95 > -P:
        return "at least about zero"
    return "not determined"


POSSIBLE = {"positive": {"positive"}, "negative": {"negative"}, "about zero": {"about zero"},
            "at most about zero": {"negative", "about zero"}, "at least about zero": {"positive", "about zero"},
            "not determined": {"positive", "negative", "about zero"}}


def _pvals(R: float, se: float, df: int = 10 ** 6) -> dict:
    from scipy.stats import t

    cdf = lambda z: float(t.cdf(z, df))
    return {"pos": cdf((P - R) / se), "neg": cdf((R + P) / se),
            "eq": max(cdf((-P - R) / se), cdf((R - P) / se))}


def summarize(data: Data, name: str, ms: list[str], mask=None) -> dict:
    import numpy as np

    pr = pooled(data, name, ms, mask)
    if pr is None:
        return {"models": [], "label": "no competent model"}
    fk = data.factor_keys(name)
    var, vw = multiway_var(pr["psi"], [data.factors[f][pr["ok"]] for f in fk])
    se = math.sqrt(var)
    df = min(len({v for v in data.factors[f][pr["ok"]]}) for f in fk[1:]) - 1
    q95, q90 = tq(df)
    unstable = denominator_unstable(data, pr["ok"], pr["Gs"])
    return {"models": list(ms), "R": pr["R"], "se": se, "se_world_only": math.sqrt(vw), "df": df,
            "ci95": [pr["R"] - q95 * se, pr["R"] + q95 * se], "ci90": [pr["R"] - q90 * se, pr["R"] + q90 * se],
            "n_items": pr["n"], "denominator_nonpositive_share": unstable,
            "dz": float(np.mean([v["dz"] for v in pr["per_model"].values()])),
            "nats": float(np.mean([v["nats"] for v in pr["per_model"].values()])), "per_model": pr["per_model"]}


def point(data: Data, name: str, ms: list[str], mask) -> float:
    pr = pooled(data, name, ms, mask)
    return pr["R"] if pr else float("nan")


def _same_side(lab: str, e: float) -> bool:
    return {"positive": e > P, "negative": e < -P, "about zero": abs(e) < P, "at most about zero": e < P,
            "at least about zero": e > -P}.get(lab, False)


def run(items: dict, scores: dict, b: int = x1.B) -> dict:
    import numpy as np

    data = Data(items, scores, b)
    comp = {(m, n): competence(items[n], *values(scores[(m, n)])) for (m, n) in scores}
    models_all = [m for m in data.models if all(comp.get((m, n), {}).get("pass") for n in CONDITIONS)]
    base = {"workstream": "X2N", "scale": "fraction of G(a), pooled over the model set (R)", "margin_P": P,
            "primary_family": list(PRIMARY), "replication_b": list(REPLICATION), "bridge": BRIDGE,
            "competence": {f"{m}|{n}": c for (m, n), c in comp.items()},
            "models_competent_in_all_namings": models_all,
            "competence_lost_under_renaming": {m: [n for n in CONDITIONS if not comp.get((m, n), {}).get("pass")]
                                               for m in data.models},
            "n_items": len(data.base), "n_worlds": int(data.factors["world"].max()) + 1 if data.base else 0}
    # review fix 7: an empty claim set is reported before anything is computed on it
    if not models_all:
        return {**base, "G_a": {"models": []}, "summary": {}, "sensitivity": {},
                "accounts": {"reading": "not determined (no model competent in all four namings)",
                             "labels": {k: "no competent model" for k in PRIMARY}},
                "bridge_reading": bridge("no competent model")}
    # G(a) first (S10): the model-averaged per-item goal effect, standardized, multiway variance, X2's C1 margin
    gbar = np.mean(np.vstack([data.series(m, "G_a") for m in models_all]), axis=0)
    okg = np.isfinite(gbar)
    mu, sd = float(gbar[okg].mean()), float(gbar[okg].std(ddof=1))
    var_g, _ = multiway_var((gbar[okg] - mu) / okg.sum(), [data.factors[f][okg] for f in data.factor_keys("G_a")])
    dz_g, se_dz = mu / sd, math.sqrt(var_g) / sd
    df_g = min(len(set(data.factors[f][okg])) for f in data.factor_keys("G_a")[1:]) - 1
    q95g = tq(df_g)[0]
    ga = {"models": models_all, "nats": mu, "dz": dz_g, "se_dz": se_dz, "df": df_g,
          "ci95": [dz_g - q95g * se_dz, dz_g + q95g * se_dz], "positive": bool(dz_g - q95g * se_dz > G_MARGIN)}
    names = [f"{k}_{n}" for n in CONDITIONS for k in WITHIN] + list(ACROSS)
    summary = {}
    for name in names:
        summary[name] = summarize(data, name, models_all)
        summary[name]["role"] = ("confirmatory (primary family)" if name in PRIMARY else
                                 "confirmatory (replication in (b))" if name in REPLICATION else
                                 "confirmatory (bridge check)" if name == BRIDGE else "exploratory")
    for tag, conds in (("N_c|models_competent_in_b_and_c", ("b", "c")), ("N_c|models_competent_in_a", ("a",))):
        ms = [m for m in data.models if all(comp.get((m, n), {}).get("pass") for n in conds)]
        summary[tag] = {**(summarize(data, "N_c", ms) if ms else {"models": [], "label": "no competent model"}),
                        "role": "exploratory (S9)"}
    ps_sup, ps_eq = {}, {}
    for name in PRIMARY + REPLICATION + (BRIDGE,):
        s = summary[name]
        if s.get("models") and s["se"] > 0:
            pv = _pvals(s["R"], s["se"], s["df"])
            ps_sup[(name, "pos")], ps_sup[(name, "neg")], ps_eq[(name, "eq")] = pv["pos"], pv["neg"], pv["eq"]
    fam = lambda d, keys: {k: v for k, v in d.items() if k[0] in keys}
    adj = {}
    for keys in (PRIMARY, REPLICATION, (BRIDGE,)):
        adj.update(x1.holm(fam(ps_sup, keys))); adj.update(x1.holm(fam(ps_eq, keys)))
    decompose = ga["positive"]
    for name, s in summary.items():
        if not s.get("models"):
            continue
        p = ({k: adj.get((name, k), 1.0) for k in ("pos", "neg", "eq")}
             if name in PRIMARY + REPLICATION + (BRIDGE,) else None)
        s["holm_adjusted_p"] = p
        if not decompose:
            s["label"] = "nothing to decompose"
        elif s["denominator_nonpositive_share"] > DENOM_MAX:
            s["label"] = "not determined (unstable denominator)"
        else:
            s["label"] = label(s["R"], s["se"], p, s["df"])
    # sensitivities: leave one name out (B4); few-shot overlap in (a), binding (review fix 4)
    sens = {"leave_one_name_out": {}, "fewshot_overlap": {}}
    for name in PRIMARY + REPLICATION + (BRIDGE,):
        s = summary[name]
        if not s.get("models") or s["label"] not in POSSIBLE or s["label"] == "not determined":
            continue
        worst, robust = None, True
        for f in data.name_keys(name):
            for lev in range(int(data.factors[f].max()) + 1):
                if data.level_names[f][lev] == "":
                    continue
                e = point(data, name, s["models"], data.factors[f] != lev)
                robust &= _same_side(s["label"], e)
                if worst is None or abs(e - s["R"]) > abs(worst["R"] - s["R"]):
                    worst = {"factor": f, "name": str(data.level_names[f][lev]), "R": e}
        sens["leave_one_name_out"][name] = {"robust": robust, "largest_move": worst}
    labels_for_accounts = {}
    for name in PRIMARY:
        s = summary[name]
        lab = s.get("label", "no competent model")
        labels_for_accounts[name] = lab
        if name in ("D_a", "U_a", "Ng_a") and s.get("models"):
            rep = summary[name[:-1] + "b"]
            no_overlap = point(data, name, s["models"], ~data.fewshot_overlap_a)
            agree = (lab not in ("positive", "negative", "about zero", "at most about zero", "at least about zero")
                     or (_same_side(lab, rep.get("R", float("nan"))) and _same_side(lab, no_overlap)))
            sens["fewshot_overlap"][name] = {"label_a": lab, "R_b": rep.get("R"), "label_b": rep.get("label"),
                                             "R_without_overlap_items": no_overlap,
                                             "n_without_overlap_items": int((~data.fewshot_overlap_a).sum()),
                                             "robust": agree}
            if not agree:  # binding: the account verdict does not use a label that the (b) or no-overlap reading crosses
                s["label_qualified"] = lab + ", not robust to few-shot overlap"
                labels_for_accounts[name] = "not determined"
    for name in ("U_a",):  # exploratory: U by whether W is named in the failure's last observation (review fix 5)
        for vis in (True, False):
            mask = data.w_visible == vis
            if mask.any() and summary[name].get("models"):
                sens.setdefault("U_by_W_visibility", {})[f"W_in_last_observation={vis}"] = {
                    "R": point(data, name, summary[name]["models"], mask), "n_items": int(mask.sum())}
    return {**base, "G_a": ga, "summary": summary, "sensitivity": sens,
            "accounts": accounts(labels_for_accounts) if decompose else
            {"reading": "nothing to decompose: G(a) is not positive", "labels": labels_for_accounts},
            "bridge_reading": bridge(summary[BRIDGE].get("label", "no competent model"))}


def bridge(lab: str) -> str:
    """S2: N_b (other household nouns against the originals: words and one token changed, meaning type kept)."""
    return {"about zero": "bridge holds: (c) and (d) against (b) can be read as against the original names",
            "positive": "bridge fails: other household nouns raise the effect; naming contrasts are against (b) only",
            "negative": "bridge fails: other household nouns lower the effect; naming contrasts are against (b) only",
            }.get(lab, "bridge not determined: naming contrasts are against (b) only")


PRED = {
    "lexical_priming": {"D_a": {"about zero"}, "U_a": {"positive"}, "Ng_a": {"about zero"}, "N_c": {"about zero"},
                        "N_d": {"about zero"}},
    "semantic_association": {"D_a": {"about zero"}, "U_a": {"positive"}, "Ng_a": {"about zero"},
                             "N_c": {"negative"}, "N_d": {"negative", "about zero"}},
    "goal_dependent_distortion": {"D_a": {"positive"}, "U_a": {"about zero", "negative"}, "Ng_a": {"about zero"},
                                  "N_c": {"about zero"}, "N_d": {"about zero"}},
    "verb_frame_or_failed_negation": {"D_a": {"positive"}, "U_a": {"about zero", "negative"}, "Ng_a": {"positive"},
                                      "N_c": {"about zero"}, "N_d": {"about zero"}},
}


def accounts(lab: dict) -> dict:
    """Section 8 of the note. Each label stands for a set of possible outcomes (POSSIBLE: "at most about zero" is
    negative or about zero). An account is contradicted (cannot be the sole account) when some primary label's possible
    outcomes all lie outside its prediction, consistent when every primary label's possible outcomes lie inside it,
    untested otherwise."""
    out = {}
    for acc, pr in PRED.items():
        poss = {k: POSSIBLE.get(lab[k], set()) for k in pr}
        bad = [k for k, allowed in pr.items() if poss[k] and not (poss[k] & allowed)]
        missing = [k for k, allowed in pr.items() if k not in bad and not (poss[k] and poss[k] <= allowed)]
        out[acc] = {"status": "contradicted" if bad else ("consistent" if not missing else "untested"),
                    "contradicted_by": bad, "not_determined": missing}
    cons = [a for a, v in out.items() if v["status"] == "consistent"]
    if "no competent model" in lab.values():
        reading = "not determined (no model competent in all four namings)"
    elif len(cons) == 1 and all(out[a]["status"] == "contradicted" for a in out if a not in cons):
        reading = f"consistent with {cons[0]} as the sole account, for the average model; the others are contradicted"
    elif all(v["status"] == "contradicted" for v in out.values()):
        reading = "no single account: each is contradicted (a mixture, or an account not on the list)"
    else:
        reading = "not separated: at least one account is untested (a needed label is not determined)"
    return {"per_account": out, "reading": reading, "labels": lab}


def extras(res: dict, items: dict, scores: dict, pools: dict | None, check_tokens: dict | None,
           x2_root: Path | None) -> dict:
    """Exploratory extras promised in sections 7 and 12 of the note: Mistral's D(a) on its position-matched items,
    Mistral's N_d without items whose key names fall back to shapes Mistral splits into three tokens, and the identity of
    condition (a)'s scores with X2's own on the same prompts."""
    import numpy as np

    out = {}
    data = Data(items, scores, b=200)  # extras use point estimates only
    m = "mistral-7b-v0.3"
    if check_tokens and m in data.models:
        bad = set(check_tokens.get("x_position_mismatch_mfail_x2_ids", {}).get(m, []))
        mask = np.array([x not in bad for x in data.base])
        out["mistral_D_a_position_matched"] = {"R": point(data, "D_a", [m], mask), "n_items": int(mask.sum())}
    if pools and m in data.models:
        tc = pools["token_counts"][m]
        mf_d = {t["x2_id"]: t for t in items["d"] if t["item_set"] == "mfail"}
        mask = np.array([x in mf_d and all(tc.get(mf_d[x][k], 0) == 2 for k in ("goal_object", "swapped_goal_object"))
                         for x in data.base])
        out["mistral_N_d_two_token_names_only"] = {"R": point(data, "N_d", [m], mask), "n_items": int(mask.sum())}
    if x2_root is not None:
        diffs = {}
        a_ids = {t["id"] for t in items["a"]}
        for (mm, n), rows in scores.items():
            f = x2_root / "runs" / "chat" / mm / "scores.jsonl"
            if n != "a" or not f.exists():
                continue
            x2 = {(r["transition_id"], r["condition"]): float(r["L"]) for r in x1._read_jsonl(f)
                  if r["transition_id"] in a_ids}
            d = [abs(float(r["L"]) - x2[(r["transition_id"], r["condition"])]) for r in rows
                 if (r["transition_id"], r["condition"]) in x2]
            diffs[mm] = {"n_compared": len(d), "max_abs_diff": max(d) if d else None}
        out["identity_a_vs_x2"] = diffs
    return out


def main(argv=None) -> int:
    from wf.research.x2n.frozen import check_files

    ap = argparse.ArgumentParser(prog="wf.research.x2n.analysis")
    ap.add_argument("--root", required=True); ap.add_argument("--items-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pools", default=None); ap.add_argument("--check-tokens", default=None)
    ap.add_argument("--x2-root", default=None, help="X2's TextWorld output root, for the identity check of (a)")
    a = ap.parse_args(argv)
    d = Path(a.items_dir)
    sha = check_files(d)  # S6: the frozen SHA-256s
    items, scores = load(Path(a.root), d, {n: sha[n]["items"] for n in CONDITIONS})
    res = run(items, scores)
    rd = lambda f: json.loads(Path(f).read_text()) if f and Path(f).exists() else None
    res["exploratory_extras"] = extras(res, items, scores, rd(a.pools), rd(a.check_tokens),
                                       Path(a.x2_root) if a.x2_root else None)
    res.update({**x1.provenance(), "design": "notes/research/x2n_name_design.md", "sha256": sha,
                "bootstrap_seed": x1.SEED})
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(res["accounts"]["reading"], "|", res["bridge_reading"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
