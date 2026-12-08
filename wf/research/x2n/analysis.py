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

Scale (S4). Each contrast is read as a fraction of the goal effect in the original naming: per model,
R = mean_i(contrast_i) / mean_i(G(a)_i) over the same items (both in nats); the summary is the mean of R over the model
set. Labels on R with the margin P = 0.25 for every contrast: "positive" when the 95% interval lies above +P and the
Holm-adjusted one-sided p is below 0.025; "negative" symmetrically; "about zero" when the 90% interval lies within +-P
and the Holm-adjusted equivalence p is below 0.05; else "not determined". The standardized mean and the mean in nats
are co-reported without labels. If G(a) is not positive (its standardized 95% interval above X2's C1 margin 0.10 on
the model set), the reading is "nothing to decompose" and no R is labelled (S10).

Intervals (B4). Names recur across worlds, so the bootstrap is a two-way pigeonhole bootstrap over worlds and goal
names: each replicate draws worlds and, independently, the goal name X of the contrast's leading naming condition ((b)
for N_b, (c) for N_c, (d) for N_d, the contrast's own condition otherwise), with replacement; an item's weight is the
product of its world's and its name's multiplicities (2,000 replicates, seed 20261205, shared by all models and
contrasts). The recurrence of Z and W names is covered by the leave-one-name-out sensitivity, which drops every X, Z
and W name of every condition the contrast uses in turn. (Resampling every name role as its own factor would overstate
the variance about as many times as there are factors; a pigeonhole bootstrap is conservative per factor.)

Model sets (S3, S9). Gate per model and naming condition: yes/no neutral-line AUC of twins against mention-matched
failures >= 0.70, not degenerate, median yes+no mass >= 0.5 under the aligned and neutral lines, with every twin and
mention-matched failure scored on those two lines (B1: completeness per use; a contrast uses the items where its own
lines are scored). The confirmatory set is the models that pass in all four naming conditions; the verdict is about the
average model of that set. Per-model values, N_c on the models passing in (b) and (c) or in (a), and any loss of
competence under renaming are reported as results (exploratory).

Primary family (confirmatory): D_a, U_a, Ng_a, N_c, N_d (Holm over their ten superiority and five equivalence tests).
N_b is the bridge check, with its own reading. Sensitivities (pre-specified): leave-one-name-out (a determined label is
robust if no single name's exclusion moves the point estimate across the label's threshold), and (a)'s contrasts
without the items whose X, Z or W appears in X2's few-shot text (B2).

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
    """Per model and condition, the per-item contrasts on the common base of X2 items; the item factors for the
    pigeonhole bootstrap (world; X, Z and W names per naming condition); one shared set of replicate multiplicities."""

    def __init__(self, items: dict, scores: dict, b: int, seed: int = x1.SEED):
        import numpy as np

        self.models = sorted({m for m, _ in scores})
        self.vals = {(m, n): per_item(items[n], values(scores[(m, n)])[0]) for (m, n) in scores}
        mf = {n: {t["x2_id"]: t for t in items[n] if t["item_set"] == "mfail"} for n in CONDITIONS}
        # B1: the base is (a)'s items; a condition scored on fewer items (a budget cut) leaves NaN there
        self.base = sorted(mf["a"])
        self.factors = {"world": np.unique([mf["a"][x]["game_id"] for x in self.base], return_inverse=True)[1]}
        self.level_names = {}
        for n in CONDITIONS:
            for role in ROLES:
                labels = [mf[n][x][role] if x in mf[n] else "" for x in self.base]
                self.level_names[f"{role}|{n}"], self.factors[f"{role}|{n}"] = np.unique(labels, return_inverse=True)
        self.fewshot_overlap_a = np.array([bool(mf["a"][x].get("fewshot_overlap")) for x in self.base])
        rng = np.random.default_rng(seed)
        self.mult = {}
        for f, idx in self.factors.items():
            k = int(idx.max()) + 1 if len(idx) else 0
            self.mult[f] = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(b)]).astype(float)
        self._w = {}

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
        """The two-way bootstrap's factors: world, and the goal name X in the contrast's leading naming condition
        ((b) for N_b, (c) for N_c, (d) for N_d, the contrast's own condition otherwise)."""
        return ("world", f"goal_object|{conds_of(name)[0]}")

    def name_keys(self, name: str) -> tuple:
        """The leave-one-name-out sensitivity's names: X, Z and W in every condition the contrast uses."""
        return tuple(f"{role}|{n}" for n in conds_of(name) for role in ROLES)

    def weights(self, name: str):
        """Replicates x items: the product of each item's factor multiplicities."""
        import numpy as np

        fk = self.factor_keys(name)
        if fk not in self._w:
            w = np.ones((next(iter(self.mult.values())).shape[0], len(self.base)))
            for f in fk:
                w = w * self.mult[f][:, self.factors[f]]
            self._w[fk] = w
        return self._w[fk]


def ratio(x, g, w=None):
    """sum(w x) / sum(w g) over items where both are finite; w is a vector or a replicates x items matrix."""
    import numpy as np

    ok = np.isfinite(x) & np.isfinite(g)
    xx, gg = np.where(ok, x, 0.0), np.where(ok, g, 0.0)
    if w is None:
        return float(xx.sum() / gg.sum()) if gg.sum() > 0 else float("nan")
    num, den = (w * xx).sum(axis=-1), (w * gg).sum(axis=-1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def dz(x, w=None):
    import numpy as np

    ok = np.isfinite(x)
    xx = np.where(ok, x, 0.0)
    w = (np.ones_like(xx) if w is None else w) * ok
    n = w.sum(axis=-1)
    m = (w * xx).sum(axis=-1) / np.where(n > 0, n, 1)
    var = (w * (xx - np.expand_dims(m, -1)) ** 2).sum(axis=-1) / np.where(n > 1, n - 1, 1)
    out = np.where((n >= 3) & (var > 0), m / np.sqrt(np.where(var > 0, var, 1)), np.nan)
    return float(out) if np.ndim(out) == 0 else out


def label(ci95, ci90, p: dict | None) -> str:
    lo95, hi95 = ci95; lo90, hi90 = ci90
    if any(v != v for v in (lo95, hi95, lo90, hi90)):
        return "not determined"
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


def summarize(data: Data, name: str, ms: list[str], mask=None) -> dict:
    """Mean over `ms` of per-model R, standardized mean and nats; pigeonhole bootstrap of the mean R."""
    import numpy as np

    keep = np.ones(len(data.base), bool) if mask is None else mask
    per, draws = {}, []
    w = data.weights(name)
    for m in ms:
        x, g = data.series(m, name), data.series(m, "G_a")
        if x is None or g is None:
            continue
        x = np.where(keep, x, np.nan)
        if not np.isfinite(x).any():
            continue
        per[m] = {"R": ratio(x, g), "dz": dz(x), "nats": float(np.nanmean(x)), "n": int(np.isfinite(x).sum())}
        draws.append(ratio(x, g, w))
    if not per:
        return {"models": [], "label": "no competent model"}
    dr = np.mean(np.vstack(draws), axis=0)
    s = x1._summ(dr)
    return {"models": sorted(per), "R": float(np.mean([v["R"] for v in per.values()])),
            "dz": float(np.mean([v["dz"] for v in per.values()])),
            "nats": float(np.mean([v["nats"] for v in per.values()])), "ci95": s["ci95"], "ci90": s["ci90"],
            "_draws": dr, "per_model": per}


def point(data: Data, name: str, ms: list[str], mask) -> float:
    import numpy as np

    rs = []
    for m in ms:
        x, g = data.series(m, name), data.series(m, "G_a")
        if x is not None and g is not None:
            rs.append(ratio(np.where(mask, x, np.nan), np.where(mask, g, np.nan)))
    return float(np.nanmean(rs)) if rs else float("nan")


def _same_side(lab: str, e: float) -> bool:
    return {"positive": e > P, "negative": e < -P, "about zero": abs(e) < P, "at most about zero": e < P,
            "at least about zero": e > -P}.get(lab, False)


def run(items: dict, scores: dict, b: int = x1.B) -> dict:
    import numpy as np

    data = Data(items, scores, b)
    comp = {(m, n): competence(items[n], *values(scores[(m, n)])) for (m, n) in scores}
    models_all = [m for m in data.models if all(comp.get((m, n), {}).get("pass") for n in CONDITIONS)]
    names = [f"{k}_{n}" for n in CONDITIONS for k in WITHIN] + list(ACROSS)
    # G(a) first (S10): standardized, world-and-name bootstrap, X2's C1 margin
    ga = {"models": models_all, "positive": False}
    if models_all:
        w = data.weights("G_a")
        gs = [data.series(m, "G_a") for m in models_all]
        s = x1._summ(np.mean(np.vstack([dz(g, w) for g in gs]), axis=0))
        ga.update({"dz": float(np.mean([dz(g) for g in gs])), "nats": float(np.mean([np.nanmean(g) for g in gs])),
                   "ci95": s["ci95"], "positive": bool(s["ci95"][0] > G_MARGIN)})
    summary = {}
    for name in names:
        summary[name] = summarize(data, name, models_all)
        summary[name]["role"] = ("confirmatory (primary family)" if name in PRIMARY else
                                 "confirmatory (bridge check)" if name == BRIDGE else "exploratory")
    for tag, conds in (("N_c|models_competent_in_b_and_c", ("b", "c")), ("N_c|models_competent_in_a", ("a",))):
        ms = [m for m in data.models if all(comp.get((m, n), {}).get("pass") for n in conds)]
        summary[tag] = {**summarize(data, "N_c", ms), "role": "exploratory (S9)"}
    ps_sup, ps_eq = {}, {}
    for name in PRIMARY + (BRIDGE,):
        dr = summary[name].get("_draws")
        if dr is not None:
            ps_sup[(name, "pos")] = x1._p_above(dr, P); ps_sup[(name, "neg")] = x1._p_above(-dr, P)
            ps_eq[(name, "eq")] = max(x1._p_above(dr, -P), x1._p_above(-dr, -P))
    fam = lambda d, keys: {k: v for k, v in d.items() if k[0] in keys}
    adj = {**x1.holm(fam(ps_sup, PRIMARY)), **x1.holm(fam(ps_eq, PRIMARY)),
           **x1.holm(fam(ps_sup, (BRIDGE,))), **x1.holm(fam(ps_eq, (BRIDGE,)))}
    decompose = ga["positive"]
    for name, s in summary.items():
        if not s.get("models"):
            continue
        p = {k: adj.get((name, k), 1.0) for k in ("pos", "neg", "eq")} if name in PRIMARY + (BRIDGE,) else None
        s["holm_adjusted_p"] = p
        s["label"] = label(s["ci95"], s["ci90"], p) if decompose else "nothing to decompose"
    sens = {"leave_one_name_out": {}, "fewshot_overlap_excluded_a": {}}
    for name in PRIMARY + (BRIDGE,):
        s = summary[name]
        if not s.get("models") or s["label"] in ("not determined", "nothing to decompose"):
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
    for name in ("D_a", "U_a", "Ng_a"):
        s = summary[name]
        if s.get("models"):
            e = point(data, name, s["models"], ~data.fewshot_overlap_a)
            sens["fewshot_overlap_excluded_a"][name] = {"R": e, "n_items": int((~data.fewshot_overlap_a).sum()),
                                                        "same_side_as_label": _same_side(s.get("label", ""), e)}
    for s in summary.values():
        s.pop("_draws", None)
    lab = {k: summary[k].get("label", "no competent model") for k in PRIMARY}
    return {"workstream": "X2N", "scale": "fraction of G(a) (R)", "margin_P": P, "primary_family": list(PRIMARY),
            "bridge": BRIDGE, "competence": {f"{m}|{n}": c for (m, n), c in comp.items()},
            "models_competent_in_all_namings": models_all,
            "competence_lost_under_renaming": {m: [n for n in CONDITIONS if not comp.get((m, n), {}).get("pass")]
                                               for m in data.models},
            "n_items": len(data.base), "n_worlds": int(data.factors["world"].max()) + 1 if data.base else 0,
            "G_a": ga, "summary": summary, "sensitivity": sens,
            "accounts": accounts(lab) if decompose else {"reading": "nothing to decompose: G(a) is not positive",
                                                         "labels": lab},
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
    data = Data(items, scores, b=200)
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
