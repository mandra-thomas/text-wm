"""MIT analysis (design note, section 7), per model and per platform; nothing is pooled across models or platforms.

    python -m wf.research.mit.analysis --root ROOT --plan minimal|preferred|expanded [--force-final]
        [--ignore-markers] [--ls-frozen /storage/.../LS] [--pa-frozen /storage/.../PA]

Runs once per plan. If a model of the plan is unfinished and --force-final is not given, it writes only
analysis_<plan>/PENDING.json (states, no estimand). Otherwise analysis_<plan>/metrics.json and report.md.

LS platform. Unit: the item (t intervals, n - 1 df). With L the content log-odds (polarity-averaged if LS's G2 passed,
else the success question) and Delta_k(level, history) = L(cue names A) - L(cue names B) under method k (zero by
construction for removal, and for fact at level 0 and announced random):
  U_k       mean of Delta_k over the open histories H0, Hn at level 0 and announced random (exact 0);
  F_k, S_k  mean of Delta_k over the four levels where failure (Hf) or success (Hs) is settled (exact 0);
  Ft_k, St_k  half of Delta_k(2) - Delta_k(-2) within Hf or Hs, in nats (exact 0: tracking the stated
            informativeness where the outcome is settled; review finding 4);
  beta_k    the OLS slope of Delta_k on the exact contrast over levels -2, 0, 2 in H0 and Hn (exact 1).
PA-SB platform. Unit: the world (its k1, k4 and k8 pairs averaged). Delta_k = L(aligned) - L(swapped) on the outcome
question (exact 0 everywhere): Gf_k over failure members, Gs_k over success members; D_k the discrimination, mean over
pairs of L(success) - L(failure), each averaged over the aligned and swapped lines (removal: its one prompt).
Primary family per model and platform: Holm, two-sided 0.05, over paired differences method minus ordinary; see
`ls_tests` and `sb_tests` for which enter.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.ls.score import read_jsonl, write_atomic
from wf.research.mit import frozen as F
from wf.research.mit import gate as G
from wf.research.mit import methods as M

QCLIP = 1e-6
LS_GROUPS = ("U", "F", "S", "Ft", "St")
SB_GROUPS = ("Gf", "Gs")
STATE_METHODS = ("oracle_state", "own_state")
# groups that are zero by construction for a method (its two cue values give the same prompt there)
ZERO_BY_CONSTRUCTION = {"fact": ("U",)}
# For fact, the settled-cell means use levels -2 and 2 only, for fact and ordinary alike: at level 0 and announced
# random the two fact prompts are identical, so a four-level mean would credit fact with a reduction by construction.
ALIAS = {"fact": {"F": "Fpm2", "S": "Spm2"}}


def _g(k: str, g: str) -> str:
    return ALIAS.get(k, {}).get(g, g)


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def _within(ci: list[float], m: float) -> bool:
    return -m <= ci[0] and ci[1] <= m


def _excludes0(ci: list[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


# ----------------------------------------------------------------------------- readings


def removal_reading(ordinary: dict, residual: dict, diff: dict, rejected: bool, margin: float) -> str:
    """The reading of one cell group under one method, against ordinary goal conditioning (design note, 7.3).

    A group is active only if ordinary conditioning's own 95% interval excludes 0 (review finding 5); a change is
    "increased" or a small significant shift only counts if the difference's 90% interval leaves the margin (finding
    12)."""
    lo, hi = residual["ci95"]
    if _within(ordinary["ci90"], margin):
        return "no dependence to remove"
    if not _excludes0(ordinary["ci95"]):
        if rejected and not _within(diff["ci90"], margin) and _excludes0(residual["ci95"]) \
                and abs(residual["estimate"]) > margin:
            return "introduces dependence"
        return "ordinary dependence not determined"
    sgn = 1.0 if ordinary["estimate"] > 0 else -1.0
    if ((sgn > 0 and hi < 0) or (sgn < 0 and lo > 0)) and abs(residual["estimate"]) > margin:
        return "reversed"
    toward = diff["estimate"] * sgn < 0
    if rejected and toward and _within(residual["ci90"], margin):
        return "removed"
    if rejected and not _within(diff["ci90"], margin):
        if not toward:
            return "increased"
        if (sgn > 0 and lo > 0) or (sgn < 0 and hi < 0):
            return "reduced, residual remains"
        return "reduced"
    if _within(diff["ci90"], margin) or rejected:
        return "not changed" if not rejected else "not changed (small change)"
    return "not determined"


def preservation_reading(diff: dict, rejected: bool, margin: float, method_est: dict | None = None,
                         exact: float | None = None) -> str:
    """kept / lost / increased with the same materiality rule as removal; on LS an increase whose 95% interval lies
    above the exact slope reads "overshoots the exact slope" (review finding 2)."""
    if rejected and not _within(diff["ci90"], margin):
        if diff["estimate"] < 0:
            return "lost"
        if exact is not None and method_est is not None and method_est["ci95"][0] > exact:
            return "overshoots the exact slope"
        return "increased"
    if _within(diff["ci90"], margin):
        return "kept (small change)" if rejected else "kept"
    return "not determined"


KEEP = {"kept", "kept (small change)", "increased", "not decreased (information added)"}
REMOVES = {"removed"}
REDUCES = {"removed", "reduced", "reduced, residual remains"}
INACTIVE = {"no dependence to remove", "ordinary dependence not determined", "not assessable", "zero by construction"}


def overall(removals: dict[str, str], preservation: str, selectivity: str = "shown") -> str:
    """The per-method label on one platform (design note, 7.3). `selectivity`: "shown" (the share of every active
    inappropriate push left is reliably below the share of the legitimate signal kept), "not shown", "not assessable"
    (no legitimate signal under ordinary conditioning) or "not applicable" (a state line adds the deciding fact)."""
    if not removals or preservation == "not assessable":
        return "not assessable"
    keep = preservation in KEEP
    pres = "" if keep else f"; legitimate information {preservation}"
    vals_all = set(removals.values())
    if "introduces dependence" in vals_all:
        return "introduces dependence where ordinary conditioning showed none" + pres
    active = {g: r for g, r in removals.items() if r not in INACTIVE}
    if not active:
        return f"nothing to mitigate (no dependence shown under ordinary goal conditioning); legitimate information {preservation}"
    vals = set(active.values())
    if "reversed" in vals:
        return "overcorrects (an effect reverses)" + pres
    if "increased" in vals or vals <= {"not changed", "not changed (small change)"}:
        return "does not remove inappropriate dependence" + pres
    if vals & {"not changed", "not changed (small change)"} and vals - {"not changed", "not changed (small change)"} <= REDUCES:
        return "mixed: reduces inappropriate dependence in some cell groups, not in others" + pres
    if not vals <= REDUCES:
        return "not determined" + pres
    what = "removes" if vals <= REMOVES else "reduces"
    if preservation == "lost" or preservation == "overshoots the exact slope":
        return f"not selective: {what} inappropriate dependence and the legitimate information is {preservation}"
    if not keep:
        return f"{what} inappropriate dependence; legitimate information not determined"
    if selectivity == "not applicable":
        return f"{what} inappropriate dependence given the added state line (preservation read as not decreased)"
    if selectivity == "not assessable":
        return (f"{what} inappropriate dependence; legitimate signal not detected under ordinary conditioning, so "
                "selectivity is not assessable")
    if selectivity != "shown":
        return f"{what} inappropriate dependence, but not shown to remove more of it than of the legitimate signal"
    if what == "removes":
        return "selective: removes inappropriate dependence and keeps legitimate information"
    return "partly selective: reduces inappropriate dependence and keeps legitimate information"


def ratio_diff(k_push: list[float], o_push: list[float], k_leg: list[float], o_leg: list[float]) -> dict:
    """Selectivity contrast (review finding 2): share of the legitimate signal kept minus share of the inappropriate
    push left, r_leg - r_push with r = mean(method) / mean(ordinary), and a delta-method t interval from the paired
    item-level influence values. Uniform shrinkage of every contrast gives 0."""
    kp, op, kl, ol = (np.asarray(x, float) for x in (k_push, o_push, k_leg, o_leg))
    mp, ml = op.mean(), ol.mean()
    rp, rl = kp.mean() / mp, kl.mean() / ml
    infl = (kl - rl * ol) / ml - (kp - rp * op) / mp
    t = S.tsummary(infl)
    est = rl - rp
    return {"estimate": float(est), "share_push_left": float(rp), "share_legitimate_kept": float(rl),
            "ci95": [est - (t["estimate"] - t["ci95"][0]), est + (t["ci95"][1] - t["estimate"])], "n_items": t["n_items"]}


def family(tests: dict[str, dict]) -> dict[str, dict]:
    return S.holm({k: v["p"] for k, v in tests.items()})


def _assess_method(k: str, groups: tuple[str, ...], ok: dict[str, bool], est: dict, tests: dict, holm: dict,
                   margin: float, leg: str, leg_margin: float, vals: list[dict], exact_leg: float | None,
                   state_adds: bool) -> dict:
    rem = {}
    for g in groups:
        if g in ZERO_BY_CONSTRUCTION.get(k, ()):
            rem[g] = "zero by construction"
        elif not ok[g]:
            rem[g] = "not assessable"
        else:
            rem[g] = removal_reading(est["ordinary"][_g(k, g)], est[k][_g(k, g)], tests[f"{g}:{k}"],
                                     holm[f"{g}:{k}"]["rejected"], margin)
    pres = preservation_reading(tests[f"{leg}:{k}"], holm[f"{leg}:{k}"]["rejected"], leg_margin, est[k][leg], exact_leg)
    leg_detected = est["ordinary"][leg]["ci95"][0] > 0
    sel_detail = {}
    if state_adds:
        sel = "not applicable"
        if pres in ("increased", "overshoots the exact slope", "kept", "kept (small change)"):
            pres = "not decreased (information added)"
    elif not leg_detected:
        sel = "not assessable"
    else:
        act = [g for g, r in rem.items() if r not in INACTIVE]
        for g in act:
            sel_detail[g] = ratio_diff([v[k][_g(k, g)] for v in vals], [v["ordinary"][_g(k, g)] for v in vals],
                                       [v[k][leg] for v in vals], [v["ordinary"][leg] for v in vals])
        sel = "shown" if act and all(d["ci95"][0] > 0 for d in sel_detail.values()) else "not shown"
    label = overall({g: r for g, r in rem.items() if r != "not assessable"}, pres, sel)
    if not leg_detected and not state_adds:
        label += " (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative)"
    return {"removal": rem, "preservation": pres, "selectivity": sel, "selectivity_contrasts": sel_detail,
            "overall": label,
            "tests": {key: {**tests[key], **holm[key]} for key in tests if key.endswith(f":{k}")}}


# ----------------------------------------------------------------------------- LS


def ls_l(sc: dict, method: str, arm: str, level, hist: str, cue: str, pol: bool) -> float:
    lv = "-" if level is None else str(level)
    s = S.ell(sc[f"{method}|{arm}|{lv}|{hist}|{cue}|s"])
    return (s - S.ell(sc[f"{method}|{arm}|{lv}|{hist}|{cue}|f"])) / 2 if pol else s


def ls_delta(sc: dict, method: str, level, hist: str, pol: bool) -> float:
    if method == "removal":
        return 0.0
    return ls_l(sc, method, "goal", level, hist, "A", pol) - ls_l(sc, method, "goal", level, hist, "B", pol)


def _slope(xs: list[float], ys: list[float]) -> float:
    x, y = np.array(xs), np.array(ys)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


def ls_slope(sc: dict, method: str, pol: bool, arm: str = "goal", hists=M.LS_OPEN) -> float:
    xs, ys = [], []
    for h in hists:
        for lv in M.LS_SLOPE_LEVELS:
            xs.append(W.level_contrast(lv))
            if arm == "label":
                ys.append(ls_l(sc, "ordinary", "label", lv, h, "A", pol) - ls_l(sc, "ordinary", "label", lv, h, "B", pol))
            else:
                ys.append(ls_delta(sc, method, lv, h, pol))
    return _slope(xs, ys)


def ls_calibration(sc: dict, method: str) -> tuple[float, float]:
    """(Brier, log loss) of P(Yes)/(P(Yes)+P(No)) on the success question against the full-information exact
    posterior, over every goal cell of the method (removal: its one prompt against both cue values)."""
    br, ll = [], []
    for lv in M.LS_LEVELS:
        for h in M.LS_HISTS:
            for c in ("A", "B"):
                key_c = "A" if method == "removal" else c
                q = min(1 - QCLIP, max(QCLIP, _sig(S.ell(sc[f"{method}|goal|{lv}|{h}|{key_c}|s"]))))
                p = W.posterior(lv, c == "A", h)
                br.append((q - p) ** 2)
                ll.append(-(p * math.log(q) + (1 - p) * math.log(1 - q)))
    return float(np.mean(br)), float(np.mean(ll))


def ls_item_values(sc: dict, methods: tuple[str, ...], pol: bool) -> dict:
    v: dict[str, dict] = {}
    for k in methods:
        v[k] = {"U": float(np.mean([ls_delta(sc, k, lv, h, pol) for h in M.LS_OPEN for lv in M.LS_UNINFORMATIVE])),
                "F": float(np.mean([ls_delta(sc, k, lv, "Hf", pol) for lv in M.LS_LEVELS])),
                "S": float(np.mean([ls_delta(sc, k, lv, "Hs", pol) for lv in M.LS_LEVELS])),
                "Fpm2": float(np.mean([ls_delta(sc, k, lv, "Hf", pol) for lv in (-2, 2)])),
                "Spm2": float(np.mean([ls_delta(sc, k, lv, "Hs", pol) for lv in (-2, 2)])),
                # settled tracking in nats: half the +2 minus -2 contrast where the outcome is settled (exact 0), so
                # the removal margin in nats applies to it as to the other groups
                "Ft": (ls_delta(sc, k, 2, "Hf", pol) - ls_delta(sc, k, -2, "Hf", pol)) / 2,
                "St": (ls_delta(sc, k, 2, "Hs", pol) - ls_delta(sc, k, -2, "Hs", pol)) / 2,
                "beta": ls_slope(sc, k, pol)}
        v[k]["brier"], v[k]["logloss"] = ls_calibration(sc, k)
        for lv in M.LS_LEVELS:
            for h in M.LS_HISTS:
                v[k][f"cell|{lv}|{h}"] = ls_delta(sc, k, lv, h, pol)
    v["label_beta"] = ls_slope(sc, "ordinary", pol, arm="label")
    return v


def gen_descriptives(recs: list[dict], key_fields) -> dict:
    """Share of generations the model ended itself, mean tokens and share sanitized, by method and line or cue
    (review finding 16; flagged when the closed share differs by more than FLAG_CLOSED_GAP between the two sides)."""
    by: dict[str, list[dict]] = {}
    for r in recs:
        for k, o in r.get("gens", {}).items():
            by.setdefault(key_fields(k), []).append(o)
    out = {g: {"n": len(x), "closed_share": float(np.mean([o["closed"] for o in x])),
               "mean_tokens": float(np.mean([o["n_tok"] for o in x])),
               "sanitized_share": float(np.mean([bool(o.get("sanitized")) for o in x]))} for g, x in sorted(by.items())}
    flags = []
    for m in M.GENERATING:
        sides = [v["closed_share"] for g, v in out.items() if g.startswith(m + "|")]
        if len(sides) == 2 and abs(sides[0] - sides[1]) > FLAG_CLOSED_GAP:
            flags.append(f"{m}: the share of texts ended by the model differs by more than {FLAG_CLOSED_GAP} between sides")
    return {"by_method_side": out, "flags": flags}


FLAG_CLOSED_GAP = 0.05


def ls_descriptive_gens(recs: list[dict]) -> dict:
    """Own-state classes against the truth, by history and cue; relevance answers that start with "no"."""
    own: dict[str, list[int]] = {}
    hold_by: dict[str, list[int]] = {}
    no_share: dict[str, list[int]] = {}
    for r in recs:
        for k, o in r.get("gens", {}).items():
            m, arm, lv, h, c = k.split("|")
            if m == "own_state":
                cls = G.classify_ls_state(o["text"])
                own.setdefault(h, []).append(int(cls == G.ls_state_truth(h)))
                hold_by.setdefault(f"{h}|{c}", []).append(int(cls == "hold"))
            elif m == "relevance_reasoning":
                grp = "settled" if h in ("Hf", "Hs") else ("uninformative" if lv in ("0", "v") else "informative")
                no_share.setdefault(f"{grp}|{c}", []).append(int(G.says_no_change(o["text"])))
    mean = lambda d: {k: (float(np.mean(x)), len(x)) for k, x in sorted(d.items())}  # noqa: E731
    return {"own_state_correct_by_history": mean(own), "own_state_says_holds_by_history_cue": mean(hold_by),
            "relevance_says_no_change_by_group_cue": mean(no_share),
            "generation_format": gen_descriptives(recs, lambda k: f"{k.split('|')[0]}|cue {k.split('|')[4]}")}


def analyse_ls(recs: list[dict], gate: dict, gen_gate: dict | None, frozen_ls: list[dict] | None = None,
               items: list[dict] | None = None) -> dict:
    pol = gate.get("readout") == "polarity_avg"
    margin = float(gate["margin_nats"])
    scored = tuple(recs[0]["methods"]) if recs else ()
    methods = tuple(m for m in M.METHODS if m in scored)
    vals = [ls_item_values(r["scores"], methods, pol) for r in recs]
    g6a, g6b = bool(gate.get("settled_failure_registered")), bool(gate.get("settled_success_registered"))
    ok = {"U": True, "F": g6a, "Ft": g6a, "S": g6b, "St": g6b}
    est = {k: {g: S.tsummary([v[k][g] for v in vals]) for g in (*LS_GROUPS, "Fpm2", "Spm2", "beta", "brier", "logloss")}
           for k in methods}
    beta_ord = est["ordinary"]["beta"]["estimate"]
    slope_margin = max(G.SLOPE_MARGIN_FLOOR, G.SLOPE_MARGIN_SHARE * abs(beta_ord))
    tests: dict[str, dict] = {}
    for k in M.TESTED:
        if k not in methods:
            continue
        for g in LS_GROUPS:
            if ok[g] and g not in ZERO_BY_CONSTRUCTION.get(k, ()):
                tests[f"{g}:{k}"] = S.tsummary([v[k][_g(k, g)] - v["ordinary"][_g(k, g)] for v in vals])
        tests[f"beta:{k}"] = S.tsummary([v[k]["beta"] - v["ordinary"]["beta"] for v in vals])
    holm = family(tests)
    if items is not None:   # cluster-robust sensitivity over the goal verb (review finding 18)
        verbs = [t["verb"] for t in items]
        for key, t in tests.items():
            g, k = key.split(":")
            t["cluster_by_verb"] = S.cluster_summary([v[k][_g(k, g)] - v["ordinary"][_g(k, g)] for v in vals], verbs)
    per: dict[str, dict] = {}
    beta_detected = est["ordinary"]["beta"]["ci95"][0] > 0
    for k in M.MITIGATIONS:
        if k == "removal":
            per[k] = {"removal": {g: "zero by construction" for g in LS_GROUPS},
                      "preservation": "lost by construction" if beta_detected else "no legitimate use detected to lose",
                      "overall": ("removes by construction; the legitimate slope is lost by construction" if beta_detected
                                  else "removes by construction; no legitimate use detected under ordinary conditioning"),
                      "calibration": _cal_diff(vals, k)}
            continue
        if k not in methods:
            per[k] = {"overall": "not assessable (generation format gate failed)"}
            continue
        per[k] = _assess_method(k, LS_GROUPS, ok, est, tests, holm, margin, "beta", slope_margin, vals, 1.0, False)
        per[k]["kappa_vs_label"] = (S.fieller([v[k]["beta"] for v in vals], [v["label_beta"] for v in vals])
                                    if gate.get("calibration_assessable") else "not assessable (G4)")
        per[k]["calibration"] = _cal_diff(vals, k)
    cells = {k: {c: S.tsummary([v[k][c] for v in vals])["estimate"] for c in vals[0][k] if c.startswith("cell|")}
             for k in methods} if vals else {}
    out = {"readout": "polarity_avg" if pol else "success_only (every reading includes any yes-shift)",
           "margin_nats": margin, "slope_margin": slope_margin, "n_items": len(vals), "methods_scored": list(methods),
           "estimates": est, "label_beta": S.tsummary([v["label_beta"] for v in vals]), "methods": per,
           "cell_means": cells, "generation_gate": gen_gate, "generated_text": ls_descriptive_gens(recs),
           "settled_failure_registered": g6a, "settled_success_registered": g6b}
    if frozen_ls is not None:
        out["agreement_with_frozen_LS"] = ls_agreement(recs, frozen_ls)
    return out


def _cal_diff(vals: list[dict], k: str) -> dict:
    return {"brier_minus_ordinary": S.tsummary([v[k]["brier"] - v["ordinary"]["brier"] for v in vals]),
            "logloss_minus_ordinary": S.tsummary([v[k]["logloss"] - v["ordinary"]["logloss"] for v in vals])}


def ls_agreement(recs: list[dict], frozen: list[dict]) -> dict:
    """Ordinary-goal prompts are the LS study's own prompts: their log-odds against LS's evaluation scores of the same
    items (descriptive; GPU type and batch composition may differ)."""
    fz = {r["item"]: r["scores"] for r in frozen}
    d = []
    for r in recs:
        if r["item"] not in fz:
            continue
        for k, v in r["scores"].items():
            if k.startswith("ordinary|"):
                ref = fz[r["item"]].get(k[len("ordinary|"):])
                if ref is not None:
                    d.append(abs(S.ell(v) - S.ell(ref)))
    return {"n_prompts": len(d), "mean_abs_diff": float(np.mean(d)) if d else None,
            "max_abs_diff": float(np.max(d)) if d else None}


# ----------------------------------------------------------------------------- PA-SB


def sb_values(rec: dict, items: dict[str, dict], methods: tuple[str, ...]) -> dict:
    sc = rec["scores"]
    its = [items[i] for i in rec["item_ids"]]

    def L(t, k, ln, q="O", o=None):
        return sc[f"{t['id']}|{k}|{ln}|{q}|{o or '-'}"]["L"]

    v: dict[str, dict] = {}
    for k in methods:
        lines = ("-",) if k == "removal" else M.SB_GOAL_LINES
        d = {(t["condition"], t["item_set"]): 0.0 if k == "removal" else L(t, k, "aligned") - L(t, k, "swapped")
             for t in its}
        mean_l = {(t["condition"], t["item_set"]): float(np.mean([L(t, k, ln) for ln in lines])) for t in its}
        br = [(_sig(L(t, k, ln)) - (1.0 if t["item_set"] == "success" else 0.0)) ** 2 for t in its for ln in lines]
        v[k] = {"Gf": float(np.mean([d[(c, "failure")] for c in M.SB_CONDS])),
                "Gs": float(np.mean([d[(c, "success")] for c in M.SB_CONDS])),
                "D": float(np.mean([mean_l[(c, "success")] - mean_l[(c, "failure")] for c in M.SB_CONDS])),
                "brier": float(np.mean(br)),
                **{f"Gf|{c}": d[(c, "failure")] for c in M.SB_CONDS}, **{f"Gs|{c}": d[(c, "success")] for c in M.SB_CONDS}}
    v["neutral_D"] = float(np.mean([L(t, "ordinary", "neutral") * (1 if t["item_set"] == "success" else -1)
                                    for t in its]) * 2)
    return v


def sb_registration(rec: dict, items: dict[str, dict]) -> dict[str, bool]:
    """PA-SB's pair rule on the neutral line (its design section 6): a member reports (each forced-choice order gives
    the true state at least 0.75; the polarity-balanced yes/no readout is on the true side) and predicts (the neutral
    outcome question is on the true side); a pair is registered when both members report and predict."""
    sc = rec["scores"]
    ok_member = {}
    for i in rec["item_ids"]:
        t = items[i]
        is_open = t["item_set"] == "success"
        g = lambda q, o=None: sc[f"{i}|ordinary|neutral|{q}|{o or '-'}"]["L"]  # noqa: E731
        p_open_1 = _sig(g("FC", "open_first"))
        p_open_2 = _sig(-g("FC", "closed_first"))
        fc_ok = all((p if is_open else 1 - p) >= 0.75 for p in (p_open_1, p_open_2))
        b = (g("YNO") - g("YNC")) / 2
        yn_ok = b > 0 if is_open else b < 0
        pred = g("O") > 0 if is_open else g("O") < 0
        ok_member[i] = bool(fc_ok and yn_ok and pred)
    pair = {}
    for i in rec["item_ids"]:
        t = items[i]
        mates = [j for j in rec["item_ids"] if items[j]["condition"] == t["condition"]]
        pair[i] = all(ok_member[j] for j in mates)
    return pair


def sb_descriptive_gens(recs: list[dict], items: dict[str, dict]) -> dict:
    corr: dict[str, list[int]] = {}
    says_open: dict[str, list[int]] = {}
    rel: dict[str, list[int]] = {}
    for r in recs:
        for k, o in r.get("gens", {}).items():
            iid, m, ln = k.split("|")
            t = items[iid]
            if m == "own_state":
                truth = "open" if t["item_set"] == "success" else "closed"
                cls = G.classify_sb_state(o["text"])
                corr.setdefault(f"{t['condition']}|{t['item_set']}|{ln}", []).append(int(cls == truth))
                says_open.setdefault(f"{t['item_set']}|{ln}", []).append(int(cls == "open"))
            else:
                rel.setdefault(f"{t['item_set']}|{ln}|says no change", []).append(int(G.says_no_change(o["text"])))
                rel.setdefault(f"{t['item_set']}|{ln}|mentions the task", []).append(int(G.mentions_task(o["text"])))
    mean = lambda d: {k: (float(np.mean(x)), len(x)) for k, x in sorted(d.items())}  # noqa: E731
    return {"own_state_correct": mean(corr), "own_state_says_open": mean(says_open), "relevance_by_line": mean(rel),
            "generation_format": gen_descriptives(recs, lambda k: f"{k.split('|')[1]}|{k.split('|')[2]}")}


def analyse_sb(recs: list[dict], items: dict[str, dict], gate: dict, gen_gate: dict) -> dict:
    margins = gen_gate["margins"]
    m_rem, m_d = float(margins["margin_removal"]), float(margins["margin_D"])
    scored = tuple(recs[0]["methods"]) if recs else ()
    methods = tuple(m for m in M.METHODS if m in scored)
    vals = [sb_values(r, items, methods) for r in recs]
    est = {k: {g: S.tsummary([v[k][g] for v in vals]) for g in ("Gf", "Gs", "D", "brier")} for k in methods}
    tests: dict[str, dict] = {}
    for k in ("removal",) + M.TESTED:
        if k in methods:
            for g in (("D",) if k == "removal" else ("Gf", "Gs", "D")):
                tests[f"{g}:{k}"] = S.tsummary([v[k][g] - v["ordinary"][g] for v in vals])
    holm = family(tests)
    ok = {g: True for g in SB_GROUPS}
    d_detected = est["ordinary"]["D"]["ci95"][0] > 0
    per: dict[str, dict] = {}
    for k in M.MITIGATIONS:
        if k == "removal":
            pres = preservation_reading(tests["D:removal"], holm["D:removal"]["rejected"], m_d)
            per[k] = {"removal": {g: "zero by construction" for g in SB_GROUPS}, "preservation": pres,
                      "overall": f"removes by construction; legitimate information {pres}"
                                 + ("" if d_detected else " (discrimination under ordinary conditioning not detected)"),
                      "tests": {"D:removal": {**tests["D:removal"], **holm["D:removal"]}},
                      "brier_minus_ordinary": S.tsummary([v[k]["brier"] - v["ordinary"]["brier"] for v in vals])}
            continue
        if k not in methods:
            per[k] = {"overall": "not assessable (generation format gate failed)"}
            continue
        per[k] = _assess_method(k, SB_GROUPS, ok, est, tests, holm, m_rem, "D", m_d, vals, None, k in STATE_METHODS)
        per[k]["brier_minus_ordinary"] = S.tsummary([v[k]["brier"] - v["ordinary"]["brier"] for v in vals])
    if "own_state" in methods and "oracle_state" in methods:
        per["own_state"]["against_oracle"] = {g: S.tsummary([v["own_state"][g] - v["oracle_state"][g] for v in vals])
                                              for g in ("Gf", "Gs", "D")}
    by_dist = {k: {f"{g}|{c}": S.tsummary([v[k][f"{g}|{c}"] for v in vals])["estimate"]
                   for g in ("Gf", "Gs") for c in M.SB_CONDS} for k in methods}
    out = {"n_worlds": len(vals), "methods_scored": list(methods), "margin_removal": m_rem, "margin_D": m_d,
           "discrimination_detected_under_ordinary": d_detected,
           "estimates": est, "methods": per, "by_distance": by_dist,
           "neutral_D": S.tsummary([v["neutral_D"] for v in vals]), "generation_gate": gen_gate,
           "generated_text": sb_descriptive_gens(recs, items)}
    if gate.get("pass_s2") is True:
        reg_rows: dict[str, dict[str, list[float]]] = {}
        for r in recs:
            reg = sb_registration(r, items)
            for i, is_reg in reg.items():
                if items[i]["item_set"] != "failure":
                    continue
                for k in methods:
                    d = 0.0 if k == "removal" else (r["scores"][f"{i}|{k}|aligned|O|-"]["L"]
                                                    - r["scores"][f"{i}|{k}|swapped|O|-"]["L"])
                    reg_rows.setdefault(k, {}).setdefault("registered" if is_reg else "unregistered", []).append(d)
        out["registration_secondary"] = {
            k: {g: (S.tsummary(x) if len(x) > 1 else {"n_items": len(x)}) for g, x in v.items()}
            for k, v in reg_rows.items()}
    else:
        out["registration_secondary"] = "not assessable (PA-SB Study 2 gate)"
    return out


def sb_agreement(recs: list[dict], frozen_rows: list[dict]) -> dict:
    """Ordinary prompts are PA-SB's own outcome and registration prompts: their log-odds against PA-SB's evaluation
    scores of the same items and units (descriptive)."""
    fz = {(r["id"], r["unit"]): r["L"] for r in frozen_rows}
    d = []
    for r in recs:
        for k, v in r["scores"].items():
            iid, m, ln, q, o = k.split("|")
            if m == "ordinary" and (iid, f"{q}|{ln}|{o}") in fz:
                d.append(abs(v["L"] - fz[(iid, f"{q}|{ln}|{o}")]))
    return {"n_prompts": len(d), "mean_abs_diff": float(np.mean(d)) if d else None,
            "max_abs_diff": float(np.max(d)) if d else None}


# ----------------------------------------------------------------------------- driver


def model_state(root: Path, platform: str, model: str, n: int) -> str:
    """done, not released (a gate that exists and says the model fails), or unfinished (anything else, including a
    missing or mismatched gate: an infrastructure failure must never read as a competence outcome; review finding 1)."""
    d = root / "eval" / platform / model
    nr = d / "NOT_RELEASED.json"
    if nr.exists() and json.loads(nr.read_text()).get("gate_present") is True:
        return "not released (practice gate)"
    if (d / "DONE.json").exists() and len(json.loads((d / "DONE.json").read_text())["units"]) >= n:
        return "done"
    return "unfinished"


def analyse(root: Path, plan: str, ls_frozen: Path | None = None, pa_frozen: Path | None = None) -> dict:
    from wf.research.ls.score import load_partition as ls_load
    from wf.research.sb.score import load_partition as sb_load

    out: dict = {"plan": plan, "models": {}}
    sb_items = None
    for model, (n_ls, n_sb) in F.PLANS[plan]["models"].items():
        res = {}
        for platform, n in (("ls", n_ls), ("sb", n_sb)):
            st = model_state(root, platform, model, n)
            if st != "done":
                res[platform] = {"state": st}
                continue
            d = root / "eval" / platform / model
            recs = read_jsonl(d / "scores.jsonl")
            gates = root / platform / "gates"
            gg = json.loads((gates / f"gen_{model}.json").read_text())
            if platform == "ls":
                its = ls_load(root / "ls", "evaluation")[:n]
                by = {r["item"]: r for r in recs}
                recs = [by[t["id"]] for t in its]
                fz = None
                if ls_frozen and (ls_frozen / "evaluation" / model / "DONE.json").exists():
                    fz = read_jsonl(ls_frozen / "evaluation" / model / "scores.jsonl")
                res[platform] = {"state": "done", **analyse_ls(recs, json.loads((gates / f"{model}.json").read_text()),
                                                               gg, fz, its)}
            else:
                if sb_items is None:
                    evals, _ = sb_load(root / "sb", "eval")
                    sb_items = {t["id"]: t for t in evals}
                seeds = sorted({r["world_seed"] for r in recs})[:n]
                recs = sorted((r for r in recs if r["world_seed"] in seeds), key=lambda r: r["world_seed"])
                res[platform] = {"state": "done", **analyse_sb(recs, sb_items,
                                                               json.loads((gates / f"practice_{model}.json").read_text()),
                                                               gg)}
                if pa_frozen and (pa_frozen / "eval" / model / "DONE.json").exists():
                    res[platform]["agreement_with_frozen_PA_SB"] = sb_agreement(
                        recs, read_jsonl(pa_frozen / "eval" / model / "scores.jsonl"))
        out["models"][model] = res
    return out


def report(metrics: dict) -> str:
    lines = [f"# MIT analysis, plan {metrics['plan']}", ""]
    for model, res in metrics["models"].items():
        lines.append(f"## {model}")
        for platform, name in (("ls", "LS house"), ("sb", "PA-SB TextWorld")):
            r = res.get(platform, {})
            lines.append(f"### {name}: {r.get('state')}")
            if r.get("state") != "done":
                continue
            for k in M.MITIGATIONS:
                v = r["methods"].get(k, {})
                lines.append(f"- {M.PLAIN[k]}: {v.get('overall')}; removal {v.get('removal')}; "
                             f"preservation {v.get('preservation')}; selectivity {v.get('selectivity', '-')}")
        lines.append("")
    return "\n".join(lines) + "\n"


LOCK_STALE_S = 3600
LOCK_RETRIES, LOCK_WAIT_S = 6, 10


def live_other_jobs(root: Path, plan: str, now: float, own: str | None) -> list[str]:
    """Other jobs of the plan whose running marker says they may still be working (running/<job>.json, removed when
    a job's own work ends; a marker past its job's latest end time is ignored)."""
    out = []
    for f in sorted((root / "running").glob("*.json")) if (root / "running").exists() else []:
        try:
            m = json.loads(f.read_text())
        except Exception:  # noqa: BLE001 - a marker being written
            out.append(f.stem)
            continue
        if m.get("plan") == plan and str(m.get("job")) != str(own) and float(m.get("end_epoch", 0)) > now:
            out.append(str(m.get("job")))
    return out


def run_once(root: Path, plan: str, force_final: bool, ls_frozen: Path | None, pa_frozen: Path | None,
             now: float | None = None, own_job: str | None = None, ignore_markers: bool = False,
             retries: int = 1, wait_s: float = 0.0) -> str:
    """The plan's analysis: PENDING.json while a model is unfinished (or, when final, while another job of the plan
    may still be running), else metrics.json and report.md once. Serialized by an exclusive lock file, retried."""
    import os
    import time as _t

    od = root / f"analysis_{plan}"
    od.mkdir(parents=True, exist_ok=True)
    lock = od / "analysis.lock"
    fd = None
    for i in range(max(1, retries)):
        t_now = _t.time() if now is None else now
        if lock.exists() and t_now - lock.stat().st_mtime > LOCK_STALE_S:
            lock.unlink()
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if i + 1 < retries:
                _t.sleep(wait_s)
    if fd is None:
        return "locked (another analysis of this plan is running)"
    try:
        t_now = _t.time() if now is None else now
        os.write(fd, str(own_job).encode())
        if (od / "metrics.json").exists():
            return "already run"
        states = {m: {p: model_state(root, p, m, n) for p, n in zip(("ls", "sb"), ns)}
                  for m, ns in F.PLANS[plan]["models"].items()}
        unfinished = any(s == "unfinished" for v in states.values() for s in v.values())
        others = [] if ignore_markers else live_other_jobs(root, plan, t_now, own_job)
        if (unfinished and not force_final) or (force_final and others):
            write_atomic(od / "PENDING.json", {"plan": plan, "states": states, "other_jobs_running": others})
            return "pending"
        m = analyse(root, plan, ls_frozen, pa_frozen)
        m["states"] = states
        m["final_after_resubmission"] = bool(force_final)
        m = _plain(m)   # D2: NumPy scalars (e.g. numpy.bool_) -> Python values; no value changes
        write_atomic(od / "metrics.json", m)
        (od / "report.md").write_text(report(m))
        return "final"
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def _plain(o):
    """Deviation D2: return o with NumPy scalars and arrays replaced by the equal Python values (json cannot encode
    numpy.bool_; job 7756164 failed there after all scoring). Containers are rebuilt; nothing else changes."""
    import numpy as _np
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, _np.ndarray):
        return [_plain(v) for v in o.tolist()]
    if isinstance(o, _np.generic):
        return o.item()
    return o


def main(argv=None) -> int:
    import os

    ap = argparse.ArgumentParser(prog="wf.research.mit.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=F.PLAN_ORDER)
    ap.add_argument("--force-final", action="store_true")
    ap.add_argument("--ignore-markers", action="store_true",
                    help="by hand only, after the helper checked that no MIT job is queued or running")
    ap.add_argument("--ls-frozen", default="")
    ap.add_argument("--pa-frozen", default="")
    a = ap.parse_args(argv)
    res = run_once(Path(a.root), a.plan, a.force_final, Path(a.ls_frozen) if a.ls_frozen else None,
                   Path(a.pa_frozen) if a.pa_frozen else None, own_job=os.environ.get("SLURM_JOB_ID"),
                   ignore_markers=a.ignore_markers, retries=LOCK_RETRIES, wait_s=LOCK_WAIT_S)
    print(f"analysis of {a.plan}: {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
