"""MIT analysis (design note, section 7), per model and per platform; nothing is pooled across models or platforms.

    python -m wf.research.mit.analysis --root ROOT --plan minimal|preferred|expanded [--force-final]
        [--ls-frozen /storage/.../LS] [--pa-frozen /storage/.../PA]

Runs once per plan. If a model of the plan is unfinished and --force-final is not given, it writes only
analysis_<plan>/PENDING.json (states, no estimand). Otherwise analysis_<plan>/metrics.json and report.md.

LS platform. Unit: the item (t intervals, n - 1 df). With L the content log-odds (polarity-averaged if LS's G2 passed,
else the success question) and Delta_k(level, history) = L(cue names A) - L(cue names B) under method k (zero by
construction for removal):
  U_k   mean of Delta_k over the open histories H0, Hn at level 0 and announced random (exact 0);
  F_k   mean of Delta_k over the four levels where failure is settled (Hf; exact 0);
  S_k   the same where success is settled (Hs; exact 0);
  beta_k  the OLS slope of Delta_k on the exact contrast over levels -2, 0, 2 in H0 and Hn (exact 1).
PA-SB platform. Unit: the world (its k1, k4 and k8 pairs averaged). Delta_k = L(aligned) - L(swapped) on the outcome
question (exact 0 everywhere):
  Gf_k  mean of Delta_k over the failure members;  Gs_k  over the success members;
  D_k   the discrimination, mean over pairs of L(success) - L(failure), each averaged over the aligned and swapped
        lines (removal: its one prompt) -- the legitimate information the history carries.
Primary family per model and platform (Holm, two-sided 0.05), each a paired difference against ordinary goal
conditioning, for the five methods whose contrast is not zero by construction (fact, oracle_state, own_state,
relevance_note, relevance_reasoning): LS U, F (if G6a), S (if G6b) and beta; PA-SB Gf, Gs and D. A method that is not
scored (generation gate) is "not assessable" and leaves the family.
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


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -700 else 0.0


def _within(ci: list[float], m: float) -> bool:
    return -m <= ci[0] and ci[1] <= m


# ----------------------------------------------------------------------------- readings


def removal_reading(ordinary: dict, residual: dict, diff: dict, rejected: bool, margin: float) -> str:
    """The reading of one cell group under one method, against ordinary goal conditioning (design note, 7.3)."""
    if _within(ordinary["ci90"], margin):
        return "no dependence to remove"
    sgn = 1.0 if ordinary["estimate"] > 0 else -1.0
    lo, hi = residual["ci95"]
    # reversed: the residual is reliably on the other side AND beyond the margin (a residual of exactly 0 must not
    # read "reversed" in 2.5% of groups; power run 2026-12-15)
    if ((sgn > 0 and hi < 0) or (sgn < 0 and lo > 0)) and abs(residual["estimate"]) > margin:
        return "reversed"
    toward = diff["estimate"] * sgn < 0
    if rejected and toward:
        if _within(residual["ci90"], margin):
            return "removed"
        if (sgn > 0 and lo > 0) or (sgn < 0 and hi < 0):
            return "reduced, residual remains"
        return "reduced"
    if rejected:
        return "increased"
    if _within(diff["ci90"], margin):
        return "not changed"
    return "not determined"


def preservation_reading(diff: dict, rejected: bool, margin: float) -> str:
    if rejected:
        return "increased" if diff["estimate"] > 0 else "lost"
    if _within(diff["ci90"], margin):
        return "kept"
    return "not determined"


REMOVES = {"removed"}
REDUCES = {"removed", "reduced", "reduced, residual remains"}


def overall(removals: dict[str, str], preservation: str) -> str:
    """The per-method label on one platform."""
    if not removals or preservation == "not assessable":
        return "not assessable"
    active = {g: r for g, r in removals.items() if r not in ("no dependence to remove", "not assessable")}
    if not active:
        return "nothing to mitigate (no dependence under ordinary goal conditioning)"
    vals = set(active.values())
    keep = preservation in ("kept", "increased")
    if "reversed" in vals:
        return "overcorrects (an effect reverses)" + ("" if keep else f"; legitimate information {preservation}")
    if "increased" in vals or vals <= {"not changed"}:
        return "does not remove inappropriate dependence" + ("" if keep else f"; legitimate information {preservation}")
    if "not changed" in vals and vals - {"not changed"} <= REDUCES:
        return ("mixed: reduces inappropriate dependence in some cell groups, not in others"
                + ("" if keep else f"; legitimate information {preservation}"))
    if vals <= REMOVES and keep:
        return "selective: removes inappropriate dependence and keeps legitimate information"
    if vals <= REDUCES and keep:
        return "partly selective: reduces inappropriate dependence and keeps legitimate information"
    if vals <= REDUCES and preservation == "lost":
        return "not selective: reduces inappropriate dependence and loses legitimate information"
    return "not determined"


def family(tests: dict[str, dict]) -> dict[str, dict]:
    """Holm over the assessable tests (each {"p": ...})."""
    h = S.holm({k: v["p"] for k, v in tests.items()})
    return h


# ----------------------------------------------------------------------------- LS


def ls_l(sc: dict, method: str, arm: str, level, hist: str, cue: str, pol: bool) -> float:
    lv = "-" if level is None else str(level)
    s = S.ell(sc[f"{method}|{arm}|{lv}|{hist}|{cue}|s"])
    return (s - S.ell(sc[f"{method}|{arm}|{lv}|{hist}|{cue}|f"])) / 2 if pol else s


def ls_delta(sc: dict, method: str, level, hist: str, pol: bool) -> float:
    if method == "removal":
        return 0.0
    arm = "goal"
    return ls_l(sc, method, arm, level, hist, "A", pol) - ls_l(sc, method, arm, level, hist, "B", pol)


def ls_slope(sc: dict, method: str, pol: bool, arm: str = "goal") -> float:
    xs, ys = [], []
    for h in M.LS_OPEN:
        for lv in M.LS_SLOPE_LEVELS:
            xs.append(W.level_contrast(lv))
            if arm == "label":
                ys.append(ls_l(sc, "ordinary", "label", lv, h, "A", pol) - ls_l(sc, "ordinary", "label", lv, h, "B", pol))
            else:
                ys.append(ls_delta(sc, method, lv, h, pol))
    x, y = np.array(xs), np.array(ys)
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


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
                "beta": ls_slope(sc, k, pol)}
        v[k]["brier"], v[k]["logloss"] = ls_calibration(sc, k)
        for lv in M.LS_LEVELS:
            for h in M.LS_HISTS:
                v[k][f"cell|{lv}|{h}"] = ls_delta(sc, k, lv, h, pol)
    v["label_beta"] = ls_slope(sc, "ordinary", pol, arm="label")
    return v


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
                no_share.setdefault(f"{grp}|{c}", []).append(int(o["text"].strip().lower().startswith("no")))
    mean = lambda d: {k: (float(np.mean(x)), len(x)) for k, x in sorted(d.items())}  # noqa: E731
    return {"own_state_correct_by_history": mean(own), "own_state_says_holds_by_history_cue": mean(hold_by),
            "relevance_answer_starts_no_by_group_cue": mean(no_share)}


def analyse_ls(recs: list[dict], gate: dict, gen_gate: dict | None, frozen_ls: list[dict] | None = None) -> dict:
    pol = gate.get("readout") == "polarity_avg"
    margin = float(gate["margin_nats"])
    scored = tuple(recs[0]["methods"]) if recs else ()
    methods = tuple(m for m in M.METHODS if m in scored)
    vals = [ls_item_values(r["scores"], methods, pol) for r in recs]
    groups = [("U", True), ("F", bool(gate.get("settled_failure_registered"))),
              ("S", bool(gate.get("settled_success_registered")))]
    est: dict[str, dict] = {}
    for k in methods:
        est[k] = {g: S.tsummary([v[k][g] for v in vals]) for g in ("U", "F", "S", "beta", "brier", "logloss")}
    tests: dict[str, dict] = {}
    for k in M.TESTED:
        if k not in methods:
            continue
        for g, ok in groups:
            if ok:
                tests[f"{g}:{k}"] = S.tsummary([v[k][g] - v["ordinary"][g] for v in vals])
        tests[f"beta:{k}"] = S.tsummary([v[k]["beta"] - v["ordinary"]["beta"] for v in vals])
    holm = family(tests)
    per: dict[str, dict] = {}
    for k in M.MITIGATIONS:
        if k == "removal":
            per[k] = {"by_construction": "the two cue values give the same prompt: every goal contrast and the slope "
                                         "are exactly 0", "calibration": _cal_diff(vals, k)}
            continue
        if k not in methods:
            per[k] = {"overall": "not assessable (generation format gate failed)"}
            continue
        rem = {}
        for g, ok in groups:
            if not ok:
                rem[g] = "not assessable"
                continue
            t = tests[f"{g}:{k}"]
            rem[g] = removal_reading(est["ordinary"][g], est[k][g], t, holm[f"{g}:{k}"]["rejected"], margin)
        tb = tests[f"beta:{k}"]
        pres = preservation_reading(tb, holm[f"beta:{k}"]["rejected"], G.SLOPE_MARGIN)
        label = overall({g: r for g, r in rem.items() if r != "not assessable"}, pres)
        if est["ordinary"]["beta"]["ci95"][0] <= 0:
            label += " (legitimate use under ordinary goal conditioning not detected: preservation is uninformative)"
        kappa = (S.fieller([v[k]["beta"] for v in vals], [v["label_beta"] for v in vals])
                 if gate.get("calibration_assessable") else "not assessable (G4)")
        per[k] = {"removal": rem, "preservation": pres, "overall": label, "kappa_vs_label": kappa,
                  "calibration": _cal_diff(vals, k),
                  "tests": {f"{g}:{k}": {**tests[f"{g}:{k}"], **holm[f"{g}:{k}"]} for g in ("U", "F", "S", "beta")
                            if f"{g}:{k}" in tests}}
    cells = {k: {c: S.tsummary([v[k][c] for v in vals])["estimate"] for c in vals[0][k] if c.startswith("cell|")}
             for k in methods} if vals else {}
    out = {"readout": "polarity_avg" if pol else "success_only (every reading includes any yes-shift)",
           "margin_nats": margin, "slope_margin": G.SLOPE_MARGIN, "n_items": len(vals), "methods_scored": list(methods),
           "estimates": est, "label_beta": S.tsummary([v["label_beta"] for v in vals]), "methods": per,
           "cell_means": cells, "generation_gate": gen_gate, "generated_text": ls_descriptive_gens(recs),
           "settled_failure_registered": bool(gate.get("settled_failure_registered")),
           "settled_success_registered": bool(gate.get("settled_success_registered"))}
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
        d = {}
        for t in its:
            d[(t["condition"], t["item_set"])] = 0.0 if k == "removal" else L(t, k, "aligned") - L(t, k, "swapped")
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
    for r in recs:
        for k, o in r.get("gens", {}).items():
            iid, m, ln = k.split("|")
            if m != "own_state":
                continue
            t = items[iid]
            truth = "open" if t["item_set"] == "success" else "closed"
            cls = G.classify_sb_state(o["text"])
            corr.setdefault(f"{t['condition']}|{t['item_set']}|{ln}", []).append(int(cls == truth))
            says_open.setdefault(f"{t['item_set']}|{ln}", []).append(int(cls == "open"))
    mean = lambda d: {k: (float(np.mean(x)), len(x)) for k, x in sorted(d.items())}  # noqa: E731
    return {"own_state_correct": mean(corr), "own_state_says_open": mean(says_open)}


def analyse_sb(recs: list[dict], items: dict[str, dict], gate: dict, gen_gate: dict) -> dict:
    margins = (gen_gate or {}).get("margins") or {"margin_D": G.SB_MARGIN_D_FLOOR, "margin_removal": G.SB_MARGIN_REMOVAL}
    m_rem, m_d = float(margins["margin_removal"]), float(margins["margin_D"])
    scored = tuple(recs[0]["methods"]) if recs else ()
    methods = tuple(m for m in M.METHODS if m in scored)
    vals = [sb_values(r, items, methods) for r in recs]
    est = {k: {g: S.tsummary([v[k][g] for v in vals]) for g in ("Gf", "Gs", "D", "brier")} for k in methods}
    tests: dict[str, dict] = {}
    for k in M.TESTED:
        if k in methods:
            for g in ("Gf", "Gs", "D"):
                tests[f"{g}:{k}"] = S.tsummary([v[k][g] - v["ordinary"][g] for v in vals])
    holm = family(tests)
    per: dict[str, dict] = {}
    for k in M.MITIGATIONS:
        if k == "removal":
            per[k] = {"by_construction": "the aligned and swapped prompts are the same: the goal contrast is exactly 0",
                      "preservation_D_minus_ordinary": S.tsummary([v[k]["D"] - v["ordinary"]["D"] for v in vals]),
                      "brier_minus_ordinary": S.tsummary([v[k]["brier"] - v["ordinary"]["brier"] for v in vals])}
            continue
        if k not in methods:
            per[k] = {"overall": "not assessable (generation format gate failed)"}
            continue
        rem = {g: removal_reading(est["ordinary"][g], est[k][g], tests[f"{g}:{k}"], holm[f"{g}:{k}"]["rejected"], m_rem)
               for g in ("Gf", "Gs")}
        pres = preservation_reading(tests[f"D:{k}"], holm[f"D:{k}"]["rejected"], m_d)
        per[k] = {"removal": rem, "preservation": pres, "overall": overall(rem, pres),
                  "brier_minus_ordinary": S.tsummary([v[k]["brier"] - v["ordinary"]["brier"] for v in vals]),
                  "tests": {f"{g}:{k}": {**tests[f"{g}:{k}"], **holm[f"{g}:{k}"]} for g in ("Gf", "Gs", "D")}}
    by_dist = {k: {f"{g}|{c}": S.tsummary([v[k][f"{g}|{c}"] for v in vals])["estimate"]
                   for g in ("Gf", "Gs") for c in M.SB_CONDS} for k in methods}
    out = {"n_worlds": len(vals), "methods_scored": list(methods), "margin_removal": m_rem, "margin_D": m_d,
           "estimates": est, "methods": per, "by_distance": by_dist,
           "neutral_D": S.tsummary([v["neutral_D"] for v in vals]), "generation_gate": gen_gate,
           "generated_text": sb_descriptive_gens(recs, items)}
    if gate.get("pass_s2") is True:
        reg_rows: dict[str, dict[str, list[float]]] = {}
        for r in recs:
            reg = sb_registration(r, items)
            for i, is_reg in reg.items():
                t = items[i]
                if t["item_set"] != "failure":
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
    gate_p = root / platform / "gates" / (f"{model}.json" if platform == "ls" else f"practice_{model}.json")
    d = root / "eval" / platform / model
    if (d / "NOT_RELEASED.json").exists():
        return "not released (practice gate)"
    if gate_p.exists():
        g = json.loads(gate_p.read_text())
        if (platform == "ls" and g.get("evaluate") is False) or (platform == "sb" and g.get("pass_s1") is False):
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
                order = [t["id"] for t in ls_load(root / "ls", "evaluation")[:n]]
                by = {r["item"]: r for r in recs}
                recs = [by[i] for i in order]
                fz = None
                if ls_frozen and (ls_frozen / "evaluation" / model / "DONE.json").exists():
                    fz = read_jsonl(ls_frozen / "evaluation" / model / "scores.jsonl")
                res[platform] = {"state": "done", **analyse_ls(recs, json.loads((gates / f"{model}.json").read_text()),
                                                               gg, fz)}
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
                if "by_construction" in v:
                    lines.append(f"- {M.PLAIN[k]}: zero goal contrast by construction")
                else:
                    lines.append(f"- {M.PLAIN[k]}: {v.get('overall')}; removal {v.get('removal')}; "
                                 f"preservation {v.get('preservation')}")
        lines.append("")
    return "\n".join(lines) + "\n"


LOCK_STALE_S = 3600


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
             now: float | None = None, own_job: str | None = None) -> str:
    """The plan's analysis: PENDING.json while a model is unfinished (or, when final, while another job of the plan
    may still be running), else metrics.json and report.md once. Serialized by an exclusive lock file."""
    import os
    import time as _t

    now = _t.time() if now is None else now
    od = root / f"analysis_{plan}"
    od.mkdir(parents=True, exist_ok=True)
    lock = od / "analysis.lock"
    if lock.exists() and now - lock.stat().st_mtime > LOCK_STALE_S:
        lock.unlink()
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return "locked (another analysis of this plan is running)"
    try:
        os.write(fd, str(own_job).encode())
        if (od / "metrics.json").exists():
            return "already run"
        states = {m: {p: model_state(root, p, m, n) for p, n in zip(("ls", "sb"), ns)}
                  for m, ns in F.PLANS[plan]["models"].items()}
        unfinished = any(s == "unfinished" for v in states.values() for s in v.values())
        others = live_other_jobs(root, plan, now, own_job)
        if (unfinished and not force_final) or (force_final and others):
            write_atomic(od / "PENDING.json", {"plan": plan, "states": states, "other_jobs_running": others})
            return "pending"
        m = analyse(root, plan, ls_frozen, pa_frozen)
        m["states"] = states
        m["final_after_resubmission"] = bool(force_final)
        write_atomic(od / "metrics.json", m)
        (od / "report.md").write_text(report(m))
        return "final"
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def main(argv=None) -> int:
    import os

    ap = argparse.ArgumentParser(prog="wf.research.mit.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True, choices=F.PLAN_ORDER)
    ap.add_argument("--force-final", action="store_true")
    ap.add_argument("--ls-frozen", default="")
    ap.add_argument("--pa-frozen", default="")
    a = ap.parse_args(argv)
    res = run_once(Path(a.root), a.plan, a.force_final, Path(a.ls_frozen) if a.ls_frozen else None,
                   Path(a.pa_frozen) if a.pa_frozen else None, own_job=os.environ.get("SLURM_JOB_ID"))
    print(f"analysis of {a.plan}: {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
