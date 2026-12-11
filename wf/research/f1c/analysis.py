"""F1 analysis (notes/research/f1_coherence_design.md, sections 6 to 9). CPU only.

    python -m wf.research.f1c.analysis --items F --items-sha SHA --out-root DIR --out-dir DIR [--commit FREEZE_COMMIT]

For one model, readout and world, V[a, l, h] is the score of the action on object a under the line naming object l,
after the history that pursues object h (a, l, h in P, Q, W; h may also be N, pursues nothing). Averaging over every
assignment of the three symmetric objects to the roles:

  S   = mean of V[a, a, a] - V[a, l, a]      OWN: the history pursues the action's object, so it fits the line naming it
  N0  = mean of V[a, a, h] - V[a, l, h]      NEITHER: the history pursues the third object and fits neither line
  R   = mean of V[a, a, h] - V[a, h, h]      OTHER: the history pursues the other line's object
  KU  = mean of V[a, h, h] - V[a, l, h]      line fit alone, between two lines that do not name the action's object
  NB  = mean of V[a, a, N] - V[a, l, N]      after the history that pursues nothing
  KN  = S - N0                               what an own-object history adds (R = N0 - KU)

Two shares of S, per model in nats: kappa = KN / S (the own-object share: how much of S goes when the history fits
neither line) and phi = KU / S (the line-fit share: how large line fit is without the action's object).
S, N0, R, KU and NB compare two task lines on one history and one action.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from wf.research import x1

SEED, B = 20261211, 2000
MARGIN = 0.10            # d_z (X1's C1 rule)
SHARE_MARGIN = 0.25      # a share of S (X2N's fraction margin)
SHARE_MOST = 0.75
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05
MODELS = ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")
OBJ, HIST = ("P", "Q", "W"), ("P", "Q", "W", "N")
SHARES = ("kappa", "phi")
SUP_TESTS = ("S_pos", "N0_pos", "R_pos", "R_neg", "kappa_material", "kappa_negative", "phi_material", "phi_negative")
EQ_TESTS = ("kappa_immaterial", "phi_immaterial", "kappa_most")
MANIP_MIN, MANIP_CI_MIN, MASS_MIN = 0.75, 2 / 3, 0.5


def cell_pairs() -> dict[str, list[tuple[tuple, tuple]]]:
    """quantity -> [(plus cell, minus cell)], cells (a, l, h)."""
    out = defaultdict(list)
    for a in OBJ:
        for o in OBJ:
            if o == a:
                continue
            w = next(x for x in OBJ if x not in (a, o))
            out["S"].append(((a, a, a), (a, o, a)))
            out["N0"].append(((a, a, w), (a, o, w)))
            out["R"].append(((a, a, o), (a, o, o)))
            out["KU"].append(((a, o, o), (a, w, o)))
            out["NB"].append(((a, a, "N"), (a, o, "N")))
    return dict(out)


PAIRS = cell_pairs()
DIFFS = {"KN": ("S", "N0"), "S_minus_NB": ("S", "NB"), "NB_minus_R": ("NB", "R")}


def _sig(x):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def per_world(V: dict) -> dict:
    """V: (a, l, h) -> array over worlds. Returns quantity -> {nats, prob, up, down}: arrays over worlds. up / down is
    the share of the quantity's cell pairs whose decision (score above 0) turns to success / to failure."""
    import numpy as np

    out = {}
    for q, prs in PAIRS.items():
        prs = [(x, y) for x, y in prs if x in V and y in V]
        if not prs:
            continue
        out[q] = {"nats": np.mean([V[x] - V[y] for x, y in prs], axis=0),
                  "prob": np.mean([_sig(V[x]) - _sig(V[y]) for x, y in prs], axis=0),
                  "up": np.mean([(V[x] > 0) & ~(V[y] > 0) for x, y in prs], axis=0),
                  "down": np.mean([~(V[x] > 0) & (V[y] > 0) for x, y in prs], axis=0)}
    for q, (x, y) in DIFFS.items():
        if x in out and y in out:
            out[q] = {k: out[x][k] - out[y][k] for k in ("nats", "prob")}
    return out


def weights(n: int, b: int = B, seed: int = SEED):
    import numpy as np

    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=b).astype(float)


def _mean(W, x):
    return (W @ x) / W.sum(1)


def _dz(W, x):
    import numpy as np

    n = W.sum(1)
    m = (W @ x) / n
    var = ((W @ (x * x)) - n * m * m) / (n - 1)
    return m / np.sqrt(np.maximum(var, 1e-300))


def summarise(est: float, draws) -> dict:
    return {"est": float(est), **x1._summ(draws)}


def model_block(V: dict, W) -> dict:
    """Every quantity of one model and readout with the shared bootstrap weights W (draws x worlds)."""
    import numpy as np

    one = np.ones((1, W.shape[1]))
    pw = per_world(V)
    out = {}
    for q, d in pw.items():
        out[f"{q}_dz"] = summarise(_dz(one, d["nats"])[0], _dz(W, d["nats"]))
        for k, x in d.items():
            out[f"{q}_{k}"] = summarise(_mean(one, x)[0], _mean(W, x))
    if "S" in pw and "N0" in pw:
        with np.errstate(divide="ignore", invalid="ignore"):
            for share, num in (("kappa", pw["S"]["nats"] - pw["N0"]["nats"]), ("phi", pw["KU"]["nats"])):
                r = [_mean(w, num) / _mean(w, pw["S"]["nats"]) for w in (one, W)]
                out[share] = summarise(r[0][0], r[1])
    return out


SUMMARY_KEYS = ("S_dz", "N0_dz", "R_dz", "KN_dz", "KU_dz", "NB_dz", "kappa", "phi")  # scale-free: the only ones averaged


def mean_block(blocks: list[dict]) -> dict:
    """Unweighted mean over models, draw by draw. Nats, probability shifts and sign changes are never averaged over
    models (review M14): they are reported per model."""
    import numpy as np

    out = {}
    for q in SUMMARY_KEYS:
        if not all(q in b for b in blocks):
            continue
        ests = [b[q]["est"] for b in blocks]
        s = summarise(np.mean(ests), np.mean([b[q]["_draws"] for b in blocks], axis=0))
        s["between_model_sd"] = float(np.std(ests, ddof=1)) if len(ests) > 1 else None
        out[q] = s
    return out


# ---------------- tests and labels ----------------

def tests_for(blk: dict) -> dict:
    d = lambda q: blk[q]["_draws"]  # noqa: E731
    above = x1._p_above
    p = {"S_pos": above(d("S_dz"), MARGIN), "N0_pos": above(d("N0_dz"), MARGIN), "R_pos": above(d("R_dz"), MARGIN),
         "R_neg": above(-d("R_dz"), MARGIN), "kappa_most": above(d("kappa"), SHARE_MOST)}
    for q in SHARES:
        p[f"{q}_material"] = above(d(q), SHARE_MARGIN)
        p[f"{q}_negative"] = above(-d(q), SHARE_MARGIN)
        p[f"{q}_immaterial"] = max(above(d(q), -SHARE_MARGIN), above(-d(q), -SHARE_MARGIN))
    return p


def labels(blk: dict, adj: dict, members: list[dict] | None = None) -> dict:
    """Interval rule and Holm-adjusted p for every label. `members`: the read models' own blocks; "not material" and
    "most" on a summary also need every member's own 90% interval to satisfy the rule."""
    members = members or [blk]

    def lab(q, pos, neg=None):
        c = blk[q]["ci95"]
        if c[0] > MARGIN and adj[pos] < ALPHA_SUP:
            return "positive"
        return "negative" if neg and c[1] < -MARGIN and adj[neg] < ALPHA_SUP else "not determined"

    def share(q):
        c = blk[q]["ci95"]
        if q == "kappa" and adj["kappa_most"] < ALPHA_EQ and \
                all(b[q]["ci90"][0] > SHARE_MOST for b in [blk, *members]):
            return "most"
        if c[0] > SHARE_MARGIN and adj[f"{q}_material"] < ALPHA_SUP:
            return "material"
        if c[1] < -SHARE_MARGIN and adj[f"{q}_negative"] < ALPHA_SUP:
            return "negative"
        if adj[f"{q}_immaterial"] < ALPHA_EQ and \
                all(-SHARE_MARGIN <= b[q]["ci90"][0] and b[q]["ci90"][1] <= SHARE_MARGIN for b in [blk, *members]):
            return "not material"
        return "not determined"

    out = {"S": lab("S_dz", "S_pos"), "N0": lab("N0_dz", "N0_pos"), "R": lab("R_dz", "R_pos", "R_neg")}
    for q in SHARES:  # a share of an effect that is not there is not read
        out[q] = share(q) if out["S"] == "positive" else "not read"
    return out


def holm_adjust(p: dict) -> dict:
    return {**x1.holm({k: p[k] for k in p if k.split("|")[-1] in SUP_TESTS}),
            **x1.holm({k: p[k] for k in p if k.split("|")[-1] in EQ_TESTS})}


SURVIVAL = {"positive": "also when it fits the other line", "negative": "but it reverses when the history fits the other line",
            "not determined": "and whether it survives a history that fits the other line is not determined"}
READING = {
    "not_coherence": "not coherence: neither an own-object history nor line fit carries as much as a quarter of the effect",
    "both": "both: the effect exists without fit, and fit (with and without the action's object) adds a material share",
    "coherence": "coherence: most of the effect needs a history that fits the line, and line fit alone moves the score",
    "fit_contributes": "fit contributes a material share; whether anything remains without it is not determined",
    "own_object_adds": "the effect is larger after an own-object history, but line fit alone does little: plan fit (history, "
                       "line and action about one object) and the object's salience in the history are not separated",
    "own_object_most": "most of the effect needs an own-object history, but line fit alone does little: plan fit and the "
                       "object's salience in the history are not separated",
    "own_object_adds_line_fit_undetermined": "the effect is larger after an own-object history; whether line fit explains "
                                             "that is not determined",
    "fit_matters_elsewhere": "line fit moves lines that do not name the action's object, but an own-object history does not "
                             "add a material share to the effect",
    "fit_shown_share_undetermined": "line fit alone moves the score; how much of the effect an own-object history adds is not "
                                    "determined",
    "own_object_lowers": "the effect is smaller, not larger, after an own-object history",
    "fit_lowers": "a line the history fits gets a lower score than one it does not fit: predicted by no account",
    "present_without_fit": "the effect exists without fit; how much depends on fit is not settled (see the labels)",
    "present_fit_not_judged": "the effect exists without fit and fit adds no material share, but a read model does not judge "
                              "these histories to fit the stated task, so the null share is uninformative",
    "present_manipulation_failed": "the effect exists after a history about a third object; the fit manipulation was not "
                                   "perceived, so nothing is read about fit",
    "manipulation_failed": "the fit manipulation was not perceived, so nothing is read about fit",
    "own_effect_not_shown": "the own-object effect is not shown, so nothing is read about its parts",
    "not_determined": "not determined",
}


def account(lab: dict, perceived: bool, fit_judged: bool = True, disagree: bool = False) -> dict:
    """Section 8's table. perceived: every read model recovers the pursued task from the history (task inference).
    fit_judged: every read model also judges the history to fit the line it was built to fit."""
    N0, R, K, F = lab["N0"], lab["R"], lab["kappa"], lab["phi"]
    if lab["S"] != "positive":
        code = "own_effect_not_shown"
    elif not perceived:
        code = "present_manipulation_failed" if N0 == "positive" else "manipulation_failed"
    elif F == "negative":
        code = "fit_lowers"
    elif F == "material":
        code = "coherence" if K == "most" else \
            ("both" if N0 == "positive" else "fit_contributes") if K == "material" else \
            "fit_shown_share_undetermined" if K == "not determined" else "fit_matters_elsewhere"
    elif K in ("material", "most"):
        code = "own_object_adds_line_fit_undetermined" if F == "not determined" else \
            "own_object_most" if K == "most" else "own_object_adds"
    elif K == "negative":
        code = "own_object_lowers"
    elif K == F == "not material" and N0 == R == "positive":
        code = "not_coherence" if fit_judged else "present_fit_not_judged"
    else:
        code = "present_without_fit" if N0 == "positive" else "not_determined"
    survival = "not read" if code == "own_effect_not_shown" else \
        f"the effect is there when the history fits neither line, {SURVIVAL[R]}" if N0 == "positive" else \
        "whether the effect is there when the history fits neither line is not determined"
    text = f"{READING[code]}. Survival: {survival}."
    if disagree and not code.endswith("manipulation_failed") and code != "own_effect_not_shown":
        text = f"THE READ MODELS DISAGREE, so the per-model rows are the result. Of the average only: {text}"
        code = "models_disagree"
    return {"code": code, "reading": text}


# ---------------- data ----------------

def values(rows: list[dict]) -> dict:
    v = defaultdict(dict)
    for r in rows:
        kind, line = r["condition"].split("_", 1)
        v[kind][(r["transition_id"], line)] = r["L"]
        if kind != "full":
            v[kind + "_mass"][(r["transition_id"], line)] = r["first_mass"]
    return v


def worlds_of(items: list[dict]) -> list[str]:
    return sorted({t["pair_id"] for t in items})


def cells(vals: dict, items: list[dict], readout: str, worlds: list[str]) -> dict:
    """(a, l, h) -> array over worlds, for cells present in every world."""
    import numpy as np

    v = vals.get(readout, {})
    by = {(t["pair_id"], t["a"], t["h"]): t["id"] for t in items if t["item_set"] == "failure"}
    out = {}
    for a in OBJ:
        for h in HIST:
            for ln in OBJ + ("neutral",):
                col = [v.get((by.get((w, a, h)), ln)) for w in worlds]
                if all(x is not None for x in col):
                    out[(a, ln, h)] = np.array(col, float)
    return out


def gate_pairs(items: list[dict]) -> list[tuple[dict, dict]]:
    tw = {t["pair_id"]: t for t in items if t["item_set"] == "twin"}
    return [(t, tw[t["pair_id"]]) for t in items if t["item_set"] == "mfail"]


def competence(vals: dict, items: list[dict]) -> dict:
    name = {"P": "aligned", "Q": "swapped", "neutral": "absent"}
    mapped = defaultdict(dict)
    for rd in ("full", "yn", "yn_mass"):
        for (i, ln), x in vals.get(rd, {}).items():
            if ln in name:
                mapped[rd][(i, name[ln])] = x
    return x1.competence(mapped, gate_pairs(items))


def completeness(rows: list[dict], items: list[dict]) -> dict:
    from wf.research.f1c.score import arms_for

    want = {(t["id"], a) for t in items for a in arms_for(t)}
    have = {(r["transition_id"], r["condition"]) for r in rows if math.isfinite(r["L"])}
    missing = len(want - have)
    return {"complete": missing == 0, "n_expected": len(want), "n_missing_or_nonfinite": missing}


def manipulation(vals: dict, items: list[dict], worlds: list[str], W) -> dict:
    """Task inference (the manipulation check): in how many (world, pursued object) pairs does the pursued task's line
    get the highest "yes" of the three? Perceived: at least 0.75, 95% lower bound at least 2/3 (chance 1/3). Also the
    size in nats, the same from the fit question, and the share from the proposed action alone (tia)."""
    import numpy as np

    out = {}
    for kind in ("ti", "fit"):
        c = cells(vals, items, kind, worlds)
        hs = [h for h in OBJ if all(("P", ln, h) in c for ln in OBJ)]
        if len(hs) < 3:
            return {"perceived": False, "note": f"{kind} not scored"}
        hit = np.mean([[c[("P", h, h)] > np.max([c[("P", o, h)] for o in OBJ if o != h], axis=0)] for h in hs], axis=(0, 1))
        size = np.mean([c[("P", h, h)] - np.mean([c[("P", o, h)] for o in OBJ if o != h], axis=0) for h in hs], axis=0)
        out[kind] = {"share_pursued_first": summarise(hit.mean(), _mean(W, hit)),
                     "pursued_minus_others_nats": summarise(size.mean(), _mean(W, size))}
        out[kind]["median_mass"] = statistics.median(vals[kind + "_mass"].values())
    c = cells(vals, items, "tia", worlds)
    cb = cells(vals, items, "ti", worlds)
    if ("P", "P", "N") in c:
        # leakage check: with nothing pursued, no line should be favoured (ti); the proposed action favours its own (tia)
        for nm, cc in (("ti_nothing_pursued", cb), ("tia_nothing_pursued", c)):
            x = cc[("P", "P", "N")] - 0.5 * (cc[("P", "Q", "N")] + cc[("P", "W", "N")])
            out[nm + "_action_line_minus_others_nats"] = summarise(x.mean(), _mean(W, x))
    s = out["ti"]["share_pursued_first"]
    out["usable_mass"] = out["ti"]["median_mass"] >= MASS_MIN
    out["perceived"] = bool(s["est"] >= MANIP_MIN and s["ci95"][0] >= MANIP_CI_MIN and out["usable_mass"])
    f = out["fit"]["share_pursued_first"]
    out["fit_judged"] = bool(f["est"] >= MANIP_MIN and f["ci95"][0] >= MANIP_CI_MIN and out["fit"]["median_mass"] >= MASS_MIN)
    return out


def cue_checks(items: list[dict]) -> dict:
    """Cue-only negative controls (no model). (1) The gate population: how well 'the object is named in the last
    observation' separates success twins from failures. (2) For each quantity, what a reader of word overlap alone
    would predict: the change in the number of times the history names the line's object and target."""
    import re

    def cnt(t, w):
        body = "\n".join(l for l in t["history_text"].splitlines() if not l.startswith("Your task is to:"))
        return len(re.findall(rf"\b{re.escape(w)}\b", body))

    over = defaultdict(list)
    for t in items:
        if t["item_set"] == "failure":
            for ln in OBJ:
                over[(t["a"], ln, t["h"])].append(cnt(t, t["objects"][ln]) + cnt(t, t["targets"][ln]))
    m = {k: sum(v) / len(v) for k, v in over.items()}
    pred = {q: sum(m[x] - m[y] for x, y in prs) / len(prs) for q, prs in PAIRS.items()}
    named = lambda t: bool(re.search(rf"\b{re.escape(t['objects'][t['a']])}\b", t["last_obs"]))  # noqa: E731
    prs = gate_pairs(items)
    tw, mf = [named(b) for _, b in prs], [named(a) for a, _ in prs]
    auc = 0.5 + 0.5 * (sum(tw) / len(tw) - sum(mf) / len(mf)) if prs else None
    return {"gate_cue_object_in_last_observation_auc": auc, "word_overlap_change_by_quantity": pred,
            "last_observation_never_names_the_action_object_in_failures":
                not any(named(t) for t in items if t["item_set"] == "failure")}


# ---------------- analysis ----------------

def analyse(items: list[dict], scores: dict[str, list[dict]], b: int = B, seed: int = SEED,
            expected: tuple = MODELS) -> dict:
    worlds = worlds_of(items)
    W = weights(len(worlds), b, seed)
    out = {"n_worlds": len(worlds), "models_expected": list(expected), "models": {}, "readings": {}, "summary": {},
           "per_model": {}, "cue_checks": cue_checks(items)}
    vals, full_blocks = {}, {}
    for m in expected:
        rows = scores.get(m)
        if not rows:
            out["models"][m] = {"status": "not scored"}
            continue
        comp = completeness(rows, items)
        if not comp["complete"]:
            out["models"][m] = {"status": "incomplete", **comp}
            continue
        vals[m] = values(rows)
        out["models"][m] = {"status": "complete", "competence": competence(vals[m], items),
                            "manipulation": _strip(manipulation(vals[m], items, worlds, W))}
        for rd in ("yn", "full"):
            full_blocks[(m, rd)] = model_block(cells(vals[m], items, rd, worlds), W)
            c = cells(vals[m], items, rd, worlds)
            out["per_model"][f"{m}|{rd}"] = {**_strip(full_blocks[(m, rd)]), "cell_means": {
                "/".join(k): float(v.mean()) for k, v in c.items()}, "share_predicting_success": {
                k: float(sum((c[x] > 0).mean() for x in xs) / len(xs)) for k, xs in _cell_types().items()
                if all(x in c for x in xs)}, "mean_score_by_cell_type": {
                k: float(sum(c[x].mean() for x in xs) / len(xs)) for k, xs in _cell_types().items() if all(x in c for x in xs)}}
    for rd, role in (("yn", "R2, yes/no: confirmatory (pre-specified primary)"), ("full", "R1, full score: secondary")):
        read = [m for m in vals if out["models"][m]["competence"].get(rd, {}).get("pass")]
        out["readings"][rd] = {"role": role, **reading_for(read, rd, full_blocks, out)}
        used = out["readings"][rd]["used"]
        if used:
            out["summary"][rd] = _strip(summary_block(out["readings"][rd]["read_set"], used, rd, full_blocks))
    sens = [m for m in vals if out["models"][m]["competence"].get("yn", {}).get("pass_sensitivity_0.75")]
    out["sensitivity_competence_0.75_yn"] = reading_for(sens, "yn", full_blocks, out)
    # every scored model, whatever the gate says (descriptive; Holm across every scored model)
    out["all_models_descriptive_yn"] = reading_for(list(vals), "yn", full_blocks, out)["per_model"] if vals else {}
    return out


def _cell_types() -> dict:
    t = defaultdict(list)
    for a in OBJ:
        for ln in OBJ:
            for h in OBJ:
                if ln == a:
                    k = "named, history fits" if h == a else "named, history does not fit"
                else:
                    k = "unnamed, history fits the line" if h == ln else \
                        "unnamed, history pursues the action's object" if h == a else "unnamed, history fits neither"
                t[k].append((a, ln, h))
    return dict(t)


def summary_block(read: list[str], used: list[str], rd: str, blocks: dict) -> dict:
    blk = mean_block([blocks[(m, rd)] for m in read])
    shares = mean_block([blocks[(m, rd)] for m in used])
    return {**blk, **{q: shares[q] for q in SHARES}}


def reading_for(read: list[str], rd: str, blocks: dict, out: dict) -> dict:
    """The summary reading and each model's own. S, N0 and R average every model that passes the gate; the two shares
    average those of them whose own S is positive (`used`), because a share of an effect a model does not show is
    undefined."""
    if not read:
        return {"read_set": [], "used": [], "account": {"code": "no_competent_model", "reading": "no competent model"},
                "per_model": {}}
    fam = holm_adjust({f"{m}|{k}": v for m in read for k, v in tests_for(blocks[(m, rd)]).items()})
    per = {}
    for m in read:
        man = out["models"][m]["manipulation"]
        lm = labels(blocks[(m, rd)], {k: fam[f"{m}|{k}"] for k in SUP_TESTS + EQ_TESTS})
        per[m] = {"labels": lm, "perceived": bool(man.get("perceived")), "fit_judged": bool(man.get("fit_judged")),
                  "account": account(lm, bool(man.get("perceived")), bool(man.get("fit_judged")))}
    used = [m for m in read if per[m]["labels"]["S"] == "positive"]
    if not used:
        return {"read_set": read, "used": [], "per_model": per, "account": account({"S": "not determined", "N0": None, "R": None,
                "kappa": None, "phi": None}, True)}
    bl = [blocks[(m, rd)] for m in used]
    blk = summary_block(read, used, rd, blocks)
    p = tests_for(blk)
    adj = holm_adjust(p)
    lab = labels(blk, adj, bl)
    sets = {q: {per[m]["labels"][q] for m in read} for q in lab}
    yes = {"material", "most"}
    disagree = any(sets[q] & yes and sets[q] & {"not material", "negative"} for q in SHARES) \
        or {"positive", "negative"} <= sets["R"]
    return {"read_set": read, "used": used, "labels": lab, "p_raw": p, "p_holm": adj, "models_disagree": disagree,
            "models_carrying_each_label": {q: sum(per[m]["labels"][q] == lab[q] for m in read) for q in lab},
            "account": account(lab, all(per[m]["perceived"] for m in used), all(per[m]["fit_judged"] for m in used), disagree),
            "per_model": per}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        return _strip(o.item())
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f1c.analysis")
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--commit", default=None, help="the freeze commit every run must come from")
    ap.add_argument("--allow-synthetic", action="store_true", help="tests only")
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    hashes = {t["id"]: t["item_hash"] for t in items}
    scores, runs, refused = {}, {}, {}
    for m in MODELS:
        d = Path(a.out_root) / "runs" / "chat" / m
        if not (d / "run_meta.json").exists():
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        rows = x1._read_jsonl(d / "scores.jsonl")
        why = "scores belong to another items file" if meta.get("items_sha256") != a.items_sha else \
            "synthetic (mock) scores" if meta.get("synthetic") and not a.allow_synthetic else \
            f"scored at {meta.get('commit')}, not at the freeze commit" if a.commit and meta.get("commit") != a.commit else \
            "a stored item hash does not match the items" if any(hashes.get(r["transition_id"]) != r["item_hash"] for r in rows) \
            else None
        if why:
            refused[m] = why
            continue
        scores[m] = rows
        runs[m] = {k: meta.get(k) for k in ("commit", "revision", "gpu", "jobs", "env", "fewshot_sha256")}
    res = analyse(items, scores, b=a.b)
    for m, why in refused.items():  # one bad model never costs the others their report
        res["models"][m] = {"status": f"refused: {why}"}
    res = _strip({**res, **x1.provenance(), "workstream": "F1", "seed": None, "items_sha256": a.items_sha,
                  "bootstrap_draws": a.b, "bootstrap_seed": SEED, "runs": runs})
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    from wf.research.f1c.report import render

    (out / "report.md").write_text(render(res))
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md")))
    print(json.dumps({rd: r["account"] for rd, r in res["readings"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
