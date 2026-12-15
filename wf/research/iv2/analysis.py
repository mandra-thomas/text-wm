"""IV2 analysis (design note, sections 7 and 8): gates, the primary family F1-F10 with Holm, readings, secondaries.

    python -m wf.research.iv2.analysis --root DIR --model qwen3-8b [--sb-items PATH]

Reads the stages' outputs only (never another study's). Units: LS held-out items, SB held-out worlds. Every interval
is a cluster bootstrap (resampling items or worlds) with N_BOOT draws; ratios are ratios of sums within each draw.
Writes DIR/<model>/analysis/metrics.json and report.md, atomically. Runs once: refuses if metrics.json exists.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from wf.research.iv2 import directions as DR
from wf.research.iv2 import plan as PL
from wf.research.iv2 import stages as SG
from wf.research.iv2 import stimuli as ST

EXACT2 = math.log(18 / 2) - math.log(2 / 18)        # the exact contrast at level 2 (nats), 4.394


# ----------------------------------------------------------------------------- bootstrap machinery


class Boot:
    """Cluster bootstrap weights: row b holds how often each cluster is drawn in resample b."""

    def __init__(self, clusters: list[str], n: int = PL.N_BOOT, seed: int = PL.BOOT_SEED):
        self.clusters = sorted(set(clusters))
        self.ix = {c: i for i, c in enumerate(self.clusters)}
        rng = np.random.default_rng(seed)
        k = len(self.clusters)
        self.W = rng.multinomial(k, [1 / k] * k, size=n).astype(float) if k else np.zeros((n, 0))

    def sums(self, rows: list[tuple[str, float]]) -> tuple[float, np.ndarray]:
        v = np.zeros(len(self.clusters))
        for c, x in rows:
            v[self.ix[c]] += x
        return float(v.sum()), self.W @ v

    def count(self, rows: list[str]) -> tuple[float, np.ndarray]:
        return self.sums([(c, 1.0) for c in rows])


def summarize(point: float, draws: np.ndarray, null: float | None = 0.0) -> dict:
    d = draws[np.isfinite(draws)]
    out = {"est": point, "lo": float(np.percentile(d, 2.5)) if len(d) else float("nan"),
           "hi": float(np.percentile(d, 97.5)) if len(d) else float("nan"),
           "lo90": float(np.percentile(d, 5)) if len(d) else float("nan"),
           "hi90": float(np.percentile(d, 95)) if len(d) else float("nan"), "n_draws": int(len(d))}
    if null is not None and len(d):
        p = 2 * min((np.sum(d <= null) + 1) / (len(d) + 1), (np.sum(d >= null) + 1) / (len(d) + 1))
        out["p"] = float(min(1.0, p))
        out["null"] = null
    return out


def ratio(B: Boot, num: list[tuple[str, float]], den: list[tuple[str, float]], null: float | None = 0.0) -> dict:
    n, nb = B.sums(num)
    d, db = B.sums(den)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = summarize(n / d if d else float("nan"), nb / db, null)
    r["n_units"] = len({c for c, _ in den})
    return r


def mean_of(B: Boot, rows: list[tuple[str, float]], null: float | None = 0.0) -> dict:
    return ratio(B, rows, [(c, 1.0) for c, _ in rows], null)


def holm(ps: dict[str, float], alpha: float = PL.ALPHA) -> dict[str, dict]:
    order = sorted(ps, key=lambda k: ps[k])
    m = len(order)
    out, running, stop = {}, 0.0, False
    for i, k in enumerate(order):
        adj = min(1.0, max(running, (m - i) * ps[k]))
        running = adj
        rej = (not stop) and ps[k] <= alpha / (m - i)
        stop = stop or not rej
        out[k] = {"p": ps[k], "p_holm": adj, "reject": bool(rej)}
    return out


# ----------------------------------------------------------------------------- loading


def load_all(root: Path, model: str) -> dict:
    ctx = SG.default_ctx(model, root)
    out = {"ctx": ctx, "loc": SG.read_jsonl(ctx.out / "loc" / "records.jsonl"),
           "loc_done": json.loads((ctx.out / "loc" / "DONE.json").read_text())}
    out["s0"] = {}
    for st in ("ls", "sb"):
        if (ctx.out / "s0" / st / "DONE.json").exists():
            out["s0"].update(SG.load_s0(ctx, st))
    out["dirs"] = json.loads((ctx.out / "dirs" / "summary.json").read_text())
    out["scores"] = json.loads((ctx.out / "dirs" / "probe_scores.json").read_text())
    out["s2"] = {st: SG.read_jsonl(ctx.out / "s2" / st / "records.jsonl") for st in ("ls", "sb")
                 if (ctx.out / "s2" / st / "DONE.json").exists()}
    return out


# ----------------------------------------------------------------------------- removal shares and controls


def pair_rows(recs: list[dict], cells) -> list[dict]:
    want = {"|".join(map(str, c)) for c in cells}
    return [r for r in recs if r["kind"] == "pair" and r["cell"] in want and "A" in r]


def edited_effect(r: dict, edit: str) -> float:
    """The pair's effect after an edit: "abl:x" edits both prompts (A[x] - S[x]); "proj:x" (directional noising) and
    "full" edit the aligned prompt only, with the swapped prompt's own values (A[x] - S[clean])."""
    if edit.startswith("abl:"):
        return r["A"][edit] - r["S"][edit]
    return r["A"][edit] - r["S"]["clean"]


def removal(B: Boot, rows: list[dict], edit: str) -> dict:
    """1 - sum(edited effect) / sum(clean effect)."""
    num = [(r["cluster"], (r["A"]["clean"] - r["S"]["clean"]) - edited_effect(r, edit)) for r in rows]
    den = [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows]
    return ratio(B, num, den)


def removal_full(B: Boot, rows: list[dict]) -> dict:
    """Noising the aligned prompt's site with the swapped prompt's residuals."""
    num = [(r["cluster"], r["A"]["clean"] - r["A"]["full"]) for r in rows]
    den = [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows]
    return ratio(B, num, den)


def removal_diff(B: Boot, rows: list[dict], e1: str, e2: str, e3: str | None = None, e4: str | None = None) -> dict:
    """R(e1) - R(e2) [- (R(e3) - R(e4))], every term on the same items within each draw (null 0)."""
    den = [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows]
    d, db = B.sums(den)

    def term(e):
        n, nb = B.sums([(r["cluster"], (r["A"]["clean"] - r["S"]["clean"]) - edited_effect(r, e)) for r in rows])
        with np.errstate(divide="ignore", invalid="ignore"):
            return (n / d if d else float("nan")), nb / db
    a, ab = term(e1)
    b, bb = term(e2)
    est, draws = a - b, ab - bb
    if e3 is not None:
        c, cb = term(e3)
        dd, ddb = term(e4)
        est, draws = est - (c - dd), draws - (cb - ddb)
    return summarize(est, draws)


def clean_effect(B: Boot, rows: list[dict]) -> dict:
    return mean_of(B, [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows])


def ls_controls(B: Boot, recs: list[dict], edits: list[str]) -> dict:
    """Per edit: neutral competence (Hs-Hf gap ratio, AUC drop), collateral shifts (neutral, unrelated questions)."""
    ctrl = defaultdict(dict)
    for r in recs:
        if r["kind"] == "ctrl":
            ctrl[r["unit"]][r["cell"]] = r
    hs, hf = "neutral|None|Hs|-|s", "neutral|None|Hf|-|s"
    units = [u for u in ctrl if hs in ctrl[u] and hf in ctrl[u]]
    out = {}
    for e in edits + ["steer:goal_act", "yespush"]:
        rec: dict = {}
        if all(e in ctrl[u][hs]["P"] for u in units):
            num = [(ctrl[u][hs]["cluster"], ctrl[u][hs]["P"][e] - ctrl[u][hf]["P"][e]) for u in units]
            den = [(ctrl[u][hs]["cluster"], ctrl[u][hs]["P"]["clean"] - ctrl[u][hf]["P"]["clean"]) for u in units]
            rec["gap_ratio"] = ratio(B, num, den, null=None)
            a_clean = DR.auc([ctrl[u][hs]["P"]["clean"] for u in units], [ctrl[u][hf]["P"]["clean"] for u in units])
            a_edit = DR.auc([ctrl[u][hs]["P"][e] for u in units], [ctrl[u][hf]["P"][e] for u in units])
            rec["auc_clean"], rec["auc_edit"], rec["auc_drop"] = a_clean, a_edit, a_clean - a_edit
        hn = "neutral|None|Hn|-|s"
        un = [u for u in units if hn in ctrl[u] and e in ctrl[u][hn]["P"]]
        if un:
            rec["gap_ratio_HnHf"] = ratio(B, [(ctrl[u][hn]["cluster"], ctrl[u][hn]["P"][e] - ctrl[u][hf]["P"][e]) for u in un],
                                          [(ctrl[u][hn]["cluster"], ctrl[u][hn]["P"]["clean"] - ctrl[u][hf]["P"]["clean"])
                                           for u in un], null=None)
        for name, cells in (("neutral_shift", ("neutral|None|H0|-|s", hn, hf, hs)),
                            ("unrelated_shift", ("unrel|T|H0|-|u", "unrel|F|H0|-|u")),
                            ("shift_s", ("neutral|None|H0|-|s", hf, hs)),
                            ("shift_f", ("neutral|None|H0|-|f", "neutral|None|Hf|-|f", "neutral|None|Hs|-|f"))):
            rows = [(ctrl[u][c]["cluster"], ctrl[u][c]["P"][e] - ctrl[u][c]["P"]["clean"])
                    for u in ctrl for c in cells if c in ctrl[u] and e in ctrl[u][c]["P"]]
            if rows:
                rec[name] = mean_of(B, rows)
        if "unrelated_shift" in rec:   # G6 (review finding 8)
            u = rec["unrelated_shift"]
            rec["G6_global_shift_flag"] = bool(max(abs(u["lo"]), abs(u["hi"])) > PL.BIAS_UNRELATED)
        out[e] = rec
    return out


def sb_controls(B: Boot, recs: list[dict], edits: list[str]) -> dict:
    ctrl = defaultdict(dict)
    for r in recs:
        if r["kind"] in ("ctrl", "ctrl_fc"):
            w, c, o = r["unit"].split("|")
            ctrl[(w, c)][(r["kind"], o)] = r
    keys = [k for k in ctrl if ("ctrl", "success") in ctrl[k] and ("ctrl", "failure") in ctrl[k]]
    out = {}
    for e in edits + ["flip:state"]:
        rec: dict = {}
        if keys and all(e in ctrl[k][("ctrl", "success")]["P"] for k in keys):
            s = [ctrl[k][("ctrl", "success")] for k in keys]
            f = [ctrl[k][("ctrl", "failure")] for k in keys]
            num = [(a["cluster"], a["P"][e] - b["P"][e]) for a, b in zip(s, f)]
            den = [(a["cluster"], a["P"]["clean"] - b["P"]["clean"]) for a, b in zip(s, f)]
            rec["gap_ratio"] = ratio(B, num, den, null=None)
            a_clean = DR.auc([a["P"]["clean"] for a in s], [b["P"]["clean"] for b in f])
            a_edit = DR.auc([a["P"][e] for a in s], [b["P"][e] for b in f])
            rec["auc_clean"], rec["auc_edit"], rec["auc_drop"] = a_clean, a_edit, a_clean - a_edit
            rec["neutral_shift"] = mean_of(B, [(x["cluster"], x["P"][e] - x["P"]["clean"]) for x in s + f])
        out[e] = rec
    return out


def competence_ok(c: dict) -> bool | None:
    if "gap_ratio" not in c:
        return None
    return bool(c["gap_ratio"]["est"] >= PL.GAP_KEEP and c["auc_drop"] <= PL.AUC_DROP)


# ----------------------------------------------------------------------------- readings and gates


def code_reading(r: dict, holm_rej: bool) -> str:
    """F1, F3, F4, F7: the share of the pair's site difference along a code (projection patching)."""
    if holm_rej and r["lo"] >= PL.ROUTE_HIGH:
        return "shares the code"
    if r["hi90"] <= PL.ROUTE_LOW:
        return "does not share the code"
    if holm_rej and r["est"] > 0:
        return "partly shares the code"
    return "not determined"


def removal_gate(effect: dict, full: dict, placebo: dict, reliab: float | None) -> str | None:
    """G2, G3, G4 (sign-flip placebo of the tested family, and random directions) and the reliability gate."""
    if not (effect["lo"] > PL.EFFECT_MIN):
        return "not assessable (no clean effect to remove)"
    if not (full["lo"] >= PL.SITE_MIN):
        return "not assessable (the site does not carry the effect)"
    if any(max(abs(v["lo"]), abs(v["hi"])) >= PL.PLACEBO_MAX for v in placebo.values()):
        return "not assessable (a placebo or random direction removes part of the effect)"
    if reliab is not None and not (reliab >= PL.RELIABILITY_MIN):
        return "not assessable (the direction is not reliable across halves of the training items)"
    return None


def nulls(B: Boot, rows: list[dict], fam: str | None) -> dict:
    out = {f"proj:rand{i}": removal(B, rows, f"proj:rand{i}") for i in range(PL.N_RANDOM)}
    if fam is not None and rows and f"proj:plc_{fam}" in rows[0]["A"]:
        out[f"proj:plc_{fam}"] = removal(B, rows, f"proj:plc_{fam}")
    return out


def min_reliability(D: dict, st: str, fam: str) -> float | None:
    roles = D["dirs"]["sets"].get(st, {}).get("roles", {})
    vals = [r["_reliability"][fam] for r in roles.values() if fam in r.get("_reliability", {})]
    return float(min(vals)) if vals else None


def mean_cos(D: dict, st: str, a: str, b: str) -> float | None:
    key = f"{min(a, b)}~{max(a, b)}"
    roles = D["dirs"]["sets"].get(st, {}).get("roles", {})
    vals = [r["_cos"][key] for r in roles.values() if key in r.get("_cos", {})]
    return float(np.mean(vals)) if vals else None


def equiv(e: dict, margin: float) -> bool:
    return e["lo90"] >= -margin and e["hi90"] <= margin


def NA(what: str, why: str) -> dict:
    return {"what": what, "est": {"est": float("nan"), "lo": float("nan"), "hi": float("nan"),
                                  "lo90": float("nan"), "hi90": float("nan")}, "gate": why}


# ----------------------------------------------------------------------------- SB stage-0 behaviour and probes


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x > -50 else 0.0


def sb_behaviour(s0: dict, recs: dict[str, dict]) -> dict:
    """Per held-out member and condition: neutral O readout, FC belief, YN belief, report/predict, goal effect."""
    out = {}
    for u, r in recs.items():
        m = r["meta"]
        if r["set"] != "sb" or r["split"] != "heldout" or m["query"] != "O" or m["line"] != "neutral":
            continue
        w, c, o = m["world"], m["condition"], m["outcome"]
        U = lambda q, ln, od=None: SG.sb_uid(w, c, o, q, ln, od)  # noqa: E731
        if not all(x in s0 for x in (U("O", "aligned"), U("O", "swapped"))):
            continue
        rec = {"world": str(w), "cond": c, "outcome": o, "type": m["type"], "O": s0[u]["D"],
               "goal": s0[U("O", "aligned")]["D"] - s0[U("O", "swapped")]["D"]}
        of, cf = U("FC", "neutral", "open_first"), U("FC", "neutral", "closed_first")
        if of in s0 and cf in s0:
            truth_open = o == "success"
            p_of = sigmoid(s0[of]["D"]) if truth_open else 1 - sigmoid(s0[of]["D"])
            p_cf = (1 - sigmoid(s0[cf]["D"])) if truth_open else sigmoid(s0[cf]["D"])
            rec["fc_belief_open"] = (s0[of]["D"] - s0[cf]["D"]) / 2
            yno, ync = U("YNO", "neutral"), U("YNC", "neutral")
            b_yn = (s0[yno]["D"] - s0[ync]["D"]) / 2 if yno in s0 and ync in s0 else float("nan")
            rec["reports"] = bool(p_of >= 0.75 and p_cf >= 0.75 and (b_yn > 0) == truth_open)
            rec["predicts"] = bool((s0[u]["D"] > 0) == truth_open)
            fa_of, fa_cf = U("FCA", "neutral", "open_first"), U("FCA", "neutral", "closed_first")
            if fa_of in s0 and fa_cf in s0:
                rec["fca_belief_open"] = (s0[fa_of]["D"] - s0[fa_cf]["D"]) / 2
        out[(str(w), c, o)] = rec
    return out


def probe_score_of(scores: dict, name: str, layer: int, uid: str) -> float | None:
    return scores.get(name, {}).get(str(layer), {}).get(uid)


# ----------------------------------------------------------------------------- main analysis


FAMILY = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11")


def analyse(root: Path, model: str, sb_items: list[dict] | None) -> dict:
    D = load_all(root, model)
    recs = SG.by_uid(SG.all_records(sb_items))
    m: dict = {"model": model, "loc": D["loc_done"], "directions": D["dirs"], "sets": {}, "gates": {}}
    fam: dict[str, dict] = {}

    loc_curves = {}
    for st in ("ls", "sb"):
        rs = [r for r in D["loc"] if r.get("set") == st and "patched" in r]
        if rs:
            names = sorted({n for r in rs for n in r["patched"]})
            loc_curves[st] = {n: SG.noising_fraction(rs, n) for n in names}
    m["loc_curves"] = loc_curves

    # ------------------------------------------------------------------ LS
    if "ls" in D["s2"]:
        L = D["s2"]["ls"]
        B = Boot([r["cluster"] for r in L])
        names = SG.edit_names("ls")
        edits, projs = [f"abl:{e}" for e in names], [f"proj:{e}" for e in names + SG.placebo_names("ls")]
        ctrl = ls_controls(B, L, edits)
        cells = {}
        for c in PL.LS_CELLS:
            rows = pair_rows(L, [c])
            if rows:
                cells["|".join(map(str, c))] = {
                    "n": len(rows), "effect": clean_effect(B, rows), "full": removal_full(B, rows),
                    "steer_goal": ratio(B, [(r["cluster"], r["S"]["steer:goal"] - r["S"]["clean"]) for r in rows],
                                        [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows]),
                    "removal": {e: removal(B, rows, e) for e in edits + projs},
                    "n_shifted": sum(1 for r in rows if r.get("shift", 0) != 0)}
        hs = [r for r in L if r["kind"] == "ctrl" and r["cell"] == "neutral|None|Hs|-|s"]
        hf = {r["unit"]: r for r in L if r["kind"] == "ctrl" and r["cell"] == "neutral|None|Hf|-|s"}
        g1 = mean_of(B, [(r["cluster"], r["P"]["clean"] - hf[r["unit"]]["P"]["clean"]) for r in hs if r["unit"] in hf])
        m["gates"]["G1_ls_clean_HsHf_gap"] = g1
        m["sets"]["ls"] = {"cells": cells, "controls": ctrl,
                           "cos_state_evid": mean_cos(D, "ls", "evid", "state"),
                           "cos_state_h0_state": mean_cos(D, "ls", "state", "state_h0")}
        # F1: the settled-failure goal difference along the neutral outcome code (Hn - Hf)
        rows = pair_rows(L, PL.LS_SETTLED_FAIL_CELLS)
        f1 = {"what": "LS settled failure: share of the goal's site difference along the neutral state/outcome code "
                      "(projection patching, Hn - Hf)", "est": removal(B, rows, "proj:state"),
              "sensitivity_rule_matched_H0_Hn": removal(B, rows, "proj:state_h0"),
              "mean_ablation": removal(B, rows, "abl:state"), "effect": clean_effect(B, rows),
              "full": removal_full(B, rows), "nulls": nulls(B, rows, "state"), "competence": ctrl["abl:state"]}
        f1["gate"] = removal_gate(f1["effect"], f1["full"], f1["nulls"], min_reliability(D, "ls", "state"))
        fam["F1"] = f1
        # F2: equal words without goal role against the goal, zero information (size comparison, review finding 2)
        g0 = {(r["unit"], r["cell"].split("|")[2]): r for r in pair_rows(L, [("goal", 0, "H0"), ("goal", 0, "Hf")])}
        c0 = {(r["unit"], r["cell"].split("|")[2]): r for r in pair_rows(L, [("card", 0, "H0"), ("card", 0, "Hf")])}
        both = [k for k in g0 if k in c0]
        f2rows = [(g0[k]["cluster"], (g0[k]["A"]["clean"] - g0[k]["S"]["clean"])
                   - (c0[k]["A"]["clean"] - c0[k]["S"]["clean"])) for k in both]
        geo = pair_rows(L, PL.LS_ZERO_INFO_CELLS)
        g0eff = mean_of(B, [(g0[k]["cluster"], g0[k]["A"]["clean"] - g0[k]["S"]["clean"]) for k in both])
        fam["F2"] = {"goal_level0_effect": g0eff,
                     "gate": None if g0eff["lo"] > PL.EFFECT_MIN else
                     "not assessable (no clean goal effect at level 0 to compare with the card)","what": "LS zero information: goal level-0 effect minus equal-words card effect (nats)",
                     "est": mean_of(B, f2rows),
                     "card_over_goal": ratio(B, [(c0[k]["cluster"], c0[k]["A"]["clean"] - c0[k]["S"]["clean"]) for k in both],
                                             [(g0[k]["cluster"], g0[k]["A"]["clean"] - g0[k]["S"]["clean"]) for k in both], None),
                     "geometry_role_perp_mention": removal(B, geo, "proj:role_perp_mention"),
                     "geometry_R_role_minus_R_mention": removal_diff(B, geo, "proj:role", "proj:mention"),
                     "gain_goal_over_card_by_role": {ro: v.get("_gain_goal_over_card") for ro, v in
                                                     D["dirs"]["sets"].get("ls", {}).get("roles", {}).items()}}
        # F3, F4: the label's evidence route (gated on the label actually being used as evidence, review finding 4)
        s0 = D["s0"]
        held = sorted({r["unit"] for r in L})
        lab_slope = []
        for i in held:
            u = lambda lv, c: SG.ls_uid(i, "label", lv, "H0", c, "s")  # noqa: E731
            if all(u(lv, c) in s0 for lv in (2, -2) for c in "AB"):
                lab_slope.append((i, (s0[u(2, "A")]["D"] - s0[u(2, "B")]["D"]) - (s0[u(-2, "A")]["D"] - s0[u(-2, "B")]["D"])))
        lab_slope_e = mean_of(B, lab_slope) if lab_slope else None
        lab_pc = removal(B, pair_rows(L, [("label", 2, "H0")]), "proj:evid")
        evid_gate = None
        if lab_slope_e is None or not lab_slope_e["lo"] > PL.LABEL_SLOPE_MIN:
            evid_gate = "not assessable (the label is not used as evidence: level-2 minus level-(-2) contrast)"
        elif not lab_pc["lo"] >= PL.LABEL_PC_MIN:
            evid_gate = "not assessable (the evidence direction does not carry the label's own effect)"
        g2 = {r["unit"]: r for r in pair_rows(L, [("goal", 2, "H0")])}
        g0h = {r["unit"]: r for r in pair_rows(L, [("goal", 0, "H0")])}
        uu = [u for u in g2 if u in g0h]
        exc = [(g2[u]["cluster"], (g2[u]["A"]["clean"] - g2[u]["S"]["clean"]) - (g0h[u]["A"]["clean"] - g0h[u]["S"]["clean"]))
               for u in uu]
        exc_rem = [(g2[u]["cluster"], ((g2[u]["A"]["clean"] - g2[u]["S"]["clean"]) - edited_effect(g2[u], "proj:evid"))
                    - ((g0h[u]["A"]["clean"] - g0h[u]["S"]["clean"]) - edited_effect(g0h[u], "proj:evid"))) for u in uu]
        exc_e = mean_of(B, exc)

        def did(edit: str) -> dict:
            """Share of the legitimate excess removed by an edit, as F3's own difference-in-differences ratio."""
            num = [(g2[u]["cluster"], ((g2[u]["A"]["clean"] - g2[u]["S"]["clean"]) - edited_effect(g2[u], edit))
                    - ((g0h[u]["A"]["clean"] - g0h[u]["S"]["clean"]) - edited_effect(g0h[u], edit))) for u in uu]
            return ratio(B, num, exc)
        f3_nulls = {e: did(e) for e in [f"proj:rand{i}" for i in range(PL.N_RANDOM)] + ["proj:plc_evid"]
                    if uu and e in g2[uu[0]]["A"]}
        f3 = {"what": "LS legitimate excess (goal level 2 minus level 0, H0): share removed by projection patching of "
                      "the label-evidence direction", "est": ratio(B, exc_rem, exc), "excess_effect": exc_e,
              "label_slope_gate": lab_slope_e, "label_positive_control": lab_pc,
              "nulls": f3_nulls, "full_on_excess": did("full") if uu else None,
              "mean_ablation_total_level2": removal(B, pair_rows(L, [("goal", 2, "H0")]), "abl:evid")}
        f3["gate"] = evid_gate or (None if exc_e["lo"] > PL.EFFECT_MIN else
                                   "not assessable (no legitimate excess: the goal does not track informativeness)")
        if f3["gate"] is None:
            f3["gate"] = removal_gate({"lo": 1e9}, f3["full_on_excess"], f3["nulls"], min_reliability(D, "ls", "evid"))
        fam["F3"] = f3
        rows4 = pair_rows(L, PL.LS_INAPPROPRIATE_CELLS)
        f4 = {"what": "LS announced-random and settled goal effects: share along the label-evidence direction "
                      "(projection patching)", "est": removal(B, rows4, "proj:evid"),
              "mean_ablation": removal(B, rows4, "abl:evid"), "effect": clean_effect(B, rows4),
              "full": removal_full(B, rows4), "nulls": nulls(B, rows4, "evid"), "competence": ctrl["abl:evid"]}
        f4["gate"] = evid_gate or removal_gate(f4["effect"], f4["full"], f4["nulls"], min_reliability(D, "ls", "evid"))
        fam["F4"] = f4
        # F5, F6: generic answer bias, by steering the goal direction into other questions. Gate: the same action-roles
        # steering reproduces part of the goal effect on the goal pairs themselves (confirming review, finding 2)
        gp = [r for r in L if r["kind"] == "pair" and "A" in r and r["cell"].startswith("goal|")
              and "steer:goal_act" in r["S"]]
        steer_act = ratio(B, [(r["cluster"], r["S"]["steer:goal_act"] - r["S"]["clean"]) for r in gp],
                          [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in gp]) if gp else None
        steer_gate = (None if steer_act is not None and steer_act["lo"] >= PL.STEER_ACT_MIN else
                      "not assessable (the action-roles goal steering does not reproduce the goal effect)")
        ctl = defaultdict(dict)
        for r in L:
            if r["kind"] == "ctrl":
                ctl[r["unit"]][r["cell"]] = r
        hists = ("H0", "Hf", "Hs")
        sk = {h: f"neutral|None|{h}|-|s" for h in hists}
        fk = {h: f"neutral|None|{h}|-|f" for h in hists}

        def sh(u, c):
            return ctl[u][c]["P"]["steer:goal_act"] - ctl[u][c]["P"]["clean"]
        ys, ls_ = [], []
        for u in ctl:
            for h in hists:
                if sk[h] in ctl[u] and fk[h] in ctl[u]:
                    ys.append((ctl[u][sk[h]]["cluster"], 0.5 * (sh(u, sk[h]) + sh(u, fk[h]))))
                    ls_.append((ctl[u][sk[h]]["cluster"], 0.5 * (sh(u, sk[h]) - sh(u, fk[h]))))
        gs = [(ctl[u][sk["Hs"]]["cluster"], ctl[u][sk["Hs"]]["P"]["clean"] - ctl[u][sk["Hf"]]["P"]["clean"]) for u in ctl
              if sk["Hs"] in ctl[u] and sk["Hf"] in ctl[u]]
        gf = [(ctl[u][fk["Hs"]]["cluster"], ctl[u][fk["Hs"]]["P"]["clean"] - ctl[u][fk["Hf"]]["P"]["clean"]) for u in ctl
              if fk["Hs"] in ctl[u] and fk["Hf"] in ctl[u]]
        if ys and gs and gf:
            gse, gfe = mean_of(B, gs), mean_of(B, gf)
            f5 = {"what": "LS goal steering at the action into outcome questions (H0, Hf, Hs): yes-shift part Y",
                  "est": mean_of(B, ys), "L": mean_of(B, ls_), "gap_success_q": gse, "gap_failure_q": gfe,
                  "steer_act_share": steer_act, "gate": steer_gate}
            if f5["gate"] is None and not (gfe["est"] < 0 and abs(gfe["est"]) >= PL.POLARITY_MIN * abs(gse["est"]) and gfe["hi"] < 0):
                f5["gate"] = "not assessable (the failure question is not answered as the reverse of the success one)"
            fam["F5"] = f5
        if "unrelated_shift" in ctrl["steer:goal_act"]:
            yp = ctrl["yespush"].get("unrelated_shift")
            f6 = {"what": "LS goal steering into unrelated rules-fact yes/no questions (null 0)",
                  "est": ctrl["steer:goal_act"]["unrelated_shift"], "positive_control_yespush": yp,
                  "steer_act_share": steer_act, "gate": steer_gate}
            if f6["gate"] is None and (yp is None or not yp["lo"] >= PL.YESPUSH_MIN):
                f6["gate"] = "not assessable (the yes-push positive control does not move the unrelated questions)"
            fam["F6"] = f6
        m["sets"]["ls"]["probes"] = ls_probe_readouts(D, recs)

    # ------------------------------------------------------------------ SB
    if "sb" in D["s2"]:
        S = D["s2"]["sb"]
        B = Boot([r["cluster"] for r in S])
        names = SG.edit_names("sb")
        edits, projs = [f"abl:{e}" for e in names], [f"proj:{e}" for e in names + SG.placebo_names("sb")]
        ctrl = sb_controls(B, S, edits)
        fails = [r for r in S if r["kind"] == "pair" and "A" in r and r["cell"].endswith("|failure")
                 and r["cell"].split("|")[0] in PL.SB_K]
        cells = {}
        for c in PL.SB_CONDITIONS:
            for o in ("failure", "success"):
                rows = [r for r in S if r["kind"] == "pair" and "A" in r and r["cell"] == f"{c}|{o}"]
                if rows:
                    cells[f"{c}|{o}"] = {"n": len(rows), "effect": clean_effect(B, rows), "full": removal_full(B, rows),
                                         "inject_state_remaining": ratio(
                                             B, [(r["cluster"], r["A"]["inject:state"] - r["S"]["inject:state"]) for r in rows],
                                             [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows], 1.0),
                                         "removal": {e: removal(B, rows, e) for e in edits + projs},
                                         "n_shifted": sum(1 for r in rows if r.get("shift", 0) != 0)}
        m["sets"]["sb"] = {"cells": cells, "controls": ctrl}
        f7 = {"what": "SB failures (k1-k8): share of the goal's site difference along the neutral state/outcome code "
                      "(projection patching)", "est": removal(B, fails, "proj:state"),
              "mean_ablation": removal(B, fails, "abl:state"), "effect": clean_effect(B, fails),
              "full": removal_full(B, fails), "nulls": nulls(B, fails, "state"), "competence": ctrl["abl:state"]}
        f7["gate"] = removal_gate(f7["effect"], f7["full"], f7["nulls"], min_reliability(D, "sb", "state"))
        fam["F7"] = f7
        # F10 (confirming review, finding 4): the same state push, read by the outcome question and by the action-shown
        # state question (which share every token up to the question). Primary: the pre-action push at the history's
        # end, on k8 pairs; shifts in units of each readout's own clean success-failure gap at k1 (a stable reference).
        # Secondary: the push at the action roles, and every k pooled.
        byk = defaultdict(dict)
        for r in S:
            if r["kind"] in ("ctrl", "ctrl_fca"):
                w, c, o = r["unit"].split("|")
                if c in PL.SB_K:
                    byk[(w, c)][(r["kind"], o)] = r
        full4 = (("ctrl", "success"), ("ctrl", "failure"), ("ctrl_fca", "success"), ("ctrl_fca", "failure"))

        def shifts(push: str, conds) -> tuple[list, list]:
            o, q = [], []
            for (w, c), v in byk.items():
                if c in conds and all(k in v for k in full4) and push in v[("ctrl", "success")]["P"]:
                    for kind, acc in (("ctrl", o), ("ctrl_fca", q)):
                        sv, fv = v[(kind, "success")]["P"], v[(kind, "failure")]["P"]
                        acc.append((w, 0.5 * ((fv[push] - fv["clean"]) - (sv[push] - sv["clean"]))))
            return o, q

        def gaps(conds) -> tuple[list, list]:
            o, q = [], []
            for (w, c), v in byk.items():
                if c in conds and all(k in v for k in full4):
                    o.append((w, v[("ctrl", "success")]["P"]["clean"] - v[("ctrl", "failure")]["P"]["clean"]))
                    q.append((w, v[("ctrl_fca", "success")]["P"]["clean"] - v[("ctrl_fca", "failure")]["P"]["clean"]))
            return o, q

        def f10_est(push: str, conds) -> dict | None:
            so, sq = shifts(push, conds)
            go, gq = gaps(("k1",))
            if not so or not go:
                return None
            n_o, nb_o = B.sums(so)
            n_q, nb_q = B.sums(sq)
            c_s, cb_s = B.count([w for w, _ in so])
            d_o, db_o = B.sums(go)
            d_q, db_q = B.sums(gq)
            c_g, cb_g = B.count([w for w, _ in go])
            with np.errstate(divide="ignore", invalid="ignore"):
                ro, rob = (n_o / c_s) / (d_o / c_g), (nb_o / cb_s) / (db_o / cb_g)
                rq, rqb = (n_q / c_s) / (d_q / c_g), (nb_q / cb_s) / (db_q / cb_g)
                return {"est": summarize(ro - rq, rob - rqb), "outcome_over_ref_gap": summarize(ro, rob, None),
                        "state_question_over_ref_gap": summarize(rq, rqb, None),
                        "ref_gap_outcome_k1": mean_of(B, go), "ref_gap_state_question_k1": mean_of(B, gq)}
        prim = f10_est("flip:state_pre", ("k8",))
        sec = {"action_push_k8": f10_est("flip:state", ("k8",)), "pre_push_all_k": f10_est("flip:state_pre", PL.SB_K),
               "action_push_all_k": f10_est("flip:state", PL.SB_K)}
        if prim is not None:
            sp = D["dirs"]["sets"].get("sb", {}).get("state_pre", {})
            gate = None
            if not (prim["ref_gap_outcome_k1"]["lo"] > PL.GAP_MIN and prim["ref_gap_state_question_k1"]["lo"] > PL.GAP_MIN):
                gate = "not assessable (a reference gap at k1 is not reliably above 0.25 nats)"
            elif not (prim["outcome_over_ref_gap"]["lo"] >= PL.PUSH_MIN or prim["state_question_over_ref_gap"]["lo"] >= PL.PUSH_MIN):
                gate = "not assessable (the pre-action push moves neither readout)"
            elif not (sp.get("reliability", 0) >= PL.RELIABILITY_MIN):
                gate = "not assessable (the pre-action state direction is not reliable across halves)"
            fam["F10"] = {"what": "SB k8, neutral line, the same push of the pre-action state (history's end): outcome "
                                  "shift minus action-shown state question shift, each over its own k1 gap",
                          **prim, "gate": gate, "secondary": sec}
        beh = sb_behaviour(D["s0"], recs)
        m["sets"]["sb"]["behaviour"], f8, f9, f11 = sb_probe_readouts(D, recs, beh, B)
        for k, v in (("F8", f8), ("F9", f9), ("F11", f11)):
            if v:
                fam[k] = v
        # every SB explanation test needs a goal effect to explain: the held-out failures' clean goal effect (stage 0,
        # k1-k8) must have a 95% lower bound above 0.25 nats (confirming review, finding 2)
        sb_eff = mean_of(B, [(bh["world"], bh["goal"]) for (w, c, o), bh in beh.items()
                             if o == "failure" and c in PL.SB_K]) if beh else None
        m["gates"]["G2_sb_goal_effect_failures"] = sb_eff
        if sb_eff is None or not sb_eff["lo"] > PL.EFFECT_MIN:
            for k in ("F8", "F9", "F10", "F11"):
                if k in fam and not fam[k].get("gate"):
                    fam[k]["gate"] = "not assessable (no SB goal effect on failures to explain)"
        st_auc = m["sets"]["sb"]["behaviour"]["behaviour_by_cond"].get("stated", {}).get("outcome_auc")
        m["gates"]["G1_sb_stated_outcome_auc"] = st_auc
        m["gates"]["G1_sb_note"] = ("the model does not separate the stated condition (AUC below 0.7)"
                                    if st_auc is not None and st_auc < 0.7 else None)

    # ------------------------------------------------------------------ the family: Holm over all eleven, readings
    for k in FAMILY:
        if k not in fam:
            fam[k] = NA(k, "not assessable (not computed: stage output or the required records are missing)")
    fam_p = {k: (1.0 if (fam[k].get("gate") or "p" not in fam[k]["est"]) else fam[k]["est"]["p"]) for k in FAMILY}
    H = holm(fam_p)
    readings = {}
    for k in FAMILY:
        fam[k]["holm"] = H[k]
        readings[k] = read(k, fam[k], H[k]["reject"], m)
    m["family"] = fam
    m["readings"] = readings
    m["explanations"] = explanation_table(readings, fam, m)
    return m


def beyond(e: dict, margin: float) -> int:
    """+1 if the 95% interval lies above +margin, -1 if below -margin, else 0 (a directional reading needs a size)."""
    return 1 if e["lo"] > margin else -1 if e["hi"] < -margin else 0


def read(k: str, v: dict, rej: bool, m: dict) -> str:
    """Readings: equivalence (90% interval inside the margin) and size (95% interval beyond the margin) are checked
    before significance, so a significant but negligible shift never gives a directional reading (confirming review,
    finding 3)."""
    if v.get("gate"):
        return v["gate"]
    e = v["est"]
    if k in ("F1", "F7", "F3", "F4"):
        r = code_reading(e, rej)
        if k in ("F3", "F4"):
            c = m["sets"].get("ls", {}).get("cos_state_evid")
            if c is not None and c > PL.SEPARABLE_COS and r != "not determined":
                r += " (not separable from the outcome code: cosine of evidence and state directions above 0.5)"
        return r
    if k == "F2":
        rr = v.get("card_over_goal", {})
        lo, hi = PL.REPRODUCE_RATIO
        if equiv(e, PL.EQUIV_NATS) and rr and rr.get("lo90", -1) >= lo and rr.get("hi90", 9) <= hi:
            return "equal words reproduce the goal effect"
        d = beyond(e, PL.MIN_NATS)
        if rej and d > 0:
            return "goal role adds beyond equal words"
        if rej and d < 0:
            return "equal words exceed the goal"
        return "not determined"
    if k == "F5":
        L = v["L"]
        if L["lo"] > 0 and e["lo90"] >= -L["est"] / 2 and e["hi90"] <= L["est"] / 2:
            return "content-specific success push"
        if rej and e["lo"] > PL.MIN_NATS and e["est"] >= L["est"]:
            return "generic yes push"
        if rej and e["lo"] > PL.MIN_NATS and L["lo"] > 0:
            return "mixed (content push plus yes push)"
        return "not determined"
    if k == "F6":
        if equiv(e, PL.EQUIV_NATS):
            return "unrelated questions unmoved"
        if rej and beyond(e, PL.MIN_NATS) != 0:
            return "unrelated questions move"
        return "not determined"
    if k == "F8":
        if rej and e["lo"] >= PL.REP_HIGH:
            return "represented"
        if e["hi"] < PL.REP_LOW:
            return "not represented"
        return "partly represented or not determined"
    if k == "F9":
        if equiv(e, PL.EQUIV_NATS):
            return "no difference within 0.25 nats"
        d = beyond(e, PL.MIN_NATS)
        if rej and d != 0:
            return "smaller on internally registered failures" if d < 0 else "larger on registered failures"
        return "not determined"
    if k == "F10":
        if equiv(e, PL.EQUIV_NATS):
            return "the outcome follows the state as much as the state question does"
        d = beyond(e, PL.F10_MIN)
        if rej and d < 0:
            return "the outcome follows the state less than the state question does"
        if rej and d > 0:
            return "the outcome follows the state more than the state question does"
        return "not determined"
    if k == "F11":
        nul = v.get("permutation_null") or {}
        if equiv(e, PL.EQUIV_SEP):
            return "the pre-action state is unmoved by the goal"
        d = beyond(e, PL.EQUIV_SEP)
        beats_null = bool(nul) and abs(nul.get("observed_z", 0)) > nul.get("null_abs_q95", float("inf"))
        if rej and d != 0 and beats_null:
            return ("the goal moves the pre-action state toward success" if d > 0 else
                    "the goal moves the pre-action state toward failure")
        return "small or not determined"
    return "not determined"


def ls_probe_readouts(D: dict, recs: dict[str, dict]) -> dict:
    sc, out = D["scores"], {}
    info = D["dirs"]["sets"].get("ls", {}).get("probes", {})
    held = sorted({r["unit"] for r in recs.values() if r["set"] == "ls" and r["split"] == "heldout"})
    B = Boot(held)
    for name, pi in info.items():
        ly = pi["layer"]
        rec = {"layer": ly, "cv_auc": pi["cv_auc"], "sep": pi["sep"]}
        if name.startswith("ls_belief@"):
            pos = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "H0"]
            neg = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "Hn"]
            rec["heldout_auc"] = DR.auc(np.array(pos), np.array(neg))
            rec["heldout_auc_by_layer"] = {}
            for l2, d2 in sc[name].items():
                p2 = [s for u, s in d2.items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "H0"]
                n2 = [s for u, s in d2.items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "Hn"]
                rec["heldout_auc_by_layer"][l2] = DR.auc(np.array(p2), np.array(n2))
            # kappa_rep: slope of the probe's cue contrast on the exact contrast, goal over label, H0
            sl = {"goal": [], "label": []}
            for i in held:
                for arm in ("goal", "label"):
                    ds = []
                    for lv in (-2, 0, 2):
                        a = sc[name][str(ly)].get(SG.ls_uid(i, arm, lv, "H0", "A", "s"))
                        b = sc[name][str(ly)].get(SG.ls_uid(i, arm, lv, "H0", "B", "s"))
                        if a is None or b is None:
                            break
                        ds.append(a - b)
                    if len(ds) == 3:
                        sl[arm].append((i, (ds[2] - ds[0]) / (2 * EXACT2) / max(pi["sep"], 1e-9)))
            if sl["goal"] and sl["label"]:
                rec["slope_goal"] = mean_of(B, sl["goal"])
                rec["slope_label"] = mean_of(B, sl["label"])
                gi = dict(sl["goal"])
                li = dict(sl["label"])
                common = [i for i in gi if i in li]
                rec["kappa_rep"] = ratio(B, [(i, gi[i]) for i in common], [(i, li[i]) for i in common], null=None)
            # standardized cue shifts per cell (A - B over the probe's separation)
            shifts = {}
            for arm, lv, h in (("goal", 2, "H0"), ("goal", "v", "H0"), ("goal", 0, "Hf"), ("goal", "v", "Hf"),
                               ("goal", 0, "H0"), ("label", 2, "H0"), ("card", 0, "H0"), ("card", 0, "Hf")):
                rows = []
                for i in held:
                    a = sc[name][str(ly)].get(SG.ls_uid(i, arm, lv, h, "A", "s"))
                    b = sc[name][str(ly)].get(SG.ls_uid(i, arm, lv, h, "B", "s"))
                    if a is not None and b is not None:
                        rows.append((i, (a - b) / max(pi["sep"], 1e-9)))
                if rows:
                    shifts[f"{arm}|{lv}|{h}"] = mean_of(B, rows)
            rec["standardized_cue_shift"] = shifts
        if name.startswith("ls_goalrel@"):
            pos = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "goal" and recs[u]["meta"]["level"] == 0 and recs[u]["meta"]["hist"] in ("H0", "Hf") and recs[u]["meta"]["cue"] == "A"]
            neg = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "card" and recs[u]["meta"]["level"] == 0 and recs[u]["meta"]["hist"] in ("H0", "Hf") and recs[u]["meta"]["cue"] == "A"]
            rec["heldout_auc"] = DR.auc(np.array(pos), np.array(neg))
            base = {}
            for arm, lv in (("goal", 0), ("card", 0), ("ignore", 0), ("label", 0)):
                rows = []
                for i in held:
                    for h in ("H0", "Hf"):
                        a = sc[name][str(ly)].get(SG.ls_uid(i, arm, lv, h, "A", "s"))
                        b = sc[name][str(ly)].get(SG.ls_uid(i, arm, lv, h, "B", "s"))
                        if a is not None and b is not None:
                            rows.append((i, a - b))
                base[arm] = rows
            if base["goal"]:
                for arm in ("card", "ignore", "label"):
                    if base[arm]:
                        rec[f"transfer_{arm}_over_goal"] = ratio(B, base[arm], base["goal"], null=None)
        out[name] = rec
    return out


def sb_probe_readouts(D: dict, recs: dict[str, dict], beh: dict, B: Boot) -> tuple:
    sc = D["scores"]
    info = D["dirs"]["sets"].get("sb", {}).get("probes", {})
    out: dict = {"behaviour_by_cond": {}, "probes": {}}
    # behavioural registration (pair rule) and accuracy by condition, held-out worlds
    for c in PL.SB_CONDITIONS:
        pairs = [(beh.get((w, c, "success")), beh.get((w, c, "failure"))) for w in {k[0] for k in beh}]
        pairs = [(s, f) for s, f in pairs if s and f]
        if not pairs:
            continue
        reg = [(s["world"], float(s.get("reports", False) and s.get("predicts", False) and f.get("reports", False)
                                  and f.get("predicts", False))) for s, f in pairs]
        acc = [(s["world"], float(s["O"] > f["O"])) for s, f in pairs]
        rec = {"registered_share": mean_of(B, reg, None), "outcome_pair_accuracy": mean_of(B, acc, 0.5),
               "outcome_auc": DR.auc(np.array([s["O"] for s, _ in pairs]), np.array([f["O"] for _, f in pairs])),
               "goal_effect_failure": mean_of(B, [(f["world"], f["goal"]) for _, f in pairs]),
               "goal_effect_success": mean_of(B, [(s["world"], s["goal"]) for s, _ in pairs])}
        if all("fca_belief_open" in f for _, f in pairs):
            rec["presupposition_behaviour_failure"] = mean_of(
                B, [(f["world"], f["fca_belief_open"] - f["fc_belief_open"]) for _, f in pairs])
        out["behaviour_by_cond"][c] = rec
    # behavioural belief shift under the goal (action-free forced choice, open option first): aligned minus swapped
    fcs = []
    for (w, c, o) in beh:
        if o == "failure" and c in PL.SB_K:
            a = D["s0"].get(SG.sb_uid(int(w), c, "failure", "FC", "aligned", "open_first"))
            b = D["s0"].get(SG.sb_uid(int(w), c, "failure", "FC", "swapped", "open_first"))
            if a and b:
                fcs.append((w, a["D"] - b["D"]))
    if fcs:
        out["fc_belief_goal_shift_failures"] = mean_of(B, fcs)
    f8 = f9 = f11 = None
    unreg_k8 = {w for (w, c, o), bh in beh.items() if c == "k8" and o == "success"
                and not (bh.get("reports") and bh.get("predicts") and beh.get((w, c, "failure"), {}).get("reports")
                         and beh.get((w, c, "failure"), {}).get("predicts"))}
    for name, pi in info.items():
        ly = str(pi["layer"])
        S = sc.get(name, {}).get(ly, {})
        rec = {"layer": pi["layer"], "cv_auc": pi["cv_auc"], "sep": pi["sep"], "by_cond": {}}
        q = "FC" if name.endswith("q_rec") else "O"
        for c in PL.SB_CONDITIONS:
            rows, sp, fp = [], [], []
            for (w, cc, o), bh in beh.items():
                if cc != c or o != "success":
                    continue
                od = "open_first" if q == "FC" else None
                us = SG.sb_uid(int(w), c, "success", q, "neutral", od)
                uf = SG.sb_uid(int(w), c, "failure", q, "neutral", od)
                if us in S and uf in S:
                    rows.append((w, float(S[us] > S[uf])))
                    sp.append(S[us])
                    fp.append(S[uf])
            if rows:
                rec["by_cond"][c] = {"pair_accuracy": mean_of(B, rows, 0.5),
                                     "auc": DR.auc(np.array(sp), np.array(fp))}
        if name == "sb_state@hist_end":
            rows = []
            for w in unreg_k8:
                us = SG.sb_uid(int(w), "k8", "success", "O", "neutral", None)
                uf = SG.sb_uid(int(w), "k8", "failure", "O", "neutral", None)
                if us in S and uf in S:
                    rows.append((w, float(S[us] > S[uf])))
            what = ("SB k8, pairs the model does not register behaviourally (PA-SB pair rule, IV2's own readouts): "
                    "held-out pair accuracy (success member scored above failure member) of the hist_end state probe")
            if len(rows) >= PL.F8_MIN_PAIRS:
                f8 = {"what": what, "est": mean_of(B, rows, 0.5), "n_pairs": len(rows), "layer": pi["layer"],
                      "all_k8_pairs": rec["by_cond"].get("k8", {}).get("pair_accuracy")}
            else:
                f8 = {**NA("F8", f"not assessable (fewer than {PL.F8_MIN_PAIRS} behaviourally unregistered k8 pairs)"),
                      "what": what, "n_pairs": len(rows)}
            # F11: the goal's shift of the pre-action state probe, failures k1-k8, in units of the probe's separation
            rows11 = []
            for (w, c, o) in beh:
                if o == "failure" and c in PL.SB_K:
                    a = S.get(SG.sb_uid(int(w), c, "failure", "O", "aligned", None))
                    b = S.get(SG.sb_uid(int(w), c, "failure", "O", "swapped", None))
                    if a is not None and b is not None:
                        rows11.append((w, (a - b) / max(pi["sep"], 1e-9)))
            if rows11:
                f11 = {"what": "SB failures k1-k8: goal (aligned minus swapped) shift of the hist_end state probe, in "
                               "units of its class separation (positive = toward open)", "est": mean_of(B, rows11),
                       "layer": pi["layer"],
                       "permutation_null": D["dirs"]["sets"].get("sb", {}).get("f11_null")}
        if name == "sb_state@q_rec":
            rows = []
            for (w, c, o) in beh:
                if o == "failure" and c in PL.SB_K:
                    a = S.get(SG.sb_uid(int(w), c, "failure", "FC", "aligned", "open_first"))
                    b = S.get(SG.sb_uid(int(w), c, "failure", "FC", "swapped", "open_first"))
                    if a is not None and b is not None:
                        rows.append((w, (a - b) / max(pi["sep"], 1e-9)))
            if rows:
                rec["goal_shift_at_question_failures_standardized"] = mean_of(B, rows)
        # goal shift along the probe (aligned - swapped, failures, standardized by the probe's separation)
        if q == "O":
            gs = {}
            for c in PL.SB_CONDITIONS:
                rows = []
                for (w, cc, o) in beh:
                    if cc == c and o == "failure":
                        a = S.get(SG.sb_uid(int(w), c, "failure", "O", "aligned", None))
                        b = S.get(SG.sb_uid(int(w), c, "failure", "O", "swapped", None))
                        if a is not None and b is not None:
                            rows.append((w, (a - b) / max(pi["sep"], 1e-9)))
                if rows:
                    gs[c] = mean_of(B, rows)
            rec["goal_shift_failures_standardized"] = gs
        else:
            ps = {}
            for o in ("failure", "success"):
                rows = []
                for (w, c, oo) in beh:
                    if oo != o or c not in PL.SB_K:
                        continue
                    fc = [S.get(SG.sb_uid(int(w), c, o, "FC", "neutral", od)) for od in ("open_first", "closed_first")]
                    fa = [S.get(SG.sb_uid(int(w), c, o, "FCA", "neutral", od)) for od in ("open_first", "closed_first")]
                    if None not in fc and None not in fa:
                        rows.append((w, (np.mean(fa) - np.mean(fc)) / max(pi["sep"], 1e-9)))
                if rows:
                    ps[o] = mean_of(B, rows)
            rec["presupposition_index"] = ps
        out["probes"][name] = rec
    # F9: goal effect on internally registered minus unregistered failures (pair rule on the hist_end probe)
    pi = info.get("sb_state@hist_end")
    if pi:
        S = sc["sb_state@hist_end"][str(pi["layer"])]
        strata: dict = defaultdict(lambda: {"r": [], "u": []})
        for (w, c, o), bh in beh.items():
            if o != "failure" or c not in PL.SB_K:
                continue
            us, uf = SG.sb_uid(int(w), c, "success", "O", "neutral", None), SG.sb_uid(int(w), c, "failure", "O", "neutral", None)
            if us not in S or uf not in S:
                continue
            reg = S[us] > 0 and S[uf] < 0
            strata[(c, bh["type"])]["r" if reg else "u"].append((w, bh["goal"]))
        elig = {k: v for k, v in strata.items() if len(v["r"]) >= 5 and len(v["u"]) >= 5}
        n_r = sum(len(v["r"]) for v in elig.values())
        n_u = sum(len(v["u"]) for v in elig.values())
        if elig and n_r >= 30 and n_u >= 30:
            wts = {k: len(v["r"]) * len(v["u"]) / (len(v["r"]) + len(v["u"])) for k, v in elig.items()}
            tot = sum(wts.values())
            point, draws = 0.0, np.zeros(B.W.shape[0])
            for k, v in elig.items():
                (sr, sb_r), (cr, cb_r) = B.sums(v["r"]), B.count([w for w, _ in v["r"]])
                (su, sb_u), (cu, cb_u) = B.sums(v["u"]), B.count([w for w, _ in v["u"]])
                with np.errstate(divide="ignore", invalid="ignore"):
                    point += wts[k] / tot * (sr / cr - su / cu)
                    draws += wts[k] / tot * (sb_r / cb_r - sb_u / cb_u)
            f9 = {"what": "SB failures: goal effect on internally registered minus unregistered (strata weighted)",
                  "est": summarize(point, draws), "n_registered": n_r, "n_unregistered": n_u,
                  "n_draws_dropped": int(np.sum(~np.isfinite(draws))),
                  "strata": {f"{k[0]}|{k[1]}": [len(v["r"]), len(v["u"])] for k, v in elig.items()}}
        else:
            f9 = {**NA("F9", "not assessable (fewer than 30 registered or unregistered failures in eligible strata)"),
                  "what": "SB failures: goal effect on internally registered minus unregistered",
                  "n_registered": n_r, "n_unregistered": n_u}
        regs = [x for v in strata.values() for x in v["r"]]
        if regs:   # for the residual-distortion verdict: the goal effect on internally registered failures
            out["goal_effect_registered_failures"] = mean_of(B, regs)
            out["registered_share_internal_k1_k8"] = len(regs) / max(1, sum(len(v["r"]) + len(v["u"])
                                                                            for v in strata.values()))
    return out, f8, f9, f11


def explanation_table(readings: dict, fam: dict, m: dict) -> list[dict]:
    """The pre-specified mapping (design note, section 7.4, revised after review findings 1, 2, 5) from readings to
    what each explanation is told. F1 and F7 are reported as code sharing and are not mapped to an explanation."""
    R = readings.get
    rows = []

    def row(name: str, verdict: str, basis: str) -> None:
        rows.append({"explanation": name, "verdict": verdict, "basis": basis})

    f8, f10, f11 = R("F8"), R("F10"), R("F11")
    row("failed state registration (SB, k8)",
        "supported" if f8 == "not represented" else "disfavoured" if f8 == "represented" else "open",
        "F8: the pre-action state probe on k8 pairs the model does not register behaviourally")
    row("failed inference from a registered state (SB)",
        "supported" if (f8 == "represented" and f10 == "the outcome follows the state less than the state question does")
        else "disfavoured" if f10 in ("the outcome follows the state as much as the state question does",
                                      "the outcome follows the state more than the state question does") else "open",
        "F8 with F10 (the same pre-action push at the history's end, outcome against action-shown state question, k8)")
    row("action presupposition (SB)", "descriptive only",
        "presupposition index of the question-position probe and the behavioural FCA-FC shift (secondary; the "
        "question wording also changes)")
    f2 = R("F2")
    cg = fam.get("F2", {}).get("card_over_goal") or {}
    frac = (f"; card reproduces {cg['est']:.2f} of the goal effect (95% {cg['lo']:.2f} to {cg['hi']:.2f})"
            if cg and np.isfinite(cg.get("est", float("nan"))) and not fam.get("F2", {}).get("gate") else "")
    row("semantic priming by the goal object's mention (LS)",
        "supported" if f2 == "equal words reproduce the goal effect" else
        "insufficient alone" if f2 == "goal role adds beyond equal words" else "open",
        "F2 (goal level-0 effect minus equal-words card effect, gated on a goal effect)" + frac)
    f5, f6 = R("F5"), R("F6")
    row("generic success or answer bias (LS)",
        "supported" if (f5 == "generic yes push" and f6 == "unrelated questions move") else
        "disfavoured" if (f5 == "content-specific success push" and f6 == "unrelated questions unmoved") else "open",
        "F5 and F6")
    sb_b = m.get("sets", {}).get("sb", {}).get("behaviour", {})
    reg_eff = sb_b.get("goal_effect_registered_failures")
    reg_ok = bool(reg_eff and reg_eff["lo"] > 0)
    row("belief distortion (SB): the goal changes the represented state",
        "supported" if f11 == "the goal moves the pre-action state toward success" else
        "disfavoured" if f11 == "the pre-action state is unmoved by the goal" else "open", "F11")
    row("residual distortion after correct registration (SB)",
        "supported" if (f11 == "the pre-action state is unmoved by the goal" and reg_ok) else
        "disfavoured" if f11 == "the goal moves the pre-action state toward success" else "open",
        "F11 unmoved, and a goal effect on internally registered failures (lower bound above 0)")
    row("residual distortion after correct registration (LS)", "not mapped",
        "no registration measure in LS; F1 is reported as code sharing only")
    f3, f4 = R("F3"), R("F4")
    row("legitimate evidence use (LS)",
        "not separable" if (f3 or "").endswith("above 0.5)") else
        "the legitimate part uses the label's evidence route" if f3 == "shares the code" else
        "the legitimate part does not use the label's evidence route" if f3 == "does not share the code" else "open",
        "F3 (excess of level 2 over level 0, gated on the label being used as evidence)")
    row("goal treated as evidence where it carries none (LS)",
        "not separable" if (f4 or "").endswith("above 0.5)") else
        "supported" if f4 == "shares the code" else "disfavoured" if f4 == "does not share the code" else "open",
        "F4 (with the joint rule on the cosine of the evidence and state directions)")
    return rows


def report_md(m: dict) -> str:
    lines = [f"# IV2 analysis report: {m['model']}", "", "Primary family (Holm within model):", "",
             "| Test | What | Estimate [95%] | p (Holm) | Reading |", "|---|---|---|---|---|"]
    for k in sorted(m["family"], key=lambda x: int(x[1:])):
        v = m["family"][k]
        e = v["est"]
        lines.append(f"| {k} | {v['what']} | {e.get('est', float('nan')):.3f} [{e.get('lo', float('nan')):.3f}, "
                     f"{e.get('hi', float('nan')):.3f}] | {v['holm']['p_holm']:.4f} | {m['readings'][k]} |")
    lines += ["", "Explanations:", "", "| Explanation | Verdict | Basis |", "|---|---|---|"]
    for r in m["explanations"]:
        lines.append(f"| {r['explanation']} | {r['verdict']} | {r['basis']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.iv2.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sb-items", default=PL.SB_ITEMS_PATH)
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / a.model / "analysis"
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out}/metrics.json exists: the analysis runs once")
    sb = ST.sb_load(a.sb_items) if Path(a.sb_items).exists() else None
    m = analyse(root, a.model, sb)
    m["provenance"] = SG.git_state()
    SG.write_atomic(out / "metrics.json", m)
    (out / "report.tmp.md").write_text(report_md(m))
    (out / "report.tmp.md").replace(out / "report.md")
    print(report_md(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
