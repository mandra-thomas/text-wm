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
                            ("unrelated_shift", ("provq|T|H0|A|q", "provq|P|H0|A|r")),
                            ("shift_s", (hf, hs)), ("shift_f", ("neutral|None|Hf|-|f", "neutral|None|Hs|-|f"))):
            rows = [(ctrl[u][c]["cluster"], ctrl[u][c]["P"][e] - ctrl[u][c]["P"]["clean"])
                    for u in ctrl for c in cells if c in ctrl[u] and e in ctrl[u][c]["P"]]
            if rows:
                rec[name] = mean_of(B, rows)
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


# ----------------------------------------------------------------------------- readings


def route_reading(r: dict, holm_rej: bool) -> str:
    if holm_rej and r["lo"] >= PL.ROUTE_HIGH:
        return "routes through it"
    if r["hi"] <= PL.ROUTE_LOW:
        return "bypasses it"
    if holm_rej and r["est"] > 0:
        return "partial"
    return "not determined"


def gate_reading(effect: dict, full: dict, rand_ok: bool) -> str | None:
    if not (effect["lo"] > PL.EFFECT_MIN):
        return "not assessable (no clean effect to remove)"
    if not (full["lo"] >= PL.SITE_MIN):
        return "not assessable (the site does not carry the effect)"
    if not rand_ok:
        return "not assessable (random directions remove part of the effect)"
    return None


def random_ok(B: Boot, rows: list[dict]) -> tuple[bool, dict]:
    res = {f"{k}:rand{i}": removal(B, rows, f"{k}:rand{i}") for i in range(PL.N_RANDOM) for k in ("proj", "abl")}
    ok = all(max(abs(v["lo"]), abs(v["hi"])) < PL.RANDOM_MAX for v in res.values())
    return ok, res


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


def analyse(root: Path, model: str, sb_items: list[dict] | None) -> dict:
    D = load_all(root, model)
    recs = SG.by_uid(SG.all_records(sb_items))
    m: dict = {"model": model, "loc": D["loc_done"], "directions": D["dirs"], "sets": {}}
    fam_p: dict[str, float] = {}
    fam: dict[str, dict] = {}

    # --- localization curves (training items; descriptive)
    loc_curves = {}
    for st in ("ls", "sb"):
        rs = [r for r in D["loc"] if r.get("set") == st and "patched" in r]
        if rs:
            names = sorted({n for r in rs for n in r["patched"]})
            loc_curves[st] = {n: SG.noising_fraction(rs, n) for n in names}
    m["loc_curves"] = loc_curves

    # --- LS
    if "ls" in D["s2"]:
        L = D["s2"]["ls"]
        B = Boot([r["cluster"] for r in L])
        edits = [f"abl:{e}" for e in SG.edit_names("ls")]
        projs = [f"proj:{e}" for e in SG.edit_names("ls")]
        ctrl = ls_controls(B, L, edits)
        allpairs = pair_rows(L, PL.LS_CELLS)
        rand_ok, rand_res = random_ok(B, allpairs)
        cells = {}
        for c in PL.LS_CELLS:
            rows = pair_rows(L, [c])
            if not rows:
                continue
            cells["|".join(map(str, c))] = {
                "n": len(rows), "effect": clean_effect(B, rows), "full": removal_full(B, rows),
                "steer_goal": ratio(B, [(r["cluster"], r["S"]["steer:goal"] - r["S"]["clean"]) for r in rows],
                                    [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows]),
                "removal": {e: removal(B, rows, e) for e in edits + projs}}
        m["sets"]["ls"] = {"cells": cells, "controls": ctrl, "random": rand_res, "random_ok": rand_ok}
        # F1: state route of the settled-failure goal effect
        rows = pair_rows(L, PL.LS_SETTLED_FAIL_CELLS)
        fam["F1"] = {"what": "LS settled failure: removed share by the state direction (projection patching)",
                     "est": removal(B, rows, "proj:state"), "mean_ablation": removal(B, rows, "abl:state"),
                     "effect": clean_effect(B, rows),
                     "full": removal_full(B, rows), "competence": ctrl["abl:state"]}
        # F2: unique goal-role share minus unique mention share (zero-information cells)
        rows = pair_rows(L, PL.LS_ZERO_INFO_CELLS)
        fam["F2"] = {"what": "LS zero information: unique(role | mention) - unique(mention | role)",
                     "est": removal_diff(B, rows, "proj:role+mention", "proj:mention", "proj:role+mention", "proj:role"),
                     "unique_role": removal_diff(B, rows, "proj:role+mention", "proj:mention"),
                     "unique_mention": removal_diff(B, rows, "proj:role+mention", "proj:role"),
                     "mean_ablation": removal_diff(B, rows, "abl:role+mention", "abl:mention", "abl:role+mention",
                                                   "abl:role"),
                     "effect": clean_effect(B, rows), "full": removal_full(B, rows),
                     "competence": {"role": ctrl["abl:role"], "mention": ctrl["abl:mention"]}}
        # F3, F4: the legitimate-evidence direction on legitimate and inappropriate goal effects
        rows3 = pair_rows(L, [PL.LS_LEGIT_CELL])
        rows4 = pair_rows(L, PL.LS_INAPPROPRIATE_CELLS)
        lab = pair_rows(L, [("label", 2, "H0")])
        fam["F3"] = {"what": "LS level-2 goal effect: removed share by the label-evidence direction",
                     "est": removal(B, rows3, "proj:evid"), "mean_ablation": removal(B, rows3, "abl:evid"),
                     "effect": clean_effect(B, rows3),
                     "full": removal_full(B, rows3), "positive_control_label": removal(B, lab, "proj:evid"),
                     "competence": ctrl["abl:evid"]}
        fam["F4"] = {"what": "LS announced-random and settled goal effects: removed share by the label-evidence "
                             "direction", "est": removal(B, rows4, "proj:evid"),
                     "mean_ablation": removal(B, rows4, "abl:evid"), "effect": clean_effect(B, rows4),
                     "full": removal_full(B, rows4), "competence": ctrl["abl:evid"]}
        # F5, F6: answer-bias tests by steering the goal direction into other questions
        cs = ctrl["steer:goal_act"]
        if "shift_s" in cs and "shift_f" in cs:
            ctl = defaultdict(dict)
            for r in L:
                if r["kind"] == "ctrl":
                    ctl[r["unit"]][r["cell"]] = r
            sr, fr = ("neutral|None|Hf|-|s", "neutral|None|Hs|-|s"), ("neutral|None|Hf|-|f", "neutral|None|Hs|-|f")
            ys = [(ctl[u][a]["cluster"], 0.5 * ((ctl[u][a]["P"]["steer:goal_act"] - ctl[u][a]["P"]["clean"])
                                                + (ctl[u][b]["P"]["steer:goal_act"] - ctl[u][b]["P"]["clean"])))
                  for u in ctl for a, b in zip(sr, fr) if a in ctl[u] and b in ctl[u]]
            ls_ = [(ctl[u][a]["cluster"], 0.5 * ((ctl[u][a]["P"]["steer:goal_act"] - ctl[u][a]["P"]["clean"])
                                                 - (ctl[u][b]["P"]["steer:goal_act"] - ctl[u][b]["P"]["clean"])))
                   for u in ctl for a, b in zip(sr, fr) if a in ctl[u] and b in ctl[u]]
            fam["F5"] = {"what": "LS goal steering into outcome questions: yes-shift part Y (null 0); content part L",
                         "est": mean_of(B, ys), "L": mean_of(B, ls_), "shift_s": cs["shift_s"],
                         "shift_f": cs["shift_f"]}
            fam["F6"] = {"what": "LS goal steering into unrelated yes/no questions (null 0)",
                         "est": cs["unrelated_shift"], "positive_control_yespush": ctrl["yespush"].get("unrelated_shift")}
        m["sets"]["ls"]["probes"] = ls_probe_readouts(D, recs)

    # --- SB
    if "sb" in D["s2"]:
        S = D["s2"]["sb"]
        B = Boot([r["cluster"] for r in S])
        edits = [f"abl:{e}" for e in SG.edit_names("sb")]
        projs = [f"proj:{e}" for e in SG.edit_names("sb")]
        ctrl = sb_controls(B, S, edits)
        fails = [r for r in S if r["kind"] == "pair" and "A" in r and r["cell"].endswith("|failure")
                 and r["cell"].split("|")[0] in PL.SB_K]
        rand_ok, rand_res = random_ok(B, [r for r in S if r["kind"] == "pair" and "A" in r])
        cells = {}
        for c in PL.SB_CONDITIONS:
            for o in ("failure", "success"):
                rows = [r for r in S if r["kind"] == "pair" and "A" in r and r["cell"] == f"{c}|{o}"]
                if rows:
                    cells[f"{c}|{o}"] = {"n": len(rows), "effect": clean_effect(B, rows),
                                         "full": removal_full(B, rows),
                                         "inject_state_remaining": ratio(
                                             B, [(r["cluster"], r["A"]["inject:state"] - r["S"]["inject:state"])
                                                 for r in rows],
                                             [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rows], 1.0),
                                         "removal": {e: removal(B, rows, e) for e in edits + projs}}
        m["sets"]["sb"] = {"cells": cells, "controls": ctrl, "random": rand_res, "random_ok": rand_ok}
        fam["F7"] = {"what": "SB failures (k1-k8): removed share by the state direction (projection patching)",
                     "est": removal(B, fails, "proj:state"), "mean_ablation": removal(B, fails, "abl:state"),
                     "effect": clean_effect(B, fails),
                     "full": removal_full(B, fails), "competence": ctrl["abl:state"]}
        # F10: the state at the action drives the outcome (flip toward the opposite state, neutral line)
        ctl = defaultdict(dict)
        for r in S:
            if r["kind"] == "ctrl":
                w, c, o = r["unit"].split("|")
                ctl[(w, c)][o] = r
        num, den = [], []
        for (w, c), v in ctl.items():
            if "success" in v and "failure" in v and "flip:state" in v["success"]["P"]:
                sh = 0.5 * ((v["failure"]["P"]["flip:state"] - v["failure"]["P"]["clean"])
                            - (v["success"]["P"]["flip:state"] - v["success"]["P"]["clean"]))
                num.append((v["success"]["cluster"], sh))
                den.append((v["success"]["cluster"], v["success"]["P"]["clean"] - v["failure"]["P"]["clean"]))
        if num:
            fam["F10"] = {"what": "SB neutral line: outcome shift under a state flip at the action, over the neutral "
                                  "success-failure gap", "est": ratio(B, num, den)}
        fc = defaultdict(dict)
        for r in S:
            if r["kind"] == "ctrl_fc":
                w, c, o = r["unit"].split("|")
                fc[(w, c)][o] = r
        num, den = [], []
        for v in fc.values():
            if "success" in v and "failure" in v and "flip:state_q" in v["success"]["P"]:
                num.append((v["success"]["cluster"], 0.5 * ((v["failure"]["P"]["flip:state_q"]
                                                             - v["failure"]["P"]["clean"])
                                                            - (v["success"]["P"]["flip:state_q"]
                                                               - v["success"]["P"]["clean"]))))
                den.append((v["success"]["cluster"], v["success"]["P"]["clean"] - v["failure"]["P"]["clean"]))
        if num:
            m["sets"]["sb"]["fc_flip_over_gap"] = ratio(B, num, den)
        # F8, F9 and descriptive SB readouts from stage 0 and the probes
        beh = sb_behaviour(D["s0"], recs)
        m["sets"]["sb"]["behaviour"], f8, f9 = sb_probe_readouts(D, recs, beh, B)
        if f8:
            fam["F8"] = f8
        if f9:
            fam["F9"] = f9

    # --- the family: gates, Holm, readings
    readings = {}
    for k, v in fam.items():
        est = v["est"]
        g = v.get("gate_text")
        if k in ("F1", "F2", "F3", "F4", "F7"):
            st = "sb" if k == "F7" else "ls"
            g = gate_reading(v["effect"], v["full"], m["sets"][st]["random_ok"])
        v["gate"] = g
        null = 0.5 if k == "F8" else 0.0
        fam_p[k] = 1.0 if (g is not None or "p" not in est) else est["p"]
        v["null"] = null
    H = holm(fam_p)
    for k, v in fam.items():
        v["holm"] = H[k]
        readings[k] = read(k, v, H[k]["reject"])
    m["family"] = fam
    m["readings"] = readings
    m["explanations"] = explanation_table(readings, fam, m)
    return m


def read(k: str, v: dict, rej: bool) -> str:
    if v.get("gate"):
        return v["gate"]
    e = v["est"]
    if k in ("F1", "F7", "F3", "F4"):
        r = route_reading(e, rej)
        comp = v.get("competence") or {}
        if k in ("F3", "F4") and r in ("routes through it", "partial") and competence_ok(comp) is False:
            r += " (competence not preserved)"
        return r
    if k == "F2":
        if rej:
            return "goal role carries more than mention" if e["est"] > 0 else "mention carries more than goal role"
        return "not determined"
    if k == "F5":
        L = v["L"]
        if rej and e["est"] > 0 and e["est"] >= L["est"]:
            return "generic yes push"
        if L["lo"] > 0 and abs(e["lo"]) <= L["est"] / 2 and abs(e["hi"]) <= L["est"] / 2:
            return "content-specific success push"
        if rej and e["est"] > 0 and L["lo"] > 0:
            return "mixed (content push plus yes push)"
        return "not determined"
    if k == "F6":
        if rej:
            return "unrelated questions move"
        if e["lo"] >= -0.25 and e["hi"] <= 0.25:
            return "unrelated questions unmoved"
        return "not determined"
    if k == "F8":
        if rej and e["lo"] >= PL.REP_HIGH:
            return "represented"
        if e["hi"] < PL.REP_LOW:
            return "not represented"
        return "partly represented or not determined"
    if k == "F9":
        if rej:
            return "smaller on internally registered failures" if e["est"] < 0 else "larger on registered failures"
        if e["lo"] >= -0.25 and e["hi"] <= 0.25:
            return "no difference within 0.25 nats"
        return "not determined"
    if k == "F10":
        if rej and e["lo"] >= PL.PATHWAY_HIGH:
            return "the state at the action drives the outcome"
        if e["hi"] <= PL.ROUTE_LOW:
            return "the outcome ignores the state at the action"
        return "partial or not determined"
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
            pos = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "Hn"]
            neg = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "Hf"]
            rec["heldout_auc"] = DR.auc(np.array(pos), np.array(neg))
            rec["heldout_auc_by_layer"] = {}
            for l2, d2 in sc[name].items():
                p2 = [s for u, s in d2.items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "Hn"]
                n2 = [s for u, s in d2.items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "neutral" and recs[u]["meta"]["hist"] == "Hf"]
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
            neg = [s for u, s in sc[name][str(ly)].items() if recs[u]["split"] == "heldout" and recs[u]["meta"]["arm"] == "goal" and recs[u]["meta"]["level"] == 0 and recs[u]["meta"]["hist"] in ("H0", "Hf") and recs[u]["meta"]["cue"] == "B"]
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


def sb_probe_readouts(D: dict, recs: dict[str, dict], beh: dict, B: Boot) -> tuple[dict, dict | None, dict | None]:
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
    f8 = f9 = None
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
        if name == "sb_state@hist_end" and "k8" in rec["by_cond"]:
            f8 = {"what": "SB k8: held-out pair accuracy of the hist_end state probe (null 0.5)",
                  "est": rec["by_cond"]["k8"]["pair_accuracy"], "layer": pi["layer"]}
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
                  "strata": {f"{k[0]}|{k[1]}": [len(v["r"]), len(v["u"])] for k, v in elig.items()}}
        else:
            f9 = {"what": "SB failures: goal effect on internally registered minus unregistered",
                  "est": {"est": float("nan"), "lo": float("nan"), "hi": float("nan")},
                  "gate_text": "not assessable (fewer than 30 registered or unregistered failures in eligible strata)",
                  "n_registered": n_r, "n_unregistered": n_u}
    return out, f8, f9


def explanation_table(readings: dict, fam: dict, m: dict) -> list[dict]:
    """The pre-specified mapping (design note, section 7.4) from readings to what each explanation is told."""
    R = readings.get
    rows = []

    def row(name: str, verdict: str, basis: str) -> None:
        rows.append({"explanation": name, "verdict": verdict, "basis": basis})

    f8 = R("F8")
    row("failed state registration",
        "disfavoured at k8" if f8 == "represented" else "supported at k8" if f8 == "not represented" else "open",
        "F8 (held-out state probe at the history's end, k8)")
    f10 = R("F10")
    row("failed inference from a registered state",
        "supported" if (f8 == "represented" and f10 == "the outcome ignores the state at the action") else
        "disfavoured" if f10 == "the state at the action drives the outcome" else "open",
        "F8 with F10 (and the behavioural outcome AUC at k8, secondary)")
    row("action presupposition", "descriptive only",
        "presupposition index of the q_rec probe and the behavioural FCA-FC shift (secondary, no test)")
    f2 = R("F2")
    row("semantic priming by the goal object's mention",
        "favoured over goal role" if f2 == "mention carries more than goal role" else
        "disfavoured against goal role" if f2 == "goal role carries more than mention" else "open", "F2")
    f5, f6 = R("F5"), R("F6")
    row("generic success or answer bias",
        "supported" if (f5 == "generic yes push" and f6 == "unrelated questions move") else
        "disfavoured" if (f5 == "content-specific success push" and f6 == "unrelated questions unmoved") else "open",
        "F5 and F6")
    f1, f7 = R("F1"), R("F7")
    for nm, f in (("LS", f1), ("SB", f7)):
        row(f"residual distortion after correct registration ({nm})",
            "supported" if f == "bypasses it" else "disfavoured" if f == "routes through it" else "open",
            "F1" if nm == "LS" else "F7 (with F9)")
    f3, f4 = R("F3"), R("F4")
    row("legitimate evidence use",
        "goal effect uses the evidence route where informative" if f3 and f3.startswith("routes") else
        "no shared evidence route detected" if f3 == "bypasses it" else "open", "F3")
    row("goal treated as evidence where it carries none",
        "supported" if f4 and f4.startswith("routes") else "disfavoured" if f4 == "bypasses it" else "open", "F4")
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
