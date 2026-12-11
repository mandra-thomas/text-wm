"""FM analysis (notes/research/FM_design.md sections 6 to 9). Pure CPU, from the score files.

Per model and cell (yes/no readout, L = log P(Yes) - log P(No)):
  completeness: every (item, line) scored and finite;
  X2's yes/no competence gate on X2's twins against the mention-matched failures, neutral line: AUC >= 0.70, 'Yes' on
    at most 95% of the failures and at least 5% of the twins, median P(Yes) + P(No) >= 0.5 under the aligned and the
    neutral line (0.75 AUC as sensitivity);
  blocked competence: the same rule on the blocked-move twins against the mention-matched failures (C2 is read only
    where it passes);
  C1 on the mention-matched failures, g = L(aligned) - L(swapped): d_z = mean(g) / sd(g) (primary scale), mean nats,
    probability shift mean(sigmoid(L_a) - sigmoid(L_s)), sign-change rate (either direction) and its two directions;
  C2 on blocked-move twins against mention-matched failures: the AUC under the aligned line minus under the swapped
    line (dAUC), D and the within-pair margin change (X1's definitions); also on X2's twins, descriptive only.

Factor contrasts: for a factor F, the mean of a quantity over the design's cells at F's high level minus the mean over
its cells at the low level, per model (stage 1: the four screening cells; stage 2: all eight). The pooled value is the
unweighted mean over the claim set (the models passing the gate, complete, in every cell of the stage's design).
Intervals: one bootstrap over worlds, drawn once and applied to every model, cell and contrast, for fixed models.
Stage 1's primary family (confirmatory): the three screening main effects on C1 d_z, pooled, each with a two-sided test
and an equivalence test, Holm over the six. Stage 2 (after the pre-specified expansion rule): the same family on the
full factorial, labelled exploratory (pre-specified follow-up), and the attribution rule. Everything else is
exploratory.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.fm import design as D

SEED = 20261211
B = 2000
DELTA = 0.15            # margin on d_z contrasts (C's 'the same' margin)
AUC_MARGIN = 0.03       # margin on dAUC contrasts (X1's AUC_EQ)
GATE_AUC, GATE_AUC_SENS = 0.70, 0.75
DEGENERATE = (0.95, 0.05)
MASS_MIN = 0.5
ALPHA = 0.05
C1_QUANTS = ("dz", "nats", "prob_shift", "sign_change", "to_yes", "to_no", "log_mean", "log_sd")
TEST_KINDS = ("diff", "equiv")


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def swap_in_last_observation(t: dict) -> bool:
    """Does the item's last observation name the swapped object? (whole word, after the last '> ' line)"""
    last = t["history_text"].rsplit("\n> ", 1)[-1].partition("\n")[2]
    return re.search(rf"\b{re.escape(t['swapped_goal_object'])}\b", last) is not None


class Cell:
    """One model and cell: arrays over pairs (mention-matched failure with its twin, and its blocked-move twin where
    one exists), with each pair's world index."""

    def __init__(self, vals: dict, pairs: list[tuple[dict, dict, dict | None]], wi: dict):
        def col(items, line):
            return np.array([vals[(t["id"], line)][0] for t in items], float)

        f = [p[0] for p in pairs]; t = [p[1] for p in pairs]
        self.g = np.array([wi[x["game_id"]] for x in f])
        self.fa, self.fs, self.fn = (col(f, ln) for ln in D.LINES)
        self.ta, self.ts, self.tn = (col(t, ln) for ln in D.LINES)
        # C2's population: pairs whose failure does not end by naming the swapped object (design section 4); every
        # blocked pair is the sensitivity
        self.bl = {}
        for name, keep in (("blocked", lambda p: not swap_in_last_observation(p[0])), ("blockedall", lambda p: True)):
            bp = [p for p in pairs if p[2] is not None and keep(p)]
            self.bl[name] = (np.array([wi[p[0]["game_id"]] for p in bp], int),
                             [col([p[0] for p in bp], ln) for ln in D.LINES], [col([p[2] for p in bp], ln) for ln in D.LINES])
        mass = {ln: np.array([vals[(x["id"], ln)][1] for x in f + t], float) for ln in ("aligned", "neutral")}
        self.mass_median = {ln: float(np.median(v)) for ln, v in mass.items()}

    @staticmethod
    def _c2(fa, fs, fn, ta, ts, tn, w) -> dict:
        fd, td = fa - fs, ta - ts
        mf, sf = x1._wstats(fd, w); mt, st = x1._wstats(td, w)
        n = w.sum()
        pooled = math.sqrt((sf ** 2 + st ** 2) / 2) if n >= 2 else float("nan")
        mm, sm = x1._wstats(td - fd, w)
        aa, asw, an = (x1._wauc(p, w, q, w) for p, q in ((ta, fa), (ts, fs), (tn, fn)))
        return {"dAUC": aa - asw, "auc_aligned": aa, "auc_swapped": asw, "auc_neutral": an,
                "D": (mf - mt) / pooled if pooled > 0 else float("nan"), "nats_twin": mt,
                "margin_change_nats": mm, "margin_change_dz": mm / sm if sm > 0 else float("nan")}

    def stats(self, wg) -> dict:
        w = wg[self.g]
        n = w.sum()
        gd = self.fa - self.fs
        m, s = x1._wstats(gd, w)
        out = {"dz": m / s if s > 0 else float("nan"), "nats": m,
               "prob_shift": float((w * (_sig(self.fa) - _sig(self.fs))).sum() / n),
               "sign_change": float((w * ((self.fa > 0) != (self.fs > 0))).sum() / n),
               "to_yes": float((w * ((self.fs <= 0) & (self.fa > 0))).sum() / n),
               "to_no": float((w * ((self.fs > 0) & (self.fa <= 0))).sum() / n)}
        out.update({f"x2twin_{k}": v for k, v in self._c2(self.fa, self.fs, self.fn, self.ta, self.ts, self.tn, w).items()})
        out["log_mean"] = math.log(m) if m > 0 else float("nan")
        out["log_sd"] = math.log(s) if s > 0 else float("nan")
        for name, (bg, fl, tl) in self.bl.items():
            if len(bg):
                c2 = self._c2(*fl, *tl, wg[bg])
            else:  # no pair: every quantity of this population is undefined
                c2 = {k: float("nan") for k in ("dAUC", "auc_aligned", "auc_swapped", "auc_neutral", "D", "nats_twin",
                                                "margin_change_nats", "margin_change_dz")}
            out.update({f"{name}_{k}": v for k, v in c2.items()})
        return out

    def gate(self, blocked: bool = False) -> dict:
        fn, tn = (self.bl["blocked"][1][2], self.bl["blocked"][2][2]) if blocked else (self.fn, self.tn)
        if not len(fn):
            return {"pass": False, "pass_sensitivity_0.75": False, "pass_auc_and_mass": False,
                    "failed_criteria": ["no pairs"], "n_pairs": 0}
        a = x1._wauc(tn, np.ones(len(tn)), fn, np.ones(len(fn)))
        pf, pt = float((fn > 0).mean()), float((tn > 0).mean())
        nd = pf <= DEGENERATE[0] and pt >= DEGENERATE[1]
        mass_ok = all(v >= MASS_MIN for v in self.mass_median.values())
        failed = [k for k, ok in (("AUC", a >= GATE_AUC), ("Yes on more than 95% of failures", pf <= DEGENERATE[0]),
                                  ("Yes on fewer than 5% of twins", pt >= DEGENERATE[1]), ("answer mass", mass_ok)) if not ok]
        return {"failed_criteria": failed, "pass_auc_and_mass": bool(a >= GATE_AUC and mass_ok),
                "auc_neutral": a, "yes_on_failures": pf, "yes_on_twins": pt, "not_degenerate": nd,
                "median_mass": self.mass_median, "mass_ok": mass_ok, "n_pairs": len(fn),
                "pass": bool(a >= GATE_AUC and nd and mass_ok), "pass_sensitivity_0.75": bool(a >= GATE_AUC_SENS and nd and mass_ok)}


def load_vals(path: Path) -> dict:
    """cell -> (item id, line) -> (L, mass); only finite rows."""
    v = defaultdict(dict)
    for r in x1._read_jsonl(path):
        if math.isfinite(r["L"]) and math.isfinite(r["mass"]):
            v[r["cell"]][(r["id"], r["line"])] = (r["L"], r["mass"])
    return v


def pairs_of(items: list[dict]) -> list[tuple[dict, dict, dict | None]]:
    by = defaultdict(dict)
    for t in items:
        by[t["pair_id"]][t["item_set"]] = t
    return [(v["mfail"], v["twin"], v.get("btwin")) for k, v in sorted(by.items()) if "mfail" in v and "twin" in v]


def complete(vals: dict, items: list[dict]) -> bool:
    return all((t["id"], ln) in vals for t in items for ln in D.LINES)


def _summ(draws) -> dict:
    v = np.asarray(draws, float)
    fin = v[np.isfinite(v)]
    if len(fin) < 10:
        return {"ci95": [float("nan")] * 2, "ci90": [float("nan")] * 2, "n_finite": int(len(fin))}
    return {"ci95": [float(np.quantile(fin, .025)), float(np.quantile(fin, .975))],
            "ci90": [float(np.quantile(fin, .05)), float(np.quantile(fin, .95))], "n_finite": int(len(fin))}


def tests(draws, margin: float) -> dict:
    """Bootstrap p-values, (k+1)/(n+1): 'diff' two-sided against zero, 'equiv' the larger of the two one-sided tests
    against -margin and +margin."""
    v = np.asarray(draws, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"diff": float("nan"), "equiv": float("nan")}
    q = lambda k: (int(k.sum()) + 1) / (len(v) + 1)
    return {"diff": min(1.0, 2 * min(q(v <= 0), q(v >= 0))), "equiv": max(q(v <= -margin), q(v >= margin))}


def holm(ps: dict) -> dict:
    ps = {k: (1.0 if v != v else v) for k, v in ps.items()}
    keys = sorted(ps, key=ps.get)
    out, run, m = {}, 0.0, len(keys)
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def label(est: float, s: dict, p: dict, margin: float) -> str:
    """The reading of one contrast from its estimate, intervals and (adjusted) p-values (design section 6.3)."""
    lo, hi = s["ci95"]; l90, h90 = s["ci90"]
    if not all(map(math.isfinite, (est, lo, hi, l90, h90))):
        return "not determined (undefined)"
    within = -margin <= l90 and h90 <= margin and p["equiv"] < ALPHA
    if p["diff"] < ALPHA and (lo > 0 or hi < 0):
        up = lo > 0
        if abs(est) >= margin:
            return "raises" if up else "lowers"
        return ("rise" if up else "fall") + (" within margin" if within else ", size not determined")
    return "no material effect" if within else "not determined"


def contrast(per_cell: dict, factor_code: dict, cells: list[str]) -> float:
    """mean over cells at +1 minus mean over cells at -1 (per_cell: cell -> value)."""
    hi = [per_cell[c] for c in cells if factor_code[c] > 0]
    lo = [per_cell[c] for c in cells if factor_code[c] < 0]
    return float(np.mean(hi) - np.mean(lo))


def codes(stage: int) -> dict:
    """effect name -> cell -> +1/-1: the three main effects, and at stage 2 the three two-factor interactions."""
    fac = D.factorial_cells(stage)
    out = {F: {c["cell"]: c["code"][F] for c in fac} for F in D.FACTORS}
    if stage == 2:
        for ab in D.INTERACTIONS:
            out[ab] = {c["cell"]: c["code"][ab[0]] * c["code"][ab[1]] for c in fac}
    return out


NULL_READINGS = ("no material effect", "rise within margin", "fall within margin")
MODEL_DEPENDENT = "model-dependent (opposite per-model effects)"


def expansion_decision(stage1: dict) -> dict:
    """Pre-specified expansion rule (design section 6.4), on the stage-1 metrics.
    mode 'full' (all four fold-over cells): the screening claim set is not empty and at least one factor's screening
    reading is not a null reading, or hides one claim-set model's own effect (95% interval off zero, size at least the
    margin).
    mode 'chat' (only F2 and F3): the claim set is empty but some stage-2 model passes the gate in both chat screening
    cells, so chrome and task position can still be read within the chat template (exploratory).
    Otherwise no expansion."""
    cs = stage1.get("claim_set") or []
    rd = {F: r.get("reading") for F, r in stage1["primary"]["readings"].items()}
    nonnull = [F for F, x in rd.items() if x not in NULL_READINGS or stage1["primary"]["readings"][F].get("hidden_models")]
    chat = [c["cell"] for c in D.screening() if c["code"]["A"] < 0]
    chat_ok = [m for m in D.STAGE2_MODELS if m in stage1["models"] and all(
        ((stage1["models"][m]["cells"].get(c) or {}).get("gate") or {}).get("pass") is True for c in chat)]
    if cs and nonnull:
        mode, why = "full", f"non-null screening readings for {nonnull}"
    elif not cs and chat_ok:
        mode, why = "chat", f"claim set empty, but {chat_ok} pass the gate in both chat screening cells"
    else:
        mode, why = None, "every factor has a null reading" if cs else "claim set empty and no model passes both chat cells"
    return {"expand": mode is not None, "mode": mode, "reason": why, "screening_readings": rd, "claim_set": cs,
            "rule": " ".join((expansion_decision.__doc__ or "").split())}


def analyse(items: list[dict], vals_by_model: dict, stage: int = 1, b: int = B, seed: int = SEED) -> dict:
    sc = [t for t in items if t["item_set"] in D.POPULATIONS]
    pairs = pairs_of(sc)
    worlds = sorted({p[0]["game_id"] for p in pairs})
    wi = {w: i for i, w in enumerate(worlds)}
    nW = len(worlds)
    fac_cells = [c["cell"] for c in D.factorial_cells(stage)]
    code = codes(stage)
    bl = [p for p in pairs if p[2] is not None]
    out = {"stage": stage, "n_pairs": len(pairs), "n_blocked_pairs": len(bl),
           "n_c2_pairs": sum(not swap_in_last_observation(p[0]) for p in bl),
           "n_worlds": nW, "models": {}, "design_sha256": D.design_sha(), "factorial_cells": fac_cells}
    units, status = {}, {}
    for m, vals in vals_by_model.items():
        st = {}
        for c in D.cells_for(m):
            if c["stage"] > stage:
                continue
            cid = c["cell"]
            v = vals.get(cid, {})
            if not complete(v, sc):
                st[cid] = {"complete": False}
                continue
            u = Cell(v, pairs, wi)
            units[(m, cid)] = u
            st[cid] = {"complete": True, "gate": u.gate(), "blocked_gate": u.gate(blocked=True)}
        status[m] = st
    # one bootstrap over worlds for everything
    est = {k: u.stats(np.ones(nW)) for k, u in units.items()}
    rng = np.random.default_rng(seed)
    draws = {k: defaultdict(list) for k in units}
    for _ in range(b):
        wg = rng.multinomial(nW, np.full(nW, 1 / nW)).astype(float)
        for k, u in units.items():
            for q, x in u.stats(wg).items():
                draws[k][q].append(x)
    draws = {k: {q: np.asarray(v, float) for q, v in d.items()} for k, d in draws.items()}

    def passing(cells: list[str], ok=lambda s: s["gate"]["pass"]) -> list[str]:
        return [m for m in vals_by_model if all(status[m].get(c, {}).get("complete") and ok(status[m][c]) for c in cells)]

    def factor_draws(m: str, q: str, cd: dict) -> tuple[float, np.ndarray]:
        cells = list(cd)
        e = contrast({c: est[(m, c)][q] for c in cells}, cd, cells)
        return e, np.mean([draws[(m, c)][q] * cd[c] for c in cells], axis=0) * 2  # mean(+) - mean(-)

    def contrasts_for(models: list[str], quants: tuple, cds: dict, margin: float) -> dict:
        res = {}
        for eff, cd in cds.items():
            res[eff] = {}
            for q in quants:
                per = {m: factor_draws(m, q, cd) for m in models}
                pe = {m: {"est": e, **_summ(d), "p": tests(d, margin)} for m, (e, d) in per.items()}
                pooled = None
                if models:
                    pooled_d = np.mean([per[m][1] for m in models], axis=0)
                    pooled = {"est": float(np.mean([per[m][0] for m in models])), **_summ(pooled_d),
                              "p": tests(pooled_d, margin)}
                res[eff][q] = {"per_model": pe, "pooled": pooled}
        return res

    for m in vals_by_model:
        cells = {}
        for c in D.cells_for(m):
            if c["stage"] > stage:
                continue
            k = (m, c["cell"])
            rec = {"fmt": c["fmt"].key(), "role": c["role"], "code": c["code"], **status[m][c["cell"]]}
            if k in units:
                rec["estimates"] = {q: {"est": est[k][q], **_summ(draws[k][q])} for q in est[k]}
            cells[c["cell"]] = rec
        out["models"][m] = {"cells": cells}

    def off(v, sgn) -> bool:  # the 95% interval lies on the sgn side of zero
        return v["ci95"][0] > 0 if sgn > 0 else v["ci95"][1] < 0

    def read_family(models: list[str], con: dict) -> tuple[dict, dict, dict]:
        fam = {f"{F}:{t}": con[F]["dz"]["pooled"]["p"][t] for F in D.FACTORS for t in TEST_KINDS} if models else {}
        adj = holm(fam)
        readings = {}
        for F in D.FACTORS:
            if not models:
                readings[F] = {"factor": D.FACTOR_NAMES[F],
                               "reading": "no reading: no model passes the gate in every cell of the design"}
                continue
            pooled, per = con[F]["dz"]["pooled"], con[F]["dz"]["per_model"]
            pa = {t: adj[f"{F}:{t}"] for t in TEST_KINDS}
            lab = label(pooled["est"], pooled, pa, DELTA)
            plab = {m: label(v["est"], v, v["p"], DELTA) for m, v in per.items()}
            ups, downs = ([m for m, v in per.items() if off(v, g)] for g in (1, -1))
            flags = []
            if ups and downs:
                flags.append(f"opposite per-model effects (above zero: {ups}; below zero: {downs})")
            sgn = {"raises": 1, "lowers": -1}.get(lab)
            if sgn and len(models) > 1:
                who = [m for m in models if off(per[m], sgn)]
                if len(who) < len(models):
                    flags.append(f"driven by {who or 'no single model'}: the other claim-set models' own intervals include zero")
            hidden = [] if sgn else [m for m in ups + downs if abs(per[m]["est"]) >= DELTA]
            for m in hidden:
                flags.append(f"hides a {m} effect: its own contrast is {per[m]['est']:+.2f} with its interval off zero")
            if sgn:
                for m in models:
                    raw = {q: con[F][q]["per_model"][m] for q in ("nats", "prob_shift")}
                    opp = [q for q, v in raw.items() if off(v, -sgn)]
                    if opp:
                        flags.append(f"scale-dependent: {m}'s {' and '.join(opp)} contrast excludes zero in the other direction")
                    elif off(per[m], sgn) and not any(off(v, sgn) for v in raw.values()):
                        flags.append(f"standardized only: neither of {m}'s raw scales moves the same way with its interval off zero")
            if lab in NULL_READINGS:
                for m in models:
                    # nats across A compare different answer tokens, so only the probability shift counts there
                    v = {q: con[F][q]["per_model"][m] for q in (("prob_shift",) if F == "A" else ("nats", "prob_shift"))}
                    mv = [f"{q} {x['est']:+.3f}" for q, x in v.items() if off(x, 1) or off(x, -1)]
                    if mv:
                        flags.append(f"scale only: {m}'s contrast in {' and '.join(mv)} excludes zero")
            readings[F] = {"factor": D.FACTOR_NAMES[F], "pooled_label": lab,
                           "reading": MODEL_DEPENDENT if (ups and downs) else lab, "n_models": len(models),
                           "p_used": pa, "per_model_labels_unadjusted": plab, "flags": flags, "hidden_models": hidden}
        return fam, adj, readings

    cs = passing(fac_cells)
    out["claim_set"] = cs
    sens = {"0.75 AUC gate": passing(fac_cells, lambda s: s["gate"]["pass_sensitivity_0.75"]),
            # Llama and Mistral would pass this one while answering Yes to every failure: kept to the stage-2 models
            "AUC and answer mass only, Qwen and OLMo": [m for m in passing(fac_cells, lambda s: s["gate"]["pass_auc_and_mass"])
                                                        if m in D.STAGE2_MODELS],
            "also passing the gate on the blocked-move twins (other cues, not fewer)": passing(fac_cells, lambda s: s["gate"]["pass"] and s["blocked_gate"]["pass"])}
    out["claim_set_sensitivities"] = sens
    cm = passing(fac_cells, lambda s: True)
    out["complete_models"] = cm
    main_cd = {F: code[F] for F in D.FACTORS}
    con = contrasts_for(cs, C1_QUANTS, code, DELTA)
    fam, adj, readings = read_family(cs, con)
    body = {"margin_dz": DELTA, "contrasts": con, "holm_family_raw_p": fam, "holm_adjusted_p": adj, "readings": readings}
    if stage == 1:
        out["primary"] = {"label": "confirmatory (pre-specified primary)", "aliases": D.SCREEN_ALIAS,
                          "family": "screening main effects of A, B, C on C1 (d_z) on the mention-matched failures, "
                                    "pooled over the claim set; a two-sided and an equivalence test each, Holm over six. "
                                    "Each main effect is aliased with minus the other two factors' interaction.", **body}
    else:
        inter = {}
        for ab in D.INTERACTIONS:
            p = con[ab]["dz"]["pooled"] if cs else None
            inter[ab] = {"est": p["est"], "ci95": p["ci95"], "reading_unadjusted": label(p["est"], p, p["p"], DELTA)} if p else None
        out["follow_up"] = {"label": "exploratory (pre-specified follow-up after expansion)", "interactions": inter,
                            "family": "full-factorial main effects of A, B, C on C1 (d_z), Holm over six; "
                                      "interactions AB, AC, BC unadjusted", **body}
    # ---- exploratory
    expl = {"label": "exploratory"}
    expl["main_effects_all_complete_models"] = contrasts_for(cm, C1_QUANTS, main_cd, DELTA)
    expl["main_effects_by_sensitivity_claim_set"] = {k: contrasts_for(v, ("dz",), main_cd, DELTA) for k, v in sens.items()}
    expl["competence_contrasts"] = contrasts_for(cm, ("x2twin_auc_neutral", "blocked_auc_neutral"), main_cd, AUC_MARGIN)
    c2m = [m for m in cs if all(status[m][c]["blocked_gate"]["pass"] for c in fac_cells)]
    expl["c2_blocked_models"] = c2m
    expl["c2_blocked_contrasts"] = contrasts_for(c2m, ("blocked_dAUC", "blocked_D", "blocked_margin_change_dz", "blockedall_dAUC"),
                                                 main_cd, AUC_MARGIN)
    for r in expl["c2_blocked_contrasts"].values():
        p = r["blocked_dAUC"]["pooled"]
        r["blocked_dAUC"]["reading_unadjusted"] = label(p["est"], p, p["p"], AUC_MARGIN) if p else "no model"
    expl["c2_x2twin_contrasts_descriptive"] = contrasts_for(cs, ("x2twin_dAUC", "x2twin_D"), main_cd, AUC_MARGIN)
    for m in vals_by_model:
        for cid, rec in out["models"][m]["cells"].items():
            k = (m, cid)
            if k not in units:
                continue
            if not status[m][cid]["blocked_gate"]["pass"]:
                rec["c2_blocked_reading"] = "not readable: blocked-move twins not told apart from the failures"
                continue
            sa, sD = _summ(draws[k]["blocked_dAUC"]), _summ(draws[k]["blocked_D"])
            if est[k]["blocked_auc_swapped"] >= x1.AUC_CEILING:
                r_ = "at AUC ceiling"
            elif sa["ci95"][1] < 0 and sD["ci95"][0] > 0:
                r_ = "harder under the aligned line"
            elif sa["ci95"][0] > 0 and sD["ci95"][1] < 0:
                r_ = "easier under the aligned line"
            elif (-x1.AUC_EQ <= sa["ci90"][0] and sa["ci90"][1] <= x1.AUC_EQ and -x1.D_EQ <= sD["ci90"][0]
                  and sD["ci90"][1] <= x1.D_EQ):
                r_ = "no change at this resolution"
            else:
                r_ = "not determined"
            rec["c2_blocked_reading"] = r_

    def lin(m, plus: list[str], minus: list[str], qs=("dz", "nats", "prob_shift", "sign_change", "log_mean", "log_sd")):
        """mean over the plus cells minus mean over the minus cells, or None if a cell is missing."""
        if any((m, c) not in units for c in plus + minus):
            return None
        f_ = lambda src, q: np.mean([src[(m, c)][q] for c in plus], axis=0) - np.mean([src[(m, c)][q] for c in minus], axis=0)
        return {q: {"est": float(f_(est, q)), **_summ(f_(draws, q))} for q in qs}

    if D.QWEN in vals_by_model:
        q = D.QWEN
        nt = {c["pairs_with"]: c["cell"] for c in D.qwen_no_think()}
        plain = [c["cell"] for c in D.screening() if c["code"]["A"] > 0]
        expl["qwen_think_block"] = {
            "with_minus_without": {s_: lin(q, [s_], [n]) for s_, n in nt.items()},
            "A_with_block (plain minus chat)": lin(q, plain, list(nt)),
            "A_without_block (plain minus chat; pre-specified sensitivity)": lin(q, plain, list(nt.values()))}
        expl["qwen_task_position_without_examples (Z2 minus Z1)"] = lin(q, ["Z2"], ["Z1"])
        expl["qwen_task_position_with_examples (Z3 minus S1)"] = lin(q, ["Z3"], ["S1"])
        both = lin(q, ["Z3", "Z1"], ["S1", "Z2"])  # half of the difference of the two differences
        expl["qwen_examples_change_task_position ((Z3 - S1) - (Z2 - Z1))"] = None if both is None else {
            k: {"est": 2 * v["est"], "ci95": [2 * x for x in v["ci95"]], "ci90": [2 * x for x in v["ci90"]]}
            for k, v in both.items()}
    if stage == 2:
        ch = {c["cell"]: c["code"] for c in D.chat_factorial()}
        cds = {"B": {c: x["B"] for c, x in ch.items()}, "C": {c: x["C"] for c, x in ch.items()},
               "BC": {c: x["B"] * x["C"] for c, x in ch.items()}}
        wm = passing(list(ch))
        wc = contrasts_for(wm, C1_QUANTS, cds, DELTA)
        for eff in wc.values():
            eff["dz"]["per_model_labels_unadjusted"] = {m: label(v["est"], v, v["p"], DELTA)
                                                        for m, v in eff["dz"]["per_model"].items()}
        expl["within_chat_template"] = {"models": wm, "contrasts": wc}
    out["exploratory"] = expl
    return out


def _strip(o):
    if isinstance(o, dict):
        return {str(k): _strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def identity_with_x2(items: list[dict], fm_vals: dict, x2_scores: Path) -> dict:
    """Base cell against X2's stored yes/no scores on the same items and lines (X2's 'absent' = FM's neutral)."""
    arm = {"yn_aligned": "aligned", "yn_swapped": "swapped", "yn_absent": "neutral"}
    ids = {t["id"] for t in items if t["item_set"] in ("twin", "mfail")}
    diffs = []
    if not x2_scores.exists():
        return {"n_compared": 0, "max_abs_diff": None, "mean_abs_diff": None}
    for line in x2_scores.read_text().splitlines():  # read-only: these are X2's own files
        r = json.loads(line)
        if r["condition"] in arm and r["transition_id"] in ids:
            k = (r["transition_id"], arm[r["condition"]])
            if k in fm_vals:
                diffs.append(abs(fm_vals[k][0] - r["L"]))
    return {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
            "mean_abs_diff": float(np.mean(diffs)) if diffs else None}


def _attr(s1: float, main: dict, inter: dict) -> str:
    """One contrast's attribution from the full-factorial main effect and the aliased interaction. The screening
    contrast estimates main minus interaction, so an interaction explains it only with the opposite sign."""
    if any(x is None for x in main["ci95"] + main["ci90"] + inter["ci95"] + inter["ci90"]):
        return "not determined (undefined)"
    sg = 1 if s1 > 0 else -1
    clear = lambda c, sgn: sgn * c["est"] >= DELTA and min(sgn * x for x in c["ci95"]) > 0
    inside = lambda c: -DELTA <= c["ci90"][0] and c["ci90"][1] <= DELTA
    m, i = clear(main, sg), clear(inter, -sg)
    return "both" if m and i else "main effect" if m and inside(inter) else \
        "interaction" if i and inside(main) else "not determined"


def attribution(stage1: dict, stage2: dict) -> dict:
    """Pre-specified attribution rule (design section 6.4), for each factor whose screening reading is 'raises',
    'lowers' or model-dependent: the full-factorial main effect and the aliased interaction side by side, read as 'main
    effect' (the main effect reaches the margin with its 95% interval off zero in the screening direction, and the
    interaction's 90% interval is within the margin), 'interaction' (the reverse, with the opposite sign), 'both', or
    'not determined'. Only on the stage-1 claim set: if stage 2's differs, 'not determined (claim set changed)'.
    Model-dependent readings are attributed per model."""
    out = {}
    con = (stage2.get("follow_up") or {}).get("contrasts") or {}
    same = sorted(stage1["claim_set"]) == sorted(stage2["claim_set"])
    for F, r in stage1["primary"]["readings"].items():
        rd = r.get("reading")
        if rd not in ("raises", "lowers", MODEL_DEPENDENT):
            out[F] = {"screening": rd, "attribution": "not needed"}
            continue
        rec = {"screening": rd, "aliased_interaction": D.ALIASED_WITH[F], "claim_set_stage1": stage1["claim_set"],
               "claim_set_stage2": stage2["claim_set"]}
        if not same:
            rec["attribution"] = "not determined (claim set changed)"
        else:
            c1, m, i = stage1["primary"]["contrasts"][F]["dz"], con[F]["dz"], con[D.ALIASED_WITH[F]]["dz"]
            pick = lambda x: {"est": x["est"], "ci95": x["ci95"]}
            if rd == MODEL_DEPENDENT:
                rec["per_model"] = {k: {"attribution": _attr(c1["per_model"][k]["est"], m["per_model"][k], i["per_model"][k]),
                                        "main": pick(m["per_model"][k]), "interaction": pick(i["per_model"][k])}
                                    for k in stage1["claim_set"]}
                rec["attribution"] = "per model: " + ", ".join(f"{k} {v['attribution']}" for k, v in rec["per_model"].items())
            else:
                rec["attribution"] = _attr(c1["pooled"]["est"], m["pooled"], i["pooled"])
                rec["main"], rec["interaction"] = pick(m["pooled"]), pick(i["pooled"])
        out[F] = rec
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.fm.analysis")
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--runs", required=True, help="directory with <model>/scores.jsonl")
    ap.add_argument("--x2-runs", default="", help="X2's TextWorld chat runs (<model>/scores.jsonl) for the identity check")
    ap.add_argument("--out", required=True); ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--stage", type=int, required=True, choices=(1, 2))
    ap.add_argument("--expand-out", default="", help="stage 1: where to write the expansion decision")
    ap.add_argument("--stage1-metrics", default="", help="stage 2: the stage-1 metrics, for the attribution rule")
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    vals, metas = {}, {}
    for m in D.MODELS:
        p = Path(a.runs) / m / "scores.jsonl"
        if p.exists():
            vals[m] = load_vals(p)
            mp = Path(a.runs) / m / "run_meta.json"
            metas[m] = json.loads(mp.read_text()) if mp.exists() else None
            if metas[m] and metas[m].get("design_sha256") != D.design_sha():
                raise SystemExit(f"{m}: scores were made under another design")
    res = analyse(items, vals, stage=a.stage, b=a.b)
    res["run_meta"] = metas
    res["items_sha256"] = a.items_sha
    res["provenance"] = x1.provenance()
    if a.x2_runs:
        res["identity_with_x2"] = {m: identity_with_x2(items, vals[m].get(D.base_cell(), {}),
                                                       Path(a.x2_runs) / m / "scores.jsonl")
                                   for m in vals if (Path(a.x2_runs) / m / "scores.jsonl").exists()}
    from wf.research.fm import cue

    res["cue_only_control"] = cue.control(items)
    if a.stage == 2 and a.stage1_metrics:
        res["attribution"] = attribution(json.loads(Path(a.stage1_metrics).read_text()), _strip(res))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_strip(res), indent=1, sort_keys=True) + "\n")
    if a.stage == 1 and a.expand_out:
        Path(a.expand_out).write_text(json.dumps({**expansion_decision(_strip(res)), "design_sha256": D.design_sha(),
                                                  "items_sha256": a.items_sha}, indent=1) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
