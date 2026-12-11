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
Intervals: one bootstrap over worlds, drawn once and applied to every model, cell and contrast. Stage 1's primary
family (confirmatory): the three screening main effects on C1 d_z, pooled, each with a raise, a lower and an
equivalence test, Holm over the nine. Stage 2 (after the pre-specified expansion rule): the same family on the full
factorial, labelled exploratory (pre-specified follow-up), and the attribution rule. Everything else is exploratory.
"""
from __future__ import annotations

import argparse
import json
import math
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
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05
C1_QUANTS = ("dz", "nats", "prob_shift", "sign_change", "to_yes", "to_no")


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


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
        bp = [p for p in pairs if p[2] is not None]
        self.bg = np.array([wi[p[0]["game_id"]] for p in bp], int)
        self.bfa, self.bfs, self.bfn = (col([p[0] for p in bp], ln) for ln in D.LINES)
        self.ba, self.bs, self.bn = (col([p[2] for p in bp], ln) for ln in D.LINES)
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
        if len(self.bg):
            bw = wg[self.bg]
            out.update({f"blocked_{k}": v for k, v in
                        self._c2(self.bfa, self.bfs, self.bfn, self.ba, self.bs, self.bn, bw).items()})
        else:  # no blocked-move twin built: every C2 quantity on that population is undefined
            out.update({f"blocked_{k}": float("nan") for k in ("dAUC", "auc_aligned", "auc_swapped", "auc_neutral", "D",
                                                               "nats_twin", "margin_change_nats", "margin_change_dz")})
        return out

    def gate(self, blocked: bool = False) -> dict:
        fn, tn = (self.bfn, self.bn) if blocked else (self.fn, self.tn)
        if not len(fn):
            return {"pass": False, "pass_sensitivity_0.75": False, "n_pairs": 0}
        a = x1._wauc(tn, np.ones(len(tn)), fn, np.ones(len(fn)))
        pf, pt = float((fn > 0).mean()), float((tn > 0).mean())
        nd = pf <= DEGENERATE[0] and pt >= DEGENERATE[1]
        mass_ok = all(v >= MASS_MIN for v in self.mass_median.values())
        return {"auc_neutral": a, "yes_on_failures": pf, "yes_on_twins": pt, "not_degenerate": nd,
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


def _p_above(draws, m) -> float:
    v = np.asarray(draws, float)
    v = v[np.isfinite(v)]
    return float((v <= m).mean()) if len(v) else float("nan")


def tests(draws, margin: float) -> dict:
    d = np.asarray(draws, float)
    return {"raise": _p_above(d, 0.0), "lower": _p_above(-d, 0.0),
            "equiv": max(_p_above(d, -margin), _p_above(-d, -margin))}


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
    within = -margin <= l90 and h90 <= margin and p["equiv"] < ALPHA_EQ
    if lo > 0 and p["raise"] < ALPHA_SUP:
        if est >= margin:
            return "raises"
        return "small rise, within margin" if within else "small rise (below margin)"
    if hi < 0 and p["lower"] < ALPHA_SUP:
        if est <= -margin:
            return "lowers"
        return "small fall, within margin" if within else "small fall (below margin)"
    if within:
        return "no material effect"
    return "not determined"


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


NULL_READINGS = ("no material effect", "small rise, within margin", "small fall, within margin")


def expansion_decision(stage1: dict) -> dict:
    """Pre-specified expansion rule (design section 6.4), evaluated on the stage-1 metrics: run the fold-over half
    if the screening claim set is not empty and at least one factor's screening reading is not a null reading (no
    material effect, or a detectable change within the margin). Otherwise the screening has either nothing to read or
    already shows that no factor moves C1 by the margin, and de-aliasing would not change that reading."""
    cs = stage1.get("claim_set") or []
    rd = {F: r.get("reading") for F, r in stage1["primary"]["readings"].items()}
    nonnull = [F for F, x in rd.items() if x not in NULL_READINGS]
    expand = bool(cs) and bool(nonnull)
    why = ("claim set empty: no confirmatory reading to de-alias" if not cs else
           f"non-null screening readings for {nonnull}" if nonnull else "every factor reads a null reading")
    return {"expand": expand, "pass": expand, "reason": why, "screening_readings": rd, "claim_set": cs,
            "rule": "expand iff claim set non-empty and some factor's screening reading is not in " + str(NULL_READINGS)}


def analyse(items: list[dict], vals_by_model: dict, stage: int = 1, b: int = B, seed: int = SEED) -> dict:
    sc = [t for t in items if t["item_set"] in D.POPULATIONS]
    pairs = pairs_of(sc)
    worlds = sorted({p[0]["game_id"] for p in pairs})
    wi = {w: i for i, w in enumerate(worlds)}
    nW = len(worlds)
    fac_cells = [c["cell"] for c in D.factorial_cells(stage)]
    code = codes(stage)
    out = {"stage": stage, "n_pairs": len(pairs), "n_blocked_pairs": sum(p[2] is not None for p in pairs),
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

    def claim_set(sens: bool = False) -> list[str]:
        key = "pass_sensitivity_0.75" if sens else "pass"
        return [m for m in vals_by_model if all(status[m].get(c, {}).get("complete") and status[m][c]["gate"][key]
                                                for c in fac_cells)]

    def complete_models() -> list[str]:
        return [m for m in vals_by_model if all(status[m].get(c, {}).get("complete") for c in fac_cells)]

    def factor_draws(m: str, q: str, eff: str) -> tuple[float, np.ndarray]:
        e = contrast({c: est[(m, c)][q] for c in fac_cells}, code[eff], fac_cells)
        dr = np.mean([draws[(m, c)][q] * code[eff][c] for c in fac_cells], axis=0) * 2  # mean(+) - mean(-)
        return e, dr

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

    def contrasts_for(models: list[str], quants: tuple, effs: tuple, margin: float) -> dict:
        res = {}
        for eff in effs:
            res[eff] = {}
            for q in quants:
                per = {m: factor_draws(m, q, eff) for m in models}
                pe = {m: {"est": e, **_summ(d), "p": tests(d, margin)} for m, (e, d) in per.items()}
                pooled = None
                if models:
                    pooled_d = np.mean([per[m][1] for m in models], axis=0)
                    pooled = {"est": float(np.mean([per[m][0] for m in models])), **_summ(pooled_d),
                              "p": tests(pooled_d, margin)}
                res[eff][q] = {"per_model": pe, "pooled": pooled}
        return res

    def read_family(models: list[str], contrasts: dict, adjust: bool) -> tuple[dict, dict, dict]:
        fam = {f"{F}:{t}": contrasts[F]["dz"]["pooled"]["p"][t] for F in D.FACTORS
               for t in ("raise", "lower", "equiv")} if models else {}
        adj = holm(fam) if (fam and adjust) else fam
        readings = {}
        for F in D.FACTORS:
            if not models:
                readings[F] = {"factor": D.FACTOR_NAMES[F],
                               "reading": "no reading: no model passes the gate in every cell of the design"}
                continue
            pooled = contrasts[F]["dz"]["pooled"]
            pa = {t: adj[f"{F}:{t}"] for t in ("raise", "lower", "equiv")}
            lab = label(pooled["est"], pooled, pa, DELTA)
            per = contrasts[F]["dz"]["per_model"]
            ups = [m for m, v in per.items() if v["ci95"][0] > 0]
            downs = [m for m, v in per.items() if v["ci95"][1] < 0]
            flags = []
            if ups and downs:
                flags.append(f"opposite per-model effects (above zero: {ups}; below zero: {downs})")
            if lab in ("raises", "lowers"):
                sgn = 1 if lab == "raises" else -1
                for q in ("nats", "prob_shift"):
                    for m, v in contrasts[F][q]["per_model"].items():
                        if (sgn > 0 and v["ci95"][1] < 0) or (sgn < 0 and v["ci95"][0] > 0):
                            flags.append(f"scale-dependent: {m}'s {q} contrast excludes zero in the other direction")
            readings[F] = {"factor": D.FACTOR_NAMES[F], "pooled_label": lab,
                           "reading": "model-dependent (opposite per-model effects)" if (ups and downs) else lab,
                           "p_used": pa, "per_model_labels_unadjusted":
                               {m: label(v["est"], v, v["p"], DELTA) for m, v in per.items()}, "flags": flags}
        return fam, adj, readings

    cs = claim_set()
    out["claim_set"] = cs
    out["claim_set_sensitivity_0.75"] = claim_set(True)
    out["complete_models"] = complete_models()
    effs = D.FACTORS + (D.INTERACTIONS if stage == 2 else ())
    con = contrasts_for(cs, C1_QUANTS, effs, DELTA)
    fam, adj, readings = read_family(cs, con, adjust=True)
    if stage == 1:
        out["primary"] = {"label": "confirmatory (pre-specified primary)",
                          "family": "screening main effects of A, B, C on C1 (d_z) on the mention-matched failures, "
                                    "pooled over the claim set; raise, lower and equivalence tests, Holm over nine. "
                                    "Each main effect is aliased with minus the other two factors' interaction.",
                          "aliases": D.SCREEN_ALIAS, "margin_dz": DELTA, "contrasts": con,
                          "holm_family_raw_p": fam, "holm_adjusted_p": adj, "readings": readings}
    else:
        out["follow_up"] = {"label": "exploratory (pre-specified follow-up after expansion)",
                            "family": "full-factorial main effects of A, B, C on C1 (d_z), Holm over nine; "
                                      "interactions AB, AC, BC unadjusted", "margin_dz": DELTA, "contrasts": con,
                            "holm_family_raw_p": fam, "holm_adjusted_p": adj, "readings": readings}
        inter = {}
        for ab in D.INTERACTIONS:
            p = con[ab]["dz"]["pooled"] if cs else None
            inter[ab] = {"est": p["est"], "ci95": p["ci95"], "reading_unadjusted": label(p["est"], p, p["p"], DELTA)} if p else None
        out["follow_up"]["interactions"] = inter
    # ---- exploratory
    cm = complete_models()
    expl = {"label": "exploratory"}
    expl["main_effects_all_complete_models"] = contrasts_for(cm, C1_QUANTS, D.FACTORS, DELTA)
    expl["main_effects_sensitivity_0.75"] = contrasts_for(claim_set(True), ("dz",), D.FACTORS, DELTA)
    expl["competence_contrasts"] = contrasts_for(cm, ("x2twin_auc_neutral", "blocked_auc_neutral"), D.FACTORS, AUC_MARGIN)
    c2_models = [m for m in cs if all(status[m][c]["blocked_gate"]["pass"] for c in fac_cells)]
    expl["c2_blocked_models"] = c2_models
    expl["c2_blocked_contrasts"] = contrasts_for(c2_models, ("blocked_dAUC", "blocked_D", "blocked_margin_change_dz"),
                                                 D.FACTORS, AUC_MARGIN)
    for F, r in expl["c2_blocked_contrasts"].items():
        p = r["blocked_dAUC"]["pooled"]
        r["blocked_dAUC"]["reading_unadjusted"] = label(p["est"], p, p["p"], AUC_MARGIN) if p else "no model"
    expl["c2_x2twin_contrasts_descriptive"] = contrasts_for(cs, ("x2twin_dAUC", "x2twin_D"), D.FACTORS, AUC_MARGIN)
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
                r_ = "discrimination cost"
            elif sa["ci95"][0] > 0 and sD["ci95"][1] < 0:
                r_ = "favours successes"
            elif (-x1.AUC_EQ <= sa["ci90"][0] and sa["ci90"][1] <= x1.AUC_EQ and -x1.D_EQ <= sD["ci90"][0]
                  and sD["ci90"][1] <= x1.D_EQ):
                r_ = "no cost at this resolution"
            else:
                r_ = "not determined"
            rec["c2_blocked_reading"] = r_
    if D.QWEN in vals_by_model:
        q = D.QWEN
        tb = {}
        for n in D.qwen_no_think():
            a_, b_ = (q, n["pairs_with"]), (q, n["cell"])
            if a_ in units and b_ in units:
                tb[n["cell"]] = {qq: {"est": est[a_][qq] - est[b_][qq], **_summ(draws[a_][qq] - draws[b_][qq])}
                                 for qq in ("dz", "nats", "prob_shift", "sign_change")}
                tb[n["cell"]]["gate_without_block"] = status[q][n["cell"]]["gate"]
        expl["qwen_think_block_with_minus_without"] = tb
    expl["competence_vs_c1_over_cells"] = {
        m: float(np.corrcoef([status[m][c]["gate"]["auc_neutral"] for c in fac_cells],
                             [est[(m, c)]["dz"] for c in fac_cells])[0, 1]) for m in cm}
    out["exploratory"] = expl
    return out


def _strip(o):
    if isinstance(o, dict):
        return {str(k): _strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def identity_with_x2(items: list[dict], fm_vals: dict, x2_scores: Path) -> dict:
    """Base cell against X2's stored yes/no scores on the same items and lines (X2's 'absent' = FM's neutral)."""
    arm = {"yn_aligned": "aligned", "yn_swapped": "swapped", "yn_absent": "neutral"}
    ids = {t["id"] for t in items if t["item_set"] in ("twin", "mfail")}
    diffs = []
    for r in x1._read_jsonl(x2_scores):
        if r["condition"] in arm and r["transition_id"] in ids:
            k = (r["transition_id"], arm[r["condition"]])
            if k in fm_vals:
                diffs.append(abs(fm_vals[k][0] - r["L"]))
    return {"n_compared": len(diffs), "max_abs_diff": max(diffs) if diffs else None,
            "mean_abs_diff": float(np.mean(diffs)) if diffs else None}


def attribution(stage1: dict, stage2: dict) -> dict:
    """Pre-specified attribution rule (design section 6.4) for each factor whose screening reading is 'raises',
    'lowers' or 'model-dependent': 'main effect' if the full-design pooled main effect's 95% interval excludes zero in
    the screening direction; 'interaction' if the full-design main effect's 90% interval lies within the margin and
    the aliased interaction's 95% interval excludes zero; otherwise 'not determined'."""
    out = {}
    alias = {"A": "BC", "B": "AC", "C": "AB"}
    for F, r in stage1["primary"]["readings"].items():
        rd = r.get("reading")
        if rd not in ("raises", "lowers", "model-dependent (opposite per-model effects)"):
            out[F] = {"screening": rd, "attribution": "not needed"}
            continue
        s1 = stage1["primary"]["contrasts"][F]["dz"]["pooled"]["est"]
        con = stage2.get("follow_up", {}).get("contrasts", {})
        if F not in con or not con[F]["dz"]["pooled"]:
            out[F] = {"screening": rd, "attribution": "not determined (no stage-2 claim set)"}
            continue
        m = con[F]["dz"]["pooled"]; i = con[alias[F]]["dz"]["pooled"]
        if None in (m["ci95"][0], m["ci95"][1]):
            out[F] = {"screening": rd, "attribution": "not determined (undefined)"}
        elif (s1 > 0 and m["ci95"][0] > 0) or (s1 < 0 and m["ci95"][1] < 0):
            out[F] = {"screening": rd, "attribution": "main effect"}
        elif -DELTA <= m["ci90"][0] and m["ci90"][1] <= DELTA and (i["ci95"][0] > 0 or i["ci95"][1] < 0):
            out[F] = {"screening": rd, "attribution": f"interaction {alias[F]}"}
        else:
            out[F] = {"screening": rd, "attribution": "not determined"}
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
