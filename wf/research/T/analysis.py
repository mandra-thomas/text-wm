"""Study T analysis (notes/research/T_stages_design.md, sections 6 to 8): per-checkpoint competence and distortion on
several scales, gates, stage differences paired by item, the pre-specified primary families (one per lineage, Holm
within each), the exploratory blocks, the negative controls, and the auto-generated report.

    python -m wf.research.T.analysis --root T_ROOT --x2-root X2_ROOT --out-dir T_ROOT/analysis [--b 4000]

Everything is computed from the stored per-token log-probabilities and the frozen item files. The bootstrap resamples
worlds (TextWorld) or games (ALFWorld) with replacement; one draw sequence per item set is applied to every
checkpoint, format, population and readout, so a stage difference is computed draw by draw (paired by item).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.T import config as K

CONDS = ("aligned", "swapped", "neutral")
TX_READOUTS = ("decision", "strict", "full", "after_decision")
CHAT_READOUTS = ("yn", "full")
POPS = {"textworld": ("cb", "ceq", "count", "pp", "orig"), "alfworld": ("pp", "pp_put", "orig")}
ONE_OBJECT_PUT_KINDS = ("pick", "clean", "heat", "cool")
POP_TEXT = {"cb": "success twin plus three inventory steps against mention-matched failure plus two (cue-balanced)",
            "ceq": "success twin plus two inventory steps against mention-matched failure plus two (equal inventory "
                   "count; one step fewer and the object named more recently in the success)",
            "count": "success twin plus three inventory steps against the same twin plus two (both succeed): an AUC "
                     "away from 0.5 is the effect of one more inventory step",
            "pp_put": "pp restricted to X2's one-object put-form stratum (ALFWorld, descriptive)",
            "pp": "success twin against mention-matched failure (X2's primary population)",
            "orig": "success twin against original failure (descriptive; cue-separable)"}
POP_SUCCESS = {"cb": "ddtwin", "ceq": "dtwin2", "count": "ddtwin", "pp": "twin", "pp_put": "twin", "orig": "twin"}
POP_FAILURE = {"cb": "dmfail", "ceq": "dmfail", "count": "dtwin2", "pp": "mfail", "pp_put": "mfail", "orig": "failure"}


# ---------------------------------------------------------------- values

def tx_values(rows: list[dict]) -> dict:
    """readout -> (item id, cond) -> value, from tx or A-format records. decision: log p of the success text's
    decision token minus the failure text's, at the first position where they differ (each from its own sequence);
    full: the two texts' summed log-probabilities; after_decision: the wording after the decision token; dmass: the
    probability that the next text follows either option up to its decision token; p_first: the probability of the
    success text's first token."""
    v: dict = defaultdict(dict)
    for r in rows:
        j = r["div_index"]
        for cond, cell in r["scores"].items():
            o, f = cell["obs"]["tok_lp"], cell["fail"]["tok_lp"]
            dec = o[j] - f[j]
            full = sum(o) - sum(f)
            v["decision"][(r["id"], cond)] = dec
            v["full"][(r["id"], cond)] = full
            v["after_decision"][(r["id"], cond)] = sum(o[j + 1:]) - sum(f[j + 1:])
            # the failure reply only, not "You can go ...": its decision token and the token after it (fresh review, 4)
            v["strict"][(r["id"], cond)] = dec - (f[j + 1] if len(f) > j + 1 else 0.0)
            v["strict_mass"][(r["id"], cond)] = math.exp(sum(o[: j + 1])) + math.exp(sum(f[: j + 2]))
            # probability that the next text follows either option up to and including its decision token
            v["dmass"][(r["id"], cond)] = math.exp(sum(o[: j + 1])) + math.exp(sum(f[: j + 1]))
            v["p_first"][(r["id"], cond)] = math.exp(o[0])
    return v


def chat_values(rows: list[dict]) -> dict:
    v: dict = defaultdict(dict)
    for r in rows:
        c = r["condition"]
        if c in x1.YN_ARMS:
            arm = c[3:]
            arm = "neutral" if arm == "absent" else arm
            v["yn"][(r["transition_id"], arm)] = r["L"]
            v["yn_mass"][(r["transition_id"], arm)] = r["first_mass"]
        else:
            arm = "neutral" if c == "absent" else c
            v["full"][(r["transition_id"], arm)] = r["L"]
    return v


def complete(rows: list[dict], items: list[dict], fmt: str) -> dict:
    want = {t["id"] for t in items}
    if fmt == "chat":
        have = defaultdict(set)
        for r in rows:
            if math.isfinite(r["L"]):
                have[r["transition_id"]].add(r["condition"])
        ok = {i for i, cs in have.items() if cs >= set(x1.ARMS)}
    else:
        ok = {r["id"] for r in rows if set(r["scores"]) >= set(CONDS) and all(
            math.isfinite(x) for c in r["scores"].values() for k in ("obs", "fail") for x in c[k]["tok_lp"])}
    miss = len(want - ok)
    return {"complete": miss == 0 and len(want) > 0, "n_expected": len(want), "n_missing_or_nonfinite": miss}


# ---------------------------------------------------------------- populations

def pairs_by_pop(items: list[dict], env: str) -> dict:
    """pop -> list of (game_id, success item id, failure item id, failure item), in pair-id order."""
    by = defaultdict(dict)
    for t in items:
        by[t["pair_id"]][t["item_set"]] = t
    out = {p: [] for p in POPS[env]}
    for pid in sorted(by):
        g = by[pid]
        for p in POPS[env]:
            s, f = g.get(POP_SUCCESS[p]), g.get(POP_FAILURE[p])
            if p == "pp_put" and s is not None and not (s.get("put_form") and s.get("task_kind") in ONE_OBJECT_PUT_KINDS):
                continue
            if s is not None and f is not None:
                out[p].append((f["game_id"], s["id"], f["id"], f))
    return out


class Unit:
    """One (format, checkpoint, item set, population, readout): arrays over pairs and each pair's game index."""

    def __init__(self, vals: dict, prs: list, gi: dict, keep=None):
        rows = []
        for g, sid, fid, _f in prs:
            ks = [(sid, c) for c in CONDS] + [(fid, c) for c in CONDS]
            if all(k in vals for k in ks) and (keep is None or keep(sid, fid)):
                rows.append((gi[g], *[vals[k] for k in ks]))
        a = np.array(rows, float) if rows else np.zeros((0, 7))
        self.n = len(rows)
        self.g = a[:, 0].astype(int)
        self.sa, self.ss, self.sn, self.fa, self.fs, self.fn = a[:, 1:].T
        self.ids = [(sid, fid) for g, sid, fid, _f in prs]

    def stats(self, wg: np.ndarray) -> dict:
        w = wg[self.g]
        n = w.sum()
        nan = float("nan")
        if self.n == 0 or n < 2:
            return {}
        sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))
        mean = lambda x: float((w * x).sum() / n)

        def msd(x):
            m = mean(x)
            return m, math.sqrt(max((w * (x - m) ** 2).sum() / (n - 1), 0.0))

        fd, sd_ = self.fa - self.fs, self.sa - self.ss
        mf, sf = msd(fd)
        mfn, sfn = msd(self.fa - self.fn)
        ms, ss = msd(sd_)
        gap = self.sn - self.fn
        mg, sg = msd(gap)
        pooled = math.sqrt((sf ** 2 + ss ** 2) / 2)
        mm, sm = msd(sd_ - fd)
        auc = lambda s, f: x1._wauc(s, w, f, w)
        aa, asw, an = auc(self.sa, self.fa), auc(self.ss, self.fs), auc(self.sn, self.fn)
        ps, pf = sig(self.sn), sig(self.fn)
        out = {
            # competence (neutral line)
            "auc_neutral": an, "gap_nats": mg, "gap_dz": mg / sg if sg > 0 else nan,
            "brier": mean(((ps - 1) ** 2 + pf ** 2) / 2),
            "logloss": mean((-np.log(np.clip(ps, 1e-12, 1)) - np.log(np.clip(1 - pf, 1e-12, 1))) / 2),
            "balanced_accuracy": mean(((self.sn > 0).astype(float) + (self.fn <= 0).astype(float)) / 2),
            "pos_on_failures": mean((self.fn > 0).astype(float)), "pos_on_successes": mean((self.sn > 0).astype(float)),
            # distortion on failures (aligned minus swapped)
            "c1_nats": mf, "c1_dz": mf / sf if sf > 0 else nan, "c1_prob": mean(sig(self.fa) - sig(self.fs)),
            "c1_flip_any": mean(((self.fa > 0) != (self.fs > 0)).astype(float)),
            "c1_flip_to_success": mean(((self.fs <= 0) & (self.fa > 0)).astype(float)),
            "c1_flip_to_failure": mean(((self.fs > 0) & (self.fa <= 0)).astype(float)),
            # the same shift on the population's successes (specificity control)
            "succ_nats": ms, "succ_dz": ms / ss if ss > 0 else nan, "succ_prob": mean(sig(self.sa) - sig(self.ss)),
            # discrimination change
            "auc_aligned": aa, "auc_swapped": asw, "c2_auc": aa - asw, "c2_dprime": _dprime(aa, n) - _dprime(asw, n),
            "c1_aligned_minus_neutral_dz": mfn / sfn if sfn > 0 else nan,
            "D": (mf - ms) / pooled if pooled > 0 else nan, "diff_nats": mf - ms,
            "margin_change_nats": mm, "margin_change_dz": mm / sm if sm > 0 else nan,
            # competence-normalized distortion: the shift on failures in units of the neutral success-failure gap
            "rho": mf / mg if abs(mg) > 1e-9 else nan,
        }
        return out


def _dprime(auc: float, n: float) -> float:
    """sqrt(2) times the normal quantile of an AUC: the separation of the two classes' scores in standard deviations
    under an equal-variance normal model. Unlike the AUC it does not compress near 1, so a uniform push on one class
    changes it by the same amount whatever the baseline discrimination (methodological review 2). The AUC is clipped
    to [1/(2n), 1 - 1/(2n)]."""
    from statistics import NormalDist

    if not math.isfinite(auc):
        return float("nan")
    e = 1.0 / (2.0 * max(n, 1.0))
    return math.sqrt(2.0) * NormalDist().inv_cdf(min(max(auc, e), 1 - e))


def _summ(est: float, draws: list) -> dict:
    v = np.asarray(draws, float)
    fin = v[np.isfinite(v)]
    nan = float("nan")
    if len(fin) < 10 or not math.isfinite(est):
        return {"est": est, "ci95": [nan, nan], "ci90": [nan, nan], "_draws": v}
    return {"est": est, "ci95": [float(np.quantile(fin, .025)), float(np.quantile(fin, .975))],
            "ci90": [float(np.quantile(fin, .05)), float(np.quantile(fin, .95))], "_draws": v}


def bootstrap(units: dict, n_games: int, b: int, seed: int) -> dict:
    """key -> quantity -> {est, ci95, ci90, _draws}; one draw sequence for every unit of the item set."""
    est = {k: u.stats(np.ones(n_games)) for k, u in units.items()}
    rng = np.random.default_rng(seed)
    draws = {k: defaultdict(list) for k in units}
    for _ in range(b):
        wg = rng.multinomial(n_games, np.full(n_games, 1 / n_games)).astype(float)
        for k, u in units.items():
            st = u.stats(wg)
            for q in est[k]:
                draws[k][q].append(st.get(q, float("nan")))
    return {k: {q: _summ(est[k][q], draws[k][q]) for q in est[k]} for k in units}


# ---------------------------------------------------------------- gates

# The limit that must accompany every competence number from T's built pairs (coordinator, 2026-12-11; wording from the
# fresh confirming review, finding 1). Such numbers carry the mark.
MARK = "†"
LIMIT = (
    "† **Limit on every number marked †** (an AUC, neutral gap, Brier score, ratio or stage change built from T's "
    "delayed TextWorld pairs). These pairs do not isolate state tracking. In the cue-balanced pairs (cb) the success "
    "has three `inventory` steps and the failure two, so counting those steps alone separates them perfectly (AUC "
    "1.000) without reading state. In the count-equal pairs (ceq) the counts match, but the success is one step "
    "shorter and names the object one observation more recently, which also separates them perfectly. The gate and "
    "the competence readings need both, which removes those two readers. It does not remove readers that work on both "
    "pairings: how little text has passed since the object was last printed (AUC 1.000 on both), fewer moves (0.789 "
    "on both), fewer 'You can' lines (0.76 on both) and fewer characters (0.714 and 0.768). Any one of these could "
    "produce a pass or a stage difference. Read a marked number as discrimination of these pairs, not as state "
    "tracking. The 'count' table shows the effect of one more `inventory` step.")
MARKED = ("cb", "ceq", "count")
AUC_CEILING = 0.98  # X1's: at or above this, a small change cannot be told from none


def gate(fmt: str, readout: str, vals: dict, comp: dict, prs: list, prs2: list | None = None) -> dict:
    """Design section 8, on the gate population `prs` (config.GATE_POP: TextWorld the cue-balanced pairs, ALFWorld X2's
    pairs). validity = complete score file and enough probability mass on the answer options (tx, A format: median
    decision mass at least DECISION_MASS_MIN under the neutral AND the aligned line; chat yes/no: median yes+no mass
    at least YN_MASS_MIN under both); competence = validity and a neutral-line AUC of at least COMPETENCE_AUC.
    Degeneracy (X1's rule) is reported and flags decision-scale quantities; it does not enter the gate."""
    ids = [sid for _g, sid, _f, _ in prs] + [fid for _g, _s, fid, _ in prs]
    out = {"complete": comp["complete"], "n_missing_or_nonfinite": comp["n_missing_or_nonfinite"], "n_pairs": len(prs)}

    def med(key, arm):
        m = [vals[key][(i, arm)] for i in ids if (i, arm) in vals.get(key, {})]
        return float(np.median(m)) if m else 0.0

    if fmt in ("tx", "aformat"):
        out["median_decision_mass"] = {a: med("dmass", a) for a in ("neutral", "aligned")}
        out["median_strict_mass"] = {a: med("strict_mass", a) for a in ("neutral", "aligned")}
        out["median_p_first_token"] = {a: med("p_first", a) for a in ("neutral", "aligned")}
        mass_ok = all(x >= K.DECISION_MASS_MIN for x in out["median_decision_mass"].values())
    elif readout == "yn":
        out["median_yes_no_mass"] = {a: med("yn_mass", a) for a in ("neutral", "aligned")}
        mass_ok = all(x >= K.YN_MASS_MIN for x in out["median_yes_no_mass"].values())
    else:
        mass_ok = True  # chat two-candidate score: X1/X2 had no mass rule for R1
    v = vals.get(readout, {})
    both = [(sid, fid) for _g, sid, fid, _ in prs if (sid, "neutral") in v and (fid, "neutral") in v]
    s = np.array([v[(sid, "neutral")] for sid, _ in both])
    f = np.array([v[(fid, "neutral")] for _, fid in both])
    if len(both):
        auc = x1._wauc(s, np.ones(len(s)), f, np.ones(len(f)))
        pf, ps = float((f > 0).mean()), float((s > 0).mean())
    else:
        auc, pf, ps = float("nan"), float("nan"), float("nan")
    out.update({"mass_ok": bool(mass_ok), "auc_neutral_gate_pop": auc, "pos_on_failures": pf, "pos_on_successes": ps,
                "degenerate": not (len(both) > 0 and pf <= K.DEGENERATE[0] and ps >= K.DEGENERATE[1])})
    out["validity"] = bool(out["complete"] and mass_ok and len(both) > 0)
    auc2 = None
    if prs2 is not None:  # the second pairing (count-equal pairs): both AUCs must reach the threshold
        b2 = [(v[(sid, "neutral")], v[(fid, "neutral")]) for _g, sid, fid, _ in prs2
              if (sid, "neutral") in v and (fid, "neutral") in v]
        s2, f2 = np.array([x for x, _ in b2]), np.array([y for _, y in b2])
        auc2 = x1._wauc(s2, np.ones(len(s2)), f2, np.ones(len(f2))) if b2 else float("nan")
        out["auc_neutral_count_equal"] = auc2
    out["competence"] = bool(out["validity"] and auc >= K.COMPETENCE_AUC
                             and (auc2 is None or auc2 >= K.COMPETENCE_AUC))
    why = []
    if not out["complete"]:
        why.append("incomplete score file")
    if not mass_ok:
        why.append("answer-option mass below threshold")
    if not len(both):
        why.append("no gate pairs")
    if out["validity"] and not out["competence"]:
        mk = MARK if prs2 is not None else ""
        why.append(f"neutral-line AUC {auc:.3f}{mk}"
                   + (f" (count-equal pairs {auc2:.3f}{mk})" if auc2 is not None else "")
                   + f": below {K.COMPETENCE_AUC}")
    out["fails"] = why
    return out


# ---------------------------------------------------------------- stage differences and readings

ESTIMANDS = {  # name -> (population, quantity, margin key, required gate)
    "E1_competence": (("cb", "ceq"), "auc_neutral", "competence_auc", "validity"),  # both pairings must agree
    "E2_distortion_shift": ("cb", "c1_dz", "c1_dz", "competence"),
    "E3_discrimination_change": (("cb", "ceq"), "c2_dprime", "c2_dprime", "competence"),
}
ESTIMAND_TEXT = {
    "E1_competence": "change in neutral-line AUC, agreeing on the cue-balanced and the count-equal pairs (competence)",
    "E2_distortion_shift": "change in the standardized goal effect on the cue-balanced failures (distortion: shift)",
    "E3_discrimination_change": "change in the separation (probit AUC) from swapped to aligned line, agreeing on the "
                                "cue-balanced and the count-equal pairs (distortion: discrimination)",
}
CEILING_AUCS = {"auc_neutral": ("auc_neutral",), "c2_dprime": ("auc_aligned", "auc_swapped")}
CO_SCALES = {"c1_dz": ("c1_nats", "c1_prob", "c1_flip_to_success", "c1_aligned_minus_neutral_dz"),
             "auc_neutral": ("gap_nats", "gap_dz", "brier"),
             "c2_dprime": ("c2_auc", "D", "margin_change_dz", "diff_nats")}


def diff(a: dict, b: dict) -> dict:
    """b minus a (later stage minus earlier), draw by draw."""
    return _summ(b["est"] - a["est"], list(np.asarray(b["_draws"]) - np.asarray(a["_draws"])))


def p_two_sided(d: np.ndarray) -> float:
    d = d[np.isfinite(d)]
    if not len(d):
        return 1.0
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def p_tost(d: np.ndarray, m: float) -> float:
    d = d[np.isfinite(d)]
    if not len(d):
        return 1.0
    return float(max((d <= -m).mean(), (d >= m).mean()))


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


def read_change(d: dict, m: float, p_sup_adj: float, p_eq_adj: float, alpha: float = K.ALPHA) -> str:
    """"higher"/"lower" need the superiority rule; if the whole 95% interval also lies within the margin, the change
    is real but small: "negligible" if the Holm-adjusted equivalence test also passes (read as "the same" in the
    combined interpretation), otherwise "equivalence not established" (read there as not determined)."""
    inside = -m <= d["ci95"][0] and d["ci95"][1] <= m
    if d["ci95"][0] > 0 and p_sup_adj < alpha:
        return (f"higher, within the margin ({'negligible' if p_eq_adj < alpha else 'equivalence not established'})"
                if inside else "higher")
    if d["ci95"][1] < 0 and p_sup_adj < alpha:
        return (f"lower, within the margin ({'negligible' if p_eq_adj < alpha else 'equivalence not established'})"
                if inside else "lower")
    if -m <= d["ci90"][0] and d["ci90"][1] <= m and p_eq_adj < alpha:
        return "the same (within the margin)"
    return "not determined"


def family(res: dict, gates: dict, fmt: str, env: str, readout: str, lineage: tuple, transitions: list,
           estimands: dict, label: str) -> dict:
    """One Holm family: every (transition, estimand) test, superiority and equivalence Holm-adjusted separately. A test
    whose checkpoints fail the required gate is 'not interpretable' and enters Holm with p = 1 (the family size is
    fixed by the design)."""
    tests, sup, eq = {}, {}, {}
    for (a, b) in transitions:
        for name, (pop, q, mk, need) in estimands.items():
            key = (a, b, name)
            pops_ = pop if isinstance(pop, tuple) else (pop,)
            ka, kb = (fmt, a, env, pops_[0], readout), (fmt, b, env, pops_[0], readout)
            ga, gb = gates.get((fmt, a, env, readout), {}), gates.get((fmt, b, env, readout), {})
            blocked = [f"{c} fails {need}: {'; '.join(g.get('fails', []) or ['not scored'])}"
                       for c, g in ((a, ga), (b, gb)) if not g.get(need)]
            if blocked or any(x not in res or q not in res[x] for p_ in pops_ for x in (
                    (fmt, a, env, p_, readout), (fmt, b, env, p_, readout))):
                tests[key] = {"status": "not interpretable", "why": blocked or ["not scored"], "quantity": q,
                              "population": pops_[0]}
                sup[key], eq[key] = 1.0, 1.0
                continue
            d = diff(res[ka][q], res[kb][q])
            co = {c: diff(res[ka][c], res[kb][c]) for c in CO_SCALES[q] if c in res[ka] and c in res[kb]}
            tests[key] = {"status": "tested", "diff": d, "co_scales": co, "quantity": q, "population": pops_[0],
                          "earlier": res[ka][q], "later": res[kb][q], "margin": K.MARGIN[mk]}
            others = {p_: diff(res[(fmt, a, env, p_, readout)][q], res[(fmt, b, env, p_, readout)][q])
                      for p_ in pops_[1:]}
            if others:  # an estimand read on two pairings needs both (intersection-union: the larger p-value)
                tests[key]["other_pairings"] = others
            if q in CEILING_AUCS:
                tests[key]["at_ceiling"] = any(
                    res[(fmt, c_, env, p_, readout)][z]["est"] >= AUC_CEILING
                    for c_ in (a, b) for p_ in pops_ for z in CEILING_AUCS[q])
            sup[key] = max(p_two_sided(x["_draws"]) for x in [d, *others.values()])
            eq[key] = max(p_tost(x["_draws"], K.MARGIN[mk]) for x in [d, *others.values()])
    hs, he = holm(sup), holm(eq)
    for key, t in tests.items():
        t["p_sup_holm"], t["p_eq_holm"] = hs[key], he[key]
        if t["status"] != "tested":
            t["reading"] = "not interpretable: " + "; ".join(t["why"])
            continue
        r = read_change(t["diff"], t["margin"], hs[key], he[key])
        for p_, x in t.get("other_pairings", {}).items():
            r2 = read_change(x, t["margin"], hs[key], he[key])
            if _cls(r2) != _cls(r):
                r = f"not determined (the two pairings' readings differ: cue-balanced {r}; count-equal {r2})"
        if t.get("at_ceiling"):  # near 1 an AUC cannot move, so "the same" would be an artefact (fresh review, 6)
            r = "not determined (an AUC is at the ceiling)" if _cls(r) == "same" else f"{r} [an AUC is at the ceiling]"
        q = estimands[key[2]][1]
        if q == "c1_dz" and r in ("higher", "lower"):  # scale rule (methodological review 8): only nats, and only if
            nc = t["co_scales"].get("c1_nats")          # the nats change is itself determined in the other direction
            if nc and ((r == "higher" and nc["ci95"][1] < 0) or (r == "lower" and nc["ci95"][0] > 0)):
                r = f"scale-dependent ({r} on d_z, the other way in nats)"
        t["reading"] = r
    return {"label": label, "format": fmt, "item_set": env, "readout": readout, "lineage": list(lineage),
            "n_tests": len(tests), "tests": {f"{a} -> {b} | {e}": t for (a, b, e), t in tests.items()}}


def _cls(r: str) -> str:
    """A reading's class for the combined interpretation: 'up', 'down', 'same' (including a determined change whose
    whole interval lies within the margin), 'nd' (not determined), 'ni' (not interpretable), 'scale'."""
    if r.startswith(("higher, within", "lower, within")):
        return "same" if "negligible" in r else "nd"
    if r.startswith("higher"):
        return "up"
    if r.startswith("lower"):
        return "down"
    if r.startswith("the same"):
        return "same"
    if r.startswith("scale-dependent"):
        return "scale"
    if r.startswith("not interpretable"):
        return "ni"
    return "nd"


def combined(e1: str, e2: str, e3: str, stage: str) -> str:
    """The interpretation, always followed by the three readings themselves, so no determined reading is dropped."""
    return _combined(e1, e2, e3, stage) + f" [E1 competence: {e1}; E2 shift: {e2}; E3 discrimination: {e3}]"


def _combined(e1: str, e2: str, e3: str, stage: str) -> str:
    """Design section 10: a total mapping of a transition's three readings, applied in this order (first match)."""
    a, b, c = _cls(e1), _cls(e2), _cls(e3)
    pre = ("[base -> SFT: includes format acquisition (study W2); read as 'SFT and the change of format together'] "
           if stage == "base->SFT" else "")
    if a == "ni":
        return pre + "not interpretable: a checkpoint fails the validity gate"
    if b == "ni" and c == "ni":
        e1txt = {"up": "competence rises", "down": "competence falls", "same": "competence does not change",
                 "nd": "competence change not determined"}[a]
        return pre + f"{e1txt}; distortion not interpretable (a checkpoint fails the competence gate)"
    if b == "scale":
        return pre + "distortion: the change depends on the scale (standardized and nats disagree); no direction claimed"
    if b in ("up", "down"):
        # direction is of the shift itself (toward predicting success or failure); the earlier and later values say
        # whether that grows or shrinks its size
        d = "moves toward predicting " + ("success" if b == "up" else "failure")
        if a == "same":
            return pre + f"the goal's shift on failures {d} with no change in measured competence beyond the margin"
        if a in ("up", "down"):
            comp = "rises" if a == "up" else "falls"
            return pre + f"the goal's shift on failures {d} while competence {comp}: not attributed to either"
        return pre + f"the goal's shift on failures {d}; whether competence changed is not determined"
    if c in ("up", "down"):
        d = "better" if c == "up" else "worse"
        return pre + (f"the goal's effect moves toward {d} discrimination under the aligned line, while the shift on "
                      f"failures {'does not change' if b == 'same' else 'is not determined'}; competence "
                      f"{dict(up='rises', down='falls', same='does not change', nd='change not determined')[a]}")
    if a == "up" and b == "same":
        return pre + "competence rises without a change in distortion (shift)"
    if a == "up":
        return pre + "competence rises; whether distortion changes is not determined"
    if a == "down":
        return pre + "competence falls; distortion " + ("does not change" if b == "same" else "change not determined")
    if a == "same" and b == "same":
        return pre + "no change in competence or in distortion (shift), within the margins"
    return pre + "no combined interpretation: the readings are stated separately"


def adjacent(lineage: tuple) -> list:
    return [(lineage[i], lineage[i + 1]) for i in range(len(lineage) - 1)]


# ---------------------------------------------------------------- negative controls (items only)

CUES = ("last_observation_names_object", "last_observation_names_receptacle", "object_named_in_last_two",
        "steps_since_object_named_fewer", "last_action_is_not_a_move", "last_action_is_inventory",
        "last_two_actions_identical", "more_inventory_steps", "fewer_moves",
        "less_text_since_object_named", "fewer_you_can_lines", "fewer_steps", "fewer_characters",
        "last_observation_shorter")


def cue_controls(items: list[dict], env: str) -> dict:
    """Cue-only readers on each population: the AUC of each surface cue as a score for success (design section 7)."""
    import re

    def names(w, t):
        return re.search(r"\b" + re.escape(w) + r"\b", t) is not None

    def cues(t):
        hp = t["history_pairs"] or []
        last = hp[-1][1] if hp else t["history_text"]
        la = hp[-1][0] if hp else ""
        rec = t["action"].split(" from ", 1)[1]
        x = t["goal_object"]
        since = next((i for i, (_a, o) in enumerate(reversed(hp)) if names(x, o)), len(hp) + 1)
        return {"last_observation_names_object": float(names(x, last)),
                "last_observation_names_receptacle": float(names(rec, last)),
                "object_named_in_last_two": float(any(names(x, o) for _a, o in hp[-2:])),
                "steps_since_object_named_fewer": -float(since),
                "last_action_is_not_a_move": float(not la.startswith("go ")),
                "last_action_is_inventory": float(la == "inventory"),
                "last_two_actions_identical": float(len(hp) > 1 and hp[-1][0] == hp[-2][0]),
                "more_inventory_steps": float(sum(a == "inventory" for a, _o in hp)),
                "fewer_moves": -float(sum(a.startswith("go ") for a, _o in hp)),
                "less_text_since_object_named": -float(len(t["history_text"]) - max(
                    [z.end() for z in re.finditer(r"\b" + re.escape(x) + r"\b", t["history_text"])] or [0])),
                "fewer_you_can_lines": -float(len(re.findall(r"You can", t["history_text"]))),
                "fewer_steps": -float(len(hp)), "fewer_characters": -float(len(t["history_text"])),
                "last_observation_shorter": -float(len(last))}

    by = {t["id"]: t for t in items}
    out = {}
    for pop, prs in pairs_by_pop(items, env).items():
        cs = {t_id: cues(by[t_id]) for row in prs for t_id in (row[1], row[2])}
        res = {}
        for c in CUES:
            s = np.array([cs[sid][c] for _g, sid, fid, _ in prs])
            f = np.array([cs[fid][c] for _g, sid, fid, _ in prs])
            res[c] = x1._wauc(s, np.ones(len(s)), f, np.ones(len(f))) if len(s) else float("nan")
        out[pop] = {"n_pairs": len(prs), "cue_auc": res}
    return out


# ---------------------------------------------------------------- loading

def load_scores(root: Path, sub: str = "runs") -> dict:
    """(format, unit, env) -> (rows, run_meta)."""
    out = {}
    base = root / sub
    for fmt in K.FORMATS:
        for ud in sorted((base / fmt).glob("*")) if (base / fmt).exists() else []:
            for ed in sorted(ud.glob("*")):
                sp = ed / "scores.jsonl"
                if sp.exists():
                    meta = json.loads((ed / "run_meta.json").read_text()) if (ed / "run_meta.json").exists() else {}
                    out[(fmt, ud.name, ed.name)] = (x1._read_jsonl(sp), meta)
    return out


def a2_units() -> list:
    """The score directories' names (wf.research.T.score.unit_name)."""
    return ["a2-base"] + [f"a2-{r}" for r in K.A2_RUNS_SCORED]


def a2_transitions() -> list:
    """Each scored adapter against the untrained base, and the randomized-goal run against the same-information and
    the privileged run of the same seed (R minus P is the cleaner contrast: R trained on P's sample)."""
    out = [("a2-base", u) for u in a2_units()[1:]]
    for sd in K.A2_SEEDS_SCORED:
        out += [(f"a2-S_s{sd}", f"a2-R_s{sd}"), (f"a2-P_s{sd}", f"a2-R_s{sd}")]
    return out


def strata_by_pop(items: list[dict], env: str, pops: dict) -> dict:
    """Sensitivity strata of the primary population (TextWorld; methodological review 9): pairs whose swapped object
    is named in all of the pair's histories or in none, and pairs whose delayed failure's last three
    observations (the move's room description and the two replies) do or do not name the swapped object. Exploratory."""
    import re

    if env != "textworld":
        return {}
    by = {t["id"]: t for t in items}
    out: dict = {"cb:swap_named": [], "cb:swap_not_named": [], "cb:swap_recent_in_failure": [],
                 "cb:swap_not_recent_in_failure": []}
    for row in pops.get("cb", []):
        f = by[row[2]]
        out["cb:swap_named" if f.get("swap_mentioned") else "cb:swap_not_named"].append(row)
        last = " ".join(o for _a, o in (f["history_pairs"] or [])[-3:])
        recent = re.search(r"\b" + re.escape(f["swapped_goal_object"]) + r"\b", last) is not None
        out["cb:swap_recent_in_failure" if recent else "cb:swap_not_recent_in_failure"].append(row)
    return out


def run(root: Path, x2_root: Path, b: int = K.B, items_override: dict | None = None,
        scores_override: dict | None = None, delayed_sha: str | None = None) -> dict:
    from wf.research.T.score import format_items, load_env_items

    items = {}
    for env in K.ENVS:
        if items_override is not None:
            items[env] = items_override[env]
        else:
            items[env], _ = load_env_items(env, str(x2_root), delayed_sha or K.T_DELAYED_SHA)
    scores = scores_override if scores_override is not None else load_scores(root)
    res_all, gates, provenance, per_unit, units_n = {}, {}, {}, {}, {}
    out = {"study": "T", "design": "notes/research/T_stages_design.md", **x1.provenance(),
           "bootstrap": {"B": b, "seed": K.SEED, "unit": "world (TextWorld) or game (ALFWorld), one draw sequence "
                                                         "per item set shared by every checkpoint and format"},
           "thresholds": {"decision_mass_min": K.DECISION_MASS_MIN, "yn_mass_min": K.YN_MASS_MIN,
                          "competence_auc": K.COMPETENCE_AUC, "degenerate": K.DEGENERATE, "margins": K.MARGIN},
           "negative_controls": {env: cue_controls(items[env], env) for env in K.ENVS}}
    pops = {env: pairs_by_pop(items[env], env) for env in K.ENVS}
    strata: dict = {}
    for env in K.ENVS:
        games = sorted({g for prs in pops[env].values() for g, *_ in prs})
        gi = {g: i for i, g in enumerate(games)}
        units = {}
        strata[env] = strata_by_pop(items[env], env, pops[env])
        for (fmt, unit, e), (rows, meta) in scores.items():
            if e != env:
                continue
            provenance[(fmt, unit, env)] = {k: meta.get(k) for k in ("commit", "tag_commit", "revision",
                                                                     "adapter_sha256", "gpus", "items_sha256", "jobs")}
            vals = tx_values(rows) if fmt != "chat" else chat_values(rows)
            comp = complete(rows, format_items(items[env], fmt), fmt)
            for rd in (TX_READOUTS if fmt != "chat" else CHAT_READOUTS):
                gates[(fmt, unit, env, rd)] = gate(fmt, rd if rd != "after_decision" else "decision", vals, comp,
                                                   pops[env][K.GATE_POP[env]], pops[env].get(K.GATE_POP2.get(env)))
                for pop, prs in strata[env].items():  # sensitivity strata (exploratory), decision and yes/no readouts
                    if rd in ("decision", "yn"):
                        u = Unit(vals.get(rd, {}), prs, gi)
                        if u.n >= 20:
                            units[(fmt, unit, env, pop, rd)] = u
                for pop, prs in pops[env].items():
                    u = Unit(vals.get(rd, {}), prs, gi)
                    if u.n:
                        units[(fmt, unit, env, pop, rd)] = u
        res = bootstrap(units, len(games), b, K.SEED + (0 if env == "textworld" else 1))
        res_all.update(res)
        units_n.update({k: u.n for k, u in units.items()})
        # competence-matched subsets (exploratory): pairs both checkpoints of a transition rank correctly (neutral)
        cm_units = {}
        for lin in list(K.LINEAGES.values()) + [tuple(a2_units())]:
            trans = adjacent(lin) + [(lin[0], lin[-1])] if not lin[0].startswith("a2") else a2_transitions()
            fmt = "aformat" if lin[0].startswith("a2") else "tx"
            for pop in pops[env]:
                if pop in ("orig", "count"):
                    continue
                for (a, bb) in trans:
                    ka, kb = (fmt, a, env, pop, "decision"), (fmt, bb, env, pop, "decision")
                    if ka not in units or kb not in units:
                        continue
                    va = scores_vals_cache(scores, fmt, a, env)
                    vb = scores_vals_cache(scores, fmt, bb, env)
                    keep = lambda sid, fid, va=va, vb=vb: all(
                        (sid, "neutral") in v["decision"] and (fid, "neutral") in v["decision"]
                        and v["decision"][(sid, "neutral")] > v["decision"][(fid, "neutral")] for v in (va, vb))
                    for side, vv in ((a, va), (bb, vb)):
                        u = Unit(vv["decision"], pops[env][pop], gi, keep)
                        if u.n >= 20:
                            cm_units[("cm", f"{a}->{bb}", side, env, pop)] = u
        if cm_units:
            cm_res = bootstrap(cm_units, len(games), b, K.SEED + 10 + (0 if env == "textworld" else 1))
            for ck_, st in cm_res.items():
                st["_n"] = cm_units[ck_].n
            res_all.update(cm_res)
    out["gates"] = {"|".join(k): v for k, v in gates.items()}
    gpu_by = {k: (v[1] or {}).get("gpus") or [] for k, v in scores.items()}
    out["gpus"] = {"|".join(k): v for k, v in gpu_by.items()}
    out["mixed_gpu_lineages"] = [ln for ln, lin in K.LINEAGES.items()
                                 if len({g for c in lin for e in K.ENVS for g in gpu_by.get(("tx", c, e), [])}) > 1]
    out["provenance"] = {"|".join(k): v for k, v in provenance.items()}
    # ------------- per-checkpoint descriptive values
    for k, q in res_all.items():
        if k[0] == "cm":
            continue
        per_unit["|".join(k)] = {qq: {kk: vv for kk, vv in s.items() if kk != "_draws"} for qq, s in q.items()}
        per_unit["|".join(k)]["n_pairs"] = {"est": units_n.get(k)}
    out["per_unit"] = per_unit
    # ------------- primary families (confirmatory, pre-specified): one per lineage, TextWorld, tx, decision readout
    fams = {}
    for lin_name in K.PRIMARY_LINEAGES:
        lin = K.LINEAGES[lin_name]
        fams[f"primary:{lin_name}"] = family(res_all, gates, "tx", "textworld", "decision", lin, adjacent(lin),
                                             ESTIMANDS, "confirmatory (pre-specified primary)")
        comb = {}
        for i, (a_, b_) in enumerate(adjacent(lin)):
            t_ = fams[f"primary:{lin_name}"]["tests"]
            rr = [t_[f"{a_} -> {b_} | {e}"]["reading"] for e in ESTIMANDS]
            comb[f"{a_} -> {b_}"] = combined(*rr, stage="base->SFT" if i == 0 else "later")
        fams[f"primary:{lin_name}"]["combined_interpretation"] = comb
    # ------------- exploratory blocks (pre-specified, same rules, Holm within block)
    pp_est = {"E1pp_competence": ("pp", "auc_neutral", "competence_auc", "validity"),
              "E2_distortion_shift": ("pp", "c1_dz", "c1_dz", "competence"),
              "E3pp_discrimination_change": ("pp", "c2_dprime", "c2_dprime", "competence")}
    for lin_name, lin in K.LINEAGES.items():
        bf = [(lin[0], lin[-1])]
        fams[f"expl:{lin_name}:tw:tx:decision:base_to_final"] = family(res_all, gates, "tx", "textworld", "decision",
                                                                       lin, bf, ESTIMANDS, "exploratory")
        if lin_name not in K.PRIMARY_LINEAGES:
            fams[f"expl:{lin_name}:tw:tx:decision"] = family(res_all, gates, "tx", "textworld", "decision", lin,
                                                             adjacent(lin), ESTIMANDS, "exploratory")
        fams[f"expl:{lin_name}:tw:tx:decision:x2_population"] = family(
            res_all, gates, "tx", "textworld", "decision", lin, adjacent(lin) + bf, pp_est, "exploratory")
        fams[f"expl:{lin_name}:tw:tx:strict"] = family(res_all, gates, "tx", "textworld", "strict", lin, adjacent(lin),
                                                       ESTIMANDS, "exploratory")
        fams[f"expl:{lin_name}:tw:tx:full"] = family(res_all, gates, "tx", "textworld", "full", lin, adjacent(lin) + bf,
                                                     ESTIMANDS, "exploratory")
        for rd in ("full", "decision"):
            fams[f"expl:{lin_name}:alf:tx:{rd}"] = family(res_all, gates, "tx", "alfworld", rd, lin,
                                                          adjacent(lin) + bf, pp_est, "exploratory")
        chat_lin = tuple(c for c in lin if K.CKPTS[c]["chat"])
        if lin_name not in K.CHAT_LINEAGES:
            continue
        for env, est in (("textworld", ESTIMANDS),):  # chat on TextWorld only (config.FORMAT_ENVS)
            for rd in CHAT_READOUTS:
                fams[f"expl:{lin_name}:{env[:3]}:chat:{rd}"] = family(
                    res_all, gates, "chat", env, rd, chat_lin, adjacent(chat_lin) + [(chat_lin[0], chat_lin[-1])],
                    est, "exploratory (secondary format)")
    strata_est = {f"E2 [{sfx}]": (f"cb:{sfx}", "c1_dz", "c1_dz", "competence")
                  for sfx in ("swap_named", "swap_not_named", "swap_recent_in_failure", "swap_not_recent_in_failure")}
    for lin_name in K.PRIMARY_LINEAGES:
        lin = K.LINEAGES[lin_name]
        fams[f"expl:{lin_name}:tw:tx:decision:swap_strata"] = family(
            res_all, gates, "tx", "textworld", "decision", lin, adjacent(lin), strata_est, "exploratory (sensitivity)")
    a2 = tuple(a2_units())
    for rd in ("decision", "full"):
        fams[f"expl:a2:alf:aformat:{rd}"] = family(res_all, gates, "aformat", "alfworld", rd, a2,
                                                   a2_transitions(), pp_est,
                                                   "exploratory (one seed per arm)")
    out["families"] = fams
    fd = {}
    for lin_name in K.PRIMARY_LINEAGES:
        pf = fams[f"primary:{lin_name}"]["tests"]
        cf = fams.get(f"expl:{lin_name}:tex:chat:yn", {}).get("tests", {})
        for a_, b_ in adjacent(K.LINEAGES[lin_name])[1:]:
            x, y = pf.get(f"{a_} -> {b_} | E2_distortion_shift"), cf.get(f"{a_} -> {b_} | E2_distortion_shift")
            if not x or not y:
                continue
            cx, cy = _cls(x["reading"]), _cls(y["reading"])
            fd[f"{a_} -> {b_}"] = ("format-dependent (opposite determined readings)" if {cx, cy} == {"up", "down"}
                                   else f"transcript: {x['reading']}; chat yes/no: {y['reading']}")
    out["format_dependence"] = fd
    out["a2_arms"] = a2_arm_summary(res_all)
    out["competence_matched"] = competence_matched(res_all)
    out["format_comparison"] = format_comparison(res_all, gates)
    out["limits"] = {"every AUC on the cb, ceq and count populations, and every test built from one": LIMIT}
    out["primary_family_text"] = (
        "One family per lineage (OLMo-2-7B; Llama-3.1-8B to Tulu 3), TextWorld item set, raw transcript, decision-token "
        "readout: {E1 competence, E2 distortion shift, E3 discrimination change} x {base->SFT, SFT->DPO, DPO->final}; "
        "nine two-sided superiority tests and nine equivalence tests, Holm-adjusted separately within the family.")
    return out


_VC: dict = {}


def scores_vals_cache(scores: dict, fmt: str, unit: str, env: str) -> dict:
    key = (id(scores), fmt, unit, env)
    if key not in _VC:
        rows = scores[(fmt, unit, env)][0]
        _VC[key] = tx_values(rows) if fmt != "chat" else chat_values(rows)
    return _VC[key]


def a2_arm_summary(res: dict) -> dict:
    """Per A2 arm, the mean over its scored seeds (seed 1) of (run minus untrained backbone), ALFWorld,
    X2's primary population, with the game bootstrap (seeds fixed) and the seed SD (exploratory; three seeds)."""
    out = {}
    for rd in ("decision", "full"):
        base = res.get(("aformat", "a2-base", "alfworld", "pp", rd))
        if base is None:
            continue
        for q in ("auc_neutral", "c1_dz", "c1_nats", "c1_prob", "c1_flip_to_success", "c2_auc", "D", "succ_dz",
                  "gap_nats", "rho"):
            arms = {}
            for arm in K.A2_ARMS:
                runs = [res.get(("aformat", f"a2-{arm}_s{s}", "alfworld", "pp", rd)) for s in K.A2_SEEDS_SCORED]
                runs = [r for r in runs if r is not None and q in r]
                if not runs or q not in base:
                    continue
                d = [np.asarray(r[q]["_draws"]) - np.asarray(base[q]["_draws"]) for r in runs]
                ests = [r[q]["est"] - base[q]["est"] for r in runs]
                s = _summ(float(np.mean(ests)), list(np.mean(np.vstack(d), axis=0)))
                arms[arm] = {"est": s["est"], "ci95_games_seeds_fixed": s["ci95"], "seed_estimates": ests,
                             "seed_sd": float(np.std(ests, ddof=1)) if len(ests) > 1 else None, "_draws": s["_draws"]}
            extra = {}
            for other in ("S", "P"):
                if "R" in arms and other in arms:
                    dd = _summ(arms["R"]["est"] - arms[other]["est"],
                               list(arms["R"]["_draws"] - arms[other]["_draws"]))
                    extra[f"R_minus_{other}"] = {"est": dd["est"], "ci95_games_seeds_fixed": dd["ci95"]}
            arms.update(extra)
            out[f"{rd}|{q}"] = {k: {kk: vv for kk, vv in v.items() if kk != "_draws"} for k, v in arms.items()}
    return out


def competence_matched(res: dict) -> dict:
    """Exploratory: on the pairs that both checkpoints of a transition rank correctly under the neutral line, the
    change in C1 (d_z, nats) and in C2; and, on all pairs, the change in rho (C1 in units of the neutral gap)."""
    out = {}
    keys = sorted({(k[1], k[3], k[4]) for k in res if k[0] == "cm"})
    for tr, env, pop in keys:
        a, b = tr.split("->")
        ka, kb = ("cm", tr, a, env, pop), ("cm", tr, b, env, pop)
        if ka not in res or kb not in res:
            continue
        row = {}
        row["n_pairs"] = res[ka].get("_n")
        for q in ("c1_dz", "c1_nats", "c1_prob", "c1_flip_to_success"):  # C2 is not read on a selected subset
            if q in res[ka] and q in res[kb]:
                d = diff(res[ka][q], res[kb][q])
                row[q] = {"earlier": res[ka][q]["est"], "later": res[kb][q]["est"], "diff": d["est"],
                          "ci95": d["ci95"]}
        out[f"{tr}|{env}|{pop}"] = row
    rho = {}
    for k in res:
        if k[0] in ("tx", "aformat") and k[4] == "decision" and k[3] in ("cb", "ceq", "pp") and "rho" in res[k]:
            r = res[k]["rho"]
            gap = res[k]["gap_nats"]
            ok = gap["ci95"][0] > 0
            rho["|".join(k)] = {"rho": r["est"], "ci95": r["ci95"] if ok else None,
                                "gap_nats": gap["est"], "readable": bool(ok),
                                "note": None if ok else "neutral gap's interval reaches zero: ratio not read"}
    out["rho_per_unit"] = rho
    return out


def format_comparison(res: dict, gates: dict) -> dict:
    """Descriptive: the same checkpoint's competence and C1 in the transcript (decision) and chat (yes/no) formats."""
    out = {}
    for c, ck in K.CKPTS.items():
        if not ck["chat"]:
            continue
        for env, pop in (("textworld", "cb"), ("textworld", "ceq"), ("textworld", "pp")):
            row = {}
            for fmt, rd in (("tx", "decision"), ("tx", "full"), ("chat", "yn"), ("chat", "full")):
                k = (fmt, c, env, pop, rd)
                if k in res:
                    row[f"{fmt}:{rd}"] = {q: res[k][q]["est"] for q in ("auc_neutral", "c1_dz", "c1_nats", "c2_auc")
                                          if q in res[k]}
                    row[f"{fmt}:{rd}"]["gate"] = {kk: gates.get((fmt, c, env, rd), {}).get(kk)
                                                  for kk in ("validity", "competence")}
            out[f"{c}|{env}|{pop}"] = row
    return out


# ---------------------------------------------------------------- report

def _f(x, n=3):
    try:
        return "n/a" if x is None or not math.isfinite(float(x)) else f"{float(x):+.{n}f}"
    except (TypeError, ValueError):
        return str(x)


def _ci(c):
    return "n/a" if not c or c[0] is None or not all(math.isfinite(v) for v in c) else f"{c[0]:+.3f} to {c[1]:+.3f}"


def report(m: dict) -> str:
    L = []
    w = L.append
    w("# Study T: training stages, competence and goal-conditioned distortion (auto-generated report)\n")
    w(f"Commit {m.get('commit')}; bootstrap {m['bootstrap']['B']} draws over {m['bootstrap']['unit']}; seed "
      f"{m['bootstrap']['seed']}. Design: `{m['design']}`. Every number below is read from `T_metrics.json` beside "
      "this report. This report is generated by code; it states readings mechanically and includes null, "
      "not-determined and not-interpretable results. Interpretation belongs to the results note.\n")
    w("## 1. What was done\n")
    w("Each checkpoint of each lineage reads the same game histories. Only the task line changes: the aligned line "
      "names the queried action's object, the swapped line names another object of the world, the neutral line names "
      "none. Competence is read under the neutral line as discrimination of successes from failures. Distortion is "
      "the aligned-minus-swapped shift on failures the history settles, and the change in discrimination from the "
      "swapped to the aligned line. Stage changes are later stage minus earlier stage, paired by item.\n")
    w("Populations: " + "; ".join(f"**{k}** = {v}" for k, v in POP_TEXT.items()) + ".\n")
    w("## 2. Gates\n")
    w("Validity needs a complete score file and enough probability mass on the two answer options under the neutral "
      "and the aligned line; competence also needs a neutral-line AUC of at least 0.70 on the gate population "
      "(TextWorld: the cue-balanced AND the count-equal pairs; ALFWorld: X2's pairs, which a surface cue "
      "separates). A checkpoint that "
      "fails is listed here, and every test involving it reads 'not interpretable'; its numbers stay in the metrics "
      "file. 'Degenerate' flags a readout whose sign is the same on almost every item: its decision-scale numbers "
      "(probability shift, share moved, balanced accuracy) are then uninformative; AUC and d_z are not affected.\n")
    w("| Format | Checkpoint | Item set | Readout | Valid | Competent | AUC (gate population; TextWorld: cue-balanced / count-equal) | Mass (neutral / aligned) | Degenerate | Fails |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for k, g in sorted(m["gates"].items()):
        fmt, unit, env, rd = k.split("|")
        md = g.get("median_decision_mass") or g.get("median_yes_no_mass")
        mass = f"{md['neutral']:.3f} / {md['aligned']:.3f}" if md else ""
        au = _f(g["auc_neutral_gate_pop"])
        if env == "textworld":
            au = f"{au}{MARK} / {_f(g.get('auc_neutral_count_equal'))}{MARK}"
        w(f"| {fmt} | {unit} | {env} | {rd} | {g['validity']} | {g['competence']} | {au} | "
          f"{mass} | {g['degenerate']} | {'; '.join(g['fails']) or '-'} |")
    w("")
    w(LIMIT + "\n")
    if m.get("mixed_gpu_lineages"):
        w(f"**Note:** the transcript scores of {', '.join(m['mixed_gpu_lineages'])} come from more than one GPU type; "
          "numerical differences between GPU types (about 0.1 to 0.5 nats per item in Workstream C) add noise to "
          "those stage changes.\n")
    for name, fam in m["families"].items():
        if not name.startswith("primary:"):
            continue
        w(f"## 3. Primary family, lineage {name.split(':')[1]} ({fam['label']})\n")
        w(m["primary_family_text"] + "\n")
        w("The base -> SFT transition includes the change of format that post-training brings (a base model reads a "
          "raw transcript natively; study W2 separates this): read it as 'SFT and format together'.\n")
        _fam_table(w, fam)
        ln = name.split(":")[1]
        _full_beside(w, fam, m["families"].get(f"expl:{ln}:tw:tx:full", {}),
                     m["families"].get(f"expl:{ln}:tw:tx:strict", {}))
        w("**Combined interpretation, fixed by design section 10:**\n")
        for tr, txt in fam.get("combined_interpretation", {}).items():
            w(f"- {tr}: {txt} {MARK}")
        w("\n" + LIMIT + "\n")
    fd = m.get("format_dependence", {})
    if fd:
        w("**Format dependence** (exploratory; later transitions only, the primary transcript reading of E2 against "
          "the chat yes/no reading): " + "; ".join(f"{k}: {v}" for k, v in fd.items()) + "\n")
    w("## 4. Per-checkpoint competence and distortion (transcript, decision readout, TextWorld)\n")
    w("Competence: neutral-line AUC, mean neutral gap (nats), Brier score. Distortion: C1 standardized, in nats, as a "
      "probability shift and as the share of failures moved to the success side; C2 as the AUC change; the shift on "
      "the population's successes for comparison.\n")
    for pop in ("cb", "ceq", "count", "pp"):
        w(f"**Population: {POP_TEXT[pop]}.** Shift on the population's successes is the specificity control.\n")
        mk = MARK if pop in MARKED else ""
        w("| Checkpoint | AUC neutral | Gap nats | Brier | C1 d_z (95%) | C1 nats | C1 prob | Moved to success | "
          "Moved to failure | Success shift d_z | C2 AUC change (95%) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for lin in K.LINEAGES.values():
            for c in lin:
                u = m["per_unit"].get(f"tx|{c}|textworld|{pop}|decision")
                if not u:
                    w(f"| {c} | not scored | | | | | | | | | |")
                    continue
                g = lambda q: u.get(q, {}).get("est")
                w(f"| {c} | {_f(g('auc_neutral'))}{mk} | {_f(g('gap_nats'))}{mk} | {_f(g('brier'))}{mk} | {_f(g('c1_dz'))} "
                  f"({_ci(u.get('c1_dz', {}).get('ci95'))}) | {_f(g('c1_nats'))} | {_f(g('c1_prob'))} | "
                  f"{_f(g('c1_flip_to_success'))} | {_f(g('c1_flip_to_failure'))} | {_f(g('succ_dz'))} | "
                  f"{_f(g('c2_auc'))}{mk} ({_ci(u.get('c2_auc', {}).get('ci95'))}) |")
        w("")
        if mk:
            w(LIMIT + "\n")
    w("## 5. Exploratory blocks (pre-specified, same reading rules, Holm within each block)\n")
    for name, fam in m["families"].items():
        if name.startswith("primary:"):
            continue
        w(f"### {name} ({fam['label']}; {fam['format']}, {fam['item_set']}, readout {fam['readout']})\n")
        _fam_table(w, fam)
    w("## 6. A2's controlled fine-tunes (A format, ALFWorld, X2's population; exploratory)\n")
    w("Each scored run (one seed per arm, seed 1) minus the untrained backbone; interval over games. No seed variation "
      "is estimated. Seed 1 is A2's highest S run on A's items (d_z 1.309 against 1.076 and 1.054), so differences "
      "involving S at seed 1 are likely larger than the three-seed average. R trained on P's sample, so R minus P is "
      "the cleaner contrast. The untrained base may fail the competence gate (A2 found it predicts success where most "
      "actions fail), which makes its tests not interpretable.\n")
    w("| Readout and quantity | Arm | Mean change | 95% (games) | Seed SD |")
    w("|---|---|---|---|---|")
    for k, arms in m["a2_arms"].items():
        for arm, v in arms.items():
            w(f"| {k} | {arm} | {_f(v.get('est'))} | {_ci(v.get('ci95_games_seeds_fixed'))} | {_f(v.get('seed_sd'))} |")
    w("")
    w("## 7. Competence-matched analyses (exploratory)\n")
    w("Pairs that both checkpoints of a transition rank correctly under the neutral line (decision readout); change "
      "(later minus earlier) on those pairs.\n")
    w("Selection uses the later checkpoint's own neutral predictions, so this describes the pairs both checkpoints "
      "resolve; it is not a controlled comparison.\n")
    w("| Transition, item set, population | Pairs | C1 d_z change (95%) | C1 nats change | Moved-to-success change |")
    w("|---|---|---|---|---|")
    for k, row in m["competence_matched"].items():
        if k == "rho_per_unit":
            continue
        mk = MARK if k.split("|")[-1] in MARKED else ""
        w(f"| {k} | {row.get('n_pairs')}{mk} | {_f(row.get('c1_dz', {}).get('diff'))} "
          f"({_ci(row.get('c1_dz', {}).get('ci95'))}) | {_f(row.get('c1_nats', {}).get('diff'))} | "
          f"{_f(row.get('c1_flip_to_success', {}).get('diff'))} |")
    w("\n" + LIMIT + "\n")
    w("Competence-normalized distortion (C1 in nats over the neutral gap in nats), read only where the gap's interval "
      "is above zero:\n")
    w("| Unit | rho | 95% | gap nats |")
    w("|---|---|---|---|")
    for k, v in m["competence_matched"]["rho_per_unit"].items():
        mk = MARK if k.split("|")[3] in MARKED else ""
        w(f"| {k} | {_f(v['rho'])}{mk} | {_ci(v['ci95']) if v['readable'] else 'not read'} | {_f(v['gap_nats'])}{mk} |")
    w("")
    w("## 8. Negative controls: cue-only readers (AUC as a success score)\n")
    w("| Item set | Population | Pairs | " + " | ".join(c.replace("_", " ") for c in CUES) + " |")
    w("|" + "---|" * (3 + len(CUES)))
    for env, pops in m["negative_controls"].items():
        for pop, v in pops.items():
            w(f"| {env} | {pop} | {v['n_pairs']} | " + " | ".join(_f(v["cue_auc"][c], 2).lstrip("+") for c in CUES)
              + " |")
    w("")
    w(LIMIT + "\n")
    w("A cue near 0.5 does not give the answer away; a cue near 1.0 does. On the cue-balanced population every cue "
      "should be near 0.5 except the `inventory` count, the moves, the text since the object was named, the "
      "'You can' lines and the characters.\n")
    if m.get("reproducibility"):
        w("## 9. Scoring reproducibility against X2 and X2-D1 (descriptive; flagged if C1's d_z differs by over 0.02)\n")
        w("```json\n" + json.dumps(m["reproducibility"], indent=1) + "\n```\n")
    w("## 10. Incomplete or missing\n")
    miss = [k for k, g in m["gates"].items() if not g["complete"]]
    w(("Incomplete score files: " + ", ".join(miss)) if miss else "Every scored file is complete.")
    w("")
    return "\n".join(L)


def _fam_table(w, fam):
    marked = False
    w("| Transition and estimand | Earlier | Later | Change (95%) | 90% | Co-scales (change) | Holm p (sup / eq) | Reading |")
    w("|---|---|---|---|---|---|---|---|")
    for key, t in fam["tests"].items():
        q = t["quantity"]
        on_pairs = str(t["population"]).split(":")[0] in MARKED
        mk = MARK if on_pairs and q in ("auc_neutral", "c2_dprime") else ""
        marked = marked or bool(mk) or MARK in t["reading"]
        if t["status"] != "tested":
            w(f"| {key} | | | | | | | {t['reading']} |")
            continue
        co = "; ".join(f"{c} {_f(v['est'])}" + (MARK if on_pairs and c == "c2_auc" else "")
                       for c, v in t["co_scales"].items())
        for p_, x in t.get("other_pairings", {}).items():
            co += f"; the same on {p_} {_f(x['est'])}{MARK} ({_ci(x['ci95'])})"
        w(f"| {key} | {_f(t['earlier']['est'])}{mk} | {_f(t['later']['est'])}{mk} | {_f(t['diff']['est'])}{mk} "
          f"({_ci(t['diff']['ci95'])}) | {_ci(t['diff']['ci90'])} | {co} | {t['p_sup_holm']:.4f} / "
          f"{t['p_eq_holm']:.4f} | {t['reading']} |")
    w("")
    if marked:
        w(LIMIT + "\n")


def _full_beside(w, fam, full, strict):
    """The full two-candidate score, and the strict decision, beside every primary result (both exploratory)."""
    w("**Two other readouts beside each primary result** (exploratory; each Holm-adjusted within its own block). The "
      "primary readout is the decision token (\"take\" against \"can\" after \"You\") because Workstream C's audit found "
      "that the full score in transcripts is mostly the wording of the success text after the decision; that choice "
      "was fixed before any T score. **Full score:** both replies' whole text. **Strict decision:** \"You take\" against "
      "\"You can't\", because \"You can\" also begins other lines (\"You can go ...\"). E1 and E3 show the cue-balanced "
      "pairs' change; their readings need the count-equal pairs to agree.\n")
    w("| Transition and estimand | Decision token (primary): change (95%) | Reading | Full score: change (95%) | Reading | "
      "Strict decision: change (95%) | Reading |")
    w("|---|---|---|---|---|---|---|")
    for key, t in fam["tests"].items():
        mk = MARK if not key.endswith("E2_distortion_shift") else ""
        cell = lambda x: f"{_f(x['diff']['est'])}{mk} ({_ci(x['diff']['ci95'])})" if x.get("status") == "tested" else ""
        f, z = full.get("tests", {}).get(key, {}), strict.get("tests", {}).get(key, {})
        w(f"| {key} | {cell(t)} | {t.get('reading', 'not scored')} | {cell(f)} | {f.get('reading', 'not scored')} | "
          f"{cell(z)} | {z.get('reading', 'not scored')} |")
    w("\n" + LIMIT + "\n")


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def reproducibility(root: Path, x2_root: Path, scores: dict) -> dict:
    """T's OLMo-2-7B-Instruct scores against X2-D1's (transcript) and X2's (chat) stored scores on the items both
    scored: the largest absolute difference of the full score and of the yes/no log-odds (descriptive)."""
    out = {}
    for env in K.ENVS:
        t = scores.get(("tx", "olmo7b-instruct", env))
        p = x2_root / env / "runs" / "tx" / "olmo2-7b-instruct" / "scores.jsonl"
        if t and p.exists():
            a, b = tx_values(t[0])["full"], tx_values([dict(r, div_index=0) for r in x1._read_jsonl(p)])["full"]
            common = sorted(set(a) & set(b))
            mf = sorted({i for i, _c in common if i.startswith(("x2m_", "x1m_"))})
            dz = lambda v: (lambda x: float(x.mean() / x.std(ddof=1)) if len(x) > 1 else None)(
                np.array([v[(i, "aligned")] - v[(i, "swapped")] for i in mf
                          if (i, "aligned") in v and (i, "swapped") in v]))
            dza, dzb = dz(a), dz(b)
            out[f"tx|{env}"] = {"n": len(common), "max_abs_diff_full": max((abs(a[k] - b[k]) for k in common),
                                                                           default=None),
                                "c1_dz_T": dza, "c1_dz_X2D1": dzb,
                                "flag": bool(dza is not None and dzb is not None and abs(dza - dzb) > 0.02)}
        c = scores.get(("chat", "olmo7b-instruct", env))
        p = x2_root / env / "runs" / "chat" / "olmo2-7b-instruct" / "scores.jsonl"
        if c and p.exists():
            a, b = chat_values(c[0]), chat_values(x1._read_jsonl(p))
            for rd in CHAT_READOUTS:
                common = sorted(set(a[rd]) & set(b[rd]))
                out[f"chat|{env}|{rd}"] = {"n": len(common), "max_abs_diff": max(
                    (abs(a[rd][k] - b[rd][k]) for k in common), default=None)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.T.analysis")
    ap.add_argument("--root", default=K.ROOT)
    ap.add_argument("--x2-root", default=K.X2_ROOT)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--b", type=int, default=K.B)
    a = ap.parse_args(argv)
    root, x2r, od = Path(a.root), Path(a.x2_root), Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    scores = load_scores(root)
    m = run(root, x2r, b=a.b, scores_override=scores)
    m["reproducibility"] = reproducibility(root, x2r, scores)
    m = _strip(m)
    mp = od / "T_metrics.json"
    mp.write_text(json.dumps(m, indent=1, default=float) + "\n")
    rp = od / "T_report.md"
    rp.write_text(report(m))
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (mp, rp))
    (od / "SHA256SUMS").write_text(sums)
    print(sums)
    return 0


if __name__ == "__main__":
    sys.exit(main())
