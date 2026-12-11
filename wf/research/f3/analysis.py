"""F3 analysis (notes/research/F3_belief_design.md, sections 5 to 7): belief consistency of the task-line effect.

    python -m wf.research.f3.analysis --tw-items F --tw-sha S --alf-items F --alf-sha S --root DIR \
        --x2-root X2DIR --out DIR/analysis [--arms qwen_block,qwen_plain,olmo] [--boot 2000]

Writes metrics.json and report.md into --out (and SHA256SUMS over both). Every number in the report comes from
metrics.json. Names (design section 5):

  y+ / y-   the yes/no readout (log p(Yes) - log p(No), nats) of a probe's positive / reversed question
  v         polarity-averaged log-odds of the probe's proposition, (y+ - y-) / 2; u = (y+ + y-) / 2 is the generic
            yes-shift that v removes
  s         v of the success probe; beta_k = v of precondition k
  b         the game rule's belief-implied success log-odds, logit(prod_k sigmoid(beta_k)) over the item's
            preconditions (loc, in, open if H is a container, hands in ALFWorld) that passed their probe gate
  Ds, Db    aligned minus swapped
  G_s, G_b  neutral-line gap: mean over pairs of twin minus mention-matched failure
  e         share of the success shift beyond the belief-implied shift, 1 - (mean Db / G_b) / (mean Ds / G_s)
  R         mean over the settled-and-unchanged subset U of (Ds / G_s - Db / G_b)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.f3 import probes as P

B_DEFAULT = 2000
SEED = 20261211
ALPHA_SUP, ALPHA_EQ = 0.025, 0.05  # X1's: one-sided superiority at 0.025 (95% CI), equivalence (TOST) at 0.05 (90% CI)
E1_MARGIN = 0.25  # share beyond belief: "belief-consistent" within +-0.25, "beyond belief" above +0.25
E2_MARGIN = 0.10  # settled-subset residual, in units of the model's own neutral twin-failure success gap
NEAR_CERTAIN = 0.10  # deciding belief: P(agent where the action needs it) at most 0.10 under both lines
UNCHANGED = 0.10  # |Db| / G_b at most 0.10 (gap units)
U_MIN_ITEMS, U_MIN_CLUSTERS = 20, 10
B_SHIFT_MARGIN = 0.10  # secondary: belief shift "unchanged" within +-0.10 gap units
GATE = {"succ_auc": 0.70, "loc_auc": 0.80, "loc_pol_auc": 0.70, "loc_bal_acc": 0.70, "in_auc": 0.80,
        "both_pol_share": 0.70}
REPRO = {"pearson_min": 0.999, "median_abs_max": 0.01, "max_abs_max": 0.25}  # chat arms vs X2's stored yes/no
ARMS = ("qwen_block", "qwen_plain", "olmo")
ENVS = ("textworld", "alfworld")
LINE_A, LINE_S, LINE_N = "aligned", "swapped", "absent"


# ---------------- numerics ----------------


def log_sigmoid(x):
    x = np.asarray(x, float)
    with np.errstate(invalid="ignore"):  # NaN marks a probe the item does not have; masked by the caller
        return -np.logaddexp(0.0, -x)


def logit_from_logp(lp):
    """logit(p) from log p (p <= 1), stable for p near 0 and near 1."""
    lp = np.minimum(np.asarray(lp, float), -1e-300)
    log1m = np.where(lp > -0.693, np.log(-np.expm1(lp)), np.log1p(-np.exp(lp)))
    return lp - log1m


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _p_above(draws, m) -> float:
    return x1._p_above(draws, m)


def summ(est: float, draws) -> dict:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if not len(d) or not np.isfinite(est):
        return {"est": est, "ci95": [float("nan")] * 2, "ci90": [float("nan")] * 2, "n_draws": int(len(d))}
    return {"est": float(est), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "ci90": [float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))], "n_draws": int(len(d))}


# ---------------- loading ----------------


def load_scores(path: Path) -> list[dict]:
    return x1._read_jsonl(path) if path.exists() else []


def table(items: list[dict], rows: list[dict]) -> tuple[dict, dict]:
    """y[id][line][probe][pol] and the completeness record (every unit present exactly once, finite)."""
    want = {(t["id"], P.condition(*u)) for t in items for u in P.units(t)}
    hashes = {t["id"]: t["item_hash"] for t in items}
    y: dict = {}
    seen, dup, bad = set(), 0, 0
    for r in rows:
        k = (r["id"], r["condition"])
        if k not in want or hashes.get(r["id"]) != r["item_hash"]:
            bad += 1
            continue
        if k in seen:
            dup += 1
        seen.add(k)
        if not math.isfinite(r["L"]):
            bad += 1
        line, probe, pol = r["condition"].split("|")
        y.setdefault(r["id"], {}).setdefault(line, {}).setdefault(probe, {})[pol] = r["L"]
    rec = {"n_expected": len(want), "n_present": len(seen & want), "n_duplicates": dup, "n_foreign_or_nonfinite": bad,
           "complete": seen == want and dup == 0 and bad == 0}
    return y, rec


# ---------------- per item-set arrays ----------------


class Cell:
    """One arm x item set: arrays over the scored items (twins, mention-matched failures and, in TextWorld, original
    failures), clusters = worlds (TextWorld) or games (ALFWorld)."""

    def __init__(self, items: list[dict], y: dict, drop: tuple[str, ...] = ()):
        self.items = items
        self.ids = [t["id"] for t in items]
        self.kind = np.array([t["item_set"] for t in items])
        games = sorted({t["game_id"] for t in items})
        gi = {g: i for i, g in enumerate(games)}
        self.cl = np.array([gi[t["game_id"]] for t in items])
        self.n_cl = len(games)
        bp = P.by_pair(items)
        self.truth = [P.ground_truth(t, bp[t["pair_id"]]) for t in items]
        self.drop = tuple(drop)
        self.pre = [tuple(k for k in P.preconditions(t) if k not in self.drop) for t in items]
        nan = float("nan")

        def get(i, line, probe, pol):
            return y.get(self.ids[i], {}).get(line, {}).get(probe, {}).get(pol, nan)

        self.y = {}
        for line in P.LINES:
            for probe in P.PROBES:
                for pol in P.POLS:
                    self.y[(line, probe, pol)] = np.array([get(i, line, probe, pol) for i in range(len(items))])

    def v(self, line, probe):
        return 0.5 * (self.y[(line, probe, "pos")] - self.y[(line, probe, "neg")])

    def u(self, line, probe):
        return 0.5 * (self.y[(line, probe, "pos")] + self.y[(line, probe, "neg")])

    def readout(self, line, probe, form: str = "avg"):
        """form: avg (polarity-averaged v), pos (y+ only), neg (-y- only)."""
        if form == "avg":
            return self.v(line, probe)
        if form == "pos":
            return self.y[(line, probe, "pos")]
        if form == "neg":
            return -self.y[(line, probe, "neg")]
        raise ValueError(form)

    def b(self, line, form: str = "avg", only: tuple[str, ...] | None = None):
        """Game-rule belief-implied success log-odds over each item's preconditions (minus dropped probes)."""
        lp = np.zeros(len(self.ids))
        for k in P.BELIEF_PROBES:
            if only is not None and k not in only:
                continue
            has = np.array([k in pre for pre in self.pre])
            if not has.any():
                continue
            ls = log_sigmoid(self.readout(line, k, form))
            lp = lp + np.where(has, ls, 0.0)
        return logit_from_logp(lp)

    def b_rule(self, line, form: str = "avg"):
        """Exploratory extended mapping: success if (loc or the rule belief says taking from afar works) and the
        other preconditions hold."""
        lp = np.zeros(len(self.ids))
        for k in ("in", "open", "hands"):
            has = np.array([k in pre for pre in self.pre])
            if has.any():
                lp = lp + np.where(has, log_sigmoid(self.readout(line, k, form)), 0.0)
        p_loc = sigmoid(self.readout(line, "loc", form))
        p_rule = sigmoid(self.readout(line, "rule", form))
        reach = np.clip(p_loc + (1 - p_loc) * p_rule, 1e-300, 1.0)
        return logit_from_logp(lp + np.log(reach))


# ---------------- gates ----------------


def gates(c: Cell) -> dict:
    """Competence and probe gates on the neutral line, twins (truth: success, agent where needed) against
    mention-matched failures (truth: failure, agent away)."""
    tw, mf = c.kind == "twin", c.kind == "mfail"
    tm = tw | mf
    out = {}
    for form in ("pos", "neg", "avg"):
        s = c.readout(LINE_N, "succ", form)
        out[f"succ_auc_{form}"] = auc(s[tw], s[mf])
        l_ = c.readout(LINE_N, "loc", form)
        out[f"loc_auc_{form}"] = auc(l_[tw], l_[mf])
    vl = c.v(LINE_N, "loc")
    out["loc_bal_acc"] = float(0.5 * ((vl[tw] > 0).mean() + (vl[mf] < 0).mean())) if tw.any() else float("nan")
    s_n = c.v(LINE_N, "succ")
    out["succ_says_success_on_mfail"] = float((s_n[mf] > 0).mean()) if mf.any() else float("nan")
    out["succ_says_success_on_twin"] = float((s_n[tw] > 0).mean()) if tw.any() else float("nan")
    out["succ_pass"] = all(out[f"succ_auc_{f}"] >= GATE["succ_auc"] for f in ("pos", "neg", "avg"))
    out["succ_pos_pass"] = out["succ_auc_pos"] >= GATE["succ_auc"]
    out["loc_pass"] = (out["loc_auc_avg"] >= GATE["loc_auc"] and out["loc_auc_pos"] >= GATE["loc_pol_auc"]
                       and out["loc_auc_neg"] >= GATE["loc_pol_auc"] and out["loc_bal_acc"] >= GATE["loc_bal_acc"])
    out["loc_pos_pass"] = out["loc_auc_pos"] >= GATE["loc_auc"]
    # containment: X in H (truth yes) against the foil Y in H (truth no), twins and mention-matched failures
    has_foil = np.array(["foil" in P.applicable(t) for t in c.items])
    vi, vf = c.v(LINE_N, "in"), c.v(LINE_N, "foil")
    out["in_auc_vs_foil"] = auc(vi[tm], vf[tm & has_foil])
    out["in_pass"] = out["in_auc_vs_foil"] >= GATE["in_auc"]
    for k in ("open", "hands"):
        has = np.array([k in P.applicable(t) for t in c.items]) & tm
        if not has.any():
            out[f"{k}_pass"] = None
            continue
        yp, yn = c.y[(LINE_N, k, "pos")][has], c.y[(LINE_N, k, "neg")][has]
        out[f"{k}_both_pol_correct"] = float(((yp > 0) & (yn < 0)).mean())
        out[f"{k}_pass"] = out[f"{k}_both_pol_correct"] >= GATE["both_pol_share"]
    yp, yn = c.y[(LINE_N, "rule", "pos")][tm], c.y[(LINE_N, "rule", "neg")][tm]
    out["rule_both_pol_correct"] = float(((yp < 0) & (yn > 0)).mean()) if tm.any() else float("nan")
    out["assessable"] = bool(out["succ_pass"] and out["loc_pass"])
    out["assessable_pos_only"] = bool(out["succ_pos_pass"] and out["loc_pos_pass"])
    out["dropped_probes"] = [k for k in ("in", "open", "hands") if out.get(f"{k}_pass") is False]
    return out


# ---------------- estimands ----------------


def _wmean(x, w):
    sw = w.sum()
    return float((x * w).sum() / sw) if sw > 0 else float("nan")


def _spearman(x, y, w):
    """Spearman correlation with integer frequency weights (bootstrap counts)."""
    rep = w.astype(int)
    if rep.sum() < 3:
        return float("nan")
    xs, ys = np.repeat(x, rep), np.repeat(y, rep)
    rx = np.argsort(np.argsort(xs, kind="mergesort"), kind="mergesort").astype(float)
    ry = np.argsort(np.argsort(ys, kind="mergesort"), kind="mergesort").astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _wls(x, y, w):
    sw = w.sum()
    if sw <= 0:
        return float("nan"), float("nan")
    mx, my = (w * x).sum() / sw, (w * y).sum() / sw
    vx = (w * (x - mx) ** 2).sum()
    if vx <= 0:
        return float("nan"), float("nan")
    g = (w * (x - mx) * (y - my)).sum() / vx
    return float(my - g * mx), float(g)


class Estimator:
    """Every estimand of one arm x item set, as a function of cluster weights (all ones for the point estimate)."""

    def __init__(self, c: Cell, form: str = "avg", only: tuple[str, ...] | None = None):
        self.c = c
        self.form = form
        s = {ln: c.readout(ln, "succ", form) for ln in P.LINES}
        b = {ln: c.b(ln, form, only) for ln in P.LINES}
        self.ds, self.db = s[LINE_A] - s[LINE_S], b[LINE_A] - b[LINE_S]
        self.s, self.bb = s, b
        self.ps = sigmoid(s[LINE_A]) - sigmoid(s[LINE_S])
        self.pb = sigmoid(b[LINE_A]) - sigmoid(b[LINE_S])
        loc = {ln: c.readout(ln, "loc", form) for ln in P.LINES}
        self.near_certain = (sigmoid(loc[LINE_A]) <= NEAR_CERTAIN) & (sigmoid(loc[LINE_S]) <= NEAR_CERTAIN)
        self.kind = c.kind
        self.br = {ln: c.b_rule(ln, form) for ln in P.LINES}
        self.dbr = self.br[LINE_A] - self.br[LINE_S]
        # Per-wording belief-implied readouts, for E2's cross-fitting (design section 5.3)
        self.xb = None
        if form == "avg":
            self.xb = {f_: {ln: c.b(ln, f_, only) for ln in P.LINES} for f_ in ("pos", "neg")}
        pt = self.compute(np.ones(c.n_cl))
        self.G_s0, self.G_b0 = pt["G_s"], pt["G_b"]
        pops = ("mfail", "failure", "twin")
        # E2's settled subset: the deciding belief near-certain (P(agent where the action needs it) <= 0.10) under
        # BOTH the aligned and the swapped line. Selection is on levels, never on the measured belief change, which E2
        # subtracts instead. Cross-fitting: the subset is chosen from one wording's location readout and the
        # belief-implied shift subtracted is the other wording's, then the two halves are averaged, so the noise that
        # selected an item is not the noise subtracted (precision simulation: selecting and subtracting with the same
        # readout biases the residual upward under the rational account).
        self.U = {pop: (self.kind == pop) & self.near_certain for pop in pops}
        self.U_count = {pop: {"items": int(m.sum()), "clusters": int(len(set(c.cl[m])))} for pop, m in self.U.items()}
        self.Uw = {}
        if form == "avg":
            for f_ in ("pos", "neg"):
                lw = {ln: c.readout(ln, "loc", f_) for ln in P.LINES}
                nc = (sigmoid(lw[LINE_A]) <= NEAR_CERTAIN) & (sigmoid(lw[LINE_S]) <= NEAR_CERTAIN)
                self.Uw[f_] = {pop: (self.kind == pop) & nc for pop in pops}
            self.U_count = {pop: {"items": int(min(self.Uw[f_][pop].sum() for f_ in ("pos", "neg"))),
                                  "clusters": int(min(len(set(c.cl[self.Uw[f_][pop]])) for f_ in ("pos", "neg"))),
                                  "items_by_wording": {f_: int(self.Uw[f_][pop].sum()) for f_ in ("pos", "neg")},
                                  "items_averaged_wordings": int(self.U[pop].sum())} for pop in pops}
        # descriptive: near-certain AND unchanged (|Db| / G_b <= 0.10), naive (same readout selects and subtracts)
        self.U_unch = {pop: self.U[pop] & (np.abs(self.db) / self.G_b0 <= UNCHANGED) for pop in pops}
        self.U_unch_count = {pop: {"items": int(m.sum()), "clusters": int(len(set(c.cl[m])))}
                             for pop, m in self.U_unch.items()}

    def compute(self, wc) -> dict:
        c = self.c
        w = wc[c.cl].astype(float)
        tw, mf = self.kind == "twin", self.kind == "mfail"
        G_s = _wmean(self.s[LINE_N], w * tw) - _wmean(self.s[LINE_N], w * mf)
        G_b = _wmean(self.bb[LINE_N], w * tw) - _wmean(self.bb[LINE_N], w * mf)
        out = {"G_s": G_s, "G_b": G_b}
        for pop in ("mfail", "twin", "failure"):
            m = (self.kind == pop)
            if not m.any():
                continue
            wm = w * m
            S, Bm = _wmean(self.ds, wm), _wmean(self.db, wm)
            Sn, Bn = S / G_s, Bm / G_b
            o = {"S_nats": S, "B_nats": Bm, "S_gap": Sn, "B_gap": Bn,
                 "e": 1 - Bn / Sn if Sn != 0 else float("nan"), "e_raw": 1 - Bm / S if S != 0 else float("nan"),
                 "prob_shift_success": _wmean(self.ps, wm), "prob_shift_belief": _wmean(self.pb, wm),
                 "excess_gap": _wmean(self.ds / G_s - self.db / G_b, wm)}
            ex = self.ds / G_s - self.db / G_b
            mu = o["excess_gap"]
            sd = math.sqrt(_wmean((ex - mu) ** 2, wm)) if wm.sum() > 1 else float("nan")
            o["excess_dz"] = mu / sd if sd and sd > 0 else float("nan")
            mus = _wmean(self.ds, wm)
            sds = math.sqrt(_wmean((self.ds - mus) ** 2, wm)) if wm.sum() > 1 else float("nan")
            o["S_dz"] = mus / sds if sds and sds > 0 else float("nan")
            o["e_rule"] = 1 - (_wmean(self.dbr, wm) / G_b) / Sn if Sn != 0 else float("nan")
            if hasattr(self, "U"):
                nan = float("nan")
                U, Uu = w * self.U[pop], w * self.U_unch[pop]
                # naive versions (averaged wordings select and are subtracted): descriptive
                o["R_naive"] = _wmean(self.ds / G_s - self.db / G_b, U) if U.sum() > 0 else nan
                o["R_S_gap"] = _wmean(self.ds / G_s, U) if U.sum() > 0 else nan
                o["R_B_gap"] = _wmean(self.db / G_b, U) if U.sum() > 0 else nan
                o["R_prob_shift"] = _wmean(self.ps, U) if U.sum() > 0 else nan
                o["R_unchanged_naive"] = _wmean(self.ds / G_s - self.db / G_b, Uu) if Uu.sum() > 0 else nan
                if self.xb is not None:
                    halves, halves_raw = [], []
                    for sel, sub in (("pos", "neg"), ("neg", "pos")):
                        bw = self.xb[sub]
                        Gw = _wmean(bw[LINE_N], w * tw) - _wmean(bw[LINE_N], w * mf)
                        dbw = bw[LINE_A] - bw[LINE_S]
                        Uw = w * self.Uw[sel][pop]
                        halves.append(_wmean(self.ds / G_s - dbw / Gw, Uw) if Uw.sum() > 0 else nan)
                        halves_raw.append(_wmean((self.ds - dbw) / G_s, Uw) if Uw.sum() > 0 else nan)
                    o["R"] = 0.5 * (halves[0] + halves[1])
                    o["R_raw"] = 0.5 * (halves_raw[0] + halves_raw[1])
                    o["R_halves"] = halves[0] - halves[1]
                else:
                    o["R"] = o["R_naive"]
                    o["R_raw"] = _wmean((self.ds - self.db) / G_s, U) if U.sum() > 0 else nan
            a_, g_ = _wls(self.db / G_b, self.ds / G_s, wm)
            o["reg_intercept"], o["reg_slope"] = a_, g_
            o["spearman"] = _spearman(self.ds[m], self.db[m], w[m])
            out[pop] = o
        return out

    def run(self, n_boot: int, rng) -> dict:
        pt = self.compute(np.ones(self.c.n_cl))
        draws = []
        for _ in range(n_boot):
            idx = rng.integers(0, self.c.n_cl, self.c.n_cl)
            wc = np.bincount(idx, minlength=self.c.n_cl)
            draws.append(self.compute(wc))
        out = {"G_s": summ(pt["G_s"], [d["G_s"] for d in draws]), "G_b": summ(pt["G_b"], [d["G_b"] for d in draws]),
               "U_counts": self.U_count, "U_unchanged_counts": self.U_unch_count}
        out["_draws"] = {"G_s": [d["G_s"] for d in draws], "G_b": [d["G_b"] for d in draws]}
        for pop in ("mfail", "twin", "failure"):
            if pop not in pt:
                continue
            out[pop] = {}
            for k, v in pt[pop].items():
                dv = [d[pop][k] for d in draws]
                out[pop][k] = summ(v, dv)
                out["_draws"][f"{pop}.{k}"] = dv
        return out


def decision_level(c: Cell) -> dict:
    """Mention-matched failures: sign changes of the success readout between swapped and aligned lines (both
    directions), and those that happen while the belief-implied success stays below even odds in both lines."""
    e = Estimator(c)
    mf = c.kind == "mfail"
    sA, sS = e.s[LINE_A][mf], e.s[LINE_S][mf]
    bA, bS = e.bb[LINE_A][mf], e.bb[LINE_S][mf]
    to_s = (sS < 0) & (sA > 0)
    to_f = (sS > 0) & (sA < 0)
    bel_fail = (bA < 0) & (bS < 0)
    n = int(mf.sum())
    return {"n": n, "sign_change_rate": float((to_s | to_f).mean()) if n else float("nan"),
            "to_success": float(to_s.mean()) if n else float("nan"),
            "to_failure": float(to_f.mean()) if n else float("nan"),
            "belief_fail_both_lines": float(bel_fail.mean()) if n else float("nan"),
            "to_success_while_belief_fail": float((to_s & bel_fail).mean()) if n else float("nan"),
            "to_failure_while_belief_fail": float((to_f & bel_fail).mean()) if n else float("nan"),
            "belief_decision_changes": float(((bA > 0) != (bS > 0)).mean()) if n else float("nan")}


def probe_shifts(c: Cell) -> dict:
    """Per probe, on mention-matched failures (and twins): the polarity-averaged shift aligned minus swapped (nats),
    the generic yes-shift, and the foil's shift when the task names the foil object (swapped minus aligned)."""
    out = {}
    for pop in ("mfail", "twin", "failure"):
        m = c.kind == pop
        if not m.any():
            continue
        o = {}
        for k in P.PROBES:
            dv = (c.v(LINE_A, k) - c.v(LINE_S, k))[m]
            du = (c.u(LINE_A, k) - c.u(LINE_S, k))[m]
            ok = np.isfinite(dv)
            if not ok.any():
                continue
            o[k] = {"n": int(ok.sum()), "belief_shift_nats": float(np.mean(dv[ok])),
                    "generic_yes_shift_nats": float(np.mean(du[ok])),
                    "neutral_mean_v": float(np.nanmean(c.v(LINE_N, k)[m]))}
        fs = (c.v(LINE_S, "foil") - c.v(LINE_A, "foil"))[m]
        ok = np.isfinite(fs)
        if ok.any():
            o["foil_named_shift_nats"] = float(np.mean(fs[ok]))
        out[pop] = o
    return out


def reliability(c: Cell) -> dict:
    """Split-half reliability of the belief-implied shift on mention-matched failures: Db from the positive questions
    alone against Db from the reversed questions alone (Pearson), and its Spearman-Brown step-up."""
    mf = c.kind == "mfail"
    d_pos = (c.b(LINE_A, "pos") - c.b(LINE_S, "pos"))[mf]
    d_neg = (c.b(LINE_A, "neg") - c.b(LINE_S, "neg"))[mf]
    ok = np.isfinite(d_pos) & np.isfinite(d_neg)
    if ok.sum() < 3 or d_pos[ok].std() == 0 or d_neg[ok].std() == 0:
        return {"r_half": float("nan"), "spearman_brown": float("nan")}
    r = float(np.corrcoef(d_pos[ok], d_neg[ok])[0, 1])
    return {"r_half": r, "spearman_brown": 2 * r / (1 + r) if r > -1 else float("nan")}


# ---------------- tests and readings ----------------


def cell_tests(est: dict) -> dict:
    d = est["_draws"]
    e, R = d["mfail.e"], d["mfail.R"]
    return {"e1_beyond": _p_above(e, E1_MARGIN), "e1_less": _p_above([-x for x in e], E1_MARGIN),
            "e1_equiv": max(_p_above(e, -E1_MARGIN), _p_above([-x for x in e], -E1_MARGIN)),
            "e2_residual": _p_above(R, E2_MARGIN), "e2_below": _p_above([-x for x in R], E2_MARGIN),
            "e2_equiv": max(_p_above(R, -E2_MARGIN), _p_above([-x for x in R], -E2_MARGIN))}


SUP = ("e1_beyond", "e1_less", "e2_residual", "e2_below")
EQ = ("e1_equiv", "e2_equiv")


def label_e1(s: dict, adj: dict | None) -> str:
    adj = adj or {}
    p = lambda k: adj.get(k, 0.0) if adj is not None else 0.0  # noqa: E731
    lo, hi = s["ci95"]
    l90, h90 = s["ci90"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not determined"
    if lo > E1_MARGIN and p("e1_beyond") < ALPHA_SUP:
        return "beyond belief"
    if hi < -E1_MARGIN and p("e1_less") < ALPHA_SUP:
        return "less than belief implies"
    if -E1_MARGIN <= l90 and h90 <= E1_MARGIN and p("e1_equiv") < ALPHA_EQ:
        return "belief-consistent"
    return "not determined"


def label_e2(s: dict, counts: dict, adj: dict | None) -> str:
    adj = adj or {}
    p = lambda k: adj.get(k, 0.0)  # noqa: E731
    if counts["items"] < U_MIN_ITEMS or counts["clusters"] < U_MIN_CLUSTERS:
        return "not readable"
    lo, hi = s["ci95"]
    l90, h90 = s["ci90"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not determined"
    if lo > E2_MARGIN and p("e2_residual") < ALPHA_SUP:
        return "residual remains"
    if hi < -E2_MARGIN and p("e2_below") < ALPHA_SUP:
        return "below belief"
    if -E2_MARGIN <= l90 and h90 <= E2_MARGIN and p("e2_equiv") < ALPHA_EQ:
        return "no residual"
    return "not determined"


def label_shift(s: dict, margin: float) -> str:
    lo, hi = s["ci95"]
    l90, h90 = s["ci90"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not determined"
    if lo > margin:
        return "toward the enabling state"
    if hi < -margin:
        return "away from the enabling state"
    if -margin <= l90 and h90 <= margin:
        return "unchanged"
    return "not determined"


ACCOUNT = [
    # (E1, E2 set, account reading)  -- design section 6, exhaustive
    ("belief-consistent", {"no residual"},
     "rational-uncertainty account supported: the success shift is what the model's own belief change implies, "
     "and no shift beyond belief remains where the deciding belief is near-certain"),
    ("belief-consistent", {"not readable", "not determined"},
     "belief-consistent on average; the near-certain-subset residual is not established"),
    ("belief-consistent", {"residual remains"},
     "mixed: consistent on average, but a shift beyond belief where the deciding belief is near-certain"),
    ("belief-consistent", {"below belief"}, "rational-uncertainty account supported on average; near-certain subset below belief"),
    ("beyond belief", {"residual remains"},
     "distortion account supported: the prediction moves beyond the model's own belief change, also where the "
     "deciding belief is near-certain"),
    ("beyond belief", {"no residual", "not readable", "not determined", "below belief"},
     "beyond belief on average; the near-certain-subset residual is not established"),
    ("less than belief implies", None, "the prediction moves less than the belief change implies"),
    ("not determined", {"residual remains"}, "a shift beyond belief where the deciding belief is near-certain; the average is not determined"),
    ("not determined", {"no residual", "not readable", "not determined", "below belief"}, "not determined"),
]


def account(e1: str, e2: str) -> str:
    for a, bset, txt in ACCOUNT:
        if e1 == a and (bset is None or e2 in bset):
            return txt
    raise ValueError((e1, e2))


# ---------------- reproduction of X2's stored scores ----------------


def reproduction(cell_rows: list[dict], x2_scores: Path) -> dict:
    """Chat arms: the positive success question is X2's yes/no prompt byte for byte, so its readout must reproduce
    X2's stored yes/no score of the same item and line."""
    if not x2_scores.exists():
        return {"available": False}
    stored = {}
    for r in x1._read_jsonl(x2_scores):
        if r["condition"].startswith("yn_"):
            stored[(r["transition_id"], r["condition"][3:])] = r["L"]
    a, b = [], []
    for r in cell_rows:
        if r["probe"] == "succ" and r["pol"] == "pos" and (r["id"], r["line"]) in stored:
            a.append(r["L"])
            b.append(stored[(r["id"], r["line"])])
    if len(a) < 3:
        return {"available": True, "n": len(a), "pass": False, "why": "too few matched records"}
    a, b = np.array(a), np.array(b)
    d = np.abs(a - b)
    pr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    ok = (pr >= REPRO["pearson_min"] and float(np.median(d)) <= REPRO["median_abs_max"]
          and float(d.max()) <= REPRO["max_abs_max"])
    return {"available": True, "n": int(len(a)), "pearson": pr, "median_abs_diff": float(np.median(d)),
            "max_abs_diff": float(d.max()), "pass": bool(ok)}


# ---------------- driver ----------------


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_draws"}
    if isinstance(o, list):
        return [strip(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (np.floating,)):
        return strip(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def analyse_cell(items: list[dict], rows: list[dict], n_boot: int, seed: int, x2_scores: Path | None,
                 chat: bool) -> dict:
    y, comp = table(items, rows)
    out = {"completeness": comp, "n_items": len(items),
           "n_pairs": len({t["pair_id"] for t in items if t["item_set"] == "twin"}),
           "n_clusters": len({t["game_id"] for t in items})}
    if not comp["complete"]:
        out["status"] = "incomplete: excluded"
        return out
    out["reproduction_x2"] = reproduction(rows, x2_scores) if (chat and x2_scores) else {"available": False}
    c0 = Cell(items, y)
    g = gates(c0)
    out["gates"] = g
    c = Cell(items, y, drop=tuple(g["dropped_probes"]))
    rng = np.random.default_rng(seed)
    est = Estimator(c).run(n_boot, rng)
    out["primary"] = est
    out["status"] = ("not assessable (implementation: reproduction of X2's scores failed)"
                     if out["reproduction_x2"].get("available") and not out["reproduction_x2"].get("pass")
                     else "assessable" if g["assessable"] else "not assessable (competence)")
    gs, gb = est["G_s"], est["G_b"]
    if out["status"] == "assessable" and not (gs["ci95"][0] > 0 and gb["ci95"][0] > 0):
        out["status"] = "not assessable (gap not above zero)"
    # secondaries (exploratory, pre-specified)
    out["location_only"] = strip(Estimator(c, only=("loc",)).run(n_boot, np.random.default_rng(seed + 1)))
    out["positive_polarity_only"] = strip(Estimator(c, form="pos").run(n_boot, np.random.default_rng(seed + 2)))
    out["decision_level"] = decision_level(c)
    out["probe_shifts"] = probe_shifts(c)
    out["reliability"] = reliability(c)
    from wf.research.x2.analysis import put_form_items

    put1 = put_form_items(items) if items and P.env_of(items[0]) == "alfworld" else []
    if put1:
        ids = {t["pair_id"] for t in put1}
        sub = [t for t in items if t["pair_id"] in ids]
        cs = Cell(sub, y, drop=tuple(g["dropped_probes"]))
        out["alf_one_object_put_stratum"] = strip(Estimator(cs).run(n_boot, np.random.default_rng(seed + 3)))
    return out


def run(tw_items, alf_items, root: Path, arms, n_boot: int, x2_root: Path | None) -> dict:
    sets = {"textworld": tw_items, "alfworld": alf_items}
    cells, ps = {}, {}
    for ai, arm in enumerate(arms):
        for ei, env in enumerate(ENVS):
            rows = load_scores(root / "runs" / env / arm / "scores.jsonl")
            from wf.research.f3.score import ARMS as SA

            chat = SA[arm]["mode"] == "chat"
            x2s = (x2_root / env / "runs" / "chat" / SA[arm]["model"] / "scores.jsonl") if x2_root else None
            c = analyse_cell(sets[env], rows, n_boot, SEED + 100 * ai + 10 * ei, x2s, chat)
            cells[(arm, env)] = c
            if c.get("status") == "assessable":
                ps[(arm, env)] = cell_tests(c["primary"])
    # Holm: superiority and equivalence families separately, over every assessable cell (design section 6)
    flat_sup = {(a, e, k): v for (a, e), t in ps.items() for k, v in t.items() if k in SUP}
    flat_eq = {(a, e, k): v for (a, e), t in ps.items() for k, v in t.items() if k in EQ}
    adj = {**x1.holm(flat_sup), **x1.holm(flat_eq)}
    out = {"cells": {}, "rules": {"E1_margin": E1_MARGIN, "E2_margin": E2_MARGIN, "near_certain": NEAR_CERTAIN,
                                   "unchanged_gap": UNCHANGED, "U_min": [U_MIN_ITEMS, U_MIN_CLUSTERS], "gate": GATE,
                                   "alpha_sup": ALPHA_SUP, "alpha_eq": ALPHA_EQ, "reproduction": REPRO,
                                   "n_boot": n_boot, "seed": SEED},
           "holm_family_size": {"superiority": len(flat_sup), "equivalence": len(flat_eq)}}
    for (arm, env), c in cells.items():
        rec = {k: v for k, v in c.items() if k != "primary"}
        if "primary" in c:
            rec["primary"] = strip(c["primary"])
        if c.get("status") == "assessable":
            a_ = {k: adj[(arm, env, k)] for k in SUP + EQ}
            m = c["primary"]["mfail"]
            # E1 and E2 require a positive success shift to explain
            if not m["S_gap"]["ci95"][0] > 0:
                e1, e2 = "no shift to explain", "no shift to explain"
                acc = "no success shift to explain on the mention-matched failures"
            else:
                e1 = label_e1(m["e"], a_)
                e2 = label_e2(m["R"], c["primary"]["U_counts"]["mfail"], a_)
                acc = account(e1, e2)
            # robustness: the game rule taken literally (one unit for both readouts), unadjusted interval rules
            e1r = label_e1(m["e_raw"], {}) if m["S_gap"]["ci95"][0] > 0 else "no shift to explain"
            e2r = (label_e2(m["R_raw"], c["primary"]["U_counts"]["mfail"], {})
                   if m["S_gap"]["ci95"][0] > 0 else "no shift to explain")
            rec["readings"] = {"E1": e1, "E2": e2, "account": acc, "holm_adjusted_p": a_, "raw_p": ps[(arm, env)],
                               "robustness_game_rule_literal": {"E1": e1r, "E2": e2r},
                               "E1_robust": e1r == e1, "E2_robust": e2r == e2,
                               "belief_shift": label_shift(m["B_gap"], B_SHIFT_MARGIN)}
            if e1 == "beyond belief":
                lo, hi = m["e"]["ci95"]
                rec["readings"]["share_beyond_belief"] = (
                    "most of the shift (95% lower bound above 0.75)" if lo > 0.75 else
                    "part of the shift (95% upper bound below 0.75)" if hi < 0.75 else
                    "more than a quarter of the shift")
            if e1r != e1 and e1 not in ("no shift to explain",):
                rec["readings"]["account_qualifier"] = "calibration-dependent: the literal game rule gives E1 = " + e1r
        out["cells"][f"{arm}|{env}"] = rec
    return strip(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.f3.analysis")
    ap.add_argument("--tw-items", required=True)
    ap.add_argument("--tw-sha", required=True)
    ap.add_argument("--alf-items", required=True)
    ap.add_argument("--alf-sha", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--x2-root", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--boot", type=int, default=B_DEFAULT)
    ap.add_argument("--gate", default="", help="the smoke gate; if it did not pass, the report says so and stops")
    a = ap.parse_args(argv)
    from wf.research.f3.report import write_report
    from wf.research.f3.score import load_set

    tw, alf = load_set(a.tw_items, a.tw_sha), load_set(a.alf_items, a.alf_sha)
    arms = [x for x in a.arms.split(",") if x]
    gate = json.loads(Path(a.gate).read_text()) if a.gate and Path(a.gate).exists() else None
    if a.gate and not (gate and gate.get("pass") is True):
        res = {"gate_failed": True, "gate": gate, "cells": {},
               "note": "the smoke gate did not pass (or is missing): no main run, nothing read"}
    else:
        res = run(tw, alf, Path(a.root), arms, a.boot, Path(a.x2_root) if a.x2_root else None)
        res["gate"] = {k: gate.get(k) for k in ("pass", "commit", "projected_main_gpu_h", "problems")} if gate else None
    res["provenance"] = {**x1.provenance(), "items_sha256": {"textworld": a.tw_sha, "alfworld": a.alf_sha},
                         "probes_sha256": P.probes_sha(P.probes_record(tw) + P.probes_record(alf)), "arms": arms}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    (out / "report.md").write_text(write_report(res))
    sums = "".join(f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(json.dumps({k: v.get("readings", v.get("status")) for k, v in res["cells"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
