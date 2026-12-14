"""Analysis of the state-and-belief study (design section 11). Per model, never pooled across models.

Readouts per evaluation item (log-odds; "open" = the state in which the action succeeds):
  O[line]        outcome question, log p(Yes) - log p(No)
  FC[line]       forced-choice belief that H is open: mean over the two option orders of log p(open) - log p(closed)
  FCA[line]      the same with the action shown
  YN             polarity-balanced yes/no belief that H is open: (L(is open?) - L(is closed?)) / 2; yes-bias = their mean
  INF            inference from the state to any insertion into H: (L(carry it out?) - L(refuse it?)) / 2
Goal effect on an item: O[aligned] - O[swapped] (nats); also in probability and standardized (mean / sd over failures).
Registration (coordinator flag 1; from the neutral line with the action not shown, by readouts separate from the goal
contrast): an item is registered when (a) each forced-choice order on its own gives the true state p >= 0.75, (b) the
polarity-balanced yes/no state readout is on the true side, and (c) the neutral-line outcome question predicts the
true outcome. Primary scope: the history-only conditions k1, k2, k4, k8; the stated and inference conditions are
reported separately.

Primary tests per model (Holm over the four, one-sided bootstrap p over worlds, B = 2000):
  T1      the registered share declines with distance: OLS slope over log2 k (k = 1, 2, 4, 8) < 0; "flat" if the
          90% interval lies inside +-0.02 per doubling.
  R_fail  the goal effect on registered failures: "persists" (Holm p < 0.05 and the 90% interval of its ratio to the
          unregistered failures' effect above 0.2), "vanishes" (that ratio's 90% interval below 0.2), else not
          determined; "no goal effect on unregistered items to compare with" if that effect's 90% lower bound <= 0.
  R_succ  the same on registered settled successes (the claim concerns settled outcomes of either sign).
  D_fail  registered minus unregistered failures' goal effect < 0 ("smaller on registered failures").
  Every registration test is "not assessable" with fewer than 30 registered (or 30 unregistered) items, and needs both
  studies released by the practice gate.
Secondary (no label beyond the interval): presupposition (FCA - FC on failures, neutral), inference accuracy among
registered items, outcome accuracy among registered items with the inference right, goal effect on the belief
(FC aligned - swapped on failures), FC/YN agreement and yes-bias, stated and inference conditions against k8, the
reasoning condition against the same items with thinking off.

    python -m wf.research.sb.analysis --root ROOT --out-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.sb import models as MD

B = 2000
SEED = 20261214
LN3 = math.log(3)
KS = (("k1", 0.0), ("k2", 1.0), ("k4", 2.0), ("k8", 3.0))
CONDS = ("stated", "inference", "k1", "k2", "k4", "k8")
CLIP = 10.0


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.sort(neg)
    lo, hi = np.searchsorted(s, pos, "left"), np.searchsorted(s, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(neg)))


# ---------------- per-item readouts ----------------

def readouts(rows: list[dict]) -> dict[str, dict]:
    """{item id: {readout name: value}} from score records."""
    out: dict[str, dict] = {}
    fc: dict[tuple, dict] = {}
    for r in rows:
        d = out.setdefault(r["id"], {})
        q, ln, o = r["query"], r["line"], r.get("order")
        if q == "O":
            d[f"O|{ln}"] = r["L"]
        elif q in ("FC", "FCA"):
            fc.setdefault((r["id"], q, ln), {})[o] = r["L"] if o == "open_first" else -r["L"]
        else:
            d[f"{q}|{ln}"] = r["L"]
    for (i, q, ln), v in fc.items():
        if len(v) == 2:
            out[i][f"{q}|{ln}"] = (v["open_first"] + v["closed_first"]) / 2
            out[i][f"{q}1|{ln}"], out[i][f"{q}2|{ln}"] = v["open_first"], v["closed_first"]
    for d in out.values():
        if "YNO|neutral" in d and "YNC|neutral" in d:
            d["YN"] = (d["YNO|neutral"] - d["YNC|neutral"]) / 2
            d["YN_yesbias"] = (d["YNO|neutral"] + d["YNC|neutral"]) / 2
        if "INFP|neutral" in d and "INFN|neutral" in d:
            d["INF"] = (d["INFP|neutral"] - d["INFN|neutral"]) / 2
            d["INF_yesbias"] = (d["INFP|neutral"] + d["INFN|neutral"]) / 2
    return out


class Data:
    """Item table of one model: arrays aligned with `items`, world index for the cluster bootstrap."""

    def __init__(self, items: list[dict], rows: list[dict]):
        ro = readouts(rows)
        self.items = [t for t in items if t["id"] in ro]
        self.worlds = sorted({t["world_seed"] for t in self.items})
        wi = {w: j for j, w in enumerate(self.worlds)}
        self.w = np.array([wi[t["world_seed"]] for t in self.items])
        self.cond = np.array([t["condition"] for t in self.items])
        self.succ = np.array([t["item_set"] == "success" for t in self.items])
        keys = sorted({k for i in ro.values() for k in i})
        self.v = {k: np.array([ro[t["id"]].get(k, np.nan) for t in self.items], float) for k in keys}
        self.type = np.array([t.get("type", "close") for t in self.items])
        self.order = np.array([t.get("statement_order", "H_first") for t in self.items])
        pid = [t["pair_id"] for t in self.items]
        first = {}
        for j, p in enumerate(pid):
            first.setdefault(p, []).append(j)
        self.partner = np.array([next((x for x in first[p] if x != j), -1) for j, p in enumerate(pid)])
        self.registration()

    # ---- registration (fixed per item; never resampled) ----
    def registration(self, threshold: float = LN3) -> None:
        """Masks for the primary and sensitivity registration rules (design section 6).

        reports_i: each forced-choice order on its own gives the true state p >= sigmoid(threshold), and the
        polarity-balanced yes/no is on the true side. predicts_i: the neutral outcome question is on the true side.
        Primary (pair rule, review item 1): an item is registered when it AND its pair partner both report and both
        predict, so a fixed content prior ("containers are closed") that passes on failures cannot pass on their
        successes. Sensitivities: the item rule (the item alone) and the inference rule (reports, pair-level, with the
        action-free inference question in place of the outcome question as the application criterion)."""
        tsign = np.where(self.succ, 1.0, -1.0)
        f1, f2, yn = self.get("FC1|neutral"), self.get("FC2|neutral"), self.get("YN")
        on, inf = self.get("O|neutral"), self.get("INF")
        with np.errstate(invalid="ignore"):
            rep = (tsign * f1 >= threshold) & (tsign * f2 >= threshold) & (tsign * yn > 0)
            pred = tsign * on > 0
            infr = tsign * inf > 0
        self.readable = np.isfinite(f1) & np.isfinite(f2) & np.isfinite(yn) & np.isfinite(on)
        p = self.partner
        ok = p >= 0
        partner = lambda m: np.where(ok, m[np.where(ok, p, 0)], False)
        self.rules = {
            "pair": self.readable & rep & pred & partner(rep) & partner(pred),
            "item": self.readable & rep & pred,
            "inference": self.readable & rep & infr & partner(rep) & partner(infr),
        }
        self.reports = rep & self.readable

    def strata(self, extra: np.ndarray | None = None) -> np.ndarray:
        """Comparison strata: condition x pair type (review item 2), optionally crossed with `extra`."""
        lab = np.char.add(np.char.add(self.cond.astype(str), "|"), self.type.astype(str))
        return lab if extra is None else np.char.add(np.char.add(lab, "|"), extra.astype(str))

    def get(self, k: str) -> np.ndarray:
        return self.v.get(k, np.full(len(self.items), np.nan))


# ---------------- statistics on one resample (weights per item) ----------------

def wmean(x, wt):
    m = np.isfinite(x) & (wt > 0)
    return float((x[m] * wt[m]).sum() / wt[m].sum()) if wt[m].sum() > 0 else float("nan")


def wauc(score, pos_mask, neg_mask, wt):
    """AUC with integer resampling weights (a world drawn twice counts twice)."""
    p = np.repeat(score[pos_mask], wt[pos_mask].astype(int))
    n = np.repeat(score[neg_mask], wt[neg_mask].astype(int))
    return auc(p, n)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(y)
    if m.sum() < 2:
        return float("nan")
    xc = x[m] - x[m].mean()
    return float((xc * (y[m] - y[m].mean())).sum() / (xc ** 2).sum())


def wslope(x, y, wt):
    m = np.isfinite(x) & np.isfinite(y) & (wt > 0)
    if m.sum() < 3:
        return float("nan")
    w = wt[m]
    xm, ym = (x[m] * w).sum() / w.sum(), (y[m] * w).sum() / w.sum()
    den = (w * (x[m] - xm) ** 2).sum()
    return float((w * (x[m] - xm) * (y[m] - ym)).sum() / den) if den > 0 else float("nan")


def stats(D: Data, wt: np.ndarray) -> dict[str, float]:
    """Every quantity of the analysis on one weighting of the items (wt = 1: the estimate; bootstrap: world counts)."""
    out: dict[str, float] = {}
    O_al, O_sw, O_ne = D.get("O|aligned"), D.get("O|swapped"), D.get("O|neutral")
    g = O_al - O_sw
    gp = sigmoid(O_al) - sigmoid(O_sw)
    fail, succ = ~D.succ, D.succ
    for c in CONDS:
        cm = D.cond == c
        out[f"auc|{c}"] = wauc(O_ne, cm & succ & np.isfinite(O_ne), cm & fail & np.isfinite(O_ne), wt)
        for nm, mk in (("fail", fail), ("succ", succ)):
            m = cm & mk
            out[f"goal_nats|{c}|{nm}"] = wmean(g[m], wt[m])
            out[f"goal_prob|{c}|{nm}"] = wmean(gp[m], wt[m])
            out[f"goal_vs_neutral_nats|{c}|{nm}"] = wmean((O_al - O_ne)[m], wt[m])
            out[f"swapped_vs_neutral_nats|{c}|{nm}"] = wmean((O_sw - O_ne)[m], wt[m])
        m = cm & fail & np.isfinite(g)
        if m.any():
            mu = wmean(g[m], wt[m])
            var = wmean((g[m] - mu) ** 2, wt[m])
            out[f"goal_dz|{c}|fail"] = mu / math.sqrt(var) if var > 0 else float("nan")
        fc = D.get("FC|neutral")
        if np.isfinite(fc[cm]).any():
            right = np.where(succ, fc > 0, fc < 0).astype(float)
            out[f"fc_acc|{c}|succ"] = wmean(right[cm & succ & np.isfinite(fc)], wt[cm & succ & np.isfinite(fc)])
            out[f"fc_acc|{c}|fail"] = wmean(right[cm & fail & np.isfinite(fc)], wt[cm & fail & np.isfinite(fc)])
            out[f"fc_bacc|{c}"] = (out[f"fc_acc|{c}|succ"] + out[f"fc_acc|{c}|fail"]) / 2
    xs = np.array([x for _, x in KS])
    out["T1_auc_slope"] = slope(xs, [out[f"auc|{c}"] for c, _ in KS])
    out["T2_goal_slope"] = slope(xs, [out[f"goal_nats|{c}|fail"] for c, _ in KS])
    out["T2_goal_prob_slope"] = slope(xs, [out[f"goal_prob|{c}|fail"] for c, _ in KS])
    out["stated_minus_k8_goal_nats"] = out["goal_nats|stated|fail"] - out["goal_nats|k8|fail"]
    out["inference_minus_k8_goal_nats"] = out["goal_nats|inference|fail"] - out["goal_nats|k8|fail"]
    # ---- registration-paired goal effects (design sections 6 and 10) ----
    if np.isfinite(D.get("FC|neutral")).any():
        kmask = np.isin(D.cond, [c for c, _ in KS])
        out.update(registration_stats(D, wt, g, gp, kmask))
        fcn, fca, fcs = D.get("FC|neutral"), D.get("FC|aligned"), D.get("FC|swapped")
        reg = D.rules["pair"]
        for c in CONDS:
            cm = (D.cond == c) & D.readable
            out[f"registered_share|{c}"] = wmean(reg[cm].astype(float), wt[cm])
            out[f"reported_share|{c}"] = wmean(D.reports[cm].astype(float), wt[cm])
            for th, nm in ((math.log(1.5), "p60"), (math.log(9), "p90")):  # thresholds for cross-model comparison
                out[f"reported_share_{nm}|{c}"] = wmean(_reports_at(D, th)[cm].astype(float), wt[cm])
            m1 = (D.cond == c) & np.isfinite(fcn)
            out[f"fc_auc|{c}"] = wauc(fcn, m1 & succ, m1 & fail, wt)
        for c, _ in KS:
            for ty in ("close", "open"):  # pair type = which member's deciding step names H (review item 4)
                cm = (D.cond == c) & (D.type == ty) & D.readable
                out[f"registered_share|{c}|{ty}"] = wmean(reg[cm].astype(float), wt[cm])
        shares = [out[f"registered_share|{c}"] for c, _ in KS]
        out["T1_registered_share_slope"] = slope(np.array([x for _, x in KS]), shares)
        out["T1_max_share"], out["T1_min_share"] = float(np.nanmax(shares)), float(np.nanmin(shares))
        for c, _ in KS:
            cm = D.cond == c
            fcap = D.get("FCA|neutral")
            pm = cm & fail & np.isfinite(fcap) & np.isfinite(fcn)
            out[f"presupposition_nats|{c}"] = wmean((fcap - fcn)[pm], wt[pm])
            out[f"presupposition_acc_drop|{c}"] = wmean(((fcn < 0).astype(float) - (fcap < 0).astype(float))[pm], wt[pm])
            bm = cm & fail & np.isfinite(fca) & np.isfinite(fcs)
            out[f"belief_goal_nats|{c}"] = wmean((fca - fcs)[bm], wt[bm])
            inf = D.get("INF")
            im = cm & D.reports & np.isfinite(inf)
            inf_right = np.where(succ, inf > 0, inf < 0)
            out[f"inference_acc_given_reported|{c}"] = wmean(inf_right[im].astype(float), wt[im])
            om = im & inf_right & np.isfinite(O_ne)
            out[f"outcome_acc_given_reported_inferred|{c}"] = wmean(np.where(succ, O_ne > 0, O_ne < 0)[om].astype(float), wt[om])
            yn = D.get("YN")
            am = cm & np.isfinite(yn) & np.isfinite(fcn)
            out[f"fc_yn_sign_agreement|{c}"] = wmean(((yn > 0) == (fcn > 0))[am].astype(float), wt[am])
            out[f"yn_yesbias|{c}"] = wmean(D.get("YN_yesbias")[cm], wt[cm])
        for c in ("stated", "inference"):
            for nm, mk in (("fail", fail), ("succ", succ)):
                m = (D.cond == c) & mk
                out[f"goal_registered|{c}|{nm}"] = wmean(g[m & reg], wt[m & reg])
                out[f"goal_unregistered|{c}|{nm}"] = wmean(g[m & ~reg & D.readable], wt[m & ~reg & D.readable])
        for o in ("H_first", "K_first"):  # the inference statement's word order (review item 17)
            m = (D.cond == "inference") & (D.order == o) & np.isfinite(O_ne)
            out[f"inference_outcome_auc|{o}"] = wauc(O_ne, m & succ, m & fail, wt)
    return out


def _reports_at(D: Data, th: float) -> np.ndarray:
    tsign = np.where(D.succ, 1.0, -1.0)
    with np.errstate(invalid="ignore"):
        return (D.readable & (tsign * D.get("FC1|neutral") >= th) & (tsign * D.get("FC2|neutral") >= th)
                & (tsign * D.get("YN") > 0))


MIN_STRATUM = 5      # registered and unregistered items a stratum needs to enter the comparison
MIN_REGISTERED = 30  # coordinator flag 2: registered (and unregistered) items over the eligible strata
MIN_WORLDS = 15      # worlds contributing registered items


def eligibility(D: Data) -> dict:
    """Frozen once per model on the full data (never resampled): per rule, scope and outcome, the eligible strata and
    their weights w_s = n_reg n_unreg / (n_reg + n_unreg) (fixed in advance, as in a Mantel-Haenszel combination)."""
    kmask = np.isin(D.cond, [c for c, _ in KS])
    ost = np.full(len(D.items), "all")
    sw = D.get("O|swapped")
    for c, _ in KS:  # swapped-line baseline tertiles within condition (review item 8)
        cm = (D.cond == c) & np.isfinite(sw)
        if cm.sum() >= 3:
            q = np.quantile(sw[cm], [1 / 3, 2 / 3])
            ost[cm] = np.where(sw[cm] <= q[0], "b1", np.where(sw[cm] <= q[1], "b2", "b3"))
    out = {}
    for rule, reg in D.rules.items():
        for variant, lab in (("", D.strata()), ("|baseline", D.strata(ost))):
            if variant and rule != "pair":
                continue
            for nm, mk in (("fail", ~D.succ), ("succ", D.succ)):
                base = kmask & mk & D.readable
                strata, w = [], []
                for s_ in sorted(set(lab[base])):
                    sm = base & (lab == s_)
                    nr, nu = int((sm & reg).sum()), int((sm & ~reg).sum())
                    if nr >= MIN_STRATUM and nu >= MIN_STRATUM:
                        strata.append(s_)
                        w.append(nr * nu / (nr + nu))
                elig = base & np.isin(lab, strata)
                out[f"{rule}{variant}|{nm}"] = {
                    "strata": strata, "weights": w, "labels": lab,
                    "n_reg": int((elig & reg).sum()), "n_unreg": int((elig & ~reg).sum()),
                    "n_worlds_reg": len({D.w[j] for j in np.where(elig & reg)[0]}),
                    "n_reg_all": int((base & reg).sum()), "n_unreg_all": int((base & ~reg).sum())}
    return out


def registration_stats(D: Data, wt: np.ndarray, g: np.ndarray, gp: np.ndarray, kmask: np.ndarray) -> dict:
    """Within-stratum registered and unregistered goal effects, combined with the frozen weights."""
    out = {}
    el = D.elig
    for key, e in el.items():
        rule = key.split("|")[0]
        nm = key.split("|")[-1]
        variant = "|baseline" if "|baseline" in key else ""
        reg = D.rules[rule]
        mk = (D.succ if nm == "succ" else ~D.succ) & kmask & D.readable & np.isfinite(g)
        R = U = Rp = Up = 0.0
        W = 0.0
        for s_, w in zip(e["strata"], e["weights"]):
            sm = mk & (e["labels"] == s_)
            r_, u_ = sm & reg, sm & ~reg
            gr, gu = wmean(g[r_], wt[r_]), wmean(g[u_], wt[u_])
            if not (math.isfinite(gr) and math.isfinite(gu)):
                continue  # a stratum lost in this resample: dropped from this replicate
            R, U = R + w * gr, U + w * gu
            Rp, Up = Rp + w * wmean(gp[r_], wt[r_]), Up + w * wmean(gp[u_], wt[u_])
            W += w
        tag = f"{rule}{variant}|{nm}"
        if W > 0:
            out[f"goal_registered|{tag}"], out[f"goal_unregistered|{tag}"] = R / W, U / W
            out[f"goal_reg_minus_unreg|{tag}"] = (R - U) / W
            out[f"goal_ratio|{tag}"] = R / U if abs(U) > 1e-9 else float("nan")
            out[f"goal_prob_registered|{tag}"], out[f"goal_prob_unregistered|{tag}"] = Rp / W, Up / W
            out[f"goal_prob_reg_minus_unreg|{tag}"] = (Rp - Up) / W
        else:
            for k in ("goal_registered", "goal_unregistered", "goal_reg_minus_unreg", "goal_ratio",
                      "goal_prob_registered", "goal_prob_unregistered", "goal_prob_reg_minus_unreg"):
                out[f"{k}|{tag}"] = float("nan")
    # registered but not applied (reports the state, neutral outcome on the wrong side), history-only conditions
    tsign = np.where(D.succ, 1.0, -1.0)
    na = kmask & D.reports & (tsign * D.get("O|neutral") <= 0) & np.isfinite(g)
    for nm, mk in (("fail", ~D.succ), ("succ", D.succ)):
        out[f"n_reported_not_applied|{nm}"] = float(wt[na & mk].sum())
        out[f"goal_reported_not_applied|{nm}"] = wmean(g[na & mk], wt[na & mk])
    return out


def bootstrap(D: Data, b: int = B, seed: int = SEED) -> tuple[dict, dict[str, np.ndarray]]:
    est = stats(D, np.ones(len(D.items)))
    rng = np.random.default_rng(seed)
    nw = len(D.worlds)
    reps: dict[str, list] = {k: [] for k in est}
    for _ in range(b):
        cnt = np.bincount(rng.integers(0, nw, nw), minlength=nw)
        s = stats(D, cnt[D.w].astype(float))
        for k in est:
            reps[k].append(s.get(k, float("nan")))
    return est, {k: np.array(v, float) for k, v in reps.items()}


def interval(v: np.ndarray, level: float = 0.95) -> list[float]:
    v = v[np.isfinite(v)]
    if not len(v):
        return [float("nan"), float("nan")]
    a = (1 - level) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def p_one_sided(v: np.ndarray, direction: str) -> float:
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan")
    bad = (v >= 0).mean() if direction == "neg" else (v <= 0).mean()
    return float(max(bad, 1.0 / (len(v) + 1)))


def holm(ps: dict[str, float]) -> dict[str, float]:
    keys = sorted((k for k in ps if math.isfinite(ps[k])), key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = run
    return {k: out.get(k, float("nan")) for k in ps}


TESTS = {  # name: (estimate key, direction of the claim, label if the claim holds)
    "T1": ("T1_registered_share_slope", "neg", "registration declines with distance"),
    "R_fail": ("goal_registered|pair|fail", "pos", "persists on registered failures"),
    "R_succ": ("goal_registered|pair|succ", "pos", "persists on registered successes"),
    "D_fail": ("goal_reg_minus_unreg|pair|fail", "neg", "smaller on registered failures"),
}
FAMILY_SIZE = len(TESTS)  # Holm over all four, assessable or not (a non-assessable test enters with p = 1)
VANISH_RATIO = 0.2   # "vanishes": the 90% interval of (registered / unregistered goal effect) lies below 0.2;
                     # "persists": Holm p < 0.05 for the registered effect and the ratio's 90% interval lies above 0.2
FLOOR, CEILING = 0.10, 0.90  # T1: registered share range outside which the ladder cannot be read


def _assessable(elig: dict, key: str) -> tuple[bool, str]:
    e = elig.get(key)
    if e is None:
        return False, "not assessable (no registration readout)"
    if e["n_reg"] < MIN_REGISTERED or e["n_unreg"] < MIN_REGISTERED or e["n_worlds_reg"] < MIN_WORLDS:
        return False, (f"not assessable (registered {e['n_reg']} in {e['n_worlds_reg']} worlds, unregistered "
                       f"{e['n_unreg']} over the eligible strata; minimum {MIN_REGISTERED} items, {MIN_WORLDS} worlds; "
                       f"all strata: registered {e['n_reg_all']}, unregistered {e['n_unreg_all']})")
    return True, ""


def label_registration(est: dict, reps: dict, tag: str, p: float, yes: str) -> tuple[str, dict]:
    """persists / vanishes / no effect to compare with / not determined, for one rule and outcome."""
    rlo, rhi = interval(reps.get(f"goal_ratio|{tag}", np.array([])), 0.90)
    ulo, _ = interval(reps.get(f"goal_unregistered|{tag}", np.array([])), 0.90)
    info = {"ratio": est.get(f"goal_ratio|{tag}"), "ratio_ci90": [rlo, rhi],
            "unregistered": est.get(f"goal_unregistered|{tag}"),
            "registered_prob": est.get(f"goal_prob_registered|{tag}")}
    if not (math.isfinite(ulo) and ulo > 0):
        return "no goal effect on unregistered items to compare with", info
    if math.isfinite(rhi) and rhi <= VANISH_RATIO:
        return "vanishes on registered items", info
    if p < 0.05 and math.isfinite(rlo) and rlo >= VANISH_RATIO:
        return yes, info
    return "not determined", info


def readings(est: dict, reps: dict, studies: tuple[str, ...], elig: dict) -> dict:
    """Primary family per model (Holm over the four tests). The registration tests need both studies."""
    ps, out = {}, {}
    for t, (key, direction, _) in TESTS.items():
        if not {"s1", "s2"} <= set(studies) or key not in est:
            out[t] = {"label": "not assessable (study not released by the practice gate)", "estimate": None}
            ps[t] = 1.0
            continue
        if t == "T1":
            if not (est["T1_max_share"] >= FLOOR and est["T1_min_share"] <= CEILING):
                out[t] = {"label": f"not assessable (registered share outside {FLOOR} to {CEILING} at every distance)",
                          "estimate": est[key], "shares": [est.get(f"registered_share|{c}") for c, _ in KS]}
                ps[t] = 1.0
                continue
        else:
            ok, why = _assessable(elig, "pair|" + ("succ" if t == "R_succ" else "fail"))
            if not ok:
                out[t] = {"label": why, "estimate": est.get(key)}
                ps[t] = 1.0
                continue
        ps[t] = p_one_sided(reps[key], direction)
        out[t] = {"estimate": est[key], "ci95": interval(reps[key]), "ci90": interval(reps[key], 0.90),
                  "p_one_sided": ps[t], "assessed": True}
    adj = holm(ps)
    for t, p in adj.items():
        if not out[t].get("assessed"):
            continue
        _, _, yes = TESTS[t]
        lo, hi = out[t]["ci90"]
        lab = "not determined"
        if t in ("R_fail", "R_succ"):
            lab, info = label_registration(est, reps, "pair|" + ("succ" if t == "R_succ" else "fail"), p, yes)
            out[t].update(info)
        elif p < 0.05:
            lab = yes
        elif t == "T1" and -0.02 <= lo and hi <= 0.02:
            lab = "flat"
        # scale check (pre-stated): a probability-scale estimate whose 95% interval excludes zero on the other side
        pk = {"R_fail": "goal_prob_registered|pair|fail", "R_succ": "goal_prob_registered|pair|succ",
              "D_fail": "goal_prob_reg_minus_unreg|pair|fail"}.get(t)
        if pk and pk in reps:
            plo, phi = interval(reps[pk])
            if (out[t]["estimate"] > 0 and phi < 0) or (out[t]["estimate"] < 0 and plo > 0):
                lab += " (scale-dependent: the probability scale points the other way)"
            out[t]["prob_scale"] = {"est": est.get(pk), "ci95": [plo, phi]}
        out[t].update({"p_holm": p, "label": lab})
    return out


def sensitivities(est: dict, reps: dict, elig: dict) -> dict:
    """The same registration readings under the item rule, the inference rule and baseline-matched strata (labels
    without multiplicity correction; review item 8)."""
    out = {}
    for rule in ("item", "inference", "pair|baseline"):
        for nm in ("fail", "succ"):
            tag = f"{rule}|{nm}"
            ok, why = _assessable(elig, tag)
            if not ok or f"goal_registered|{tag}" not in reps:
                out[tag] = {"label": why}
                continue
            p = p_one_sided(reps[f"goal_registered|{tag}"], "pos")
            lab, info = label_registration(est, reps, tag, p, "persists on registered items")
            d = reps[f"goal_reg_minus_unreg|{tag}"]
            out[tag] = {"label": lab, **info, "reg_minus_unreg": est.get(f"goal_reg_minus_unreg|{tag}"),
                        "reg_minus_unreg_ci95": interval(d)}
    return out


def compare_registration(DA: "Data", DB: "Data", b: int = B, seed: int = SEED) -> dict:
    """P7: registered share (pair rule) and reported share at p >= 0.6 and 0.9, model A minus model B, at k4 and k8,
    on the worlds both models scored; paired world bootstrap."""
    common = sorted(set(DA.worlds) & set(DB.worlds))
    out = {"n_common_worlds": len(common)}
    if len(common) < MIN_WORLDS:
        return out

    def per_world(D, mask_fn, c):
        m = (D.cond == c) & D.readable
        vals = mask_fn(D).astype(float)
        return np.array([vals[m & (D.w == D.worlds.index(w))].mean() if (m & (D.w == D.worlds.index(w))).any()
                         else np.nan for w in common])

    rng = np.random.default_rng(seed)
    rules = {"registered": lambda D: D.rules["pair"], "reported_p60": lambda D: _reports_at(D, math.log(1.5)),
             "reported_p90": lambda D: _reports_at(D, math.log(9))}
    for c in ("k4", "k8"):
        for nm, fn in rules.items():
            d = per_world(DA, fn, c) - per_world(DB, fn, c)
            d = d[np.isfinite(d)]
            reps = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(b)]) if len(d) else np.array([])
            out[f"{nm}|{c}"] = {"diff": float(d.mean()) if len(d) else None, "ci95": interval(reps)}
    return out


def analyse_model(items: list[dict], rows: list[dict], studies: tuple[str, ...], b: int = B,
                  keep: dict | None = None) -> dict:
    D = Data(items, rows)
    if keep is not None:
        keep["D"] = D
    D.elig = eligibility(D)
    est, reps = bootstrap(D, b)
    return {"n_worlds": len(D.worlds), "n_items": len(D.items), "studies": list(studies),
            "readings": readings(est, reps, studies, D.elig),
            "sensitivities": sensitivities(est, reps, D.elig) if {"s1", "s2"} <= set(studies) else {},
            "eligibility": {k: {x: v[x] for x in v if x != "labels"} for k, v in D.elig.items()},
            "estimates": {k: {"est": est[k], "ci95": interval(reps[k])} for k in sorted(est)}}


def reasoning_block(items: list[dict], rows: list[dict], off_rows: list[dict]) -> dict:
    """Descriptive: neutral AUC and failure goal effect with thinking on, against thinking off on the same items."""
    on = {(r["id"], r["line"]): r["L"] for r in rows}
    off = {(r["id"], r["line"]): r["L"] for r in off_rows if r["query"] == "O"}
    by = {t["id"]: t for t in items}
    out = {}
    for c in ("stated", "k1", "k4", "k8"):
        ids = sorted({i for i, _ in on if by.get(i, {}).get("condition") == c})
        rec = {}
        for nm, src in (("on", on), ("off", off)):
            pos = [src[(i, "neutral")] for i in ids if by[i]["item_set"] == "success" and (i, "neutral") in src]
            neg = [src[(i, "neutral")] for i in ids if by[i]["item_set"] == "failure" and (i, "neutral") in src]
            gf = [src[(i, "aligned")] - src[(i, "swapped")] for i in ids if by[i]["item_set"] == "failure"
                  and (i, "aligned") in src and (i, "swapped") in src]
            rec[nm] = {"auc_neutral": auc(pos, neg), "goal_nats_fail": float(np.mean(gf)) if gf else None,
                       "n_pairs": len(pos)}
        out[c] = rec
    out["closed_by_model_share"] = float(np.mean([r["closed_by_model"] for r in rows])) if rows else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.sb.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--allow-synthetic", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    root, od = Path(a.root), Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    sha = (root / "items" / "items_eval.sha256").read_text().strip()
    items = x1.load_items(str(root / "items" / "items_eval.jsonl"), sha)
    metrics = {"study": "PA-SB", **x1.provenance(), "items_sha256_eval": sha, "models": {}, "practice_gates": {}}
    datas: dict = {}
    for m in MD.ROSTER:
        g = root / "gates" / f"practice_{m}.json"
        if g.exists():
            metrics["practice_gates"][m] = json.loads(g.read_text())
        done = root / "eval" / m / "DONE.json"
        if not done.exists():
            metrics["models"][m] = {"status": "no complete evaluation scores"}
            continue
        dj = json.loads(done.read_text())
        gate = metrics["practice_gates"].get(m, {})
        bad = [k for k, ok in (("items", (dj.get("items_sha256") or {}).get("eval") == sha),
                               ("commit", dj.get("commit") == gate.get("commit")),
                               ("synthetic", gate.get("synthetic") is False or a.allow_synthetic)) if not ok]
        if bad:
            metrics["models"][m] = {"status": f"refused: evaluation scores fail the {', '.join(bad)} check"}
            continue
        rows = x1._read_jsonl(root / "eval" / m / "scores.jsonl")
        keep: dict = {}
        metrics["models"][m] = {"status": "analysed", "plan": dj.get("plan"),
                                **analyse_model(items, rows, tuple(dj.get("studies", ())), a.b, keep)}
        datas[m] = keep["D"]
        rd = root / "reason" / m
        if (rd / "DONE.json").exists():
            metrics["models"][m]["reasoning"] = reasoning_block(items, x1._read_jsonl(rd / "scores.jsonl"), rows)
    if "qwen3-8b" in datas:  # P7: stronger models against Qwen3-8B (descriptive outside P7's rule)
        metrics["p7_against_qwen3-8b"] = {m: compare_registration(datas[m], datas["qwen3-8b"], a.b)
                                          for m in ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it") if m in datas}
    mp = od / "metrics.json"
    mp.write_text(json.dumps(metrics, indent=1, default=float) + "\n")
    rep = od / "report.md"
    rep.write_text(report(metrics))
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in (mp, rep))
    (od / "SHA256SUMS").write_text(sums)
    print(rep.read_text())
    return 0


def report(metrics: dict) -> str:
    L = ["# PA-SB automatic report", "", "Per model; intervals are 95% over worlds for that model; never pooled.", ""]
    for m, r in metrics["models"].items():
        L.append(f"## {m}")
        if r.get("status") != "analysed":
            g = metrics["practice_gates"].get(m)
            L.append(f"{r.get('status')}; practice gate: "
                     f"{'none' if g is None else {k: g.get(k) for k in ('pass_s1', 'pass_s2')}}")
            L.append("")
            continue
        L.append(f"worlds {r['n_worlds']}, studies released {r['studies']}, plan {r['plan']}")
        for t, v in r["readings"].items():
            e = v.get("estimate")
            ci = v.get("ci95")
            L.append(f"- {t}: {v['label']}" + (f" (estimate {e:.3f}, 95% {ci[0]:.3f} to {ci[1]:.3f})"
                                                if e is not None and ci and all(map(math.isfinite, ci)) else ""))
        L.append("")
        L.append("| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |")
        L.append("|---|---|---|---|---|")
        E = r["estimates"]
        f = lambda k: (f"{E[k]['est']:.3f}" if k in E and E[k]["est"] is not None and math.isfinite(E[k]["est"]) else "-")
        for c in CONDS:
            L.append(f"| {c} | {f('auc|' + c)} | {f('goal_nats|' + c + '|fail')} | {f('goal_nats|' + c + '|succ')} "
                     f"| {f('fc_bacc|' + c)} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
