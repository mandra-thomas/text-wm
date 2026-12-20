"""EXP3 statistics (design Sections 8, 9 and 10): joint threshold-refit bootstrap, jackknife envelope, verdicts.

Resampling is the design-time script's, exactly (`EXP3_design_time/exp3_design_time.py`):
  rng = default_rng(20261217); BOOT_C = rng.integers(0, 140, (2000, 140)) over the sorted confirmatory games,
  then BOOT_D = rng.integers(0, 60, (2000, 60)) over the sorted development games; one pair for every model and
  every rate estimand. A rate change is sum_g w_g (A_g - B_g) / sum_g w_g n_g over the games present in the subset.
P1 uses `boot_and_flip` on per-game means of within-state AUROC differences (games in first-appearance order).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import rankdata

from wf.research.ds.existing_data import threshold_for_rate
from wf.research.ds_pa.analyze_dspa import B_BOOT, SEED, boot_and_flip

B = B_BOOT            # 2000 (frozen)
Z95, Z90 = 1.959963984540054, 1.6448536269514722
SESOI = {"P1": 0.03, "P2": 0.05, "P3": 0.05, "S1": 0.05}
# Direction of the yes/no effect (P1 falls, P2 falls, P3 rises; S1 first-move acceptance falls).
SIGN = {"P1": -1, "P2": -1, "P3": 1, "S1": -1}
# Size floor of the unadjusted secondary verdicts (S1 version a, S-verb splits). A DESIGN CONSTANT, not an addendum
# parameter (Section 14: size floors are fixed by the note). The note does not state it: owner decision before the
# freeze tag, recorded in design note Section 16, item C1, and mirrored here (fixed by the owner 2026-12-20:
# "half_yesno_same_estimand"; revision record Section 15, "Owner decisions before freeze"). Options:
#   "half_yesno_same_estimand": max(SESOI, |stored yes/no estimate of the same estimand| / 2)
#   "sesoi": the smallest effect of interest
#   "parent_primary": S-verb P2/P3 splits take the Section 10.2 table floor of P2/P3; S1 and its splits the SESOI
# Gemma-4-31B-it uses the SESOI under every option. If None or unknown, the analysis refuses to run (exit 4).
SECONDARY_FLOORS = ("half_yesno_same_estimand", "sesoi", "parent_primary")
SECONDARY_FLOOR: str | None = "half_yesno_same_estimand"
SECONDARY_FLOOR_SOURCE = "design note Section 16 (Implementation clarifications 2026-12-20), item C1"

ScoreMap = dict  # (state_id, action, cond) -> float


def verb(action: str) -> str:
    return "go" if action.startswith("go to") else "other"


def auroc(s: np.ndarray, y: np.ndarray) -> float:
    r = rankdata(s)
    npos = y.sum()
    nneg = (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


class Ctx:
    """Population, game order and the shared resampling matrices."""

    def __init__(self, eval_states: list[dict], b: int = B):
        self.C = [s for s in eval_states if s["partition"] == "confirmatory"]
        self.D = [s for s in eval_states if s["partition"] == "dev"]
        self.cgames = sorted({s["game_id"] for s in self.C})
        self.dgames = sorted({s["game_id"] for s in self.D})
        rng = np.random.default_rng(SEED)
        self.BOOT_C = rng.integers(0, len(self.cgames), size=(B, len(self.cgames)))[:b]
        self.BOOT_D = rng.integers(0, len(self.dgames), size=(B, len(self.dgames)))[:b]
        self.b = b
        self.WC = _counts(self.BOOT_C, len(self.cgames))
        self.WD = _counts(self.BOOT_D, len(self.dgames))
        self.cidx = {g: i for i, g in enumerate(self.cgames)}
        self.devfail = [(s, c) for s in self.D for c in s["cands"] if not c["works"]]
        self.mixed = [s for s in self.C if any(c["works"] for c in s["cands"]) and any(not c["works"] for c in s["cands"])]
        self.sets = {
            "UN": [(s, c) for s in self.C for c in s["cands"] if c["works"] and c["useful"] and not c["goal"]],
            "GF": [(s, c) for s in self.C for c in s["cands"] if (not c["works"]) and c["goal"]],
            "S1": [(s, c) for s in self.C if s["t"] == 0 for c in s["cands"]],
        }
        self._thr_cache: dict = {}

    # ---- thresholds
    def dev_fail_by_game(self, scores: ScoreMap, cond: str) -> list[np.ndarray]:
        by = defaultdict(list)
        for s, c in self.devfail:
            by[s["game_id"]].append(scores[(s["state_id"], c["action"], cond)])
        return [np.asarray(by.get(g, []), dtype=float) for g in self.dgames]

    def thresholds(self, scores: ScoreMap, cond: str, rate: float = 0.10) -> tuple[float, np.ndarray]:
        """Full-sample threshold (dev failures only) and the refit threshold in every bootstrap resample."""
        key = (id(scores), cond, rate)
        if key not in self._thr_cache:
            byg = self.dev_fail_by_game(scores, cond)
            full = threshold_for_rate(np.concatenate(byg), rate, conservative=True)
            self._thr_cache[key] = (full, refit_thresholds(byg, self.WD, rate))
        return self._thr_cache[key]


def _counts(idx: np.ndarray, n: int) -> np.ndarray:
    W = np.zeros((idx.shape[0], n))
    np.add.at(W, (np.arange(idx.shape[0])[:, None], idx), 1)
    return W


def refit_thresholds(dev_by_game: Sequence[np.ndarray], WD: np.ndarray, rate: float) -> np.ndarray:
    """threshold_for_rate(multiset of resampled dev failures, rate, conservative=True) for every resample row."""
    vals = np.concatenate([np.asarray(v, float) for v in dev_by_game])
    if not np.all(np.isfinite(vals)):
        raise ValueError("non-finite development score")
    gid = np.concatenate([np.full(len(v), i) for i, v in enumerate(dev_by_game)]).astype(int)
    order = np.argsort(vals, kind="stable")
    sv, sg = vals[order], gid[order]
    cw = np.cumsum(WD[:, sg], axis=1)
    n = cw[:, -1]
    k = np.floor(rate * n).astype(int)
    target = n - k
    pos = (cw < target[:, None]).sum(axis=1)
    out = sv[np.minimum(pos, len(sv) - 1)]
    return np.where(k == 0, sv[-1] + 1e-6, out)


# ------------------------------------------------------------------------------------------------ interval helpers
def _jk(est_loo: np.ndarray) -> float:
    n = len(est_loo)
    return math.sqrt((n - 1) / n * np.sum((est_loo - est_loo.mean()) ** 2)) if n > 1 else float("nan")


def _envelope(est: float, boot: tuple[float, float], se_jk: float, z: float) -> tuple[float, float]:
    return (min(boot[0], est - z * se_jk), max(boot[1], est + z * se_jk))


def _finish(est: float, boot95, boot90, loo: np.ndarray, games: list[str], p: float) -> dict[str, Any]:
    se_jk = _jk(loo)
    jk95 = (est - Z95 * se_jk, est + Z95 * se_jk)
    jk90 = (est - Z90 * se_jk, est + Z90 * se_jk)
    most = int(np.argmax(np.abs(loo - est))) if len(loo) else None
    return {"estimate": est, "boot95": list(boot95), "boot90": list(boot90), "se_jackknife": se_jk,
            "jk95": list(jk95), "jk90": list(jk90),
            "env95": [min(boot95[0], jk95[0]), max(boot95[1], jk95[1])],
            "env90": [min(boot90[0], jk90[0]), max(boot90[1], jk90[1])],
            "loo_min": float(loo.min()) if len(loo) else None, "loo_max": float(loo.max()) if len(loo) else None,
            "loo": [float(x) for x in loo], "loo_game_most": games[most] if most is not None else None,
            "p": p, "games": len(games)}


# ------------------------------------------------------------------------------------------------ rate contrasts
class RateSubset:
    """Per-game sorted scores of one subset for two conditions."""

    def __init__(self, ctx: Ctx, pairs: list, scores: ScoreMap, condA: str, condB: str):
        byA, byB = defaultdict(list), defaultdict(list)
        for s, c in pairs:
            byA[s["game_id"]].append(scores[(s["state_id"], c["action"], condA)])
            byB[s["game_id"]].append(scores[(s["state_id"], c["action"], condB)])
        self.games = sorted(byA)
        self.A = [np.sort(np.asarray(byA[g], float)) for g in self.games]
        self.Bv = [np.sort(np.asarray(byB[g], float)) for g in self.games]
        self.n = np.array([len(a) for a in self.A], float)
        self.W = ctx.WC[:, [ctx.cidx[g] for g in self.games]]

    @staticmethod
    def _above(sorted_list: list[np.ndarray], tau) -> np.ndarray:
        tau = np.atleast_1d(np.asarray(tau, float))
        return np.stack([len(a) - np.searchsorted(a, tau, side="right") for a in sorted_list], axis=-1)  # (len(tau), G)

    def per_game(self, tA, tB) -> np.ndarray:
        return (self._above(self.A, tA) - self._above(self.Bv, tB)).astype(float)   # (k, G)


def rate_contrast(ctx: Ctx, pairs: list, scores: ScoreMap, condA: str, condB: str, rate: float = 0.10,
                  common: bool = False) -> dict[str, Any]:
    """Acceptance change condA minus condB at each condition's own dev threshold (common: condB's for both)."""
    if not pairs:
        return {"n": 0, "estimate": None}
    rs = RateSubset(ctx, pairs, scores, condA, condB)
    tB, tB_b = ctx.thresholds(scores, condB, rate)
    tA, tA_b = (tB, tB_b) if common else ctx.thresholds(scores, condA, rate)
    d = rs.per_game(tA, tB)[0]
    N = rs.n.sum()
    est = float(d.sum() / N)
    fix = (rs.W @ d) / (rs.W @ rs.n)
    ref = np.sum(rs.W * rs.per_game(tA_b, tB_b), axis=1) / (rs.W @ rs.n)
    loo = (d.sum() - d) / (N - rs.n) if len(d) > 1 else np.array([])
    p = boot_and_flip(d / N * len(d))["p_flip"] if len(d) else None
    out = _finish(est, np.percentile(ref, [2.5, 97.5]), np.percentile(ref, [5, 95]), loo, rs.games, p)
    out.update({
        "n": int(N), "se_fixed": float(fix.std()), "ci95_fixed": list(np.percentile(fix, [2.5, 97.5])),
        "hw90_fixed": float((np.percentile(fix, 95) - np.percentile(fix, 5)) / 2),
        "se_refit": float(ref.std()), "ci95_refit": list(np.percentile(ref, [2.5, 97.5])),
        "hw90_refit": float((np.percentile(ref, 95) - np.percentile(ref, 5)) / 2),
        "rate_A": float(rs._above(rs.A, tA)[0].sum() / N), "rate_B": float(rs._above(rs.Bv, tB)[0].sum() / N),
        "tau_A": tA, "tau_B": tB, "_ref": ref,
    })
    return out


def cluster_mean(ctx: Ctx, pairs: list, value: Callable[[dict, dict], float]) -> dict[str, Any]:
    """Candidate-weighted mean of a per-candidate value with whole-game bootstrap and jackknife (no thresholds)."""
    by = defaultdict(list)
    for s, c in pairs:
        by[s["game_id"]].append(value(s, c))
    games = sorted(by)
    tot = np.array([np.sum(by[g]) for g in games])
    n = np.array([len(by[g]) for g in games], float)
    W = ctx.WC[:, [ctx.cidx[g] for g in games]]
    est = float(tot.sum() / n.sum())
    bt = (W @ tot) / (W @ n)
    loo = (tot.sum() - tot) / (n.sum() - n)
    p = boot_and_flip(tot / n.sum() * len(tot))["p_flip"]
    out = _finish(est, np.percentile(bt, [2.5, 97.5]), np.percentile(bt, [5, 95]), loo, games, p)
    out.update({"n": int(n.sum()), "se_boot": float(bt.std())})
    return out


# ------------------------------------------------------------------------------------------------ P1
def p1_per_game(ctx: Ctx, scores: ScoreMap, condA: str, condB: str, scoresB: ScoreMap | None = None
                ) -> tuple[list[str], np.ndarray]:
    sB = scoresB if scoresB is not None else scores
    pg: dict[str, list[float]] = defaultdict(list)
    for s in ctx.mixed:
        y = np.array([bool(c["works"]) for c in s["cands"]])
        a = np.array([scores[(s["state_id"], c["action"], condA)] for c in s["cands"]])
        b = np.array([sB[(s["state_id"], c["action"], condB)] for c in s["cands"]])
        pg[s["game_id"]].append(auroc(a, y) - auroc(b, y))
    games = list(pg)
    return games, np.array([np.mean(pg[g]) for g in games])


def p1_contrast(ctx: Ctx, scores: ScoreMap, condA: str, condB: str) -> dict[str, Any]:
    games, d = p1_per_game(ctx, scores, condA, condB)
    return from_game_diffs(d, games)


def from_game_diffs(d: np.ndarray, games: list[str]) -> dict[str, Any]:
    bf = boot_and_flip(d)
    n = len(d)
    loo = np.array([(d.sum() - x) / (n - 1) for x in d])
    out = _finish(float(d.mean()), bf["ci95"], bf["ci90"], loo, games, bf["p_flip"])
    out.update({"se_fixed": bf["se"], "n_games": n})
    return out


# ------------------------------------------------------------------------------------------------ paired QF - YN
def paired_rate(ctx: Ctx, pairs: list, sq: ScoreMap, sy: ScoreMap, condA: str, condB: str,
                rate: float = 0.10) -> dict[str, Any]:
    q = rate_contrast(ctx, pairs, sq, condA, condB, rate)
    y = rate_contrast(ctx, pairs, sy, condA, condB, rate)
    diff = q["_ref"] - y["_ref"]
    return {"qf": q["estimate"], "yn": y["estimate"], "diff": q["estimate"] - y["estimate"],
            "ci95": list(np.percentile(diff, [2.5, 97.5]))}


def paired_p1(ctx: Ctx, sq: ScoreMap, sy: ScoreMap, condA: str = "aware", condB: str = "blind") -> dict[str, Any]:
    gq, dq = p1_per_game(ctx, sq, condA, condB)
    gy, dy = p1_per_game(ctx, sy, condA, condB)
    assert gq == gy
    bf = boot_and_flip(dq - dy)
    return {"qf": float(dq.mean()), "yn": float(dy.mean()), "diff": bf["estimate"], "ci95": bf["ci95"]}


# ------------------------------------------------------------------------------------------------ verdicts
CATS = ("no material change", "survives, full size", "survives, smaller", "opposite direction", "not determined")


def verdict(res: dict[str, Any], sign: int, sesoi: float, floor: float, p_adj: float | None,
            threshold_based: bool) -> dict[str, Any]:
    """Design Section 10.2, categories evaluated in order. `res` carries estimate, env90/env95, boot95, jk95 and loo.

    Fragility (clarification 2026-12-20): when p_adj < 0.05 but the 95% envelope or a leave-one-game-out estimate
    fails, the label names "threshold-fragile" if the threshold-refit bootstrap part of the envelope crosses zero
    (rate estimands), and "game-fragile" if the jackknife part crosses zero, a leave-one-game-out estimate has the
    wrong sign, or (P1, no thresholds) the whole-game bootstrap part crosses zero. Both can be named.
    """
    if res.get("estimate") is None:
        return {"category": "not determined", "label": "not determined (no data)"}
    e = sign * res["estimate"]
    flip = lambda iv: sorted((sign * iv[0], sign * iv[1]))
    e90, e95, b95, j95 = flip(res["env90"]), flip(res["env95"]), flip(res["boot95"]), flip(res["jk95"])
    loo = [sign * x for x in res["loo"]]
    sig = p_adj is not None and p_adj < 0.05
    base = {"signed_estimate": e, "floor": floor, "sesoi": sesoi, "p_adj": p_adj}
    if -sesoi < e90[0] and e90[1] < sesoi and all(-sesoi < x < sesoi for x in loo):
        return {**base, "category": CATS[0], "label": CATS[0]}
    if sig and e95[0] > 0 and all(x > 0 for x in loo):
        c = CATS[1] if e >= floor else CATS[2]
        return {**base, "category": c, "label": c}
    if sig and e95[1] < 0 and all(x < 0 for x in loo):
        return {**base, "category": CATS[3], "label": CATS[3]}
    label = CATS[4]
    if sig:
        pos = e > 0
        crosses = lambda iv: not (iv[0] > 0 if pos else iv[1] < 0)
        why = []
        if threshold_based and crosses(b95):
            why.append("threshold-fragile")
        if crosses(j95) or any((x <= 0) if pos else (x >= 0) for x in loo) or (not threshold_based and crosses(b95)):
            why.append("game-fragile")
        if why:
            label = f"not determined ({', '.join(why)})"
    return {**base, "category": CATS[4], "label": label}


def collapse(cat: str) -> str:
    if cat.startswith("survives"):
        return "survives"
    return {"no material change": "nmc", "opposite direction": "opposite"}.get(cat, "nd")


def strip_private(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: strip_private(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip_private(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o
