"""Explanatory cross-model analysis (HX). Imports the frozen decision rule; does not edit it.

The margin-to-tau rule and the reversal classes are fixed in
``notes/research/DS/11_hx_spec.md``. This module does not retune them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from wf.research.ds.existing_data import auroc_exact, threshold_for_rate
from wf.research.ds_pa.analyze_dspa import (
    B_BOOT,
    SEED,
    _get_score,
    _open_read,
    boot_and_flip,
    load_scores,
)

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT.parent / "text-wm-runs-archive" / "research_2026-12" / "DSPA" / "runs"
MODELS = ("mistral-7b-v0.3", "qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")
REF = "qwen3.5-9b"
OTHERS = ("mistral-7b-v0.3", "qwen3-8b", "gemma4-31b-it")
MARGIN_NAT = 0.5
POLS_FROZEN = ("pv10", "pv20", "pv0", "argmax", "vg10")
FPRS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)
INTERVENTIONS = (
    "failing",
    "working",
    "useful_intermediate",
    "goal_chain",
    "not_goal_chain",
    "failing_or_useful",
    "failing_or_goal_chain",
)
LOCKED_DEPDAG_CLASS = {
    "mistral-7b-v0.3": "benefit",
    "qwen3-8b": "neither",
    "qwen3.5-9b": "neither",
    "gemma4-31b-it": "neither",
}


def margin_to_tau_class(
    margin_blind: float | None,
    margin_aware: float | None,
    near_fail: float | None,
    near_useful: float | None,
) -> str:
    """Predictions-from-dev rule. Do not change the constants after confirmatory results."""
    if None in (margin_blind, margin_aware, near_fail, near_useful):
        return "undefined"
    if (margin_blind - margin_aware) >= MARGIN_NAT and near_fail > near_useful:
        return "harm"
    if (margin_aware - margin_blind) >= MARGIN_NAT and near_useful > near_fail:
        return "benefit"
    return "neither"


def confirm_prediction(prediction: str, estimate: float | None, ci95: list[float] | None) -> bool:
    if estimate is None or not ci95:
        return False
    lo, hi = ci95
    if prediction == "benefit":
        return estimate < 0 and hi < 0
    if prediction == "harm":
        return estimate > 0 and lo > 0
    if prediction == "neither":
        return lo <= 0 <= hi
    return False


def even_game(game_id: str) -> bool:
    return int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:8], 16) % 2 == 0


def pick_pv(scores: np.ndarray, tau: float, ranks: np.ndarray) -> int:
    order = np.argsort(ranks, kind="mergesort")
    for i in order:
        if np.isfinite(scores[i]) and scores[i] > tau:
            return int(i)
    return int(order[0])


def pick_argmax(scores: np.ndarray, ranks: np.ndarray) -> int:
    best_i, best = 0, (-math.inf, -10**9)
    for i, (score, rank) in enumerate(zip(scores, ranks)):
        key = (float(score) if np.isfinite(score) else -math.inf, -int(rank))
        if key > best:
            best, best_i = key, i
    return int(best_i)


def pick_vg(scores: np.ndarray, ranks: np.ndarray, useful: np.ndarray, regret: np.ndarray, tau: float) -> int:
    accepted = [i for i in range(len(scores)) if np.isfinite(scores[i]) and scores[i] > tau]
    if not accepted:
        return pick_argmax(scores, ranks)
    return min(accepted, key=lambda i: (-int(useful[i]), float(regret[i]), int(ranks[i])))


def classify_change(
    policy: str,
    i_b: int,
    i_a: int,
    works: np.ndarray,
    scores_b: np.ndarray,
    scores_a: np.ndarray,
    ranks: np.ndarray,
    tau_b: float,
    tau_a: float,
) -> str:
    """One class per changed state. Priority: fallback, inflation, suppression, other."""
    if i_b == i_a:
        return "unchanged"
    if policy == "argmax":
        if (not works[i_a]) and (scores_a[i_a] > scores_a[i_b]) and (scores_b[i_a] < scores_b[i_b]):
            return "inflation"
        if works[i_b] and (scores_a[i_b] < scores_a[i_a]):
            return "suppression"
        return "other"
    any_acc = bool(np.any(np.isfinite(scores_a) & (scores_a > tau_a)))
    if (not any_acc) and int(ranks[i_a]) == 1:
        return "fallback"
    blind_rejects = not (np.isfinite(scores_b[i_a]) and scores_b[i_a] > tau_b)
    if (not works[i_a]) and (scores_a[i_a] > tau_a) and blind_rejects and (int(ranks[i_a]) < int(ranks[i_b])):
        return "inflation"
    if works[i_b] and not (np.isfinite(scores_a[i_b]) and scores_a[i_b] > tau_a):
        return "suppression"
    return "other"


def random_restore_mask(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Restore `k` indices. The mask is a function of n, k, and rng only."""
    mask = np.zeros(n, dtype=bool)
    k = int(min(max(k, 0), n))
    if k:
        mask[rng.choice(n, size=k, replace=False)] = True
    return mask


def interaction_regret(r_aware: float, r_first: float, r_second: float, r_union: float) -> float:
    """(R_aware - R_union) - (R_aware - R_first) - (R_aware - R_second). Not assumed to be 0."""
    return (r_aware - r_union) - (r_aware - r_first) - (r_aware - r_second)


def state_decision_regret(
    scores_b: np.ndarray,
    scores_a: np.ndarray,
    works: np.ndarray,
    regret: np.ndarray,
    ranks: np.ndarray,
    tau_b: float,
    tau_a: float,
    mask: np.ndarray | None = None,
) -> tuple[float, float, float, int, int, int]:
    """Blind regret, aware regret, hybrid regret, and the three pick indices. Hybrid uses aware tau."""
    i_b = pick_pv(scores_b, tau_b, ranks)
    i_a = pick_pv(scores_a, tau_a, ranks)
    hybrid = scores_a if mask is None else np.where(mask, scores_b, scores_a)
    i_h = pick_pv(hybrid, tau_a, ranks)
    return float(regret[i_b]), float(regret[i_a]), float(regret[i_h]), i_b, i_a, i_h


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


class Pack:
    def __init__(self) -> None:
        self.state_ids: list[str] = []
        self.game_ids: list[str] = []
        self.games: list[str] = []
        self.g_state = np.zeros(0, dtype=int)
        self.ptr = np.zeros(1, dtype=int)
        self.works = np.zeros(0, dtype=bool)
        self.useful = np.zeros(0, dtype=bool)
        self.goal = np.zeros(0, dtype=bool)
        self.chain = np.zeros(0, dtype=bool)
        self.regret = np.zeros(0, dtype=float)
        self.ranks = np.zeros(0, dtype=int)
        self.L: dict[str, np.ndarray] = {}
        self.useful_imputed = False
        self.chain_present = False
        self.cand_game = np.zeros(0, dtype=int)


def load_pack(items: Path, score_dirs: list[Path], model: str, part: str) -> Pack:
    raw = []
    with _open_read(items) as fh:
        for ln in fh:
            row = json.loads(ln)
            if str(row.get("partition")) == part:
                raw.append(row)
    scores = load_scores(score_dirs, model)
    keep_prefix = {str(r.get("state_id") or r["sid"]) for r in raw}
    # Keys may contain extra pipes (ALFWorld state ids). Match on the leading state id.
    scores = {k: v for k, v in scores.items() if _state_of_key(k) in keep_prefix}
    pack = Pack()
    works, useful, goal, chain, regret, ranks = [], [], [], [], [], []
    lb, la = [], []
    chain_seen = False
    useful_missing = False
    gids = []
    for row in raw:
        sid = str(row.get("state_id") or row["sid"])
        gid = str(row["game_id"])
        block = []
        for ci, cand in enumerate(row.get("cands") or []):
            if cand.get("works") is None:
                continue
            cid = str(cand.get("cand_id", ci))
            act = str(cand.get("action", ""))
            b = _get_score(scores, sid, cid, act, "blind")
            a = _get_score(scores, sid, cid, act, "aware")
            if "in_goal_chain" in cand:
                chain_seen = True
            if cand.get("useful") is None:
                useful_missing = True
            block.append((cand, b, a))
        if not block:
            continue
        pack.state_ids.append(sid)
        gids.append(gid)
        for cand, b, a in block:
            w = bool(cand["works"])
            works.append(w)
            if cand.get("useful") is None:
                useful.append(w)
            else:
                useful.append(bool(cand["useful"]))
            goal.append(bool(cand.get("goal", cand.get("is_goal_obj", False))))
            chain.append(bool(cand.get("in_goal_chain", False)))
            reg = cand.get("regret")
            regret.append(float(reg) if reg is not None else (0.0 if w else 1.0))
            ranks.append(int(cand.get("rank", len(ranks) + 1)))
            lb.append(b)
            la.append(a)
        pack.ptr = np.append(pack.ptr, len(works))
    games = sorted(set(gids))
    g2i = {g: i for i, g in enumerate(games)}
    pack.game_ids = gids
    pack.games = games
    pack.g_state = np.array([g2i[g] for g in gids], dtype=int)
    pack.works = np.array(works, dtype=bool)
    pack.useful = np.array(useful, dtype=bool)
    pack.goal = np.array(goal, dtype=bool)
    pack.chain = np.array(chain, dtype=bool)
    pack.regret = np.array(regret, dtype=float)
    pack.ranks = np.array(ranks, dtype=int)
    pack.L = {"blind": np.array(lb, dtype=float), "aware": np.array(la, dtype=float)}
    pack.useful_imputed = bool(useful_missing)
    pack.chain_present = chain_seen
    pack.cand_game = np.repeat(pack.g_state, np.diff(pack.ptr))
    return pack


def _state_of_key(key: str) -> str:
    # state ids contain pipes for withlist (`pop|game|t|cand|cond` would be wrong).
    # Score keys are `{state_id}|{cand_or_action}|{cond}` and cond is the last field.
    head, _, _cond = key.rpartition("|")
    sid, _, _cand = head.rpartition("|")
    return sid


def _slices(pack: Pack):
    for s in range(len(pack.ptr) - 1):
        yield s, int(pack.ptr[s]), int(pack.ptr[s + 1])


def fit_tau(pack: Pack, cond: str, rate: float) -> float:
    scores = pack.L[cond]
    fail = scores[(pack.works == 0) & np.isfinite(scores)]
    if len(fail) == 0:
        return 0.0
    return float(threshold_for_rate(fail, rate, conservative=True))


def choose_states(pack: Pack, cond: str, policy: str, tau: float) -> np.ndarray:
    scores = pack.L[cond]
    picks = np.empty(len(pack.g_state), dtype=int)
    for s, lo, hi in _slices(pack):
        if hi - lo == 1 or policy == "none":
            picks[s] = lo
            continue
        sl = slice(lo, hi)
        if policy == "argmax":
            picks[s] = lo + pick_argmax(scores[sl], pack.ranks[sl])
        elif policy == "vg10":
            picks[s] = lo + pick_vg(scores[sl], pack.ranks[sl], pack.useful[sl], pack.regret[sl], tau)
        else:
            use = 0.0 if policy == "pv0" else tau
            picks[s] = lo + pick_pv(scores[sl], use, pack.ranks[sl])
    return picks


def per_game(state_vals: np.ndarray, pack: Pack) -> np.ndarray:
    out = np.zeros(len(pack.games), dtype=float)
    np.add.at(out, pack.g_state, state_vals)
    return out


def outcome_boot(pack: Pack, picks_b: np.ndarray, picks_a: np.ndarray) -> dict[str, Any]:
    fail_b = (~pack.works[picks_b]).astype(float)
    fail_a = (~pack.works[picks_a]).astype(float)
    reg_b = pack.regret[picks_b]
    reg_a = pack.regret[picks_a]
    df = boot_and_flip(per_game(fail_a - fail_b, pack))
    dr = boot_and_flip(per_game(reg_a - reg_b, pack))
    return {
        "delta_fail_per_ep": df,
        "delta_regret_per_ep": dr,
        "blind_fail_per_ep": round(float(per_game(fail_b, pack).mean()), 5),
        "aware_fail_per_ep": round(float(per_game(fail_a, pack).mean()), 5),
        "blind_regret_per_ep": round(float(per_game(reg_b, pack).mean()), 5),
        "aware_regret_per_ep": round(float(per_game(reg_a, pack).mean()), 5),
        "_fail_game": per_game(fail_a - fail_b, pack),
        "_regret_game": per_game(reg_a - reg_b, pack),
        "_regret_blind_game": per_game(reg_b, pack),
        "_regret_aware_game": per_game(reg_a, pack),
    }


def reversal_table(pack: Pack, picks_b: np.ndarray, picks_a: np.ndarray, policy: str, tau_b: float, tau_a: float) -> dict[str, Any]:
    classes = ("fallback", "inflation", "suppression", "other")
    cells = {c: {"n": 0, "fail_harm": 0, "fail_benefit": 0, "regret_harm": 0, "regret_benefit": 0} for c in classes}
    changed = 0
    for s, lo, hi in _slices(pack):
        ib, ia = int(picks_b[s] - lo), int(picks_a[s] - lo)
        sl = slice(lo, hi)
        label = classify_change(
            policy, ib, ia, pack.works[sl], pack.L["blind"][sl], pack.L["aware"][sl], pack.ranks[sl], tau_b, tau_a
        )
        if label == "unchanged":
            continue
        changed += 1
        cell = cells[label]
        cell["n"] += 1
        wb, wa = bool(pack.works[picks_b[s]]), bool(pack.works[picks_a[s]])
        rb, ra = float(pack.regret[picks_b[s]]), float(pack.regret[picks_a[s]])
        if (not wa) and wb:
            cell["fail_harm"] += 1
        if wa and (not wb):
            cell["fail_benefit"] += 1
        if ra > rb:
            cell["regret_harm"] += 1
        if ra < rb:
            cell["regret_benefit"] += 1
    return {"n_changed": changed, "classes": cells}


def within_state_margin(pack: Pack, cond: str) -> np.ndarray:
    """Per-game mean of per-state (mean working score − mean failing score). NaN if the game has no mixed state."""
    state_m = []
    state_g = []
    scores = pack.L[cond]
    for s, lo, hi in _slices(pack):
        sl = slice(lo, hi)
        finite = np.isfinite(scores[sl])
        y = pack.works[sl] & finite
        n = (~pack.works[sl]) & finite
        if not y.any() or not n.any():
            continue
        if not np.all(finite):
            continue
        state_m.append(float(scores[sl][y].mean() - scores[sl][n].mean()))
        state_g.append(int(pack.g_state[s]))
    out = np.full(len(pack.games), np.nan)
    if not state_m:
        return out
    acc = np.zeros(len(pack.games))
    cnt = np.zeros(len(pack.games))
    for m, g in zip(state_m, state_g):
        acc[g] += m
        cnt[g] += 1
    ok = cnt > 0
    out[ok] = acc[ok] / cnt[ok]
    return out


def pivotal_distance(pack: Pack, cond: str, tau: float) -> np.ndarray:
    scores = pack.L[cond]
    state_d = np.zeros(len(pack.g_state))
    for s, lo, hi in _slices(pack):
        sl = slice(lo, hi)
        i = pick_pv(scores[sl], tau, pack.ranks[sl])
        chosen = scores[sl][i]
        state_d[s] = (float(chosen) - tau) if np.isfinite(chosen) else np.nan
    return per_game(state_d, pack) / np.maximum(np.bincount(pack.g_state, minlength=len(pack.games)), 1)


def _game_rate(flag: np.ndarray, category: np.ndarray, pack: Pack) -> np.ndarray:
    den_c = category.astype(float)
    num = np.bincount(pack.cand_game, weights=flag.astype(float) * den_c, minlength=len(pack.games))
    den = np.bincount(pack.cand_game, weights=den_c, minlength=len(pack.games))
    out = np.full(len(pack.games), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def crossing_games(pack: Pack, tau_b: float, tau_a: float) -> dict[str, np.ndarray]:
    b, a = pack.L["blind"], pack.L["aware"]
    acc_b = np.isfinite(b) & (b > tau_b)
    acc_a = np.isfinite(a) & (a > tau_a)
    up = (~acc_b) & acc_a
    down = acc_b & (~acc_a)
    fail = ~pack.works
    useful = pack.useful
    rates = {
        "up_fail": _game_rate(up, fail, pack),
        "up_useful": _game_rate(up, useful, pack),
        "down_fail": _game_rate(down, fail, pack),
        "down_useful": _game_rate(down, useful, pack),
    }
    both = np.isfinite(rates["up_fail"]) & np.isfinite(rates["up_useful"])
    contrast = np.full(len(pack.games), np.nan)
    contrast[both] = rates["up_fail"][both] - rates["up_useful"][both]
    rates["up_fail_minus_useful"] = contrast
    return rates


def qual_features(pack: Pack, tau_b: float | None = None, tau_a: float | None = None) -> dict[str, Any]:
    y = pack.works.astype(int)
    finite_b = np.isfinite(pack.L["blind"])
    pooled = float(auroc_exact(pack.L["blind"][finite_b], y[finite_b])) if finite_b.any() else None
    ws = []
    mb, ma = [], []
    for s, lo, hi in _slices(pack):
        sl = slice(lo, hi)
        if not (np.all(np.isfinite(pack.L["blind"][sl])) and np.all(np.isfinite(pack.L["aware"][sl]))):
            continue
        yy = y[sl]
        if yy.min() == yy.max():
            continue
        ws.append(float(auroc_exact(pack.L["blind"][sl], yy)))
        mb.append(float(pack.L["blind"][sl][yy == 1].mean() - pack.L["blind"][sl][yy == 0].mean()))
        ma.append(float(pack.L["aware"][sl][yy == 1].mean() - pack.L["aware"][sl][yy == 0].mean()))
    if tau_b is None:
        tau_b = fit_tau(pack, "blind", 0.10)
    if tau_a is None:
        tau_a = fit_tau(pack, "aware", 0.10)
    def near(cond: str, tau: float, mask: np.ndarray) -> float | None:
        xs = pack.L[cond][mask & np.isfinite(pack.L[cond])]
        if len(xs) == 0:
            return None
        return float(np.mean(np.abs(xs - tau) <= 0.5))
    fail = ~pack.works
    useful = pack.useful
    nf, nu = near("aware", tau_a, fail), near("aware", tau_a, useful)
    margin_b = float(np.mean(mb)) if mb else None
    margin_a = float(np.mean(ma)) if ma else None
    return {
        "blind_pooled_auroc": pooled,
        "blind_within_state_auroc": float(np.mean(ws)) if ws else None,
        "within_state_margin_blind": margin_b,
        "within_state_margin_aware": margin_a,
        "tau_fpr10_blind": tau_b,
        "tau_fpr10_aware": tau_a,
        "near_fail_aware": nf,
        "near_useful_aware": nu,
        "class": margin_to_tau_class(margin_b, margin_a, nf, nu),
        "n_mixed_states": len(mb),
    }


def mask_for(pack: Pack, name: str) -> np.ndarray | None:
    if name in ("goal_chain", "not_goal_chain", "failing_or_goal_chain") and not pack.chain_present:
        return None
    fail = ~pack.works
    work = pack.works
    useful_inter = pack.useful & (~pack.goal)
    mapping = {
        "failing": fail,
        "working": work,
        "useful_intermediate": useful_inter,
        "goal_chain": pack.chain,
        "not_goal_chain": ~pack.chain,
        "failing_or_useful": fail | pack.useful,
        "failing_or_goal_chain": fail | pack.chain,
    }
    return mapping[name]


def apply_restore(pack: Pack, mask: np.ndarray) -> np.ndarray:
    out = pack.L["aware"].copy()
    out[mask] = pack.L["blind"][mask]
    return out


def picks_from_scores(pack: Pack, scores: np.ndarray, tau: float, policy: str = "pv10") -> np.ndarray:
    picks = np.empty(len(pack.g_state), dtype=int)
    for s, lo, hi in _slices(pack):
        sl = slice(lo, hi)
        if policy == "argmax":
            picks[s] = lo + pick_argmax(scores[sl], pack.ranks[sl])
        else:
            picks[s] = lo + pick_pv(scores[sl], tau, pack.ranks[sl])
    return picks


def arm_report(pack: Pack, scores: np.ndarray, picks: np.ndarray, picks_b: np.ndarray, tau: float, regret_blind_game: np.ndarray, regret_aware_game: np.ndarray) -> dict[str, Any]:
    fail = (~pack.works[picks]).astype(float)
    reg = pack.regret[picks]
    fail_b = (~pack.works[picks_b]).astype(float)
    reg_b = pack.regret[picks_b]
    changed = picks != picks_b
    df = fail - fail_b
    harm_f = int((changed & (df > 0)).sum())
    ben_f = int((changed & (df < 0)).sum())
    useful = pack.useful & np.isfinite(scores)
    retained = float(np.mean(scores[useful] > tau)) if useful.any() else None
    finite = np.isfinite(scores)
    auroc = float(auroc_exact(scores[finite], pack.works[finite].astype(int))) if finite.any() else None
    reg_game = per_game(reg, pack)
    num = regret_aware_game - reg_game
    den = regret_aware_game - regret_blind_game
    frac = _ratio(num, den)
    return {
        "feasibility_auroc": None if auroc is None else round(auroc, 4),
        "useful_retention": None if retained is None else round(retained, 4),
        "failing_selections_per_ep": boot_and_flip(per_game(fail, pack)),
        "net_regret_per_ep": boot_and_flip(reg_game),
        "delta_fail_vs_blind": boot_and_flip(per_game(df, pack)),
        "delta_regret_vs_blind": boot_and_flip(per_game(reg - reg_b, pack)),
        "n_fail_harm_vs_blind": harm_f,
        "n_fail_benefit_vs_blind": ben_f,
        "fraction_regret_removed": frac,
        "_regret_game": reg_game,
    }


def _ratio(num: np.ndarray, den: np.ndarray) -> dict[str, Any]:
    if len(den) == 0 or abs(float(den.mean())) < 0.05:
        return {"estimate": None, "undefined": True, "reason": "abs_aware_minus_blind_regret<0.05"}
    est = float(num.mean() / den.mean())
    rng = np.random.default_rng(SEED)
    n = len(num)
    idx = rng.integers(0, n, size=(B_BOOT, n))
    b = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    b = b[np.isfinite(b)]
    ci = [round(float(np.quantile(b, 0.025)), 5), round(float(np.quantile(b, 0.975)), 5)] if len(b) else [None, None]
    return {"estimate": round(est, 5), "ci95": ci, "undefined": False}


def shift_sigma(dev: Pack) -> float:
    delta = dev.L["aware"] - dev.L["blind"]
    ok = np.isfinite(delta)
    ss = 0.0
    df = 0
    for mask in (dev.works, ~dev.works):
        x = delta[ok & mask]
        if len(x) < 2:
            continue
        ss += float(((x - x.mean()) ** 2).sum())
        df += len(x) - 1
    if df <= 0:
        return 0.0
    return float(math.sqrt(ss / df))


def global_shift(dev: Pack) -> float:
    delta = dev.L["aware"] - dev.L["blind"]
    ok = np.isfinite(delta)
    return float(delta[ok].mean()) if ok.any() else 0.0


def paired_boot(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    both = np.isfinite(a) & np.isfinite(b)
    return boot_and_flip(a[both] - b[both])


def _public(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def reproduction(items: Path, published: dict[str, Any]) -> dict[str, Any]:
    mismatches = []
    ok = []
    for model in MODELS:
        dirs = [ARCHIVE / "qual_depdag" / model, ARCHIVE / "conf_depdag" / model]
        dev = load_pack(items, dirs, model, "qual")
        conf = load_pack(items, dirs, model, "confirmatory")
        taus = {cond: fit_tau(dev, cond, 0.10) for cond in ("blind", "aware")}
        taus20 = {cond: fit_tau(dev, cond, 0.20) for cond in ("blind", "aware")}
        for pol in POLS_FROZEN:
            if pol in ("pv10", "vg10"):
                tb, ta = taus["blind"], taus["aware"]
            elif pol == "pv20":
                tb, ta = taus20["blind"], taus20["aware"]
            else:
                tb = ta = 0.0
            pb = choose_states(conf, "blind", pol, tb)
            pa = choose_states(conf, "aware", pol, ta)
            got = outcome_boot(conf, pb, pa)
            exp = published[model]["decisions"][pol]["aware_minus_blind"]
            for key in ("delta_fail_per_ep", "delta_regret_per_ep"):
                g, e = got[key]["estimate"], exp[key]["estimate"]
                if abs(g - e) > 1e-4:
                    mismatches.append(f"{model} {pol} {key}: got {g} published {e}")
                else:
                    ok.append(f"{model} {pol} {key} {g}")
    return {"passed": not mismatches, "n_ok": len(ok), "mismatches": mismatches}


def run_domain(
    name: str,
    items: Path,
    score_root_dev: str | None,
    score_root_conf: str,
    part_dev: str,
    part_conf: str,
    frozen_taus: dict[str, dict[str, float]] | None,
    do_paired: bool,
    do_curve: bool,
) -> dict[str, Any]:
    dev_packs, conf_packs = {}, {}
    for model in MODELS:
        dirs = []
        if score_root_dev:
            dirs.append(ARCHIVE / score_root_dev / model)
        dirs.append(ARCHIVE / score_root_conf / model)
        dev_packs[model] = load_pack(items, dirs, model, part_dev)
        conf_packs[model] = load_pack(items, dirs, model, part_conf)
    # Key coverage relative to mistral, using confirmatory aware finite count and state ids.
    ref_states = set(conf_packs["mistral-7b-v0.3"].state_ids)
    included = []
    for model in MODELS:
        if set(conf_packs[model].state_ids) == ref_states and np.isfinite(conf_packs[model].L["aware"]).sum() == np.isfinite(conf_packs["mistral-7b-v0.3"].L["aware"]).sum():
            included.append(model)
        elif np.isfinite(conf_packs[model].L["aware"]).sum() == np.isfinite(conf_packs["mistral-7b-v0.3"].L["aware"]).sum() and conf_packs[model].state_ids == conf_packs["mistral-7b-v0.3"].state_ids:
            included.append(model)
    out: dict[str, Any] = {"domain": name, "models_included": included, "models": {}}
    games_ref = conf_packs[included[0]].games if included else []
    for model in included:
        dev, conf = dev_packs[model], conf_packs[model]
        if frozen_taus and model in frozen_taus:
            tau_b, tau_a = frozen_taus[model]["blind"], frozen_taus[model]["aware"]
            tau20_b = frozen_taus[model].get("blind20")
            tau20_a = frozen_taus[model].get("aware20")
        else:
            tau_b, tau_a = fit_tau(dev, "blind", 0.10), fit_tau(dev, "aware", 0.10)
            tau20_b, tau20_a = fit_tau(dev, "blind", 0.20), fit_tau(dev, "aware", 0.20)
        feats = qual_features(dev, tau_b, tau_a)
        pb = choose_states(conf, "blind", "pv10", tau_b)
        pa = choose_states(conf, "aware", "pv10", tau_a)
        base = outcome_boot(conf, pb, pa)
        rev = reversal_table(conf, pb, pa, "pv10", tau_b, tau_a)
        ab = choose_states(conf, "blind", "argmax", 0.0)
        aa = choose_states(conf, "aware", "argmax", 0.0)
        rev_am = reversal_table(conf, ab, aa, "argmax", 0.0, 0.0)
        am_out = outcome_boot(conf, ab, aa)
        model_out: dict[str, Any] = {
            "dev_application": feats,
            "locked_prediction": LOCKED_DEPDAG_CLASS[model] if name == "depdag" else "neither",
            "pv10": _public(base),
            "argmax": _public(am_out),
            "reversals_pv10": rev,
            "reversals_argmax": rev_am,
            "useful_imputed_as_works": conf.useful_imputed,
            "goal_chain_field_present": conf.chain_present,
            "tau_blind_pv10": tau_b,
            "tau_aware_pv10": tau_a,
        }
        # Confirmation half for DepDAG; full-sample criterion elsewhere.
        if name == "depdag":
            even = np.array([even_game(g) for g in conf.games])
            halves = {}
            for label, mask in (("even", even), ("odd", ~even)):
                sub = boot_and_flip(base["_fail_game"][mask])
                halves[label] = {
                    "n_games": int(mask.sum()),
                    "delta_fail_per_ep": sub,
                    "prediction_confirmed": confirm_prediction(LOCKED_DEPDAG_CLASS[model], sub.get("estimate"), sub.get("ci95")),
                }
            model_out["halves_pv10_fail"] = halves
            model_out["full_sample_confirms_locked"] = confirm_prediction(
                LOCKED_DEPDAG_CLASS[model], base["delta_fail_per_ep"].get("estimate"), base["delta_fail_per_ep"].get("ci95")
            )
        else:
            model_out["transfer_confirms_locked_neither"] = confirm_prediction(
                "neither", base["delta_fail_per_ep"].get("estimate"), base["delta_fail_per_ep"].get("ci95")
            )
        # Diagnostics and shams on pv10.
        sigma = shift_sigma(dev)
        gshift = global_shift(dev)
        model_out["sham_sigma_dev"] = sigma
        model_out["sham_global_shift_dev"] = gshift
        diags = {}
        regret_games = {}
        for i, iname in enumerate(INTERVENTIONS):
            mask = mask_for(conf, iname)
            if mask is None:
                diags[iname] = {"defined": False, "reason": "field_absent"}
                continue
            scores = apply_restore(conf, mask)
            picks = picks_from_scores(conf, scores, tau_a)
            report = arm_report(conf, scores, picks, pb, tau_a, base["_regret_blind_game"], base["_regret_aware_game"])
            # matched sham iii
            rng = np.random.default_rng([SEED, i])
            sham = np.zeros(len(conf.works), dtype=bool)
            for s, lo, hi in _slices(conf):
                k = int(mask[lo:hi].sum())
                sham[lo:hi] = random_restore_mask(hi - lo, k, rng)
            scores_s = apply_restore(conf, sham)
            picks_s = picks_from_scores(conf, scores_s, tau_a)
            sham_rep = arm_report(conf, scores_s, picks_s, pb, tau_a, base["_regret_blind_game"], base["_regret_aware_game"])
            r_h = report["net_regret_per_ep"]["estimate"]
            r_s = sham_rep["net_regret_per_ep"]["estimate"]
            r_a = base["aware_regret_per_ep"]
            r_b = base["blind_regret_per_ep"]
            report_public = _public(report)
            report_public["defined"] = True
            report_public["n_restored"] = int(mask.sum())
            report_public["matched_sham"] = _public(sham_rep)
            report_public["extra_regret_removed_vs_sham"] = None if None in (r_h, r_s) else round(r_s - r_h, 5)
            report_public["beats_matched_sham"] = bool(r_a is not None and r_b is not None and r_a > r_b and r_h < r_s)
            diags[iname] = report_public
            regret_games[iname] = report["_regret_game"]
        ra = base["aware_regret_per_ep"]
        interactions = {}
        pair_specs = [
            ("failing_plus_useful", (~conf.works) | conf.useful, ~conf.works, conf.useful),
        ]
        if conf.chain_present:
            pair_specs.append(("failing_plus_goal_chain", (~conf.works) | conf.chain, ~conf.works, conf.chain))
        else:
            interactions["failing_plus_goal_chain"] = {"defined": False, "reason": "field_absent"}
        for uname, union_m, first_m, second_m in pair_specs:
            regs = []
            for m in (union_m, first_m, second_m):
                sc = apply_restore(conf, m)
                pk = picks_from_scores(conf, sc, tau_a)
                regs.append(float(per_game(conf.regret[pk], conf).mean()))
            interactions[uname] = {
                "defined": True,
                "regret_union": round(regs[0], 5),
                "regret_first": round(regs[1], 5),
                "regret_second": round(regs[2], 5),
                "interaction_regret_per_ep": round(interaction_regret(ra, regs[1], regs[2], regs[0]), 5),
            }
        model_out["diagnostics_pv10"] = diags
        model_out["interactions_pv10"] = interactions
        # shams i, ii, iv, v
        shams: dict[str, Any] = {}
        # i state mean, blind tau
        state_scores = conf.L["aware"].copy()
        for s, lo, hi in _slices(conf):
            d = conf.L["aware"][lo:hi] - conf.L["blind"][lo:hi]
            d = d[np.isfinite(d)]
            if len(d):
                state_scores[lo:hi] = conf.L["aware"][lo:hi] - float(d.mean())
        pk = picks_from_scores(conf, state_scores, tau_b)
        shams["state_mean"] = _public(arm_report(conf, state_scores, pk, pb, tau_b, base["_regret_blind_game"], base["_regret_aware_game"]))
        # ii global dev shift, blind tau
        glob = conf.L["aware"] - gshift
        pk = picks_from_scores(conf, glob, tau_b)
        shams["global_mean"] = _public(arm_report(conf, glob, pk, pb, tau_b, base["_regret_blind_game"], base["_regret_aware_game"]))
        # iv shuffle deltas
        rng = np.random.default_rng([SEED, 4])
        shuffled = np.empty_like(conf.L["aware"])
        delta = conf.L["aware"] - conf.L["blind"]
        for s, lo, hi in _slices(conf):
            d = delta[lo:hi].copy()
            rng.shuffle(d)
            shuffled[lo:hi] = conf.L["blind"][lo:hi] + d
        pk = picks_from_scores(conf, shuffled, tau_a)
        shams["shuffle_within_state"] = _public(arm_report(conf, shuffled, pk, pb, tau_a, base["_regret_blind_game"], base["_regret_aware_game"]))
        # v gaussian
        reps_fail, reps_reg = [], []
        for rep in range(20):
            rng = np.random.default_rng([SEED, 5, rep])
            noisy = conf.L["aware"] + rng.normal(0.0, sigma, size=conf.L["aware"].shape)
            pk = picks_from_scores(conf, noisy, tau_a)
            reps_fail.append(float(per_game((~conf.works[pk]).astype(float), conf).mean()))
            reps_reg.append(float(per_game(conf.regret[pk], conf).mean()))
        shams["gaussian"] = {
            "sigma": sigma,
            "n_replicates": 20,
            "mean_fail_per_ep": round(float(np.mean(reps_fail)), 5),
            "mean_regret_per_ep": round(float(np.mean(reps_reg)), 5),
            "regret_replicate_p2_5_p97_5": [round(float(np.quantile(reps_reg, 0.025)), 5), round(float(np.quantile(reps_reg, 0.975)), 5)],
        }
        model_out["shams_pv10"] = shams
        # beat flags against i, ii, iv, v for each diagnostic
        null_regrets = {
            "state_mean": shams["state_mean"]["net_regret_per_ep"]["estimate"],
            "global_mean": shams["global_mean"]["net_regret_per_ep"]["estimate"],
            "shuffle_within_state": shams["shuffle_within_state"]["net_regret_per_ep"]["estimate"],
            "gaussian": shams["gaussian"]["mean_regret_per_ep"],
        }
        if base["aware_regret_per_ep"] > base["blind_regret_per_ep"]:
            for iname, block in diags.items():
                if not block.get("defined"):
                    continue
                rh = block["net_regret_per_ep"]["estimate"]
                block["beats_nulls"] = {k: bool(rh < v) for k, v in null_regrets.items()}
        if do_curve:
            curve = {}
            for rate in FPRS:
                tb, ta = fit_tau(dev, "blind", rate), fit_tau(dev, "aware", rate)
                ob = outcome_boot(conf, choose_states(conf, "blind", "pv10", tb), choose_states(conf, "aware", "pv10", ta))
                curve[f"fpr{rate:.2f}"] = {"tau_blind": tb, "tau_aware": ta, **_public(ob)}
            ob = outcome_boot(conf, choose_states(conf, "blind", "pv0", 0.0), choose_states(conf, "aware", "pv0", 0.0))
            curve["L_gt_0"] = _public(ob)
            curve["argmax"] = _public(am_out)
            model_out["policy_curve"] = curve
        # stash game-level series for paired section
        model_out["_series"] = {
            "games": conf.games,
            "margin_blind": within_state_margin(conf, "blind"),
            "margin_aware": within_state_margin(conf, "aware"),
            "dist_blind": pivotal_distance(conf, "blind", tau_b),
            "dist_aware": pivotal_distance(conf, "aware", tau_a),
            "cross": crossing_games(conf, tau_b, tau_a),
        }
        out["models"][model] = model_out
    if do_paired and REF in out["models"]:
        paired = {}
        ref = out["models"][REF]["_series"]
        for other in OTHERS:
            if other not in out["models"]:
                continue
            oth = out["models"][other]["_series"]
            # align by game id
            common = [g for g in ref["games"] if g in set(oth["games"])]
            ir = [ref["games"].index(g) for g in common]
            io = [oth["games"].index(g) for g in common]
            def take(series, idx):
                return np.asarray(series)[idx]
            mb_r, mb_o = take(ref["margin_blind"], ir), take(oth["margin_blind"], io)
            ma_r, ma_o = take(ref["margin_aware"], ir), take(oth["margin_aware"], io)
            ch_r, ch_o = ma_r - mb_r, ma_o - mb_o
            block = {
                "blind_margin": paired_boot(mb_r, mb_o),
                "margin_change_aware_minus_blind": paired_boot(ch_r, ch_o),
                "aware_pivotal_distance": paired_boot(take(ref["dist_aware"], ir), take(oth["dist_aware"], io)),
                "blind_pivotal_distance": paired_boot(take(ref["dist_blind"], ir), take(oth["dist_blind"], io)),
            }
            for key in ("up_fail", "up_useful", "down_fail", "down_useful", "up_fail_minus_useful"):
                block[key] = paired_boot(take(ref["cross"][key], ir), take(oth["cross"][key], io))
            paired[f"{REF}_minus_{other}"] = block
        out["paired"] = paired
    for model in list(out["models"]):
        out["models"][model].pop("_series", None)
    out["games_ref_n"] = len(games_ref)
    return out


def load_frozen_withlist_taus() -> dict[str, dict[str, float]]:
    path = ROOT / "notes/research/DS/dspa_withlist/metrics.json"
    # The packet names dspa_withlist_interim. That directory is not in the tree.
    # This file's dev block is 60 games and 2857 candidates, the interim size named in the packet.
    data = json.loads(path.read_text())
    out = {}
    for model, block in data.items():
        cal = block.get("calibration") or {}
        if "blind" not in cal or "aware" not in cal:
            continue
        out[model] = {
            "blind": float(cal["blind"]["tau_fpr10"]),
            "aware": float(cal["aware"]["tau_fpr10"]),
            "blind20": float(cal["blind"]["tau_fpr20"]),
            "aware20": float(cal["aware"]["tau_fpr20"]),
            "source": "notes/research/DS/dspa_withlist/metrics.json calibration; interim path absent; dev n_cands recorded in that file",
        }
    return out


def anchor_check(domain: dict[str, Any], published_path: Path, policies: tuple[str, ...]) -> list[str]:
    published = json.loads(published_path.read_text())
    bad = []
    for model, block in domain["models"].items():
        if model not in published:
            continue
        for pol in policies:
            if pol == "pv10":
                got = block["pv10"]
            elif pol == "argmax":
                got = block["argmax"]
            else:
                continue
            exp = published[model]["decisions"][pol]["aware_minus_blind"]
            for key in ("delta_fail_per_ep", "delta_regret_per_ep"):
                g, e = got[key]["estimate"], exp[key]["estimate"]
                if abs(g - e) > 1e-4:
                    bad.append(f"{domain['domain']} {model} {pol} {key}: got {g} published {e}")
    return bad


def copy_gate_notes() -> dict[str, Any]:
    def pv10(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"present": False}
        data = json.loads(path.read_text())
        rows = {}
        for model, block in data.items():
            dec = (block.get("decisions") or {}).get("pv10", {}).get("aware_minus_blind")
            if not dec:
                continue
            rows[model] = {
                "delta_fail": dec["delta_fail_per_ep"]["estimate"],
                "delta_regret": dec["delta_regret_per_ep"]["estimate"],
                "ci95_fail": dec["delta_fail_per_ep"].get("ci95"),
            }
        return rows
    return {
        "nolist": {
            "status": "not_assessable",
            "reason": "Q5 failed (low mixed exposure). Not a harm test.",
            "published_pv10_aware_minus_blind": pv10(ROOT / "notes/research/DS/dspa_nolist/metrics.json"),
        },
        "textcraft": {
            "status": "no_decision_change",
            "reason": "Qualification none-fail equals oracle-fail (0.546). Published confirmatory contrasts are the frozen record.",
            "published_pv10_aware_minus_blind": pv10(ROOT / "notes/research/DS/dsq_textcraft/metrics.json"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    items = ROOT / "data/ds_pa/depdag_v1.jsonl.gz"
    published = json.loads((ROOT / "notes/research/DS/dsq_depdag/metrics.json").read_text())
    gate = reproduction(items, published)
    print("REPRODUCTION", "PASS" if gate["passed"] else "FAIL", "ok", gate["n_ok"])
    for row in gate["mismatches"]:
        print(row)
    if not gate["passed"]:
        fail = ROOT / "notes/research/DS/hx/REPRODUCTION_FAIL.md"
        fail.write_text("# Reproduction failure\n\n" + "\n".join(f"- {m}" for m in gate["mismatches"]) + "\n", encoding="utf-8")
        raise SystemExit(2)
    if args.check and not args.run:
        return
    print("running depdag")
    depdag = run_domain("depdag", items, "qual_depdag", "conf_depdag", "qual", "confirmatory", None, True, True)
    # Locked class must match the spec. Stop rather than reinterpret.
    for model, cls in LOCKED_DEPDAG_CLASS.items():
        got = depdag["models"][model]["dev_application"]["class"]
        if got != cls:
            raise SystemExit(f"dev class drift {model}: recomputed {got} locked {cls}")
    print("running house")
    house = run_domain(
        "house",
        ROOT / "data/ds_pa/house_qual_v1.jsonl.gz",
        "qual_house",
        "conf_house_d1",
        "qual",
        "confirmatory",
        None,
        False,
        False,
    )
    print("running withlist")
    wtaus = load_frozen_withlist_taus()
    # strip source key from the tau dict consumed by run_domain
    wtaus_num = {m: {k: v for k, v in d.items() if k != "source"} for m, d in wtaus.items()}
    withlist = run_domain(
        "withlist",
        ROOT / "data/ds_pa/withlist_fresh_v1.jsonl.gz",
        None,
        "conf_withlist",
        "dev",
        "confirmatory",
        wtaus_num,
        False,
        False,
    )
    anchors = []
    anchors += anchor_check(depdag, ROOT / "notes/research/DS/dsq_depdag/metrics.json", ("pv10", "argmax"))
    # curve anchors inside depdag
    for model, block in depdag["models"].items():
        curve = block["policy_curve"]
        pub = published[model]["decisions"]
        mapping = {
            "fpr0.10": "pv10",
            "fpr0.20": "pv20",
            "L_gt_0": "pv0",
            "argmax": "argmax",
        }
        for ck, pol in mapping.items():
            for key in ("delta_fail_per_ep", "delta_regret_per_ep"):
                g = curve[ck][key]["estimate"]
                e = pub[pol]["aware_minus_blind"][key]["estimate"]
                if abs(g - e) > 1e-4:
                    anchors.append(f"curve {model} {ck} {key}: got {g} published {e}")
    anchors += anchor_check(house, ROOT / "notes/research/DS/dsq_house_d1/metrics.json", ("pv10", "argmax"))
    anchors += anchor_check(withlist, ROOT / "notes/research/DS/dspa_withlist/metrics.json", ("pv10", "argmax"))
    payload = {
        "reproduction": gate,
        "anchors": {"passed": not anchors, "mismatches": anchors},
        "withlist_tau_source": "notes/research/DS/dspa_withlist/metrics.json (packet path dspa_withlist_interim is absent; dev size 60 games / 2857 candidates matches the packet)",
        "depdag": depdag,
        "house": house,
        "withlist": withlist,
        "gates_not_used_as_tests": copy_gate_notes(),
        "locked_depdag_class": LOCKED_DEPDAG_CLASS,
    }
    outp = ROOT / "notes/research/DS/hx/metrics.json"
    outp.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    print("WROTE", outp)
    print("ANCHORS", "PASS" if not anchors else "FAIL")
    for row in anchors:
        print(row)
    # short console summary for the report
    q = depdag["models"][REF]
    print("QWEN pv10 fail", q["pv10"]["delta_fail_per_ep"]["estimate"], "regret", q["pv10"]["delta_regret_per_ep"])
    print("QWEN classes", q["reversals_pv10"])
    print("QWEN argmax classes", q["reversals_argmax"])
    for iname, block in q["diagnostics_pv10"].items():
        if not block.get("defined"):
            print("diag", iname, "undefined")
            continue
        print(
            "diag", iname,
            "R", block["net_regret_per_ep"]["estimate"],
            "extra", block["extra_regret_removed_vs_sham"],
            "beats_sham", block["beats_matched_sham"],
            "beats_nulls", block.get("beats_nulls"),
            "frac", block["fraction_regret_removed"].get("estimate"),
            "H/B", block["n_fail_harm_vs_blind"], block["n_fail_benefit_vs_blind"],
        )
    print("interactions", q["interactions_pv10"])
    print("shams R", {k: (v.get("net_regret_per_ep") or {}).get("estimate", v.get("mean_regret_per_ep")) for k, v in q["shams_pv10"].items()})
    for model, block in depdag["models"].items():
        h = block["halves_pv10_fail"]["even"]
        print("EVEN", model, block["locked_prediction"], h["delta_fail_per_ep"]["estimate"], h["delta_fail_per_ep"]["ci95"], "confirmed", h["prediction_confirmed"])
    for label, dom in (("HOUSE", house), ("WL", withlist)):
        for model, block in dom["models"].items():
            print(label, model, "class_app", block["dev_application"]["class"], "pv10", block["pv10"]["delta_fail_per_ep"]["estimate"], block["pv10"]["delta_fail_per_ep"]["ci95"], "neither_ok", block.get("transfer_confirms_locked_neither"))


if __name__ == "__main__":
    main()
