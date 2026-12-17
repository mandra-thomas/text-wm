"""Deterministic counterfactual search branching & continuation simulator for DS-R (CPU).

Implements Weitzman (``p / cost``), rank-only (``L``), uniform, object-agnostic, exact Bayesian (``p_aw``, ``p_bm``),
and full-information oracle search orderings, exact conditional expected search cost, realised hidden-state search
steps, fixed-continuation 30-step episode success, and state-level comparator / reversal analysis.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

import numpy as np

from wf.research.hc import alf_oracle as O
from wf.research.hcx import transition as T

STEP_CAP = 30
REV_TOL = 1e-9

PLAN_MODES = (
    "weitzman",
    "rank_only",
    "uniform",
    "object_agnostic",
    "exact_aw",
    "exact_bm",
    "oracle",
)


def p_at_least(qs: np.ndarray, m: int) -> float:
    """P(sum of independent Bernoulli(q_i) >= m) via exact DP."""
    if m <= 0:
        return 1.0
    if len(qs) < m:
        return 0.0
    d = np.zeros(m + 1, dtype=np.float64)
    d[0] = 1.0
    for q in qs:
        qf = float(q)
        top = d[m] + d[m - 1] * qf
        d[1:m] = d[1:m] * (1.0 - qf) + d[0 : m - 1] * qf
        d[0] *= 1.0 - qf
        d[m] = top
    return float(d[m])


def expected_search_cost(
    order: Sequence[int],
    q: np.ndarray,
    c: np.ndarray,
    need: int,
) -> float:
    """Exact E[actions to first goal sighting] visiting in ``order``, independent boxes, >= ``need`` unreported."""
    idx = np.asarray(order, dtype=np.intp)
    n = len(idx)
    if n < need:
        return float("nan")
    qo = np.asarray(q, dtype=np.float64)[idx]
    co = np.asarray(c, dtype=np.float64)[idx]
    if need == 1:
        one_m = 1.0 - qo
        pref_none = np.empty(n, dtype=np.float64)
        pref_none[0] = 1.0
        if n > 1:
            np.cumprod(one_m[:-1], out=pref_none[1:])
        norm = 1.0 - pref_none[-1] * one_m[-1]
        if norm <= 0.0:
            return float("nan")
        cum_c = np.cumsum(co)
        return float(np.dot(pref_none * qo, cum_c) / norm)
    if need == 2:
        one_m = 1.0 - qo
        pref_none = np.empty(n, dtype=np.float64)
        pref_none[0] = 1.0
        if n > 1:
            np.cumprod(one_m[:-1], out=pref_none[1:])
        suf_none = np.empty(n, dtype=np.float64)
        suf_none[-1] = 1.0
        if n > 1:
            np.cumprod(one_m[:0:-1], out=suf_none[-2::-1])
        p_none = pref_none[-1] * one_m[-1]
        p_exact_one = float(np.dot(pref_none * qo, suf_none))
        norm = 1.0 - p_none - p_exact_one
        if norm <= 0.0:
            return float("nan")
        cum_c = np.cumsum(co)
        probs = pref_none * qo * (1.0 - suf_none)
        return float(np.dot(probs, cum_c) / norm)
    norm = p_at_least(qo, need)
    if norm <= 0.0:
        return float("nan")
    tot, none_before, cum = 0.0, 1.0, 0.0
    for i in range(n):
        cum += co[i]
        if qo[i] > 0.0:
            tot += none_before * qo[i] * p_at_least(qo[i + 1 :], need - 1) * cum
        none_before *= 1.0 - qo[i]
    return float(tot / norm)


def _extract_scores(
    receptacles: Sequence[dict[str, Any]],
    scores: Sequence[float] | Mapping[str, float] | None,
) -> list[float]:
    if scores is None:
        raise ValueError("scores are required for this planning mode")
    if isinstance(scores, Mapping):
        out: list[float] = []
        for rec in receptacles:
            r = rec["r"]
            if r not in scores:
                raise KeyError(f"missing score for receptacle {r!r}")
            out.append(float(scores[r]))
        return out
    if len(scores) != len(receptacles):
        raise ValueError(f"score length {len(scores)} != receptacles length {len(receptacles)}")
    return [float(x) for x in scores]


def plan_order(
    receptacles: Sequence[dict[str, Any]],
    scores: Sequence[float] | Mapping[str, float] | None = None,
    mode: str = "weitzman",
    seed_key: str = "",
) -> list[int]:
    """Return a visit permutation (indices into ``receptacles``) under ``mode`` with deterministic tie-breaking."""
    n = len(receptacles)
    names = [str(rec["r"]) for rec in receptacles]
    costs = [float(rec["cost"]) for rec in receptacles]

    if mode == "weitzman":
        vals = _extract_scores(receptacles, scores)
        return sorted(range(n), key=lambda i: (-vals[i] / costs[i], names[i]))
    if mode == "rank_only":
        vals = _extract_scores(receptacles, scores)
        return sorted(range(n), key=lambda i: (-vals[i], names[i]))
    if mode == "uniform":
        return sorted(
            range(n),
            key=lambda i: (
                costs[i],
                hashlib.sha256(f"dsr|{seed_key}|{names[i]}".encode("utf-8")).hexdigest(),
            ),
        )
    if mode == "object_agnostic":
        return sorted(range(n), key=lambda i: (-float(receptacles[i]["p_base"]) / costs[i], names[i]))
    if mode == "exact_aw":
        return sorted(range(n), key=lambda i: (-float(receptacles[i]["p_aw"]) / costs[i], names[i]))
    if mode == "exact_bm":
        return sorted(range(n), key=lambda i: (-float(receptacles[i]["p_bm"]) / costs[i], names[i]))
    if mode == "oracle":
        return sorted(
            range(n),
            key=lambda i: (-(1.0 if receptacles[i]["has_goal"] else 0.0) / costs[i], costs[i], names[i]),
        )
    raise ValueError(f"unknown planning mode {mode!r}; expected one of {PLAN_MODES}")


def _realised_step_cost(rec: dict[str, Any], pos: int) -> int:
    """Exact environment steps to inspect ``rec`` when visited at 0-based position ``pos`` in the search order.

    If ``rec['action'] == 'open {r}'`` (agent starts standing at closed ``r``), inspecting it first (``pos == 0``)
    costs 1 step (``open r``); inspecting it later (``pos > 0``) requires returning first (``go to r``, ``open r`` = 2).
    """
    action = str(rec["action"])
    if action.startswith("open "):
        return 1 if pos == 0 else 2
    return int(rec["cost"])


def _is_closed_open(rec: dict[str, Any]) -> bool:
    return str(rec["action"]).startswith("open ") or int(rec["cost"]) == 2


def realised_search_trace(
    receptacles: Sequence[dict[str, Any]],
    order: Sequence[int],
) -> dict[str, Any]:
    """Execute ``order`` against the hidden ``has_goal`` labels until first sighting."""
    cum = 0
    closed_before = 0
    for pos, idx in enumerate(order):
        rec = receptacles[idx]
        cum += _realised_step_cost(rec, pos)
        if rec["has_goal"]:
            return {
                "hit_idx": int(idx),
                "hit_pos": int(pos),
                "hit_receptacle": str(rec["r"]),
                "realised_cost": int(cum),
                "first_hit": bool(pos == 0),
                "closed_opens_before_hit": int(closed_before),
                "n_inspected_before_hit": int(pos),
            }
        if _is_closed_open(rec):
            closed_before += 1
    return {
        "hit_idx": None,
        "hit_pos": None,
        "hit_receptacle": None,
        "realised_cost": None,
        "first_hit": False,
        "closed_opens_before_hit": int(closed_before),
        "n_inspected_before_hit": len(order),
    }


def evaluate_order(
    state: dict[str, Any],
    order: Sequence[int],
    budget: int = STEP_CAP,
) -> dict[str, Any]:
    """Evaluate a search visit order at ``state`` for expected, realised, and 30-step continuation outcomes."""
    receptacles = state["receptacles"]
    if len(order) != len(receptacles) or len(set(order)) != len(receptacles):
        raise ValueError("order must be a valid permutation of range(len(state['receptacles']))")

    c = np.array([float(rec["cost"]) for rec in receptacles], dtype=np.float64)
    # Require unconditioned q_aw (task-prior box prob). Never fall back to conditioned p_aw (M3):
    # p_aw already encodes P(found | >= need), and expected_search_cost conditions on >= need again.
    try:
        q = np.array([float(rec["q_aw"]) for rec in receptacles], dtype=np.float64)
    except KeyError as exc:
        raise KeyError(
            f"state {state.get('sid')!r}: receptacle missing required field q_aw "
            f"(conditioned p_aw fallback removed; see dsr_contract.md §3)"
        ) from exc
    need = int(state["need"])
    exp_cost = expected_search_cost(order, q, c, need)

    trace = realised_search_trace(receptacles, order)
    steps_so_far = int(state["steps_so_far"])
    real_cost = trace["realised_cost"]

    post_steps: int | None = None
    total_steps: int | None = None
    won: bool | None = None
    if real_cost is None:
        won = False
    else:
        hit_rec = receptacles[trace["hit_idx"]]
        raw_post = hit_rec.get("post_discovery_steps")
        if raw_post is not None:
            post_steps = int(raw_post)
            total_steps = steps_so_far + real_cost + post_steps
            won = bool(total_steps <= budget)

    return {
        "expected_cost": float(exp_cost),
        "realised_cost": real_cost,
        "first_hit": bool(trace["first_hit"]),
        "closed_opens_before_hit": int(trace["closed_opens_before_hit"]),
        "n_inspected_before_hit": int(trace["n_inspected_before_hit"]),
        "hit_receptacle": trace["hit_receptacle"],
        "top1_receptacle": str(receptacles[order[0]]["r"]) if order else None,
        "post_discovery_optimal_steps": post_steps,
        "total_episode_steps": total_steps,
        "won_within_budget": won,
    }


def simulate_order_with_oracle(
    game: O.Game,
    st: O.HiddenState,
    state: dict[str, Any],
    order: Sequence[int],
    budget: int = STEP_CAP,
) -> dict[str, Any]:
    """Step-by-step verification of ``order`` through ``transition.step`` + ``alf_oracle.cost_to_go``."""
    verb = game.kind if game.kind in O.TRANSFORM_APPLIANCE else None
    s = st.copy()
    steps = 0
    receptacles = state["receptacles"]
    for idx in order:
        rec = receptacles[idx]
        r = rec["r"]
        if s.loc != r:
            s = T.step(game, s, f"go to {r}", verb)
            steps += 1
        if game.openable.get(r, False) and r not in s.opened:
            s = T.step(game, s, f"open {r}", verb)
            steps += 1
        if rec["has_goal"]:
            post = int(O.cost_to_go(game, s))
            total = int(state["steps_so_far"]) + steps + post
            return {
                "realised_cost": steps,
                "hit_receptacle": r,
                "post_discovery_optimal_steps": post,
                "total_episode_steps": total,
                "won_within_budget": bool(total <= budget),
            }
    return {
        "realised_cost": None,
        "hit_receptacle": None,
        "post_discovery_optimal_steps": None,
        "total_episode_steps": None,
        "won_within_budget": False,
    }


def _reversal_block(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    d_exp = float(a["expected_cost"] - b["expected_cost"])
    ra, rb = a["realised_cost"], b["realised_cost"]
    d_real = None if (ra is None or rb is None) else float(ra - rb)
    return {
        "harmful": bool(d_exp > REV_TOL),
        "beneficial": bool(d_exp < -REV_TOL),
        "delta_expected": d_exp,
        "realised_harmful": bool(d_real is not None and d_real > 0),
        "realised_beneficial": bool(d_real is not None and d_real < 0),
        "delta_realised": d_real,
        "top1_changed": bool(a["top1_receptacle"] != b["top1_receptacle"]),
    }


def branch_state(
    state: dict[str, Any],
    pred_map: Mapping[str, Any] | None = None,
    budget: int = STEP_CAP,
) -> dict[str, Any]:
    """Run all baseline comparators and every predicted arm in ``pred_map`` on ``state``.

    Each value in ``pred_map`` may be either:
      - a sequence/mapping of calibrated probabilities (planned via ``mode="weitzman"``), or
      - a dict ``{"scores": ..., "mode": "weitzman" | "rank_only"}``.
    """
    receptacles = state["receptacles"]
    seed_key = f"{state['game']}|{state['t']}"

    comparators: dict[str, dict[str, Any]] = {}
    for base_mode in ("uniform", "object_agnostic", "exact_bm", "exact_aw", "oracle"):
        order = plan_order(receptacles, None, mode=base_mode, seed_key=seed_key)
        comparators[base_mode] = evaluate_order(state, order, budget=budget)

    if pred_map:
        for arm_name, spec in pred_map.items():
            if isinstance(spec, Mapping) and "scores" in spec and "mode" in spec:
                scores, mode = spec["scores"], str(spec["mode"])
            else:
                scores, mode = spec, "weitzman"
            order = plan_order(receptacles, scores, mode=mode, seed_key=seed_key)
            comparators[arm_name] = evaluate_order(state, order, budget=budget)

    reversals: dict[str, Any] = {
        "harmful_vs_blind": None,
        "beneficial_vs_blind": None,
        "harmful_vs_exist": None,
        "beneficial_vs_exist": None,
    }
    if "aware" in comparators and "blind" in comparators:
        rb = _reversal_block(comparators["aware"], comparators["blind"])
        reversals["harmful_vs_blind"] = rb["harmful"]
        reversals["beneficial_vs_blind"] = rb["beneficial"]
        reversals["vs_blind"] = rb
    if "aware" in comparators and "exist_neutral" in comparators:
        re = _reversal_block(comparators["aware"], comparators["exist_neutral"])
        reversals["harmful_vs_exist"] = re["harmful"]
        reversals["beneficial_vs_exist"] = re["beneficial"]
        reversals["vs_exist"] = re

    return {
        "sid": state["sid"],
        "game": state["game"],
        "t": int(state["t"]),
        "split": state["split"],
        "comparators": comparators,
        "reversals": reversals,
    }
