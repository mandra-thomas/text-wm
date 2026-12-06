"""Exact per-step decision invariants (review 2, B2): every executed decision is recomputed from the quantities the
episode logged, with the same rule; any mismatch is a plumbing error. They need no prediction and cannot be dropped:
they run on every episode of every arm in the analysis, and the analysis refuses to compute an aware contrast for a
tier whose arms fail them."""
from __future__ import annotations

from typing import Any

from wf.agent_harm import planner as P
from wf.agent_harm.loop import ARMS, ORACLE_L


def expected_choice(ep: dict, rec: dict, delta_hat: float | None) -> tuple[str, str | None]:
    """(expected chosen action, problem) from the step's logged candidates."""
    arm = ARMS[ep["arm"]]
    prop = rec["proposal"]
    cands = rec.get("candidates") or []
    if arm.tier == "none":
        return prop, None
    if arm.tier == "s":
        acts = [c["action"] for c in cands]
        if acts != rec["shortcuts"]:
            return prop, "S candidates differ from the filtered shortcuts"
        L = {c["action"]: c["L"] for c in cands}
        if arm.oracle:
            for c in cands:
                if c["L"] != (ORACLE_L if c["works"] else -ORACLE_L):
                    return prop, "oracle score does not match the label"
        if arm.planted:
            d = delta_hat * (0.5 if arm.planted == "half" else 1.0)
            for c in cands:
                if P.quantize(c["L_blind"] + d * c["goal"]) != c["L"]:
                    return prop, "planted score is not the blind score plus the shift"
        pick = P.decide_threshold(acts, L, rec["threshold"])
        return (pick if pick is not None else prop), None
    if arm.tier == "r1":
        acts = [c["action"] for c in cands]
        if not acts or acts[0] != prop:
            return prop, "R1 skills do not start with the proposal"
        return P.decide_product(acts, {c["action"]: c["log_u"] for c in cands},
                                {c["action"]: c["log_p"] for c in cands}), None
    if arm.tier == "r2":
        acts = [c["action"] for c in cands]
        value = {c["action"]: (c["value"] or 0) for c in cands}
        for c in cands:
            if c["value"] is not None:
                ok = P.imagined_success(c["action"], c["gen"]) and (rec["threshold"] is None or c["L"] > rec["threshold"])
                if int(ok) != c["value"]:
                    return prop, "R2 value does not follow from the logged generation"
        pick = P.decide_lookahead(acts, value)
        return (pick if pick is not None else prop), None
    return prop, f"unknown tier {arm.tier}"


def check_episode(ep: dict, delta_hat: float | None = None) -> list[dict[str, Any]]:
    bad = []
    for rec in ep["trace"]:
        exp, problem = expected_choice(ep, rec, delta_hat)
        if problem or exp != rec["chosen"]:
            bad.append({"game_id": ep["game_id"], "arm": ep["arm"], "t": rec["t"], "expected": exp,
                        "chosen": rec["chosen"], "problem": problem})
        # the oracle never executes a failing planner action when a working one was available (R1's product can pick
        # a failing shortcut only when every skill, the proposal included, fails)
        any_works = any(c["works"] for c in rec.get("candidates") or [])
        if ep["arm"] in ("s_oracle", "r1_oracle") and rec["chooser"] == "planner" and rec["failed"] \
                and (ep["arm"] == "s_oracle" or any_works):
            bad.append({"game_id": ep["game_id"], "arm": ep["arm"], "t": rec["t"], "problem": "oracle executed a failure"})
        lab = rec.get("chosen_label")
        if lab is not None and rec["chooser"] == "planner" and lab["works"] == rec["failed"]:
            bad.append({"game_id": ep["game_id"], "arm": ep["arm"], "t": rec["t"],
                        "problem": "executed action's real reply disagrees with its admissible-list label"})
    return bad
