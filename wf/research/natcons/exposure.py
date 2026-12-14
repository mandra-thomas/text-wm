"""Exposure diagnosis from committed aggregates.

Per-state records of the earlier ALFWorld runs are archived outside the repository, so this module works from the
committed aggregates (``notes/research/agent_harm_stage23_readout.json``) plus figures quoted, with their sources, in
``notes/research/agent_harm_design.md`` (sections 2.1, 4.7, 8 and the Stage 3/Stage 2 readout) and the claims register
(K-9, branch ``research/post-course-2026-12``). Every constant carries its source. ``classify_decision`` defines the
decision types for per-step records of a future run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

# Figures quoted in committed notes (not recomputable here because per-state data are archived off the repository).
QUOTED = {
    "stage1b_policy_proposes_settled_goal_failure_per_state": (0.043, "agent_harm_design.md 2.1 (Stage 1b, with list)"),
    "d_policy_proposes_settled_goal_failure_per_state_nolist": (0.045, "agent_harm_design.md 2.1 (D, no list)"),
    "with_list_planner_offers_strict_failing_take_per_state": (0.342, "agent_harm_design.md 4.7 (dry run, strict)"),
    "with_list_planner_offers_strict_failing_take_per_episode": (5.7, "agent_harm_design.md 4.7"),
    "with_list_working_shortcut_arrivals_per_episode": (0.7, "agent_harm_design.md 8 (D-AH2; 98 in 134 episodes)"),
    "nolist_policy_rejected_actions_per_episode": (24.0, "agent_harm_design.md Stage 3 readout (about 24 of 30)"),
    "optionc_aware_blind_identical_episode_pairs": (0.84, "agent_harm_design.md 2.1 (Option C)"),
    "optionc_games_differing_in_success": (3 / 134, "agent_harm_design.md 2.1 (Option C)"),
    "with_list_won_episode_steps": (13.0, "agent_harm_design.md 8 (Option C)"),
    "w8e_deployed_settled_route_cost_upper95_points": (0.67, "claims register K-9 (W8e, 1B checkpoint)"),
}

# Option C (with-list agent in a closed loop with an observation-readout verifier; 134 valid_unseen games x 3 seeds).
# Source: notes/optionc_metrics.json and notes/optionc_results.md @0f47529 on branch optionc-results-update.
OPTIONC_QUOTED = {
    "episodes_blind_arm": (402, "runs.optionc_qwen3-8b_obs, 134 games x 3 seeds"),
    "steps_per_episode_blind": (22.19, "arms.blind.steps"),
    "failing_goal_proposals_blind": (264, "obstruction.acceptance.blind.failing_goal.n_states (23 games)"),
    "games_with_failing_goal_proposal_blind": (23, "same, n_games"),
    "working_goal_proposals_blind": (852, "obstruction.acceptance.blind.working_goal.n_states (86 games)"),
    "overrides_per_episode_blind": (0.761, "arms.blind.n_override"),
    "abstentions_per_episode_blind": (0.682, "arms.blind.n_abstained"),
    "pairs_never_diverging": (337 / 402, "divergence.share_never"),
    "games_differing_in_success": (3, "contrasts.aware_minus_blind.success.n_games_nonzero"),
}


def optionc_rates() -> dict:
    """Natural decision frequencies of a competent agent (Option C, blind arm counts only; no aware score)."""
    q = {k: v for k, (v, _) in OPTIONC_QUOTED.items()}
    eps, steps = q["episodes_blind_arm"], q["steps_per_episode_blind"]
    rho = q["overrides_per_episode_blind"] / (q["overrides_per_episode_blind"] + q["abstentions_per_episode_blind"])
    f_per_ep = q["failing_goal_proposals_blind"] / eps
    return {
        "failing_goal_proposals_per_step": q["failing_goal_proposals_blind"] / (eps * steps),
        "failing_goal_proposals_per_episode": f_per_ep,
        "share_games_with_failing_goal_proposal": q["games_with_failing_goal_proposal_blind"] / 134,
        "failing_goal_proposals_per_exposed_episode": f_per_ep / (q["games_with_failing_goal_proposal_blind"] / 134),
        "working_goal_proposals_per_episode": q["working_goal_proposals_blind"] / eps,
        "rho_some_alternative_accepted_after_rejection": rho,
        "pivotal_failing_goal_proposals_per_episode": f_per_ep * rho,
        "pairs_never_diverging": q["pairs_never_diverging"],
        "games_differing_in_success": q["games_differing_in_success"],
        "sources": {k: s for k, (_, s) in OPTIONC_QUOTED.items()},
    }

STAGE3_EPISODES = {"valid_unseen": 134, "valid_seen": 140}  # agent_harm_design.md, Stage 3 readout


@dataclass(frozen=True)
class DecisionTypes:
    """Decision types at one step (definitions in natcons_design.md section 2)."""

    offered_settled_failing_goal: bool  # a goal-object candidate whose failure the history already settles
    offered_working_goal: bool  # a goal-object candidate that would succeed
    choice_depends_on_wm: bool  # the rule's choice changes for some world-model scores in their support
    pivotal: bool  # the aware and the blind world model lead to different executed actions


def classify_decision(step: dict) -> DecisionTypes:
    """Classify one logged step.

    ``step`` keys: ``candidates`` (list of dicts with ``goal_object`` bool and ``label`` in
    {"works", "settled_fail", "unsettled_fail"}), ``choice_aware``, ``choice_blind``, and ``choice_range`` (the set of
    actions the rule could choose as the world-model scores vary over their support; computed by the decision rule).
    """
    cands = step["candidates"]
    off_fail = any(c["goal_object"] and c["label"] == "settled_fail" for c in cands)
    off_work = any(c["goal_object"] and c["label"] == "works" for c in cands)
    depends = len(step.get("choice_range", ())) > 1
    pivotal = step["choice_aware"] != step["choice_blind"]
    return DecisionTypes(off_fail, off_work, depends, pivotal)


def propose_verify_choice(candidates: list[dict], accepted: list[bool]) -> int:
    """Propose-verify with fallback: the first candidate (policy order; index 0 is the greedy proposal) whose score
    passes the threshold, otherwise the greedy proposal. Returns the executed index."""
    for i, ok in enumerate(accepted):
        if ok:
            return i
    return 0


def pivotal_exposure(step: dict) -> int:
    """G4 count for one step (review finding 4): the number of settled-failing goal-object candidates in the policy's
    candidate set whose acceptance would change the executed action, given the other candidates' blind decisions.

    ``step["candidates"]`` in policy order, each with ``goal_object``, ``label`` and ``blind_accept`` (bool, the blind
    world model's decision at the common threshold). Uses no aware score and no outcome beyond the candidate labels.
    """
    cands = step["candidates"]
    base = [bool(c["blind_accept"]) for c in cands]
    n = 0
    for i, c in enumerate(cands):
        if not (c["goal_object"] and c["label"] == "settled_fail"):
            continue
        on, off = list(base), list(base)
        on[i], off[i] = True, False
        if propose_verify_choice(cands, on) != propose_verify_choice(cands, off):
            n += 1
    return n


def decision_rates(steps: list[dict]) -> dict:
    """Per-step and per-episode rates of each decision type; each step carries ``episode``. No outcome is read."""
    n = len(steps)
    eps = {s["episode"] for s in steps}
    types = [classify_decision(s) for s in steps]
    out: dict = {"steps": n, "episodes": len(eps)}
    for f in fields(DecisionTypes):
        k = sum(getattr(t, f.name) for t in types)
        hit = {s["episode"] for s, t in zip(steps, types) if getattr(t, f.name)}
        out[f.name] = {
            "per_step": k / n if n else float("nan"),
            "per_episode": k / len(eps) if eps else float("nan"),
            "share_episodes_with_any": len(hit) / len(eps) if eps else float("nan"),
        }
    return out


def diagnose(readout_path: str | Path) -> dict:
    """Combine the committed Stage 3/Stage 2 aggregates into expected pivotal decisions per episode.

    Under the most permissive rule (shortcut priority at log-odds 0), the expected number of failing takes executed
    because of the task line is the visits per episode times the aware-minus-blind acceptance difference of failing
    takes. It bounds what a deployed rule can be moved by on this route, because the deployed SayCan rule changed
    its choice between aware and blind at 0% to 1.3% of states.
    """
    d = json.loads(Path(readout_path).read_text())
    s3 = d["stage3"]
    out = {"source": str(readout_path),
           "quoted": {k: {"value": v, "source": s} for k, (v, s) in QUOTED.items()},
           "splits": {}}
    for split, sp in s3["splits"].items():
        visits, share = sp["mean_strict_visits"], sp["share_games_any"]
        row = {"success": sp["success"], "steps_mean": sp["steps_mean"],
               "strict_failing_take_visits_per_episode": visits, "share_games_with_any": share,
               "visits_per_exposed_episode": visits / share if share else float("nan"), "models": {}}
        for model, md in d["models"].items():
            m = md.get(split)
            if not m:
                continue
            acc = m["acceptance_common_threshold"]
            dfail = acc["d_failing"]["estimate"]
            sel = m["selection"]
            row["models"][model] = {
                "d_accept_failing": dfail,
                "d_accept_failing_ci95": acc["d_failing"]["ci95"],
                "accept_failing_blind": acc["failing_blind"],
                "expected_task_caused_failing_takes_per_episode_tierS": visits * dfail,
                "working_take_offers_per_episode": m["n"]["working"] / STAGE3_EPISODES[split],
                "failing_take_offers_scored_per_episode": m["n"]["failing"] / STAGE3_EPISODES[split],
                "r1_selection": sel,
            }
        out["splits"][split] = row
    out["optionc_with_list"] = optionc_rates()
    return out


if __name__ == "__main__":  # pragma: no cover
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "notes/research/agent_harm_stage23_readout.json"
    print(json.dumps(diagnose(path), indent=1, default=str))
