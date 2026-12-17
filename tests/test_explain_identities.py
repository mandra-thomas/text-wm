"""Unit checks for notes/research/DS/explanatory/framework.md.

The five required identities are ranking reversal, acceptance-set crossing,
first-crossing, the occupation form of the performance difference, and the
regret decomposition. Later tests lock the bound and the illustrations.
"""

from __future__ import annotations

import math


def finite_above(score: float, tau: float) -> bool:
    return math.isfinite(score) and score > tau


def acceptance_set(scores: list[float], tau: float) -> set[int]:
    return {i for i, score in enumerate(scores) if finite_above(score, tau)}


def rank1(ranks: list[int]) -> int:
    return min(range(len(ranks)), key=lambda i: ranks[i])


def first_crossing(scores: list[float], tau: float, ranks: list[int]) -> int:
    accepted = acceptance_set(scores, tau)
    if not accepted:
        return rank1(ranks)
    return min(accepted, key=lambda i: ranks[i])


def argmax_policy(scores: list[float], ranks: list[int]) -> int:
    def key(i: int) -> tuple[float, int]:
        score = scores[i]
        return (score if math.isfinite(score) else -math.inf, -ranks[i])

    return max(range(len(scores)), key=key)


def vg10(scores, tau, ranks, useful, regret) -> int:
    accepted = acceptance_set(scores, tau)
    if not accepted:
        return argmax_policy(scores, ranks)
    return min(accepted, key=lambda i: (-int(useful[i]), regret[i], ranks[i]))


def beats(i: int, j: int, scores: list[float], ranks: list[int]) -> bool:
    if scores[i] != scores[j]:
        return scores[i] > scores[j]
    return ranks[i] < ranks[j]


def pairwise_change_predicted(i: int, j: int, scores, delta, ranks) -> bool:
    """i currently beats j. True iff the perturbed pairwise winner is j."""
    margin = scores[i] - scores[j]
    assert margin > 0 or (margin == 0 and ranks[i] < ranks[j])
    excess = delta[j] - delta[i]
    return excess > margin or (excess == margin and ranks[j] < ranks[i])


def regret_of(ctg_before: float, ctg_after: float) -> float:
    return max(0.0, (1.0 + ctg_after) - ctg_before)


def is_useful(works: bool, ctg_before: float, ctg_after: float) -> bool:
    return bool(works and ctg_after < ctg_before)


def remaining(ctg_after: float) -> float:
    return 1.0 + ctg_after


def interaction_regret(r_aware: float, r_first: float, r_second: float, r_union: float) -> float:
    return (r_aware - r_union) - (r_aware - r_first) - (r_aware - r_second)


def first_crossing_changes(accepted: set[int], accepted_other: set[int], ranks: list[int]) -> bool:
    """Exact condition: chosen pv index differs."""
    fallback = rank1(ranks)

    def chosen(accepted_set: set[int]) -> int:
        if not accepted_set:
            return fallback
        return min(accepted_set, key=lambda i: ranks[i])

    if accepted and accepted_other:
        return chosen(accepted) != chosen(accepted_other)
    if (not accepted) and (not accepted_other):
        return False
    nonempty = accepted or accepted_other
    return chosen(nonempty) != fallback


END = None


def rollout(policy, trans, cost, start):
    state = start
    total = 0
    visits: dict = {}
    for _ in range(30):
        if state is END:
            return total, visits
        action = policy[state]
        visits[state] = visits.get(state, 0) + 1
        total += cost[state][action]
        state = trans[state][action]
    raise AssertionError("rollout did not terminate")


def value(policy, state, trans, cost, memo):
    if state is END:
        return 0
    if state in memo:
        return memo[state]
    action = policy[state]
    memo[state] = cost[state][action] + value(policy, trans[state][action], trans, cost, memo)
    return memo[state]


def occupation_split(states, rho_b, rho_pi, c_b, c_pi):
    local = 0.0
    occupancy = 0.0
    for state in states:
        local += rho_b.get(state, 0) * (c_pi[state] - c_b[state])
        occupancy += (rho_pi.get(state, 0) - rho_b.get(state, 0)) * c_pi[state]
    return local, occupancy


def test_regret_and_useful_match_the_environment_definition():
    assert regret_of(3, 2) == 0
    assert is_useful(True, 3, 2)
    assert regret_of(3, 3) == 1
    assert not is_useful(True, 3, 3)
    assert regret_of(3, 3) == 1 and not is_useful(False, 3, 3)
    assert regret_of(3, 5) == 3
    assert not is_useful(True, 3, 5)


def test_ranking_reversal_iff_including_ties():
    scores_grid = (-2, -1, 0, 1, 2)
    delta_grid = (-2, -1, 0, 1, 2)
    for ranks in ([1, 2], [2, 1]):
        for li in scores_grid:
            for lj in scores_grid:
                scores = [li, lj]
                if not beats(0, 1, scores, ranks):
                    continue
                for di in delta_grid:
                    for dj in delta_grid:
                        delta = [di, dj]
                        predicted = pairwise_change_predicted(0, 1, scores, delta, ranks)
                        perturbed = [li + di, lj + dj]
                        actual = not beats(0, 1, perturbed, ranks)
                        assert predicted is actual


def test_ranking_reversal_tie_equals_margin_and_uses_rank():
    # Strict leader with the later rank. Perturbation exactly equal to the
    # margin ties the scores, and the earlier rank takes the tie.
    scores = [5, 3]
    ranks = [2, 1]
    delta = [-1, 1]  # excess = 2, margin = 2
    assert beats(0, 1, scores, ranks)
    assert pairwise_change_predicted(0, 1, scores, delta, ranks)
    assert argmax_policy([4, 4], ranks) == 1
    # Same excess with the leader already earlier: the tie stays with the leader.
    ranks_keep = [1, 2]
    assert not pairwise_change_predicted(0, 1, scores, delta, ranks_keep)
    assert argmax_policy([4, 4], ranks_keep) == 0
    # Zero margin: only a strictly positive excess for the loser changes the winner.
    tied = [4, 4]
    assert beats(0, 1, tied, ranks_keep)
    assert not pairwise_change_predicted(0, 1, tied, [0, 0], ranks_keep)
    assert pairwise_change_predicted(0, 1, tied, [0, 1], ranks_keep)


def test_argmax_changes_iff_some_rival_wins_the_pairwise_test():
    scores = [4, 4, 1]
    ranks = [2, 1, 3]
    winner = argmax_policy(scores, ranks)
    assert winner == 1
    delta = [1, 0, 0]
    perturbed = [scores[k] + delta[k] for k in range(3)]
    rival_flips = [
        pairwise_change_predicted(winner, j, scores, delta, ranks)
        for j in range(3)
        if j != winner
    ]
    assert any(rival_flips)
    assert argmax_policy(perturbed, ranks) != winner
    # A within-margin perturbation of the current loser leaves the winner.
    small = [0, 0, 1]
    assert not any(
        pairwise_change_predicted(winner, j, scores, small, ranks) for j in range(3) if j != winner
    )
    held = [scores[k] + small[k] for k in range(3)]
    assert argmax_policy(held, ranks) == winner


def test_acceptance_changes_exactly_on_threshold_crossings():
    scores_grid = (-1.0, 0.0, 1.0, 2.0, float("inf"), float("nan"))
    taus = (-0.5, 0.0, 0.5)
    n = 3
    # Spot-check the identity on a product of small grids, including a moving tau.
    for a0 in scores_grid:
        for a1 in (0.0, 1.0, float("inf")):
            for tau in taus:
                for tau_other in taus:
                    left = [a0, a1, -1.0]
                    right = [a0, 0.0 if a1 == 1.0 else 1.0, 2.0]
                    accepted = acceptance_set(left, tau)
                    other = acceptance_set(right, tau_other)
                    symmetric = accepted.symmetric_difference(other)
                    flipped = {
                        i
                        for i in range(n)
                        if finite_above(left[i], tau) != finite_above(right[i], tau_other)
                    }
                    assert symmetric == flipped
    # +inf is above every finite tau and is still excluded.
    assert acceptance_set([float("inf")], 0.0) == set()
    assert 0 not in acceptance_set([0.0], 0.0)


def test_band_around_tau_is_not_the_acceptance_set_or_the_crossing_set():
    tau = 0.0
    before = [0.1, 2.0, -0.1]
    after = [0.1, -2.0, 0.2]
    accepted = acceptance_set(before, tau)
    other = acceptance_set(after, tau)
    crossed = accepted.symmetric_difference(other)
    band = {i for i, score in enumerate(before) if abs(score - tau) <= 0.5}
    assert accepted == {0, 1}
    assert crossed == {1, 2}
    assert band == {0, 2}
    assert band != accepted
    assert band != crossed
    # Index 0 is in the band and does not cross. Index 1 crosses by 4 and is outside the band.
    assert 0 in band and 0 not in crossed
    assert 1 in crossed and 1 not in band


def test_first_crossing_changes_only_under_the_exact_condition():
    score_grid = (-1.0, 0.0, 1.0, 2.0)
    taus = (-0.5, 0.0, 0.5)
    ranks = [1, 2, 3]
    for s0 in score_grid:
        for s1 in score_grid:
            for s2 in score_grid:
                for tau in taus:
                    for t0 in score_grid:
                        for t1 in ( -1.0, 0.0, 1.0):
                            for tau_other in taus:
                                left = [s0, s1, s2]
                                right = [t0, t1, 0.0]
                                accepted = acceptance_set(left, tau)
                                other = acceptance_set(right, tau_other)
                                changed = first_crossing(left, tau, ranks) != first_crossing(
                                    right, tau_other, ranks
                                )
                                assert changed is first_crossing_changes(accepted, other, ranks)
    # Non-finite rank 1 is not accepted; the finite later score is the first crossing.
    assert first_crossing([float("inf"), 1.0], 0.0, [1, 2]) == 1
    # Nothing accepted, including NaN: fallback is rank 1.
    assert first_crossing([float("nan"), -1.0], 0.0, [1, 2]) == 0
    # One side empty, the other side's first acceptance already rank 1: the index stays.
    assert first_crossing([1.0, 2.0], 0.0, [1, 2]) == first_crossing([-1.0, -1.0], 0.0, [1, 2])
    # One side empty, the other side's first acceptance is not rank 1: the index moves.
    assert first_crossing([-1.0, 1.0], 0.0, [1, 2]) != first_crossing([-1.0, -1.0], 0.0, [1, 2])


def test_vg10_key_and_empty_branch():
    scores = [0.2, 3.0, 3.0]
    tau = 0.0
    ranks = [1, 2, 3]
    # useful=1 at a later rank beats an earlier non-useful score, even if that
    # non-useful candidate has smaller regret.
    useful = [0, 0, 1]
    regret = [0.0, 0.0, 0.4]
    assert acceptance_set(scores, tau) == {0, 1, 2}
    assert vg10(scores, tau, ranks, useful, regret) == 2
    # Among useful candidates, lower regret wins, then earlier rank.
    useful_tie = [1, 1, 0]
    regret_tie = [1.0, 0.2, 0.0]
    assert vg10(scores, tau, ranks, useful_tie, regret_tie) == 1
    # Empty acceptance falls through to argmax, which here is not rank 1.
    below = [-2.0, -0.5, -0.25]
    assert acceptance_set(below, tau) == set()
    assert vg10(below, tau, ranks, useful, regret) == 2
    assert first_crossing(below, tau, ranks) == 0


def test_performance_difference_writes_the_occupancy_term():
    # Feasible detour: every action costs one step and zero fails.
    # Baseline finishes immediately. The other policy visits an extra state.
    trans = {"s": {0: END, 1: "t"}, "t": {0: END, 1: END}}
    step_cost = {"s": {0: 1, 1: 1}, "t": {0: 1, 1: 1}}
    fail_cost = {"s": {0: 0, 1: 0}, "t": {0: 0, 1: 0}}
    baseline = {"s": 0, "t": 0}
    other = {"s": 1, "t": 0}
    g_b, rho_b = rollout(baseline, trans, step_cost, "s")
    g_pi, rho_pi = rollout(other, trans, step_cost, "s")
    assert (g_b, g_pi) == (1, 2)
    assert rho_b == {"s": 1}
    assert rho_pi == {"s": 1, "t": 1}
    c_b = {"s": step_cost["s"][baseline["s"]], "t": step_cost["t"][baseline["t"]]}
    c_pi = {"s": step_cost["s"][other["s"]], "t": step_cost["t"][other["t"]]}
    local, occupancy = occupation_split(["s", "t"], rho_b, rho_pi, c_b, c_pi)
    assert local == 0
    assert occupancy == 1
    assert local + occupancy == g_pi - g_b
    # Immediate step-cost gaps do not recover the length difference.
    assert local != g_pi - g_b
    fail_b, _ = rollout(baseline, trans, fail_cost, "s")
    fail_pi, _ = rollout(other, trans, fail_cost, "s")
    assert fail_pi - fail_b == 0
    assert fail_pi - fail_b != g_pi - g_b

    # Advantage form on the same trajectory: telescoping equals the length gap.
    v_memo: dict = {}
    advantage_sum = 0
    state = "s"
    while state is not END:
        action = other[state]
        successor = trans[state][action]
        q = step_cost[state][action] + value(baseline, successor, trans, step_cost, v_memo)
        advantage_sum += q - value(baseline, state, trans, step_cost, v_memo)
        state = successor
    assert advantage_sum == g_pi - value(baseline, "s", trans, step_cost, v_memo)
    assert value(baseline, "s", trans, step_cost, v_memo) == g_b


def test_equal_occupancy_is_sufficient_and_not_necessary():
    # Two length-2 paths on disjoint intermediate states. Step costs match.
    # Visit counts differ and the occupancy-difference term sums to zero.
    trans = {"s": {0: "u", 1: "t"}, "u": {0: END}, "t": {0: END}}
    cost = {"s": {0: 1, 1: 1}, "u": {0: 1}, "t": {0: 1}}
    baseline = {"s": 0, "u": 0, "t": 0}
    other = {"s": 1, "u": 0, "t": 0}
    g_b, rho_b = rollout(baseline, trans, cost, "s")
    g_pi, rho_pi = rollout(other, trans, cost, "s")
    assert g_b == g_pi == 2
    assert rho_b != rho_pi
    c_b = {s: cost[s][baseline[s]] for s in ("s", "u", "t")}
    c_pi = {s: cost[s][other[s]] for s in ("s", "u", "t")}
    local, occupancy = occupation_split(["s", "u", "t"], rho_b, rho_pi, c_b, c_pi)
    assert occupancy == 0
    assert local + occupancy == g_pi - g_b

    # Fixed trajectory: the log forces the same visits and does not step.
    rho = {"s1": 1, "s2": 1}
    c_b = {"s1": 0, "s2": 1}
    c_pi = {"s1": 1, "s2": 1}
    local, occupancy = occupation_split(["s1", "s2"], rho, rho, c_b, c_pi)
    assert occupancy == 0
    assert local == 1
    assert local + occupancy == sum(c_pi[s] - c_b[s] for s in rho)


def test_regret_decomposition_splits_harm_benefit_and_zero():
    # (action_b, action_pi, regret_b, regret_pi)
    rows = [
        (0, 0, 1, 1),  # unchanged
        (0, 1, 0, 2),  # harmful reversal
        (1, 0, 3, 1),  # beneficial reversal
        (0, 2, 4, 4),  # reversal with equal regret
    ]
    harm = benefit = zero = 0.0
    for action_b, action_pi, regret_b, regret_pi in rows:
        gap = regret_pi - regret_b
        if action_b == action_pi:
            assert gap == 0
        if action_pi != action_b and gap > 0:
            harm += gap
        elif action_pi != action_b and gap < 0:
            benefit += gap
        else:
            zero += gap
    net = sum(regret_pi - regret_b for _, _, regret_b, regret_pi in rows)
    assert zero == 0
    assert harm == 2
    assert benefit == -2
    assert net == harm + benefit + zero
    # Unchanged states are inside the zero set, and the net does not need them written out.
    assert net == harm + benefit


def test_interaction_regret_is_the_four_term_remainder():
    assert interaction_regret(5, 3, 4, 1) == (3 + 4 - 5 - 1)
    assert interaction_regret(5, 3, 4, 1) != 0
    assert interaction_regret(5, 2, 3, 0) == 0


def test_half_gap_bound_is_sufficient_and_strict():
    scores = [10, 6, 0]
    ranks = [1, 2, 3]
    gap = 4
    within = [1, -1, 1]
    assert all(abs(d) < gap / 2 for d in within)
    held = [scores[k] + within[k] for k in range(3)]
    assert argmax_policy(held, ranks) == 0
    # Size exactly g/2 can tie, and the earlier rank of the runner-up then wins.
    boundary = [-2, 2, 0]
    tied = [scores[k] + boundary[k] for k in range(3)]
    assert argmax_policy(tied, [2, 1, 3]) == 1
    # A shift larger than g/2 on every coordinate can leave the leader in place.
    large = [5, 5, 5]
    assert any(abs(d) > gap / 2 for d in large)
    shifted = [scores[k] + large[k] for k in range(3)]
    assert argmax_policy(shifted, ranks) == 0


def test_suppressing_a_useful_action_raises_remaining_cost():
    ctg = 4
    # Useful baseline: one step of progress. Replacement does not cut ctg.
    c_useful = remaining(ctg - 1)
    c_stuck = remaining(ctg)
    assert is_useful(True, ctg, ctg - 1)
    assert c_useful < 1 + ctg <= c_stuck
    assert c_stuck > c_useful
    # Sufficient, not necessary: neither action is useful, and C still rises.
    c_worse = remaining(ctg + 2)
    assert not is_useful(True, ctg, ctg)
    assert c_worse > c_stuck
    # pv can execute the non-progress action while a cheaper feasible candidate
    # is accepted later. The rise does not require that candidate's absence.
    scores = [1.0, 2.0]
    ranks = [1, 2]
    tau = 0.0
    assert first_crossing(scores, tau, ranks) == 0
    assert acceptance_set(scores, tau) == {0, 1}
    assert remaining(ctg) > remaining(ctg - 1)


def test_feasibility_only_replacement_can_lower_or_raise_steps():
    ctg = 3
    # Rejected action works and does not cut ctg. Replacement makes progress.
    assert is_useful(False, ctg, ctg) is False
    assert is_useful(True, ctg, ctg) is False
    c_detour = remaining(ctg)
    c_progress = remaining(ctg - 1)
    assert is_useful(True, ctg, ctg - 1)
    assert c_progress < c_detour
    # Shared suffix of ctg optimal steps after the detour, versus ctg-1 after progress.
    # Both policies pay their one-step C in step-counts when the suffix is optimal:
    # detour burns 1 and still has ctg left; progress has ctg-1 left.
    steps_detour = 1 + ctg
    steps_progress = 1 + (ctg - 1)
    assert steps_progress == steps_detour - 1
    # A longer successor occupancy can exceed the one-step saving.
    extra_visits = 5
    assert (steps_progress + extra_visits) > steps_detour


def test_empty_pv_acceptance_adds_one_failure_and_does_not_fix_the_next():
    ranks = [1, 2]
    tau = 0.0
    empty_scores = [-1.0, -0.5]
    assert acceptance_set(empty_scores, tau) == set()
    assert first_crossing(empty_scores, tau, ranks) == 0

    def episode(score_rows, works_rows):
        fails = 0
        steps = 0
        for scores, works in zip(score_rows, works_rows):
            choice = first_crossing(scores, tau, ranks)
            steps += 1
            if not works[choice]:
                fails += 1
            else:
                return steps, fails
        return steps, fails

    # Rank 1 fails once, then the next scores accept a working action.
    recovered_steps, recovered_fails = episode(
        [empty_scores, [2.0, -1.0]],
        [[False, False], [True, False]],
    )
    assert (recovered_steps, recovered_fails) == (2, 1)
    # The same first fallback followed by another empty acceptance fails again.
    repeated_steps, repeated_fails = episode(
        [empty_scores, empty_scores],
        [[False, True], [False, True]],
    )
    assert (repeated_steps, repeated_fails) == (2, 2)


def test_margin_to_tau_is_not_the_decision_margin_or_the_estimand():
    def class_margin(scores, works):
        working = [score for score, ok in zip(scores, works) if ok]
        failing = [score for score, ok in zip(scores, works) if not ok]
        return sum(working) / len(working) - sum(failing) / len(failing)

    # Large feasibility separation, zero margin between the tied leaders.
    scores = [5.0, 5.0, -5.0]
    works = [True, True, False]
    ranks = [1, 2, 3]
    assert class_margin(scores, works) == 10
    assert scores[0] - scores[1] == 0
    assert argmax_policy(scores, ranks) == 0
    # Positive class margin with an empty acceptance set: pv executes rank 1.
    below = [-1.0, -3.0]
    assert class_margin(below, [True, False]) == 2
    assert acceptance_set(below, 0.0) == set()
    assert first_crossing(below, 0.0, [1, 2]) == 0
    # Same class margin, different executed fail bit and regret.
    # pv at tau=0 takes rank 1 in both states.
    left = ([3.0, 0.0], [False, True], [1.0, 0.0])
    right = ([0.1, 3.1], [True, False], [0.0, 1.0])
    assert class_margin(left[0], left[1]) == class_margin(right[0], right[1])
    assert first_crossing(left[0], 0.0, [1, 2]) == 0
    assert first_crossing(right[0], 0.0, [1, 2]) == 0
    assert left[1][0] != right[1][0]
    assert left[2][0] != right[2][0]
