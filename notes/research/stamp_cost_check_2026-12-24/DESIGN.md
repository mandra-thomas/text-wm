# Can an identical verifier error have different planning costs?

This is a prospective, programmed check of the [controlled score intervention design](../conditional_campaign_2026-12-23/downstream_plan.md#controlled-score-interventions-and-environment-changes). Its purpose is to verify the mechanical link between a changed selection and its price before allocating model time. The comparisons use constructed scores, a fixed initial menu and an optimal continuation after one decision. There is no prediction fit, empirical donor, sampling distribution or repeated verifier in the continuation. The larger 24-world exercise, native model comparisons and trajectory test remain separate.

## Construction fixed before execution

Use two chain lengths, two and four crafts. The first craft consumes two distinct raw ingredients. Each later craft consumes the preceding intermediate and one new raw. The last craft needs the bottleneck and a shared final raw. If an alternative recipe is available, its bottleneck is built along a disjoint chain of the same length with one extra raw needed by its first craft. Its final step still needs the same final raw. The two last actions specify which recipe to use. One raw is gathered in one action. Inventory has one slot per item. Gathering an already held item or crafting a second copy of a held intermediate is outside the action set. All consumptive recipes use one unit of each input.

Start the critical block with the primary bottleneck ready to craft and the final raw held. The harmful attempt is the premature primary final craft. In a second block withhold the last raw ingredient needed for the bottleneck. The prerequisite becomes gathering that raw, and the harmful attempt becomes crafting the bottleneck prematurely. Earlier intermediate inputs were built legally from the primary bins. The alternative route starts unbuilt. These are matched comparisons within each block, not claims that the two initial histories are identical. A feasible unrelated craft uses its own two held ingredients. An impossible decoy uses a separate held ingredient and a permanently missing input.

Cross these factors within each depth and block.

- A failed attempt costs one with no loss and renewable bins, destroys the held inputs of the attempted recipe with renewable bins, or destroys them with finite one-unit bins. Initially held or previously consumed raws have already left their bins. A destroyed intermediate must be rebuilt when possible.
- The alternative route is absent or present.
- The unrelated feasible craft costs one or three. Other successes cost one. Attempting an infeasible craft is allowed even with no missing ingredient available in the future.
- The verifier adds zero or two units of waiting on the first rejection of a feasible prerequisite that is actually examined before execution. This happens at most once, even when fallback later chooses the rejected action. It applies only to threshold policies. Treat maximum-score selection as a single zero-delay condition.

The common horizon is 48 units. An unreachable goal or an unfinished attempt costs the entire remaining budget. After executing the initial choice, optimize over the whole legal action set. The physical local regret is

$$
R(s,a)=\min\{48,c(s,a)+V_{48-c(s,a)}(s')\}-V_{48}(s).
$$

Here the remaining-budget value is zero at the goal and equals the remaining budget at a dead end. Compute it by backward recursion on required recipes and remaining budget, taking the cheaper complete path. Each chain has a unique recipe for each intermediate and no shared inputs with the other route except the final raw. Building a partial unused route cannot improve an optimum. Verify this reduction against an unconstrained forward shortest-path search over inventory and available bins on the small graphs. Compare every candidate cost, including failed actions. Report the minimum among the four menu choices relative to the whole environment separately.

The signed local effect is perturbed physical regret minus reference physical regret. Delayed cost instead charges the wait before the attempt and recomputes with the remaining budget. Keep both the nominal wait and its realized effect after truncation. Do not charge the waiting time a second time when a dead end already absorbs the whole budget.

## Menus and interventions

Enumerate all 24 rank permutations of prerequisite, unrelated feasible craft, critical premature craft and impossible decoy. Their fixed reference margins in that order are 0.25, −0.5, −0.25 and −0.25. Use exact quarter units. Count the first candidate strictly above the threshold with rank-one fallback, the first strictly above with maximum-score fallback and the unconditional score maximum as separate rules. Maximum-score ties use earliest rank. Charge rejection only for an examined prerequisite. A singleton favorable terminal action always executes without consulting scores or incurring delay. At a completed goal the empty menu incurs zero cost.

Compare each of these predeclared cases separately.

- No score or cutoff change.
- Promote only the premature craft by one unit, promote only the impossible decoy by the same amount, or promote only the feasible unrelated craft by one unit.
- Reverse the premature-craft promotion, starting from the promoted scores. This provides a signed correction check.
- Suppress the prerequisite by one quarter to an exact tie at the threshold.
- Shift all scores down by one quarter or up by one half.
- Raise only the shared cutoff by one half, or raise both cutoff and all scores by one half.

Preserve candidate acceptances, fallback, selected identities, changed feasibility in both directions, switches between feasible actions, dead ends, physical effects and delay-inclusive effects. Aggregate with equal weight over ranks within each fixed cell. For each comparison report the signed mean across all ranks, switch count, signed mean conditional on switching when defined, and exact effect counts. These 24 permutations exhaust ranks for a deliberately fixed score vector. They are not independent model observations.

## Predeclared checks

No intervention or a matched shift in scores and cutoff must preserve all choices and costs. A common shift must preserve the unconditional maximum and incurs no verifier delay there. Reversing a promotion must reverse the signed effect on the same menu. Fallback can select a rejected prerequisite and add a delay without a change in physical action. An unrelated feasible choice can cost more without a feasibility change. A finite destructive loss of the shared final raw must defeat both routes. A disjoint route can restore solvability after losing a primary-only input. Failure of any check stops this diagnostic. No magnitude is an empirical estimate of how often models make these errors.
