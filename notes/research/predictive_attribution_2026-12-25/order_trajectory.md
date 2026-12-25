# Ordering, trajectory accounting and first-divergence support

Independent CPU audit, 25 December 2026. Exploratory analysis of released data. Across all four models, the available interactive scores leave the sign of the objective-by-order interaction unresolved. The direction of one first-action intervention is already constrained by the archived choices and crafting rules. For Qwen3-8B, forcing the objective's first different action and then continuing with omission must save at least 0.93 interactions on average on these 180 games, conditional on the recorded deterministic score cache. This result depends on the reference. The corresponding comparison against neutral exploration has both signs in its range.

## Overlap and new quantities

The earlier fixed-menu publication at ed64b15e estimates how order changes the effect of replacing a rejected menu's default action. The ordering intervention changes the entire proposal order with first-proposal fallback. These contrasts can have opposite signs. The earlier 60-game simulator exercise compared the two proposers without a verifier. Independent execution of the archived simulator checks reproduced 16.9333 versus 5.7167 interactions, a paired saving of 11.2167 with 95% limits 10.6167 to 11.8167, and 60 completions in each arm. Its symbolic check reproduced 491 nonterminal states and 1,776 legal transitions across five shapes.

I independently replayed all 9,360 DS-CL trajectories across the four models with a symbolic simulator. Its state is the set of incomplete target-chain actions and the failures since the last success. A gather or a craft whose inputs are complete removes one unfinished action and clears every exclusion. Failure excludes that action until a success. The opening candidate order maps action names to craft and raw-input tiers. I checked every subsequent proposal list, feasibility vector, chosen action, transition, completion and path length against the original trace. Every tested threshold choice was recomputed from rounded scores with strict passage and first-proposal fallback. The earlier policy interaction of first passing versus maximum score addresses a different intervention. The replay also bounds prerequisite-first episode costs and separates failed goal attempts from failed intermediate actions.

## Reused fixed menus

The 81 released games include 552 five-choice menus. For each order I recomputed the shown-objective penalty from the two paired game costs in the frozen projection, checked the stored signed difference, and checked invariance of rejection across native, prerequisite-first and uniform order. The interaction subtracts the prerequisite-first penalty from the native penalty. The last column instead subtracts the uniform-order fallback effect from its native counterpart. Units are excess interactions per menu, weighting each game equally.

| Model | Reference | Native | Prerequisite | Uniform | Order interaction, pointwise 95% limits | Fallback interaction |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-9B | Omitted | 0.0220 | −0.0227 | 0.0003 | 0.0447 [0.0016, 0.0889] | −0.0208 |
| Qwen3.5-9B | Neutral | 0.0512 | −0.0232 | 0.0163 | 0.0744 [0.0305, 0.1188] | −0.0184 |
| Gemma-4-31B | Omitted | 0.0039 | −0.0068 | −0.0002 | 0.0106 [−0.0039, 0.0260] | 0 |
| Gemma-4-31B | Neutral | −0.0046 | −0.0113 | −0.0017 | 0.0067 [−0.0062, 0.0203] | 0 |

These 20,000 whole-game bootstrap draws hold the cutoffs fixed. A separate Qwen omission calibration refit spans −0.0051 to 0.1029. There is no refit for the new neutral comparison here. The earlier order-by-fallback publication used a different 4,000-draw bootstrap. The point estimate for its primary interaction reproduces to rounding. Its directional hypothesis failed. No new order calculation tests covariance.

## Executed costs

Every analyzed structured-proposer episode completed. Each successful action removed one indispensable step and every failure left physical distance unchanged. Hence all excess interactions here are failures. The four failure columns below add exactly to the total difference in interactions over 180 games. Each cell is the objective total less the named reference total. A failed attempt to craft the final item is a premature goal attempt. Other failures are premature intermediate crafts. The last two columns split the same total by time and also sum to it.

| Model | Reference | Goal fallback | Intermediate fallback | Goal accepted | Intermediate accepted | Total | First different action | Later |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | Omitted | 372 | 246 | −141 | 5 | 482 | 165 | 317 |
| Qwen3.5-9B | Neutral | 388 | 253 | −130 | 6 | 517 | 155 | 362 |
| Qwen3-8B | Omitted | −190 | −248 | 24 | 51 | −363 | −94 | −269 |
| Qwen3-8B | Neutral | 29 | 94 | 29 | 30 | 182 | 19 | 163 |
| Gemma-4-31B | Omitted | 0 | 0 | −43 | 59 | 16 | 41 | −25 |
| Gemma-4-31B | Neutral | 0 | 0 | −44 | 61 | 17 | 35 | −18 |
| Mistral-7B | Omitted | −107 | −48 | 102 | 13 | −40 | −64 | 24 |
| Mistral-7B | Neutral | −125 | −73 | 110 | 61 | −27 | −48 | 21 |

Qwen3.5-9B rejected an additional 11.94 useful candidates and 4.46 entire menus per episode relative to omission, or 11.07 and 4.48 relative to neutral. Those opportunities overlap the failure categories and can recur along changed paths. They cannot be added again to the interaction count. The 317 later extra failures against omission include the effects of changed histories and changed verifier responses. Their split cannot be identified by subtracting immediate regret alone.

For any path with unit action costs and shortest remaining completion distance, the capped cost can be recovered as

$$
J=V^*(s_0)+\sum_{t<T}\big[1+V^*(s_{t+1})-V^*(s_t)\big]-V^*(s_T)+(J-T).
$$

For a run stopped early and charged the full budget, the final padding is the unspent portion of that charge. The residual distance term applies even if the path failed. The separate learned-proposer experiment has censored runs and failed its original utility gate. Its objective effect remains not assessable. It does not enter the table.

## Counterfactual support

Each bound uses the recorded native scores only at the exact game, prompt line and complete prefix. The simulator is deterministic so this prefix also fixes the observations. Scoring uses one action at a time without proposal order in its prompt. The reordering intervention assumes the same rounded scores at the same history. At missing scores, enumerate every currently legal proposer choice, continue to enforce known scores where present, and use a memoized physical recursion when the prefix has no recorded descendants. Each additional unknown vector may permit any candidate under first-passing selection. These are conservative ranges conditional on the cache and transition rules. No claim is made that a particular neural network realizes either endpoint. Keep all games, assigning zero forced-action effect to identical paths.

The first two counterfactual columns change only the first divergent action under a common continuation, from the reference action to the objective action. The last column gives the native penalty less the unknown prerequisite-first penalty. Every range is in mean interactions per game. These are bounds on missing outcomes, distinct from uncertainty across games.

| Model | Reference | Complete mixed pairs among divergent games | Reference continuation | Objective continuation | Order interaction |
|---|---|---:|---:|---:|---:|
| Qwen3.5-9B | Omitted | 13 / 177 | [−1.12, 5.01] | [0.30, 4.08] | [−2.37, 6.68] |
| Qwen3.5-9B | Neutral | 3 / 174 | [−1.44, 7.19] | [−0.24, 4.07] | [−2.16, 7.09] |
| Qwen3-8B | Omitted | 11 / 167 | [−4.31, −0.93] | [−3.37, 3.51] | [−6.95, 3.08] |
| Qwen3-8B | Neutral | 6 / 157 | [−2.98, 3.16] | [−1.57, 3.60] | [−4.12, 5.79] |
| Gemma-4-31B | Omitted | 63 / 121 | [−0.02, 0.92] | [−1.07, 0.32] | [−4.17, 4.19] |
| Gemma-4-31B | Neutral | 17 / 105 | [−0.27, 3.20] | [−1.44, 0.44] | [−4.16, 4.78] |
| Mistral-7B | Omitted | 9 / 163 | [−2.06, 1.21] | [−4.14, 2.35] | [−5.31, 4.95] |
| Mistral-7B | Neutral | 4 / 168 | [−3.04, 3.57] | [−3.95, 2.46] | [−5.28, 5.09] |

For the Qwen3-8B omission comparison the upper endpoint under reference continuation has pointwise bootstrap limits −1.41 to −0.45. For Qwen3.5-9B omission the lower endpoint under objective continuation has limits −0.13 to 0.72. The latter sample-level sign is fragile to game resampling. Each endpoint has an exploratory 4,000-draw percentile interval within the six original depth-by-observation strata. These selected observations carry no familywise or fresh confirmation claim.

The no-verifier interactive control on the same 180 released game shapes costs 16.60 interactions in native order, 9.21 in expectation under a fresh uniform permutation per menu, and 5.66 in prerequisite-first order. The last equals the oracle optimum. In every reachable state, a deepest outstanding item is feasible, so prerequisite-first fallback cannot fail. A threshold policy can still skip all earlier useful options and accept an infeasible one. A direct intervention can estimate how often that happens and how much it costs. The generator guarantees success under all available ordered policies, so this endpoint has no discriminatory power. The no-verifier optimum also precludes positive additional verifier savings under prerequisite-first. An informative external test needs a proposer where visible priority alone cannot already solve every game optimally.

The continuation-by-action interaction has both signs in its available ranges for every model and reference here. Additional eligible scores could resolve it. See the [aggregate results](order_reach.json), [replay implementation](order_reach.py) and [reproduction instructions](README.md).
