# What changes when Qwen3.5-9B rejects every action?

The intervention keeps the original first passing action whenever any action clears the cutoff. After total rejection it chooses the highest score, breaking ties by proposal order, in place of the first proposal. An independent replay reproduced each game’s stopping point and physical cost bounds, all first divergence counts and all reported paired bootstrap endpoints. Scores for unseen histories remain unavailable.

## Findings

1. **The differential saving is positive across the entire feasible range for the 180 games.** The mean cost with the objective shown falls from 11.478 to 7.150–8.500 interactions. With the objective omitted it falls from 8.800 to 7.261–8.322. The original shown minus omitted difference is 2.678. After changing fallback, the difference can be anywhere from −1.172 to 1.239. The direction of the residual difference is unresolved. The sample lower bound of 1.439 on attenuation has a bootstrap interval of 0.956–1.911. The sample bound alone gives no population guarantee.

2. **Most of the differential saving is necessarily downstream in this sample.** All first changes are known. The original action failed at every change, and both rules reached total rejection with the same prior history. The alternative succeeded at 120 of 180 changes with the objective shown and 72 of 88 changes with it omitted. The remaining 92 omitted games did not change. This gives an immediate contribution of 48 failures avoided across 180 games, versus at least 211 additional failures avoided later, in the shown minus omitted comparison. The first changed action coincided with the game's opening action in only 88 shown and 9 omitted games, with 48 and 9 immediate successes respectively. Even when both first changed actions failed, the two histories and the proposer's exclusion sets differed. The downstream contribution includes subsequent decisions under the changed policy and changed state visitation. It cannot identify a separately randomized mechanism.

3. **Incomplete histories severely distort comparisons of recovery and repeated rejection.** Of the 180 games, 145 shown and 120 omitted alternative trajectories are fully cached, with 26 games incomplete in both arms. The omitted arm has only 28 complete trajectories among its 88 changed games. In 48 games its record stops immediately after the change. After an unsuccessful alternative at that point the next action succeeds in 60 of 60 shown cases and 2 of only 3 observed omitted cases. With 13 omitted next actions unknown, the omitted count can range from 2 to 15 of 16. Under original fallback, the corresponding counts are 50 of 180 and 36 of 88. These are differently selected failures, even where fully observed.

   A bound on total later rejections is available without imputing scores. Across the games with changed actions, the shown arm has 926 later total rejections under the original policy and 332–598 under the alternative. Of those events, 732 originally and 76–319 under the alternative lead to failed actions. Omitted totals are 202 versus 11–211, and failed defaults are 192 versus 2–193. Thus fewer later failed defaults with the objective shown is robust to the missing suffixes. Neither comparison is settled for omission. These are counts accumulated after the first divergence, excluding that divergence. Exposure time also changes, so the counts do not establish lower per-menu probabilities.

4. **Always choosing the highest score remains a consequential control.** It costs 7.117 interactions shown and 6.306 omitted, with a gap of 0.811. Relative to this control, the fallback-only intervention costs 0.033–1.383 more interactions shown and 0.956–2.017 more omitted. The lower endpoint interval for shown is −0.033 to 0.106. The difference between the two policies' objective gaps ranges from −1.983 to 0.428. The retrospective evidence cannot establish which rule leaves the smaller objective gap.

## Uncertainty

All savings are reductions in interactions per game. Immediate savings count failures avoided at the first differing action, including zero for unchanged games. Later savings count the difference in all subsequent failures. Each bound has its own paired 95% percentile interval. These are pointwise intervals for the indicated endpoints. The two endpoints describe uncertainty from unavailable scores, distinct from bootstrap variation across games.

| Quantity | Lower endpoint | Interval for lower | Upper endpoint | Interval for upper |
|---|---:|---:|---:|---:|
| Shown saving | 2.978 | 2.556 to 3.394 | 4.328 | 4.039 to 4.622 |
| Omitted saving | 0.478 | 0.283 to 0.667 | 1.539 | 1.300 to 1.789 |
| Differential saving | 1.439 | 0.956 to 1.911 | 3.850 | 3.500 to 4.217 |
| Shown later saving | 2.311 | 1.889 to 2.728 | 3.661 | 3.367 to 3.961 |
| Omitted later saving | 0.078 | −0.106 to 0.250 | 1.139 | 0.928 to 1.361 |
| Differential later saving | 1.172 | 0.706 to 1.622 | 3.583 | 3.233 to 3.950 |

The immediate saving is 0.667 shown (0.594 to 0.733) and 0.400 omitted (0.339 to 0.461). Their paired difference is 0.267 (0.167 to 0.367).

## Independent reconstruction

I used the bundled D3 environment for specifications, candidate order, model messages and transitions. I read the per-game score cache and cutoffs from the original Qwen3.5-9B extract, then independently replayed original, changed fallback and unconditional highest-score rules. I compared the resulting actions, outcomes and fallback flags against the original diagonal traces and unconditional costs against the saved controls. Every missing menu was wholly uncached. I used no fallback, core or analysis functions. The saved replay bounds and fallback results served only as comparison targets.

For each episode I built the prerequisite graph of required actions from the goal and initial inventory. Successful actions remove one required action. Failures exclude that action until the next success. I checked eligibility and feasibility against the environment at every observed step. Among remaining actions at least one is feasible. The shortest suffix therefore executes only the remaining required successes. For the longest suffix, every currently available infeasible action can fail once before the next success. I added those failures and one success, then maximized recursively over feasible successes with the exclusions cleared. All maximum lengths fit the original budgets. Every full path thus has the same required successes, totaling 1,019 across games. I counted later errors directly in the observed suffix and added each possible endpoint's residual steps less required successes. This independently verifies the subtraction in fallback.py lines 54 and 65–67.

For the additional rejection bounds I enumerated each possible next action from the remaining set minus current exclusions, recursing after success or failure as above. I maximized the count of menus with multiple actions and separately maximized the count of failed actions on those menus. This permits every unscored multi-action menu to be a total rejection for the upper bound and none to be a total rejection for the lower bound. The unseen maxima are 266 eligible menus and 243 failures shown, 200 menus and 191 failures omitted. They bound counts without predicting the unknown model behavior.

For uncertainty I drew 30 game indices with replacement per original depth and observation cell, with the same indices for all policies and endpoint differences, using NumPy's default generator seeded with 2026122503 for 20,000 replicates. I formed each paired contrast within game, combining opposite bound endpoints when subtracting, and computed empirical percentiles from resampled means. I compared all paired fields against fallback_results.json. No new model inference, independent validation of score provenance, comparison with prior fixed-menu experiments or native completion was part of this check.
