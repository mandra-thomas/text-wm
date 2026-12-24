# When one verifier error has several different prices

This exact check uses programmed scores on small recipe graphs. The intervention adds one unit to the score of a premature craft. It changes the same maximum-score selection from a working prerequisite to that infeasible craft in every ordering. Each number below is the increase in capped physical cost with optimal continuation from the next state. No language model was involved.

| Crafts | Premature attempt | Failure rule | Main route only | Alternative available |
|---|---|---|---:|---:|
| 2 | final | No loss | 1 | 1 |
| 2 | final | Renewable loss | 2 | 2 |
| 2 | final | Finite loss | 46 (dead end) | 46 (dead end) |
| 2 | bottleneck | No loss | 1 | 1 |
| 2 | bottleneck | Renewable loss | 2 | 2 |
| 2 | bottleneck | Finite loss | 45 (dead end) | 3 |
| 4 | final | No loss | 1 | 1 |
| 4 | final | Renewable loss | 2 | 2 |
| 4 | final | Finite loss | 46 (dead end) | 46 (dead end) |
| 4 | bottleneck | No loss | 1 | 1 |
| 4 | bottleneck | Renewable loss | 6 | 6 |
| 4 | bottleneck | Finite loss | 45 (dead end) | 7 |

Both routes need the final raw. Destroying its only copy blocks both routes. An alternative can instead bypass a destroyed ingredient used only on the primary route. A finite dead end consumes the full 48 units, so its reported increase subtracts the initial optimum. Reversing the score edit reverses the signed effect on each matched menu.

The feasible unrelated craft provides a different check. On the four-craft finite bottleneck example with an alternative and off-path price three, its promotion changes 24 of 24 maximum-score choices between two working actions. There are 0 corruptions and the mean physical increase is 3.00 units. Promoting the impossible decoy instead loses one unit, since its destroyed inputs are irrelevant to the goal.

Suppression to the exact threshold leaves no accepted candidate. In that same example, rank-one fallback changes 18 choices across 24 ranks, with mean physical increase 2.75. Maximum-score fallback under the threshold rule changes 0 choices, yet the imposed rejection delay adds 2.00 units. The unconditional maximum incurs no such delay. A common shift preserves the unconditional maximum for every rank. Matched score and cutoff shifts preserve all three policies.

The independent forward shortest-path search agreed with backward recursion in 432 checks across 48 physical cells. The grid exhausts 57,600 programmed pairs of ranked choices. These ranks and rule variants are deterministic repetitions. They supply no sampling intervals, model error frequencies or observed episode effects. Only the initial choice uses the perturbed verifier. A noisy continuation, new proposal policy or a different score distribution can change the result.
