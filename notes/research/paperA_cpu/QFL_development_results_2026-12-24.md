# QFL development results for Qwen3.5-9B

**Qwen3.5-9B passed the development checks for both ways of scoring actions.** The question at this stage was whether a verifier that cannot see the goal helps an agent complete crafting tasks in fewer interactions. Across 60 paired episodes, the verifier saved about nine interactions per episode with either scoring method. This qualified the model for a separate confirmatory test.

## What the agent did

A fixed rule proposed ranked actions in a crafting environment. Without a verifier the agent took the first proposal. An oracle control took the first feasible action if one existed. The two learned verifiers both used Qwen3.5-9B without a task line. One compared the first tokens of two possible observations, a successful action and “Nothing happens.” The other compared “Yes” with “No” in response to a feasibility question. The agent took the first action above the verifier's calibrated threshold, or the first proposal if none passed. Each verifier used the operating point calibrated for 10% false acceptance on earlier games.

The four conditions shared ten games in each combination of two observation modes (explicit state or history only) and three crafting depths (two, three or four). The outcome was interactions used, counting any episode that reached its budget at that budget. The [frozen gate record](QFL_development_analysis_2026-12-24/metrics.json) compares each learned verifier with **no verifier**, pairing results by game.

| Goal-blind verifier | Mean interactions saved per game | Paired 95% bootstrap interval for savings | Games with fewer interactions |
| --- | ---: | ---: | ---: |
| Predicted next observation | 8.7000 | 7.2167 to 10.2500 | 60 of 60 |
| Yes/no feasibility question | 8.7667 | 7.3333 to 10.3171 | 60 of 60 |

The saved interactions above reverse the sign and interval endpoints of the stored difference, which subtracts the no-verifier count from the verifier count. Both intervals lie entirely above zero in savings, satisfying the development competence rule. The gate compares each verifier with the same baseline. It does not test whether the two verifiers differ.

## Scope of the finding

The other checks passed as well. Both scoring methods used the expected tokens, had passed their prior qualification checks and had finite thresholds. Both encountered enough decisions with mixed feasibility, premature proposals to craft the goal item and useful prerequisites. The [development report](QFL_development_analysis_2026-12-24/report.md) gives the shares, implementation checks and reproduction steps.

The [separate descriptive supplement](QFL_development_analysis_2026-12-24/report.md#ranking-feasible-actions-within-a-decision) asks how often feasible actions outrank infeasible ones when both are available. Giving each game equal weight, the next-observation scores ranked a feasible action higher in 87.77% of comparisons and the yes/no scores in 89.93%, counting ties as half. Giving each mixed decision equal weight instead yielded 85.31% and 88.21%, respectively. The two policies visited different states, so these figures describe each policy’s own decisions.

No development game was scored with an objective or neutral task line. These data cannot establish whether revealing the objective affects decisions or whether that effect depends on asking a yes/no question. The confirmatory competence check remains binding. This release contains no confirmatory outcomes or analysis.

See the [frozen design](designs/QFL_question_free_closed_loop.md), especially sections 3 and 6, and [implementation clarifications](designs/QFL_implementation_clarifications.md), especially items 2 and 8–11.
