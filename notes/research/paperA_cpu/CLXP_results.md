# Can a feasibility check improve a crafting agent’s choices?

23 December 2026. TextCraft proposer pilot, three models, 645 paired trials and 1,290 episodes.

**The projected chance that the proposed experiment would qualify was low for every proposer.** Gemma usually produced just one distinct action, leaving little room for a verifier to change its decision. Qwen3-32B often struggled even when infeasible actions were filtered. Qwen3.8-27B gave the filter more opportunities to help, especially on long plans, but was projected to fall short of the required savings in the intended range of plan lengths.

The pilot measures whether there is room to study the consequences of verification. It used no learned verifier and varied no task line. The results cannot establish that context changes a verifier’s predictions or that such changes help or harm an agent.

## What the pilot observed

Each proposer saw the same 215 combinations of goal and seed. In one episode it executed its first proposed action. In the paired episode a list oracle chose the first feasible action among up to five distinct proposals from eight completions, falling back to the first proposal if none was feasible. The oracle knows whether an action can be executed. It does not know which action best advances the goal. Both policies interact with the environment, so their later histories can differ. Identical histories reuse the same proposals.

The 27 short goals required four actions in an optimal plan, each with five seeds. The 20 long goals required 15 to 27 actions, each with four seeds. None belong to the candidate pool for the proposed study. Fifteen of the 20 long goals were banner variants, limiting the diversity of that group. This count follows the frozen goal manifest and archived runs; the earlier design prose stated twelve incorrectly. The sample and analysis are unchanged.

The table gives successes at the largest budget of three times the optimal plan length plus six interactions. Short and long savings are paired mean interactions saved by the oracle. Each unsuccessful episode is charged the entire budget, including an episode ending with no parsed action. Savings therefore measure performance under a fixed cap.

| Proposer | First choice successes out of 215 | Oracle successes out of 215 | Short savings, 135 pairs | Long savings, 80 pairs |
|---|---:|---:|---:|---:|
| Gemma-4-31B-it | 203 | 205 | 0.037 | 0.125 |
| Qwen3-32B | 121 | 143 | 1.096 | 1.475 |
| Qwen3.8-27B | 202 | 208 | 0.919 | 5.300 |

On long goals, Gemma succeeded in 86.25% of first-choice episodes and 88.75% with the oracle. Qwen3-32B rose from 10.00% to 23.75%, while Qwen3.8-27B rose from 85.00% to 92.50%. The large savings for Qwen3.8-27B on long plans are a reason to distinguish the observed pilot from the projection below.

## What the pilot projected

The proposed study targets plans of lengths 5 through 14. **The pilot sampled no plans in that range.** The analysis interpolates between the short and long groups, weighting by the proposed pool’s approximate plan distribution. It projects oracle interactions per plan action, savings and their standard deviation per oracle interaction, and both success rates. All figures below depend on that interpolation.

The first qualification check, G1, asks whether the proposer is competent and leaves enough room for improvement. The simulation selects the smallest budget multiplier among 1.5, 2, 2.5 and 3 with projected first-choice success of at least 60%, or uses 3 if necessary. It requires at least 60% first-choice success, 85% oracle success, mean savings of at least 2.123 interactions and an approximate lower bound above one interaction. The last column averages simulated pass rates over 400 resamples of goals with 200 simulated development studies each, using 68 goals and 240 episodes per simulated study.

| Proposer | Selected multiplier at point estimates | First choice success | Oracle success | Mean savings | Simulated G1 pass rate |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-it | 1.5 | 94.11% | 93.90% | 0.035 | 0.000% |
| Qwen3-32B | 2.0 | 64.66% | 70.62% | 1.112 | 0.040% |
| Qwen3.8-27B | 1.5 | 78.01% | 81.54% | 1.286 | 0.295% |

No proposer reached the savings threshold at its point estimate. Both Qwen models also fell below the projected oracle success requirement there. The simulated rates describe this planning model. A zero rate means no pass was observed in these simulations. It cannot establish impossibility.

The second check, G2, asks how often a verifier could make a consequential difference. At each state on the first-choice trajectory, the simulation accepts feasible actions with probability 0.91 and infeasible actions with probability 0.12. A decision counts when flipping the acceptance of one candidate changes the selected action’s one-step regret, computed from the exact remaining cost of finishing the craft. The table projects 20 acceptance draws per episode with eight samples and a cap of five. These are simulated acceptance decisions, with no measured verifier accuracy in the pilot.

| Proposer | Consequential decisions per episode | Episodes with at least one | Exposure projection |
|---|---:|---:|---|
| Gemma-4-31B-it | 0.316 | 23.08% | Below both floors |
| Qwen3-32B | 0.939 | 55.37% | Below both floors |
| Qwen3.8-27B | 2.313 | 88.62% | Above the lower floor only |

The two exposure floors are 1.798 and 2.748 decisions per episode, each requiring coverage of at least 60% of episodes. Only Qwen3.8-27B crosses the lower floor and coverage requirement together. Its central projection for reaching any confirmatory comparison is approximately 0.187% at that floor. The projection is zero at the higher floor. These estimates combine the pilot simulation with assumptions about later qualification and discrimination, including a judgment about verifier performance. They are planning estimates. No full-study qualification decision or confirmatory effect was measured.

The [numerical report](CLXP_analysis_2026-12-23/report.md) documents the implementation, engineering checks, alternatives and reproduction commands. The [original analysis output](CLXP_analysis_2026-12-23/metrics.json) preserves all budget, exposure and sizing scenarios. The [integrity record](CLXP_analysis_2026-12-23/integrity.json) and [checksums](CLXP_analysis_2026-12-23/SHA256SUMS) accompany the data.
