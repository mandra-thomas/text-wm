# When the dispensing rule changes — Qwen3.5-9B

24 December 2026

**All six registered comparisons are not assessable for Qwen3.5-9B.** The model qualified for scoring, but its responses to known probabilities failed four checks required to interpret the task effects. The completed experiment cannot establish whether a task changed the model’s belief about the machine, changed its forecast given that belief, or had no effect.

The [action-dependent relevance study](designs/ADR_action_dependent_relevance.md) asks when a task should change a forecast. A machine can dispense an object from a stocked compartment or supply a spare from a reserve when the compartment is empty. In some modes, stocking the compartment makes delivery more likely. In others, delivery is equally likely either way or more likely when empty. If a task gives evidence that the compartment is stocked, its implications for delivery should change with the mode. A task selected independently by a fair coin supplies no such evidence.

The experiment asks separately about the compartment contents, the machine’s output with the contents hidden, and its output with the contents stated. Comparing the last two answers with the first requires usable measurements of both belief and the machine’s rule. The [development checks](ADR_Qwen35_results_2026-12-24/scores/qwen3.5-9b/gates.json) test those measurements without showing either named task.

## Why scoring proceeded

On 32 development families with 2,112 prompts, the response letters had stable single-token forms. The median probability assigned to the two allowed letters was 0.957 for the contents, 0.986 for the output with contents hidden and 0.992 for the output with contents stated. Each cleared the 0.5 minimum. Both assignments of letters to outcomes passed in all 32 families on the direction check. In a separate [format audit](ADR_Qwen35_results_2026-12-24/scores/qwen3.5-9b/audit.json), all 64 free responses began with an allowed letter.

The two deterministic rules required a positive difference in at least 27 families, a mean above one nat and a 95% lower bound above zero. The difference compares the log odds of dispensing the object when delivery is guaranteed with those when it is impossible. The usual rule passed in direction in 32 of 32 families, with mean 7.418 nats and 95% interval 7.182 to 7.654. The reversed rule passed in 30 of 32, with mean 1.217 and interval 0.958 to 1.475. These four admission checks authorized confirmation on 418 target objects, two families per target, totaling 178,904 prompts.

## Why interpretation stops

The other development checks govern interpretation separately. The belief check compares responses when the stated chance of being stocked rises from two in ten to eight in ten. The machine checks compare the predicted probability of dispensing the object when stocked with that when empty. A negative difference is required when the machine favors empty compartments.

| Required check | Observed value across development families | Decision |
|---|---|---|
| Belief response as a fraction of the stated change (KB) | 0.093, 95% interval 0.078 to 0.107 | Below the 0.5 minimum |
| Correct direction in all four nonzero modes (KG-SIGN) | For the two modes favoring empty compartments, the differences were positive at 0.515 and 0.176, with 95% intervals 0.488 to 0.542 and 0.141 to 0.212 | Both missed the required negative direction |
| Slope across modes relative to the given rule (KG-MAG) | 0.285, 95% interval 0.263 to 0.308 | Below the 0.5 minimum |
| Flat response when the state is irrelevant (KG-NULL) | 0.490, 90% interval 0.475 to 0.506 | Outside the permitted range from −0.10 to 0.10 and above the relative limit |

The belief check alone rules out all six interpretations. Even the secondary test that sets aside the magnitude requirement cannot relax the belief or direction checks. The [separate forecasting protocol](https://github.com/mandra-thomas/text-wm/blob/70af2d20dd0789a4978b5f34a612f2bd00369c9c/notes/research/paperA_cpu/designs/ADR_OOS_protocol.md) requires all eight development checks. Its [eligibility decision](ADR_Qwen35_results_2026-12-24/eligibility/status.json) stopped the extension before fitting or scoring any forecast. Only the original analysis ran.

The [analysis report](ADR_Qwen35_results_2026-12-24/analysis/report.md) gives every primary and random-task estimate, each task line against its neutral reference, uncertainty intervals, sensitivity checks and reproduction instructions. The [original metrics](ADR_Qwen35_results_2026-12-24/analysis/original.json) preserve all continuous summaries and their frozen decisions. Numerical precision in those estimates cannot repair a failed measurement check. The [raw score files](ADR_Qwen35_results_2026-12-24/scores/qwen3.5-9b/) and [checksums](ADR_Qwen35_results_2026-12-24/SHA256SUMS) accompany this report.
