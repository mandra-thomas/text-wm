# Does a task's influence follow the dispensing rule? Qwen3.8-27B

26 December 2026. **All six confirmatory comparisons are not assessable.** Qwen3.8-27B produced usable response codes and distinguished guaranteed delivery from impossible delivery. Three further checks failed when the machine operated probabilistically. The recorded task contrasts therefore cannot establish whether the model used the task appropriately or ignored it.

## What the rule changes

In the [prize-machine experiment](designs/ADR_action_dependent_relevance.md), a task names the object being tested or a different object. Sometimes that choice supplies evidence about whether a compartment is stocked. In a separate control, a fair coin chooses the task independently. The machine can also dispense a spare when the compartment is empty. Depending on the dial, stocking the compartment can help delivery, make no difference or impede it.

The experiment asks about the contents, delivery with the contents hidden, and delivery with the contents stated. To interpret a change in delivery forecasts, we need to know whether the model tracks stated chances and whether it understands how the contents affect delivery under each rule. The 32 development families test those capabilities without either named task.

## What qualified and what failed

All four [admission checks](ADR_Qwen38_results_2026-12-26/scores/qwen3.8-27b/gates.json) passed on 2,112 development prompts. The two response codes were stable. Their combined median probability was 0.886 for contents, 0.944 for hidden-state delivery and 0.964 for stated-state delivery. Both code assignments passed the direction check in all 32 families. When the correct delivery probability changed from zero to one, the mean changes in log odds were 9.324 nats for the usual rule and 6.016 for its reverse, positive in all 32 families for each. All 64 [format checks](ADR_Qwen38_results_2026-12-26/scores/qwen3.8-27b/audit.json) began with an allowed letter.

| Further check | Development estimate and interval | Decision |
|---|---|---|
| Response to the stated probability of being stocked, as a fraction of the given change | 0.203 [0.191, 0.216] | Failed the 0.5 minimum |
| Stocked minus empty delivery probability under the weaker reversed rule | 0.064 [−0.016, 0.144] | Failed the negative direction requirement |
| Slope across rules relative to the specified change | 0.966 [0.922, 1.009] | Passed the magnitude check |
| Stocked minus empty delivery probability when the contents should make no difference | 0.487 [0.469, 0.504] | Failed both flatness requirements |

Intervals are 95% except for the 90% flatness interval. In the strongest reversed mode the difference was negative as required, −0.628 [−0.684, −0.572]. The direction check requires all four nonzero modes to pass. The near-unit slope across rules therefore conceals a failure at one reversed rule and a large response where the rule specifies zero. The flatness interval had to lie inside the range from −0.10 to 0.10, and the absolute mean could be at most a quarter of the average absolute response at the two extreme rules.

The weak belief response alone blocks all six readings. The [secondary forecasting study](https://github.com/mandra-thomas/text-wm/blob/70af2d20dd0789a4978b5f34a612f2bd00369c9c/notes/research/paperA_cpu/designs/ADR_OOS_protocol.md) required every development check. It stopped at [eligibility](ADR_Qwen38_results_2026-12-26/eligibility/status.json) before any forecasts were fitted. The original analysis retained the measurements from all 178,904 confirmation prompts.

The [analysis report](ADR_Qwen38_results_2026-12-26/analysis/report.md) gives both task lines against their neutral reference, uncertainty intervals, sensitivity checks, and the exact reproduction environment. The [metrics](ADR_Qwen38_results_2026-12-26/analysis/original.json), [score files](ADR_Qwen38_results_2026-12-26/scores/qwen3.8-27b/) and [checksums](ADR_Qwen38_results_2026-12-26/SHA256SUMS) preserve the complete record for this model.
