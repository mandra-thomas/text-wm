# Replication and prerequisite studies

These studies use the same first responses, model checks and cumulative spending ledger as the [core campaign](../MATRIX.md). Expenditure in this table is already included there. A technical pass licenses the next check. Scientific estimates use completed waves only. A failed screen leaves its endpoint unassessable.

## Original house evaluation

The historical study needs exact scores for all 1,104 practice questions before the 96 evaluation families can open. A missing candidate or partial response can therefore stop this route even when the other answers are strong. The [eligibility review](../house_extension/README.md) explains each decision.

| Model | Neutral aligned | Both candidates | State |
|---|---:|---:|---|
| deepseek-flash | 95 of 96 | 95 | score pilot failed |
| deepseek-v4-pro | 0 of 0 | 0 | technical screen failed |
| gpt-6-luna | 90 of 96 | 27 | score pilot failed |
| gpt-6.1-terra | 96 of 96 | 25 | score pilot failed |

## New panels

The [ALFWorld replication](../alf_extension/PROTOCOL.md) tests whether changing the task line alters predictions on a failed action and a matched successful repair. The [source-role study](../pace_extension/PROTOCOL.md) changes who issued the same instruction. The [poster study](../sgu_extension/PROTOCOL.md) tests whether a model can use a source whose reliability reverses. Both source studies adapt released development materials. Neither authorizes a native evaluation.

The [ALFWorld wording control](../alf_wording/PROTOCOL.md) tests a semantic ambiguity on the same sixteen games at both Flash efforts. The original direct model rejected five feasible pickups under the alternative task and zero under exploration. High reasoning rejected none. This difference may reflect how the requested object was interpreted. The physical-error interpretation is provisional.

The [DeepSeek diagnostic](../first_extension/PROTOCOL.md) tests first-position scoring at two output caps and decision elicitation on separate examples. The score gate refers only to measurement readiness. Behavior is diagnostic only. Original gates stay frozen. The 312 requests include 192 score checks per model.

Each study begins with the lower effort on Flash and follows a fixed order within its provider. The first eight responses in a new wave are a transport check and remain part of that wave. All later requests use the same settings. Planning protects unfinished core forecasts and funded game commitments. Extra waves require both remaining funds and their own gates, regardless of observed effect direction.

* Openai has yet to pass the core readiness review. Extension status is waiting for controller.
* Deepseek has passed the core readiness review. Extension status is partial review.

| Model and effort | Panel | Completed | Attempted | Scheduled | Score gate | Behavior gate | Estimated USD |
|---|---|---:|---:|---:|---|---|---:|
| deepseek-flash, none | alf repair | 200 | 200 | 1808 | pass | pass | 0.007133 |
| deepseek-flash, none | measurement validation | 8 | 8 | 312 | pending | pending | 0.000362 |
| deepseek-flash, none | role pilot | 71 | 72 | 72 | ineligible | ineligible | 0.002628 |
| deepseek-flash, none | sgu pilot | 32 | 32 | 32 | pass | ineligible | 0.001775 |
| deepseek-flash, none | sgu primary | 69 | 72 | 224 | pending | pending | 0.003562 |
| deepseek-v4-pro, none | role controls | 72 | 72 | 896 | pending | pending | 0.011538 |
| deepseek-v4-pro, none | role pilot | 72 | 72 | 72 | ineligible | pass | 0.012003 |

The [numeric report](milestones.json) gives each panel’s manifest hash, denominators, channel-specific eligibility, cost and available estimates. Cumulative analyses reuse earlier waves. Table costs are incremental. Liability includes unresolved commitments. No partial panel supplies an effect estimate.
