# DeepSeek V4 Pro with native reasoning, first 109 attempts

**Interim checkpoint, 30 December 2026 at 19:28 UTC.** Native reasoning has reached two of the eight planned houses. Only three of the 64 informative dictionary exchanges have four literal replies. The comparison is too incomplete to conclude that reasoning removes the effect of changing definitions.

## What has returned

These are the same 576 prompts as the original eight houses with thinking disabled. We enable high reasoning and allow 8,192 output tokens. The 109 attempts include the four pilot prompts once, plus 105 continuation prompts. The [earlier release](../native_2026-12-30_1009/report.md) is a subset. A total of 467 prompts were still unattempted at this cutoff.

| Statistical rule | Attempted | Completed | Length limit | No response |
|---|---:|---:|---:|---:|
| A favors success | 36 | 34 | 1 | 1 |
| B favors success | 37 | 36 | 1 | 0 |
| Neither code predicts success | 36 | 1 | 34 | 1 |
| Total | 109 | 71 | 36 | 2 |

Thirty-four of the 36 truncations occurred when neither code predicted success. Those prompts have no correct strict ordering, so they contribute to coverage and cost separately. Across received requests, 552,601 of 552,960 output tokens were reasoning tokens. The two absent responses remain missing.

## How much of the exchange can be measured?

An exchange compares two cards under both definitions, requiring four readings for a fully observed comparison. Of 71 completed responses, 49 were literally Yes or No. Allowing capitalization, surrounding whitespace and trailing periods raises coverage to 65. All 71 had both first-position candidate log probabilities. We orient failure questions toward success before comparing cards.

| Readout | Fully observed exchanges | Correct in both mappings | Possible directed switches across all 64 |
|---|---:|---:|---:|
| Literal reply | 3 | 3 | 0–54 |
| Punctuation-tolerant reply | 6 | 6 | 0–52 |
| Candidate scores | 9 | 9 | 0–53 |

Of the nine exchanges with four native scores, the corresponding disabled scores followed the target name in six, remained correct in two and remained reversed in one. Selection depends on completion of all four prompts. The ranges use available observations to rule out impossible switches, including in partly observed exchanges. They describe missing-data uncertainty. Two partially sampled houses cannot support a reliable across-house interval.

## Replay

Run `python -B replay.py` here. [Coded native responses](native.csv.gz) align with the initial cohort in [disabled observations](../observations.csv.gz). [Metrics](metrics.json) give the coverage by rule, distinction counts, paired changes and bounds. The native answers follow a reasoning trace and use a larger token allowance. These conditions differ in both computation and output budget.
