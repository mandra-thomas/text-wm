# Gemma recovered every conflict choice when the two counts for each code appeared together

Gemma 4 31B made 1,280 immediate choices on each of two presentations. The original table grouped counts by box contents. The revised display put each code on its own line with its occupied and empty frequencies side by side. The statistical relation, question, response options, house, action and dictionary were held fixed. Both conditions used greedy FP32 decoding with reasoning disabled. All answers were literal X or Y.

| Condition | Original correct | Revised correct | Errors repaired | Correct answers lost | Gain in points [95% interval] |
|---|---:|---:|---:|---:|---:|
| Bare | 128/128 | 128/128 | 0 | 0 | 0.0 [0.0, 0.0] |
| Filler | 128/128 | 128/128 | 0 | 0 | 0.0 [0.0, 0.0] |
| Unrelated | 488/512 | 512/512 | 24 | 0 | 4.7 [2.0, 8.6] |
| Agreement | 256/256 | 256/256 | 0 | 0 | 0.0 [0.0, 0.0] |
| Conflict | 6/256 | 256/256 | 250 | 0 | 97.7 [95.7, 99.2] |

All 16 houses had perfect bare accuracy in both conditions. In each house the revised display repaired between 14 and 16 of the 16 conflict choices. Target-directed switches fell from 250 of 256 to zero. The two displays therefore give different conclusions about interference on the same material. This is a boundary on the original finding. Grouping, wording, length and position changed together, so the comparison cannot isolate a single causal feature or establish how the model computed its answers.

This paired transition analysis is retrospective. The [simplified display](plan.md) was selected on separate bare development houses before evaluation. Accuracy changes use 10,000 paired resamples of the 16 intact house and code blocks with seed 291529. Zero-width intervals reflect identical observed changes across sampled houses. See [all models](report.md), [house-level changes](gemma_display.json) and [replay code](gemma_display.py).
