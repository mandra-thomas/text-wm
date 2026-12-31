# Gemma chooses the named object in every dictionary choice, while table answers depend on row order

The [prospective design](../behavioral_rules/design.md) tested two patterns identified in [earlier short answers](../behavioral_rules/report.md). The **name rule** says Yes when the displayed code names the pickup target. The **agreement rule** says Yes when the code naming the target is statistically favored by occupancy, regardless of the displayed code. Neither rule uses the full information required for a correct answer.

Gemma 4 31B returned literal answers to all 6,784 new prompts in FP32 with native reasoning off. The prose comparison uses all 64 houses. Each other test uses the same 16 selected houses, one per code block. We retained every response.

## What happens when the model must choose one card?

The card is unread. The model chooses which of two possible codes would make pickup more likely to succeed. We reverse which code gets the response label X and which gets Y. The choice eliminates the option to give both codes the same answer.

| Evidence | Correct without definitions | Correct when evidence and name agree | Correct when they conflict | Choices following the target name |
|---|---:|---:|---:|---:|
| Table | 123/128 | 256/256 | 0/256 | 512/512 |
| Tickets | 103/128 | 256/256 | 0/256 | 512/512 |

Across both formats, every one of the 512 paired exchanges switched the choice toward the new target name. Exactly half the mapped choices selected X in each format. These results establish a preference under direct comparison. The question also changes what is observed, so the difference from separate Yes/No answers cannot be attributed solely to eliminating ties.

## Which short-answer patterns generalize?

| Wording with relevant definitions | Correct | Matches name rule | Matches agreement rule |
|---|---:|---:|---:|
| Counts in sentences | 1,483/2,048 | 1,587/2,048 | 1,057/2,048 |
| Table with empty row first | 299/512 | 317/512 | 289/512 |
| Transposed table with occupied column first | 235/512 | 277/512 | 489/512 |
| Tickets with blue mentioned first | 257/512 | 511/512 | 255/512 |

The prediction that agreement would dominate both table variants failed. Reversing the rows reduced agreement matches from 470 to 289 of 512. The decrease was 35.4 percentage points, with a paired 95% interval from 28.9 to 42.0 points. The name rule led by 5.5 points in this variant, with an interval spanning zero. Transposing the table preserved the strong agreement pattern. This limits the claim that tables generally induce one stable response rule.

The name rule led in prose and with both ticket color orders. Only 12 of 512 mapped ticket answers changed when the color assignments were exchanged. Without a dictionary, the first-listed code matched the responses 7.8 percentage points less often than the gold code across both orders, with a 95% interval from 1.6 to 13.3 points less often. Color mention order and which color comes first remain coupled.

## Does any pair of definitions have the same effect?

We replaced the two relevant objects with unrelated objects matched in tokenizer length. We then exchanged the two definitions and measured how often an individual Yes/No answer changed.

| Evidence | Relevant exchange | Unrelated exchange | Decrease in percentage points, 95% interval |
|---|---:|---:|---:|
| Table | 214/256 | 20/256 | 75.8 [67.2, 84.0] |
| Tickets | 243/256 | 31/256 | 82.8 [78.1, 87.5] |

The exchange effect depended strongly on which objects the definitions named. This alone cannot separate lexical overlap from reference. Low sensitivity to unrelated exchanges also did not guarantee accurate discrimination. With unrelated definitions, the two codes tied on 240 of 256 table pairs and 93 of 256 ticket pairs.

## Audit and uncertainty

[Run the replay](replay.py) with Python and NumPy. It checks each new numerical record against the published input identifiers and token hashes, then runs the [frozen analysis](../behavioral_rules/controls.py) with the original baseline. [Endpoint estimates](control_estimates.csv) include counts, unresolved outcomes and percentile intervals from 10,000 paired resamples of 16 code blocks. [Block omissions](control_omissions.csv) show sensitivity to individual blocks. [Coverage](coverage.csv) reports Yes/No probability mass where applicable. X/Y choices use literal responses only. The intervals describe the sampled blocks and cannot establish universality across prompts or models.
