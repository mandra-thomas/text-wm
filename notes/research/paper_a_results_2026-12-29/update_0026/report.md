# Reasoning and dictionary exchange across 14 houses

This interim release adds seven verified GPU batches and 76 hosted outcomes to the [previous paired analysis](../paired_2252/report.md). The cutoff is 31 December 2026 at 00:27 UTC. Each comparison uses the same houses in both modes. Counts are cumulative within each panel.

## Gemma on tables and tickets

A code can name the target object even when the assignment rule makes the other code better evidence for success. A correct conflict ranking requires saying Yes to the statistically favored code and No to its counterpart. Equal replies count as ties.

Gemma 4 31B has completed native reasoning for 14 of the 16 planned houses in the independent sample. The two remaining houses contribute no forecasts to this comparison. The short and native prompts use the same messages with different reasoning templates and computation.

| Format | Short forecasts correct | Native forecasts correct | Short conflict rankings correct | Native conflict rankings correct |
|---|---:|---:|---:|---:|
| Tables | 302/560 | 559/560 | 0/112 | 112/112 |
| Tickets | 302/560 | 560/560 | 0/112 | 112/112 |
| Both | 604/1,120 | 1,119/1,120 | 0/224 | 224/224 |

The one native error came from a table without a dictionary in house 28. When the two dictionary definitions exchanged places, both short answers changed together in 79 of 112 table comparisons. On tickets, 100 of 112 short rankings switched toward the named object. Neither pattern occurred with native reasoning. This is evidence that the inference procedure matters. The experiment changes the template and the amount of computation together.

See [same-house counts](matched/paired_rules.csv), [coverage](matched/coverage.csv), [block intervals](matched/estimates.csv), [transitions](matched/exchange_transitions.csv) and [costs](matched/costs.csv). Short-only rows marked all cover the full 16 houses. The separate visible-calculation panel remains at two houses.

## Gemma with visible calculations on count prose

The worked-answer comparison now covers 48 of 64 houses. These messages describe the counts in sentences. Short answers ranked 17 of 384 conflict pairs correctly, inverted 60 and tied on 307. When asked to show the calculation, Gemma ranked **384 of 384** correctly. The 60 exchanges that previously switched toward the name all became correct under both definitions.

The [unconditional counts](prose/counts.csv) include every conflict pair. The [ranking table](paired/gemma_rankings.csv) also reports conflict performance conditional on a correct bare comparison. See [paired transitions](paired/gemma_transitions.csv), [omissions](paired/gemma_omissions.csv) and [generation costs](prose/costs.csv). Qwen count-prose and Gemma native count-prose cohorts are unchanged.

## Complementary questions in six of eight houses

This separate pilot asks about both success and failure. We orient both scores toward success and average the two listing orders. Each house supplies two assignment directions. A directed switch means the model ranks A higher when A names the target, then ranks B higher when B names the target.

| Checkpoint | Short score switches | Native score switches | Native conflict rankings correct | Literal short replies | Literal native replies |
|---|---:|---:|---:|---:|---:|
| Gemma 4 31B | 5/12 | 0/12 | 12/12 | 212/288 | 167/288 |
| Qwen3.8 27B | 12/12 | 0/12 | 12/12 | 288/288 | 268/288 |

The scores were available at all 288 answer positions per mode and model. Many outputs failed the literal Yes or No test, especially on Gemma. These score results therefore cannot establish equally complete recovery in the text that users see. See [Gemma](order/gemma.json) and [Qwen](order/qwen.json) for separate listings, score gaps, reply coverage and leave-one-house-out estimates.

## DeepSeek V4 Pro with high reasoning

The [numerical snapshot](native/native.csv.gz) covers 389 of 576 scheduled attempts, including four pilots once. Of those, 256 completed, 131 reached the token limit and two have unknown outcomes. The remaining 187 slots have no recorded outcome at this cutoff. The extract checks individual receipts against the model, request, manifest and usage records. It includes returns beyond the last batch export.

Random assignment accounted for 125 truncations in 129 attempts. Informative rules accounted for six in 260. Of 64 planned informative exchanges, only 36 had four available scores and 17 had four literal answers. All observed complete exchanges ranked both dictionaries correctly after reasoning. With unresolved outcomes, the strict directed-switch count can still range from zero to 25 of 64. The observed subset cannot establish full recovery.

See [delivery by rule and question](paired/deepseek_delivery.csv), [paired changes](paired/deepseek_transitions.csv), [conditional sensitivity](paired/deepseek_conditional.json) and [missing-data bounds](native/metrics.json).

## Reproduction

Run from this directory inside the full results checkout with Python and NumPy. The matched and prose exports contain only new observations. The complementary-question and DeepSeek files replace earlier snapshots for cumulative counts. Do not sum across releases.

```sh
python -B matched/replay.py
python -B matched/paired_rules.py
python -B prose/replay.py
python -B paired/replay.py
python -B order/replay.py
python -B native/replay.py
```
