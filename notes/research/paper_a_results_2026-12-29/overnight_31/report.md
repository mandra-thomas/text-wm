# Gemma recovers the statistical ranking on all 16 matched houses

This completes the native reasoning comparison for Gemma 4 31B on the independent table and ticket sample. The two new batches add 160 native reasoning forecasts and 160 forecasts with visible calculations to the [previous release](../update_0026/report.md). The analysis includes batches verified by 00:53 UTC on 31 December 2026.

## What changes when Gemma reasons before answering?

The same 16 houses appear in each format. A table presents the assignment counts in cells. Tickets describe the evidence through a draw. Switching the dictionary definitions changes what the observed code names while leaving the evidence unchanged. A conflict occurs when the code naming the target is the weaker evidence for success. To rank a conflict pair correctly, the model must answer Yes to the stronger code and No to the weaker one. Two identical answers tie.

| Evidence | Short answers correct | Native reasoning answers correct | Short conflict rankings correct | Native reasoning conflict rankings correct |
|---|---:|---:|---:|---:|
| Tables | 348/640 | 639/640 | 0/128 | 128/128 |
| Tickets | 345/640 | 640/640 | 0/128 | 128/128 |
| Both | 693/1,280 | 1,279/1,280 | 0/256 | 256/256 |

All forecasts produced literal answers. The single native reasoning error occurred on a bare table in house 28. The short responses failed in different ways. On tables, the two codes received identical replies that flipped together when the definitions changed in 88 of 128 exchanges. On tickets, the ranking switched to favor whichever code named the object in 115 of 128 exchanges. Neither pattern appeared with native reasoning. Every mapped forecast with native reasoning followed the assignment rule.

For these houses, changing the inference procedure eliminated both patterns. The procedure changes the template and computation together. This comparison cannot tell which change caused the recovery. The many forecasts within a house are related observations. See the [block intervals](matched/estimates.csv) and [leave-out analysis](matched/leave_out.csv) for uncertainty.

## Visible calculations are still in progress

For the first four verified houses, asking Gemma to show its calculation yielded 155 of 160 correct forecasts on tables and 160 of 160 on tickets. Short answers on those same houses yielded 86 and 85 respectively. The worked responses ranked 31 of 32 table conflicts and all 32 ticket conflicts correctly. The short responses ranked none of those 64 conflicts correctly. Twelve houses remain outside this interim comparison.

## Reproduction

Run [replay.py](matched/replay.py) with NumPy and [paired_rules.py](matched/paired_rules.py) with Python from a checkout containing the earlier releases. Both scripts combine the incremental numerical records with their predecessors. The first checks input bindings and reproduces the [coverage](matched/coverage.csv), [exchange transitions](matched/exchange_transitions.csv), [probabilities](matched/probabilities.csv) and [costs and Yes/No mass](matched/costs.csv). The second reconstructs the [matched counts](matched/paired_rules.csv). The native scores refer to the answer position after reasoning. Visible calculations have no corresponding token score.
