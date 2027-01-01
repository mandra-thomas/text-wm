# Does it matter what the definitions name? DeepSeek-V4-Pro

The model chose between two unread cards using an explicit question about statistical evidence. We exchanged the meanings of the two codes under a neutral dictionary heading. One dictionary names the target and an alternative. The other names two unrelated objects. If the identity of the object matters, exchanging the relevant definitions should change more choices. An unrelated exchange has no target direction.

**Complete comparison.** The new controls cover 1,280 of 1,280 requests. The paired analysis includes 16 of 16 complete scenario blocks. It reuses the corresponding choices from the [256 bare and 1,024 relevant prompts](../deepseek_evidence_31/report.md). Each block includes both statistical directions, table and ticket formats, both listings and both X/Y assignments. The dictionary conditions also cross both entry orders and mappings. The new controls use the same prompts as the [open-model control design](../open_31/controls/). This is a direct choice, distinct from the earlier binary forecasts.

**Baseline competence is limited.** Across the entire baseline, only 2 of 64 table settings and 6 of 64 ticket settings passed both directions. Changes in choice can establish sensitivity to definitions. Few settings support the stronger interpretation that a previously reliable statistical choice was overturned.

## Exchanges at fixed evidence

A change requires two literal answers choosing different cards. A directed change follows the target under both assignments. The difference is the relevant change rate minus the unrelated rate in percentage points. Each planned exchange in a complete block enters the denominator. An unresolved pair counts as no observed change.

| Format | Unrelated changes | Relevant changes | Toward target | Opposite | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables | 77/256 | 150/256 | 150/256 | 0/256 | 28.5 (20.7 to 36.3) |
| Tickets | 64/256 | 151/256 | 149/256 | 2/256 | 34.0 (28.5 to 39.8) |
| Both | 141/512 | 301/512 | 299/512 | 2/512 | 31.2 (26.2 to 36.7) |

Among pairs with two literal replies, unrelated exchanges changed 141/491 choices and relevant exchanges changed 301/500. Of the latter complete pairs, 299/500 followed the target under both assignments. On common literal pairs, changes numbered 138/479 for unrelated and 290/479 for relevant definitions. The paired difference was 31.7 (26.2 to 37.6) points. The number of unresolved pairs was 21/512 for unrelated and 12/512 for relevant definitions.

## Correct under both statistical directions

A setting fixes the scenario, format, listing and label assignment. To pass, the chosen card must follow the statistical evidence under both directions. With definitions we test each of the four mapping and order combinations separately. Loss is the unrelated pass rate minus the relevant pass rate in percentage points. Retention restricts the same comparison to settings that passed without definitions.

| Format and subset | Bare | Filler | Unrelated | Relevant | Loss (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables, all | 2/64 | 7/64 | 103/256 | 53/256 | 19.5 (9.0 to 30.1) |
| Tickets, all | 6/64 | 8/64 | 43/256 | 34/256 | 3.5 (-3.5 to 10.5) |
| Both, all | 8/128 | 15/128 | 146/512 | 87/512 | 11.5 (4.5 to 18.2) |
| Tables, retention | 2/2 | 0/2 | 2/8 | 3/8 | -12.5 (-25.0 to 0.0) |
| Tickets, retention | 6/6 | 1/6 | 5/24 | 3/24 | 8.3 (-16.7 to 40.6) |
| Both, retention | 8/8 | 1/8 | 7/32 | 6/32 | 3.1 (-15.0 to 30.0) |

On previously successful settings, unrelated exchanges changed 7/32 choices. Relevant exchanges changed 21/32, of which 21 followed the target. An empty denominator indicates no qualifying settings.

## Delivery and matching

| Format | Invalid bare | Invalid filler | Invalid unrelated | Invalid relevant |
|---|---:|---:|---:|---:|
| Tables | 0/128 | 0/128 | 4/512 | 6/512 |
| Tickets | 4/128 | 1/128 | 17/512 | 6/512 |
| Both | 4/256 | 1/256 | 21/1024 | 12/1024 |

Every response other than a single literal X or Y is invalid for this endpoint. The filler uses the shared wording matched for the source tokenizer. DeepSeek reported different prompt token counts from the corresponding relevant prompt in 832/1024 filler comparisons and 640/1024 unrelated comparisons. Each filler is compared with all four dictionary presentations. On exchanges with identical unrelated and relevant token counts in both mappings the difference in change rates was 34.9 (24.2 to 45.5) points. Requiring equal lengths across the two dictionaries for both statistical directions leaves 6 contributing blocks. The corresponding strict loss in points was 4.2 (-10.0 to 18.0). The new calls followed the reference calls in time. The model identifier and returned fingerprint matched across collections.

## Reproduction and uncertainty

Run `python -B replay.py` with NumPy from this folder. The [numerical observations](observations.json.gz) include all slots. [Delivery](delivery.csv) includes any unfinished blocks. The [estimates](estimates.csv) give literal decisions, relaxed labels and first-token rankings separately, with ties unresolved. The sign of X versus Y is converted to card identity using the original design. Forward in the unrelated condition is an arbitrary orientation. Strict rates in the file weight each mapping and order by one quarter. The table above expands the dictionary counts to individual presentations.

Intervals are the 2.5th and 97.5th percentiles of 10,000 paired resamples of the 16 planned scenario blocks with seed 291529. Each draw uses the same blocks for both conditions. Empty draws are counted separately. Partial coverage and rare baseline passes can give unstable or degenerate intervals. The [block file](blocks.csv) includes leave-one-out estimates. Lower and upper change gaps assign unresolved exchanges adversarially. These comparisons are descriptive and were selected after seeing the reference results.
