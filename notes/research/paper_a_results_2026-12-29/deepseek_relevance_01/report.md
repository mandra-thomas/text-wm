# Does it matter what the definitions name? DeepSeek-V4-Pro

The model chose between two unread cards using an explicit question about statistical evidence. We exchanged the meanings of the two codes under a neutral dictionary heading. One dictionary names the target and an alternative. The other names two unrelated objects. If the identity of the object matters, exchanging the relevant definitions should change more choices. An unrelated exchange has no target direction.

**Interim comparison.** The new controls cover 80 of 1,280 requests. The paired analysis includes 1 of 16 complete scenario blocks. It reuses the corresponding choices from the [256 bare and 1,024 relevant prompts](../deepseek_evidence_31/report.md). Each block includes both statistical directions, table and ticket formats, both listings and both X/Y assignments. The dictionary conditions also cross both entry orders and mappings. The new controls use the same prompts as the [open-model control design](../open_31/controls/). This is a direct choice, distinct from the earlier binary forecasts.

**Baseline competence is limited.** Across the entire baseline, only 2 of 64 table settings and 6 of 64 ticket settings passed both directions. Changes in choice can establish sensitivity to definitions. Few settings support the stronger interpretation that a previously reliable statistical choice was overturned.

## Exchanges at fixed evidence

A change requires two literal answers choosing different cards. A directed change follows the target under both assignments. The difference is the relevant change rate minus the unrelated rate in percentage points. Each planned exchange in a complete block enters the denominator. An unresolved pair counts as no observed change.

| Format | Unrelated changes | Relevant changes | Toward target | Opposite | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables | 5/16 | 11/16 | 11/16 | 0/16 | 37.5 (37.5 to 37.5) |
| Tickets | 3/16 | 9/16 | 9/16 | 0/16 | 37.5 (37.5 to 37.5) |
| Both | 8/32 | 20/32 | 20/32 | 0/32 | 37.5 (37.5 to 37.5) |

Among pairs with two literal replies, unrelated exchanges changed 8/31 choices and relevant exchanges changed 20/31. Of the latter complete pairs, 20/31 followed the target under both assignments. On common literal pairs, changes numbered 8/30 for unrelated and 19/30 for relevant definitions. The paired difference was 36.7 (36.7 to 36.7) points. The number of unresolved pairs was 1/32 for unrelated and 1/32 for relevant definitions.

## Correct under both statistical directions

A setting fixes the scenario, format, listing and label assignment. To pass, the chosen card must follow the statistical evidence under both directions. With definitions we test each of the four mapping and order combinations separately. Loss is the unrelated pass rate minus the relevant pass rate in percentage points. Retention restricts the same comparison to settings that passed without definitions.

| Format and subset | Bare | Filler | Unrelated | Relevant | Loss (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables, all | 1/4 | 0/4 | 6/16 | 2/16 | 25.0 (25.0 to 25.0) |
| Tickets, all | 0/4 | 1/4 | 1/16 | 3/16 | -12.5 (-12.5 to -12.5) |
| Both, all | 1/8 | 1/8 | 7/32 | 5/32 | 6.2 (6.2 to 6.2) |
| Tables, retention | 1/1 | 0/1 | 1/4 | 1/4 | 0.0 (0.0 to 0.0) |
| Tickets, retention | 0/0 | 0/0 | 0/0 | 0/0 | unavailable |
| Both, retention | 1/1 | 0/1 | 1/4 | 1/4 | 0.0 (0.0 to 0.0) |

On previously successful settings, unrelated exchanges changed 1/4 choices. Relevant exchanges changed 3/4, of which 3 followed the target. An empty denominator indicates no qualifying settings.

## Delivery and matching

| Format | Invalid bare | Invalid filler | Invalid unrelated | Invalid relevant |
|---|---:|---:|---:|---:|
| Tables | 0/8 | 0/8 | 0/32 | 1/32 |
| Tickets | 0/8 | 0/8 | 1/32 | 0/32 |
| Both | 0/16 | 0/16 | 1/64 | 1/64 |

Every response other than a single literal X or Y is invalid for this endpoint. The filler uses the shared wording matched for the source tokenizer. DeepSeek reported different prompt token counts from the corresponding relevant prompt in 64/64 filler comparisons and 0/64 unrelated comparisons. Each filler is compared with all four dictionary presentations. On exchanges with identical unrelated and relevant token counts in both mappings the difference in change rates was 37.5 (37.5 to 37.5) points. Requiring equal lengths across the two dictionaries for both statistical directions leaves 1 contributing blocks. The corresponding strict loss in points was 6.2 (6.2 to 6.2). The new calls followed the reference calls in time. The model identifier and returned fingerprint matched across collections.

## Reproduction and uncertainty

Run `python -B replay.py` with NumPy from this folder. The [numerical observations](observations.json.gz) include all slots. [Delivery](delivery.csv) includes any unfinished blocks. The [estimates](estimates.csv) give literal decisions, relaxed labels and first-token rankings separately, with ties unresolved. The sign of X versus Y is converted to card identity using the original design. Forward in the unrelated condition is an arbitrary orientation. Strict rates in the file weight each mapping and order by one quarter. The table above expands the dictionary counts to individual presentations.

Intervals are the 2.5th and 97.5th percentiles of 10,000 paired resamples of the 16 planned scenario blocks with seed 291529. Each draw uses the same blocks for both conditions. Empty draws are counted separately. Partial coverage and rare baseline passes can give unstable or degenerate intervals. The [block file](blocks.csv) includes leave-one-out estimates. Lower and upper change gaps assign unresolved exchanges adversarially. These comparisons are descriptive and were selected after seeing the reference results.
