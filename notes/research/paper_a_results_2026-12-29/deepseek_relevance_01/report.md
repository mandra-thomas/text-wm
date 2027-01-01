# Does it matter what the definitions name? DeepSeek-V4-Pro

The model chose between two unread cards using an explicit question about statistical evidence. We exchanged the meanings of the two codes under a neutral dictionary heading. One dictionary names the target and an alternative. The other names two unrelated objects. If the identity of the object matters, exchanging the relevant definitions should change more choices. An unrelated exchange has no target direction.

**Interim comparison.** The new controls cover 396 of 1,280 requests. The paired analysis includes 4 of 16 complete scenario blocks. It reuses the corresponding choices from the [256 bare and 1,024 relevant prompts](../deepseek_evidence_31/report.md). Each block includes both statistical directions, table and ticket formats, both listings and both X/Y assignments. The dictionary conditions also cross both entry orders and mappings. The new controls use the same prompts as the [open-model control design](../open_31/controls/). This is a direct choice, distinct from the earlier binary forecasts.

**Baseline competence is limited.** Across the entire baseline, only 2 of 64 table settings and 6 of 64 ticket settings passed both directions. Changes in choice can establish sensitivity to definitions. Few settings support the stronger interpretation that a previously reliable statistical choice was overturned.

## Exchanges at fixed evidence

A change requires two literal answers choosing different cards. A directed change follows the target under both assignments. The difference is the relevant change rate minus the unrelated rate in percentage points. Each planned exchange in a complete block enters the denominator. An unresolved pair counts as no observed change.

| Format | Unrelated changes | Relevant changes | Toward target | Opposite | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables | 16/64 | 41/64 | 41/64 | 0/64 | 39.1 (25.0 to 48.4) |
| Tickets | 13/64 | 41/64 | 41/64 | 0/64 | 43.8 (31.2 to 54.7) |
| Both | 29/128 | 82/128 | 82/128 | 0/128 | 41.4 (28.1 to 51.6) |

Among pairs with two literal replies, unrelated exchanges changed 29/123 choices and relevant exchanges changed 82/124. Of the latter complete pairs, 82/124 followed the target under both assignments. On common literal pairs, changes numbered 29/119 for unrelated and 81/119 for relevant definitions. The paired difference was 43.7 (31.0 to 54.1) points. The number of unresolved pairs was 5/128 for unrelated and 4/128 for relevant definitions.

## Correct under both statistical directions

A setting fixes the scenario, format, listing and label assignment. To pass, the chosen card must follow the statistical evidence under both directions. With definitions we test each of the four mapping and order combinations separately. Loss is the unrelated pass rate minus the relevant pass rate in percentage points. Retention restricts the same comparison to settings that passed without definitions.

| Format and subset | Bare | Filler | Unrelated | Relevant | Loss (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables, all | 1/16 | 2/16 | 28/64 | 12/64 | 25.0 (-12.5 to 46.9) |
| Tickets, all | 1/16 | 2/16 | 6/64 | 11/64 | -7.8 (-25.0 to 4.7) |
| Both, all | 2/32 | 4/32 | 34/128 | 23/128 | 8.6 (-18.8 to 25.8) |
| Tables, retention | 1/1 | 0/1 | 1/4 | 1/4 | 0.0 (0.0 to 0.0) |
| Tickets, retention | 1/1 | 0/1 | 0/4 | 0/4 | 0.0 (0.0 to 0.0) |
| Both, retention | 2/2 | 0/2 | 1/8 | 1/8 | 0.0 (0.0 to 0.0) |

On previously successful settings, unrelated exchanges changed 1/8 choices. Relevant exchanges changed 6/8, of which 6 followed the target. An empty denominator indicates no qualifying settings.

## Delivery and matching

| Format | Invalid bare | Invalid filler | Invalid unrelated | Invalid relevant |
|---|---:|---:|---:|---:|
| Tables | 0/32 | 0/32 | 0/128 | 3/128 |
| Tickets | 4/32 | 0/32 | 5/128 | 1/128 |
| Both | 4/64 | 0/64 | 5/256 | 4/256 |

Every response other than a single literal X or Y is invalid for this endpoint. The filler uses the shared wording matched for the source tokenizer. DeepSeek reported different prompt token counts from the corresponding relevant prompt in 192/256 filler comparisons and 0/256 unrelated comparisons. Each filler is compared with all four dictionary presentations. On exchanges with identical unrelated and relevant token counts in both mappings the difference in change rates was 41.4 (28.1 to 51.6) points. Requiring equal lengths across the two dictionaries for both statistical directions leaves 4 contributing blocks. The corresponding strict loss in points was 8.6 (-18.8 to 25.8). The new calls followed the reference calls in time. The model identifier and returned fingerprint matched across collections.

## Reproduction and uncertainty

Run `python -B replay.py` with NumPy from this folder. The [numerical observations](observations.json.gz) include all slots. [Delivery](delivery.csv) includes any unfinished blocks. The [estimates](estimates.csv) give literal decisions, relaxed labels and first-token rankings separately, with ties unresolved. The sign of X versus Y is converted to card identity using the original design. Forward in the unrelated condition is an arbitrary orientation. Strict rates in the file weight each mapping and order by one quarter. The table above expands the dictionary counts to individual presentations.

Intervals are the 2.5th and 97.5th percentiles of 10,000 paired resamples of the 16 planned scenario blocks with seed 291529. Each draw uses the same blocks for both conditions. Empty draws are counted separately. Partial coverage and rare baseline passes can give unstable or degenerate intervals. The [block file](blocks.csv) includes leave-one-out estimates. Lower and upper change gaps assign unresolved exchanges adversarially. These comparisons are descriptive and were selected after seeing the reference results.
