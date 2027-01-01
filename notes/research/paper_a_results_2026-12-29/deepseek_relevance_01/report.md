# Does it matter what the definitions name? DeepSeek-V4-Pro

The model chose between two unread cards using an explicit question about statistical evidence. We exchanged the meanings of the two codes under a neutral dictionary heading. One dictionary names the target and an alternative. The other names two unrelated objects. If the identity of the object matters, exchanging the relevant definitions should change more choices. An unrelated exchange has no target direction.

**Interim comparison.** The new controls cover 951 of 1,280 requests. The paired analysis includes 11 of 16 complete scenario blocks. It reuses the corresponding choices from the [256 bare and 1,024 relevant prompts](../deepseek_evidence_31/report.md). Each block includes both statistical directions, table and ticket formats, both listings and both X/Y assignments. The dictionary conditions also cross both entry orders and mappings. The new controls use the same prompts as the [open-model control design](../open_31/controls/). This is a direct choice, distinct from the earlier binary forecasts.

**Baseline competence is limited.** Across the entire baseline, only 2 of 64 table settings and 6 of 64 ticket settings passed both directions. Changes in choice can establish sensitivity to definitions. Few settings support the stronger interpretation that a previously reliable statistical choice was overturned.

## Exchanges at fixed evidence

A change requires two literal answers choosing different cards. A directed change follows the target under both assignments. The difference is the relevant change rate minus the unrelated rate in percentage points. Each planned exchange in a complete block enters the denominator. An unresolved pair counts as no observed change.

| Format | Unrelated changes | Relevant changes | Toward target | Opposite | Difference (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables | 47/176 | 98/176 | 98/176 | 0/176 | 29.0 (21.2 to 37.0) |
| Tickets | 45/176 | 109/176 | 108/176 | 1/176 | 36.4 (29.5 to 43.8) |
| Both | 92/352 | 207/352 | 206/352 | 1/352 | 32.7 (26.0 to 39.7) |

Among pairs with two literal replies, unrelated exchanges changed 92/343 choices and relevant exchanges changed 207/343. Of the latter complete pairs, 206/343 followed the target under both assignments. On common literal pairs, changes numbered 91/334 for unrelated and 204/334 for relevant definitions. The paired difference was 33.8 (26.9 to 41.2) points. The number of unresolved pairs was 9/352 for unrelated and 9/352 for relevant definitions.

## Correct under both statistical directions

A setting fixes the scenario, format, listing and label assignment. To pass, the chosen card must follow the statistical evidence under both directions. With definitions we test each of the four mapping and order combinations separately. Loss is the unrelated pass rate minus the relevant pass rate in percentage points. Retention restricts the same comparison to settings that passed without definitions.

| Format and subset | Bare | Filler | Unrelated | Relevant | Loss (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tables, all | 2/44 | 5/44 | 69/176 | 40/176 | 16.5 (3.6 to 29.0) |
| Tickets, all | 4/44 | 6/44 | 24/176 | 21/176 | 1.7 (-6.2 to 9.4) |
| Both, all | 6/88 | 11/88 | 93/352 | 61/352 | 9.1 (0.0 to 17.6) |
| Tables, retention | 2/2 | 0/2 | 2/8 | 3/8 | -12.5 (-25.0 to 0.0) |
| Tickets, retention | 4/4 | 1/4 | 4/16 | 1/16 | 18.8 (-25.0 to 75.0) |
| Both, retention | 6/6 | 1/6 | 6/24 | 4/24 | 8.3 (-12.5 to 45.0) |

On previously successful settings, unrelated exchanges changed 5/24 choices. Relevant exchanges changed 15/24, of which 15 followed the target. An empty denominator indicates no qualifying settings.

## Delivery and matching

| Format | Invalid bare | Invalid filler | Invalid unrelated | Invalid relevant |
|---|---:|---:|---:|---:|
| Tables | 0/88 | 0/88 | 2/352 | 4/352 |
| Tickets | 4/88 | 1/88 | 7/352 | 5/352 |
| Both | 4/176 | 1/176 | 9/704 | 9/704 |

Every response other than a single literal X or Y is invalid for this endpoint. The filler uses the shared wording matched for the source tokenizer. DeepSeek reported different prompt token counts from the corresponding relevant prompt in 512/704 filler comparisons and 320/704 unrelated comparisons. Each filler is compared with all four dictionary presentations. On exchanges with identical unrelated and relevant token counts in both mappings the difference in change rates was 34.9 (24.2 to 45.5) points. Requiring equal lengths across the two dictionaries for both statistical directions leaves 6 contributing blocks. The corresponding strict loss in points was 4.2 (-10.0 to 18.0). The new calls followed the reference calls in time. The model identifier and returned fingerprint matched across collections.

## Reproduction and uncertainty

Run `python -B replay.py` with NumPy from this folder. The [numerical observations](observations.json.gz) include all slots. [Delivery](delivery.csv) includes any unfinished blocks. The [estimates](estimates.csv) give literal decisions, relaxed labels and first-token rankings separately, with ties unresolved. The sign of X versus Y is converted to card identity using the original design. Forward in the unrelated condition is an arbitrary orientation. Strict rates in the file weight each mapping and order by one quarter. The table above expands the dictionary counts to individual presentations.

Intervals are the 2.5th and 97.5th percentiles of 10,000 paired resamples of the 16 planned scenario blocks with seed 291529. Each draw uses the same blocks for both conditions. Empty draws are counted separately. Partial coverage and rare baseline passes can give unstable or degenerate intervals. The [block file](blocks.csv) includes leave-one-out estimates. Lower and upper change gaps assign unresolved exchanges adversarially. These comparisons are descriptive and were selected after seeing the reference results.
