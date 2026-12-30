# DeepSeek V4 Pro native reasoning, interim coverage

**30 December 2026, 10:09 UTC checkpoint.** Only one of eight houses has any native reasoning attempts. Two of 64 planned comparisons have all four scores and none has four literal answers. These data cannot yet establish whether reasoning reduces the influence of the dictionary.

## What was matched

We paired each native prompt with the exact system and user messages from the [initial eight houses](../report.md). The question asks about a pickup action that stays fixed as we change the definitions of the two card codes. The two configurations differ in native thinking, output allowance and time of collection. High reasoning allows 8,192 output tokens including reasoning. With thinking disabled the limit was 32. The model identifier was `deepseek-v4-pro`. Both settings request the top 20 candidates and use the same answer position at the start of the visible reply. In the native condition that position follows reasoning.

The planned set contains 576 prompts. The first 37 attempts include four early technical checks counted once, followed by 33 additional attempts. Of the 37, 23 completed, 12 exhausted the output allowance without a visible answer, and two have no usable response. The remaining 539 prompts had yet to be sent at this checkpoint. The matched disabled records had scores and literal answers on all 37 attempted prompts.

| Assignment rule | Attempted | Completed | Reached length limit | No response available |
|---|---:|---:|---:|---:|
| A favors success | 12 | 10 | 1 | 1 |
| Neither card predicts success | 12 | 0 | 11 | 1 |
| B favors success | 13 | 13 | 0 | 0 |

All 23 completed replies had both candidate scores, 13 were literal Yes or No, and 20 were usable after allowing capitalization, surrounding whitespace and final periods. The length stops are concentrated in the equal-probability rule. No native answers are available for that rule, so the checkpoint cannot support a comparison to the random baseline.

## What can be compared

A distinction compares A and B for a fixed rule, wording, listing and definition. Without definitions, four native score pairs were available. Three more were available when definitions agreed with the evidence and three when they conflicted. Each of the three conflict pairs was incorrectly ranked with thinking disabled and correctly ranked with thinking enabled. Only one of those three pairs had two literal native answers. The disabled replies tied on that pair and the native answers distinguished the codes correctly. These observations all come from the same house.

A full exchange compares the two codes under both definitions. We keep each statistical listing and question wording separate, orienting failure questions toward success before ranking. The two complete native score exchanges were different question wordings for the same reversed rule and listing. Both ranked B above A under both definitions. With thinking disabled one followed the target name and one ranked A higher under both definitions. There were no complete exchanges for strict native replies. Allowing minor formatting differences yielded one, which distinguished the codes correctly under both mappings.

The remaining 62 score exchanges and all 64 strict answer exchanges are unresolved. The number of directed switches across the planned set is bounded between 0 and 61 for both scores and literal replies. These bounds let missing values vary while respecting the observed cards, including partially observed comparisons. For example, a literal negative success prediction for A under the aligned mapping already excludes a directed switch even if B is missing. No between-block interval is estimable from a single partially observed house. We report the full roster to make the missingness and order of acquisition explicit.

## Reproduction

Run `python -B replay.py` in this directory. It joins [coded native observations](native.csv.gz) to the [disabled observations](../observations.csv.gz) by house, rule, listing, wording, mapping and card and regenerates [metrics](metrics.json). Blank measurements are unavailable. The fields strict and relaxed encode raw Yes as 1 and No as negative 1. Candidate log probabilities refer to the visible answer position. Token counts are reported only for returned usage. No raw prompts or model text are included.
