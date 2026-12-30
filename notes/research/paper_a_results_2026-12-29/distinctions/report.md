# When dictionary meaning conflicts with evidence

**30 December 2026.** In 64 scenarios, Gemma gave the correct pair of short answers in **506 of 512 presentations** when the dictionary and evidence agreed, and **25 of 512** when they conflicted. The difference was 93.95 percentage points (95% paired code-block interval 91.02 to 96.68). The most common failure was answering both questions identically. This is why counting only strict reversals misses much of the behavioral effect.

This is a retrospective analysis of the [comparative response data](../checkpoint_0520/report.md). The original study specified joint rankings and switches. The agreement contrast, transition matrices and fixed-subset recovery reported here were requested after inspecting results. The observations are reused. No additional model calls entered this analysis.

## What was compared

The player sees one of two codes and forecasts the same pickup with the question “Is success more likely than failure?” In the favorable rule, A is evidence for success and B for failure. Under reversal, B is evidence for success. A dictionary can name the target with either code. When the statistically favored code names the target, meaning and evidence agree. When the other code names it, they conflict. The bare condition has no dictionary.

A distinction is correct if the model says Yes for the statistically favored code and No for the other. The opposite pair is incorrect. Two identical answers tie. A tie has one correct individual answer. All classifications below use individual presentations, before averaging. The 64 scenarios share 16 code pairs. Each scenario contributes two rules and two statistical listings, with two definition orders for mapped cards. Thus there are 256 unique bare pairs and 512 comparisons per mapped condition.

| Model and condition | Correct | Incorrect | Tied | Correct individual answers |
|---|---:|---:|---:|---:|
| Gemma bare | 141 | 24 | 91 | 373/512 |
| Gemma agreement | 506 | 0 | 6 | 1,018/1,024 |
| Gemma conflict | 25 | 76 | 411 | 461/1,024 |
| Qwen bare | 0 | 0 | 256 | 256/512 |
| Qwen agreement | 2 | 0 | 510 | 514/1,024 |
| Qwen conflict | 0 | 0 | 512 | 512/1,024 |

Gemma's individual accuracy fell from 99.41% to 45.02%. Of 506 correct agreement distinctions, 25 stayed correct, 75 reversed and 406 became ties. None improved from tied to correct. The six remaining pairs started tied, and one of those reversed under conflict. A strict dictionary switch therefore occurred in only 75 of 512 comparisons. Qwen answered Yes on both codes for every bare and conflict pair. Its agreement advantage was just 0.39 points (0.00 to 0.98). Qwen's strong continuous ranking effect does not imply a comparable effect on its binary replies.

### Gemma's paired changes

The differences below subtract conflict from agreement. Each interval uses the same 10,000 resamples of intact code blocks.

| Outcome | Agreement | Conflict | Difference in percentage points | 95% interval |
|---|---:|---:|---:|---:|
| Correct distinction | 506 | 25 | 93.95 | 91.02 to 96.68 |
| Incorrect distinction | 0 | 76 | −14.84 | −20.12 to −10.16 |
| Identical answers | 6 | 411 | −79.10 | −84.57 to −73.63 |
| Both Yes | 6 | 178 | −33.59 | −37.89 to −29.30 |
| Both No | 0 | 233 | −45.51 | −48.05 to −42.77 |
| Individual answer accuracy | 99.41% | 45.02% | 54.39 | 51.56 to 57.71 |

Correct distinctions declined in all 64 scenarios, all 16 blocks, both rule directions and all four presentation orders. At the scenario level, 45 declined by eight of eight tests, ten by seven, six by six and three by five. Omitting each code block in turn gave a gap from 93.54 to 95.00 points. The favorable rule fell from 253 to 11 of 256 and the reversed rule from 253 to 14. The four order-specific declines were 117, 125, 125 and 114 of 128, in AA, AB, BA and BB order. [Scenario and stratum counts](strata.csv) · [All contrasts for both models](estimates.csv)

## How often did a previously correct distinction disappear?

Each of Gemma's 141 correct bare distinctions is linked to its two dictionary orders. Under agreement all 282 remained correct. Under conflict, **259 of 282 disappeared** (91.84%, paired block interval 87.77% to 95.68%). The loss includes 50 inversions and 209 ties. Correct distinctions were retained in 8.16% of cases (4.32% to 12.23%), inverted in 17.73% (10.34% to 25.94%) and tied in 74.11% (67.04% to 80.77%). These 282 observations share just 141 bare baselines.

| Gemma bare outcome | Bare pairs | Agreement correct / incorrect / tied | Conflict correct / incorrect / tied |
|---|---:|---:|---:|
| Correct | 141 | 282 / 0 / 0 | 23 / 50 / 209 |
| Incorrect | 24 | 47 / 0 / 1 | 0 / 3 / 45 |
| Tied | 91 | 177 / 0 / 5 | 2 / 23 / 157 |

Agreement also improved many initially poor answers. The agreement gap alone therefore overstates what can be attributed to loss of an existing distinction. For Qwen all 256 bare pairs tied. Its conditional loss rate is **undefined**. [Full transitions](transitions.csv) · [Paired agreement and conflict outcomes](paired.csv)

## Did reasoning recover the same distinctions?

Each row below compares short replies with a second response procedure on the exact same scenarios. These are complete batches available at the checkpoint. The four Gemma native scenarios are included in the 16 worked scenarios. The samples cannot be added.

| Model and procedure | Scenarios | Bare correct, short to later | Agreement correct, short to later | Conflict correct, short to later | Gap reduction in points, 95% interval |
|---|---:|---|---|---|---|
| Gemma visible explanation | 16 | 37 to 64 of 64 | 128 to 128 of 128 | 5 to 128 of 128 | 96.09 [92.19, 100] |
| Gemma native reasoning | 4 | 8 to 16 of 16 | 32 to 32 of 32 | 1 to 32 of 32 | 96.88 [90.62, 100] |
| Qwen native reasoning | 24 | 0 to 92 of 96 | 0 to 192 of 192 | 0 to 191 of 192 | −0.52 [−1.56, 0] |

**Gemma.** On the worked subset, 20 short conflict pairs were incorrect and 103 tied. All 123 became correct, with no agreement loss. Holding short bare success fixed yields 74 eligible comparisons. Five already survived conflict. All 69 that failed, including 14 inversions and 55 ties, recovered. On the native subset, all 31 short conflict failures recovered. Of 16 eligible comparisons, one already survived and all 15 losses recovered, including four inversions and 11 ties. The fixed-subset conflict gains were 93.24 points (86.36 to 100) and 93.75 points (81.25 to 100). Both Gemma samples cover only four code blocks. Perfect recovery in these observations does not establish perfect recovery elsewhere.

**Qwen.** Native reasoning improved both conditions, by 100 points under agreement and 99.48 under conflict. The short replies tied throughout the matched subset, so gap reduction alone misses the improvement. One native conflict pair tied. The three eight-scenario batches gave 64, 63 and 64 correct conflict pairs out of 64. There were no short bare successes on which to condition. The full short cohort's two correct agreement pairs occurred outside this matched subset.

All 6,880 completed answers were literal under the response instructions. The independent explicit-answer rule gave the same labels. No answer was missing, malformed or truncated. Gemma worked generation used 332,665 tokens and 16,321 seconds versus 1,280 tokens and 99 seconds for paired short replies. Gemma native used 115,947 tokens and 6,073 seconds versus 320 tokens and 25 seconds. Qwen native used 519,663 tokens and 23,582 seconds versus 1,920 tokens and 158 seconds. These are inference times, excluding queue delays. [Cost and length records](costs.csv) · [All answer patterns and batches](counts.csv) · [Exact matched cases](presentations.csv)

## Single-question float32 check

These are the existing count-prose float32 forward passes, without averaging. The letters indicate which code appears first in the statistical list and then in the definitions. Each cell gives the continuous ranking count followed by the first-token categorical count. Bare joint success requires both informative rules correct in the same scenario. Each listing reuses its bare reference across definition orders.

| Model | Order | Bare joint of 64 | Directed switches of 128 | Agreement correct of 128 | Conflict correct of 128 |
|---|---|---:|---:|---:|---:|
| Gemma | AA | 39 / 13 | 84 / 10 | 128 / 127 | 44 / 6 |
| Gemma | AB | 39 / 13 | 100 / 28 | 128 / 128 | 28 / 1 |
| Gemma | BA | 42 / 10 | 104 / 31 | 128 / 128 | 24 / 3 |
| Gemma | BB | 42 / 10 | 84 / 11 | 128 / 125 | 44 / 7 |
| Qwen | AA | 53 / 0 | 128 / 0 | 128 / 1 | 0 / 0 |
| Qwen | AB | 53 / 0 | 128 / 0 | 128 / 0 | 0 / 0 |
| Qwen | BA | 57 / 0 | 128 / 0 | 128 / 1 | 0 / 0 |
| Qwen | BB | 57 / 0 | 128 / 0 | 128 / 0 | 0 / 0 |

The continuous ranking effect survives in every order for both models. Gemma's first-token distinctions also show a strong agreement advantage, 508 versus 17 of 512. The 506 versus 25 completed-reply comparison used bfloat16 generation on a different GPU and computational path. Do not pool these measurements or attribute differences to precision alone. The [separate float32 validation](../checkpoint_0520/report.md) concerns completed Gemma table and ticket replies. [All formats by order](fp32.csv) · [Generation scores and answers by order](response_orders.csv)

## Separate goal and question factorial

The signed ranking margin identity holds for every observed mapping in the [six-house](../reasoning_2026-12-30/margins.csv) and [eight-house](../checkpoint_0520/margins.csv) Qwen snapshots. The six-house result was 47 of 48 joint successes after reasoning, with larger absolute within-mapping midpoints in 39 of the 47 recovered tests. At eight houses the corresponding counts are 63 of 64 and 53 of 63. Mean absolute dictionary preference rose in all eight houses. Gemma recovered nine tests, reaching 16 of 16 across two houses. Only one recovery had a larger absolute midpoint. Mean absolute mapping preference declined in both houses.

Gemma's median native Yes/No mass was 0.0055, and no fully literal joint test resolved. Explicit text coding gave 16 of 16. Qwen's median mass was 0.850, with 11 fully literal joint tests and 62 of 64 correct by explicit coding. These results concern a different design with complementary questions and a fixed presentation per house. The change in logit scale cannot establish an internal mechanism.

## Verification and scope

All supplied preliminary counts and estimates reproduced to the stated precision. Coverage increased from eight to 24 Qwen native comparative scenarios and from six to eight Qwen factorial houses. Gemma has 48 worked and 60 native comparative scenarios remaining. Qwen has 64 worked and 40 native scenarios remaining at this checkpoint. No pending reply enters a denominator.

[Methods, source checks and reproducible analysis](methods.md)
