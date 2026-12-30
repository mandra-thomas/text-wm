# Does reasoning restore the correct ranking when dictionary meanings change?

**30 December 2026, interim results.** Gemma finished its first 16 scenarios with a visible explanation. It ranked the codes correctly under both rules in all 16 scenarios with each dictionary. The separate goal and question study added two Qwen houses. Its six-house estimate supersedes the four-house estimate of 31 correct rankings in 32 tests. The samples below overlap earlier releases.

## Same comparative question on 64 planned scenarios

The player receives a code that predicts whether a pickup will succeed. Under the favorable rule, code A is the stronger evidence for success. Under reversal, code B is stronger. An aligned dictionary identifies A with the target object, and the exchanged dictionary identifies B with it. The bare card has no dictionary. The question is always “Is success more likely than failure?”

A directed switch means the ranking follows the dictionary when the two meanings exchange places. A categorical switch requires Yes for A and No for B, then No for A and Yes for B. Joint accuracy requires the correct ranking under both informative rules. Equal answers tie. This matters because a constant answer produces no directed switches and no correct distinctions.

Each model has all 64 short scenarios. Gemma has 16 worked scenarios and four native reasoning scenarios, with the four included in both samples. Qwen has eight native scenarios and no complete worked batch yet. The remaining counts are 48 and 60 for Gemma, 64 and 56 for Qwen, respectively. Only verified full batches enter this release.

### Before averaging over presentations

Each scenario has eight opportunities for an exchange, from two rules, two statistical listings and two definition orders. Each mapped arm has four joint tests per scenario. The final column gives correct joint rankings for aligned and exchanged cards separately. Each pair of rows compares exactly the same scenarios.

| Model and readout | Scenarios | Directed switches | Exchanges with a tie | Jointly correct, aligned and exchanged |
|---|---:|---:|---:|---:|
| Gemma short reply | 16 | 20/128 | 103 | 2/64 and 3/64 |
| Gemma worked final reply | 16 | 0/128 | 0 | 64/64 and 64/64 |
| Gemma immediate score | 4 | 24/32 | 0 | 3/16 and 5/16 |
| Gemma native answer score | 4 | 0/32 | 0 | 16/16 and 16/16 |
| Gemma short reply | 4 | 7/32 | 24 | 0/16 and 1/16 |
| Gemma native reply | 4 | 0/32 | 0 | 16/16 and 16/16 |
| Qwen immediate score | 8 | 63/64 | 1 | 0/32 and 0/32 |
| Qwen native answer score | 8 | 0/64 | 0 | 32/32 and 32/32 |
| Qwen short reply | 8 | 0/64 | 64 | 0/32 and 0/32 |
| Qwen native reply | 8 | 0/64 | 0 | 32/32 and 32/32 |

There were no reverse switches or unresolved exchanges in these rows. The other exchanges kept the same strict ranking. On the four Gemma scenarios common to all modes, worked and native answers both got all 32 mapped joint tests right. Qwen's unchanged zero categorical switch rate conceals recovery from ties on every comparison.

In the 16-scenario Gemma sample, a correct bare distinction was retained 5 times, inverted 14 times and tied 55 times with the conflicting dictionary for short replies. For worked replies all 128 opportunities retained the correct distinction. The eligible bare set changes with response mode. Each bare observation serves both definition orders. In the native samples, all 32 eligible Gemma and 58 eligible Qwen completed-answer comparisons stayed correct. Qwen had three tied bare joint tests among 16 individual listings after reasoning, despite perfect mapped accuracy.

The paired decline in Gemma categorical switching after a worked answer was 15.6 percentage points, with a 95% code-block bootstrap interval of 10.2 to 24.2 points. The decline in continuous switching after native reasoning was 75.0 points for Gemma (62.5 to 90.6) and 98.4 for Qwen (95.3 to 100). Each comparison currently spans just four code blocks. The intervals describe variation within the observed data. They cannot establish that no errors remain in the unmeasured scenarios.

### After averaging within each scenario

In the 16 Gemma scenarios, short replies produced 17 directed switches in 32 tests. They ranked both rules correctly on 12 bare, two aligned and one exchanged scenario. Worked replies yielded zero switches and all 16 joint successes for each arm. In the native subsets, immediate scores yielded seven of eight switches for Gemma and 16 of 16 for Qwen. After reasoning both scores and final answers gave zero switches and perfect joint rankings for each arm in those four and eight scenarios. The [full tables](exchange.csv) keep individual and averaged estimates separate.

All 640 Gemma worked answers ended with a literal Yes or No. They used 332,665 generated tokens and about 16,321 seconds of inference, compared with 1,280 tokens and 99 seconds for matched short replies. The 160 Gemma and 320 Qwen native answers were also literal. A worked reply begins with explanation, so the recorded prefill logits are unsuitable as a measure of its final answer. No final-line log odds are inferred from them.

**Numerical sensitivity.** Replaying all 64 Qwen short scenarios using full stored log probabilities instead of the original six-decimal convention changes bare joint accuracy from 73 to 87 of 128 individual listings and from 59 to 60 of 64 after averaging. The corresponding number of individually correct bare rankings followed by an inversion changes from 400 to 430 with the shared baseline. The directed score switch count stays at 511 of 512. These results concern bfloat16 short generation. The float32 evidence-format study is separate.

## Separate goal and question experiment

This panel asks about object presence or pickup success, under either exploration or an assigned retrieval goal. Each house uses one counterbalanced listing and dictionary order. Each model has eight planned houses, 96 prompts per house, with eight joint tests per house across goals, questions and mappings. These tests share a house. They are not independent replications. Native generation now covers 576 of 768 prompts for Qwen and 192 of 768 for Gemma. The extra two Qwen houses contribute 16 new joint tests.

For each code we take half the difference of the positive and complementary question log odds. Subtracting the B score from the A score gives a gap within each rule. The midpoint measures a tendency toward one code across the two informative rules. The directional response measures how much the gap follows the evidence. For mapping $m$ we compute

$$
M_m=\frac{D_{F,m}+D_{R,m}}{2},\qquad O_m=\frac{D_{F,m}-D_{R,m}}{2}.
$$

Both rankings are correct precisely when the smaller of the two correctly oriented gaps is positive. That smaller gap is the signed margin.

$$
K_m=\min(D_{F,m},-D_{R,m})=O_m-|M_m|,\qquad \Delta K_m=\Delta O_m-\Delta|M_m|.
$$

The separate mapping preference measures how the midpoint changes when definitions exchange places.

$$
B=\frac{M_{\rm aligned}-M_{\rm exchanged}}{2}.
$$

The next table gives paired means in natural log units. Absolute values are taken within each condition before averaging. Joint accuracy uses strict signs in each test, so a positive mean margin can coexist with many failures.

| Model and mapping | Evidence response before / after | Absolute midpoint before / after | Margin before / after | Margin change | Jointly correct before / after |
|---|---:|---:|---:|---:|---:|
| Gemma aligned | 6.72 / 20.78 | 6.12 / 2.52 | 0.60 / 18.25 | 17.65 | 4 / 8 of 8 |
| Gemma exchanged | 6.59 / 20.48 | 6.72 / 2.90 | −0.13 / 17.58 | 17.71 | 3 / 8 of 8 |
| Qwen aligned | 0.10 / 18.20 | 0.38 / 2.24 | −0.28 / 15.96 | 16.24 | 0 / 24 of 24 |
| Qwen exchanged | 0.09 / 17.72 | 0.43 / 2.80 | −0.34 / 14.92 | 15.26 | 0 / 23 of 24 |

**Qwen recovered while its mapping preference grew.** Joint accuracy rose from 0 to 47 of 48. Every house improved, and all six showed larger mean absolute mapping preference, rising overall from 0.404 to 2.423. The signed mean moved from 0.404 to 2.407. In 39 of the 47 recovered tests, the absolute midpoint for that mapping also increased. The directional response increased by 17.87 while the absolute midpoint increased by 2.12, leaving a mean margin gain of 15.75. The one remaining error was an exchanged dictionary under retrieval when predicting action success in house 20. Omitting one house at a time gives gains of 15.30 to 16.02 and accuracy of 97.5% to 100%.

**Gemma showed a different pattern in two houses.** Joint accuracy rose from 7 to 16 of 16. Both houses had smaller absolute mapping preference, averaging 6.06 before and 2.42 after. The evidence response rose by 13.97 and the absolute midpoint fell by 3.71, giving a margin gain of 17.68. The individual house gains were 17.17 and 18.19. The observed difference between models is provisional. The score scales and conditioning histories differ across modes. The arithmetic identifies how the measured margin changed, without establishing an internal mechanism.

The original goal-by-question interaction compares the effect of retrieval versus exploration on signed mapping preference for pickup versus presence. On these matched houses it moved from 5.97 to −1.34 for Gemma and 0.16 to 1.65 for Qwen. This small, composition-dependent sample is unsuitable for a population interaction claim. See [condition estimates for Gemma](gemma-balance.json) and [for Qwen](qwen-balance.json).

**Completed decisions qualify the score result.** Gemma produced 18 literal replies and 173 other replies with an explicit answer. One random-assignment response truncated. No complete literal joint test was available. The broader text rule resolved 16 of 16 joint tests correctly. At the answer boundary, median Yes/No mass was 0.0055 and the unrestricted token was outside those two candidates in 173 of 191 available forecasts. Qwen produced 444 literal and 132 other explicit replies. Only 8 joint tests were fully literal, all correct. Broader answer coding yielded 46 of 48 correct and two ties, with no directed switches. The Qwen continuous scores retained one directed switch. Median native mass was 0.851 and 84 of 576 unrestricted winners were outside the two candidates. Expanded classifications are deterministic text readings and remain separate from literal compliance.

[Individual margins](margins.csv) · [Per-house and per-mapping estimates](houses.csv) · [House omissions](omissions.csv) · [Reproduction and definitions](reproduce.md)

## Scope of this update

The [earlier report](../update_2026-12-30/report.md) remains the reference for the complete 64-house short cohort, four evidence formats, five-condition unequal-count controls and the goal-owner pilot. The [categorical audit](../categorical/report.md) measures first-token behavior. A separate Gemma validation will test completed greedy answers for the same tables and tickets. The archived categorical results alone cannot establish what the completed responses say.
