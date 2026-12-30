# How the same dictionary changes Gemma’s answers in two formats

**Retrospective analysis of both samples, 30 December 2026.** Changing which code names the pickup target often changes both table answers in the same direction. A strict ranking reversal misses that dependence. With colored tickets the answers usually move in opposite directions. The distinction held in every code block and every house when comparing the two candidate rules. It describes replies to these prompts. It does not identify an internal algorithm.

## What the three rules predict

Gemma forecasts whether a fixed pickup is more likely to succeed than fail. Code A and code B are fixed statistical identities within a house. A positive sign means the observed code is A for $x$, A is favored by occupancy for $r$, and A denotes the target for $m$. Negative signs select B. We recover these identities from the roster, displayed code, conditional counts and definitions, independently of their order. Each response is a literal Yes or No. Yes is positive.

The correct response follows $xr$. The **name rule** follows $xm$, predicting Yes when the displayed code names the target. The **agreement rule** follows $rm$, predicting Yes when the code naming the target is favored by occupancy, even if the other code is displayed.

| Observed | Favored | Names target | Correct | Name | Agreement |
|---|---|---|---|---|---|
| A | A | A | Yes | Yes | Yes |
| A | A | B | Yes | No | No |
| A | B | A | No | Yes | No |
| A | B | B | No | No | Yes |
| B | A | A | No | No | Yes |
| B | A | B | No | Yes | No |
| B | B | A | Yes | No | No |
| B | B | B | Yes | Yes | Yes |

The product of the alternatives is $xr$. They agree whenever the correct answer is Yes. Only correct-No cases distinguish them. Their overall match rates are therefore related.

## Rule matches and counterexamples

Each panel has 2,048 mapped replies in 64 houses and 16 code-pair blocks. Both rules, listings, mappings, definition orders and observed codes are crossed. The bare condition adds 512 replies per panel. All 10,240 short replies were literal. We verified the sealed inputs, journals, tokenizer renderings, model revision, FP32 configuration and unique input hashes against the [source checks](checks.json). A second reconstruction from published per-prompt exports reproduces the tables. Both inventories informed the hypotheses.

| Panel | Correct | Name | Agreement | Better alternative, 95% block interval | Better alternative on 1,024 disagreements | Correct on disagreements |
|---|---:|---:|---:|---|---:|---:|
| Original tables | 1,019 | 1,141 | 1,877 | Agreement 91.65% [89.84, 93.41] | 880 | 498 |
| Fresh tables | 1,007 | 1,153 | 1,881 | Agreement 91.85% [89.75, 93.90] | 876 | 494 |
| Original tickets | 1,093 | 1,977 | 965 | Name 96.53% [95.61, 97.46] | 1,018 | 518 |
| Fresh tickets | 1,083 | 1,989 | 967 | Name 97.12% [96.14, 98.05] | 1,023 | 513 |

Yes counts below are out of 512 per cell. The highlighted rows distinguish the alternatives. All other answers were No. On fresh tickets there is just one [exception](exceptions.csv) to the name rule within the two distinguishing rows. Yet in conflict when the other object is displayed, the same rule predicts No and the model says No 454 times when Yes would be correct.

| Relation | Displayed referent | Original tables | Fresh tables | Original tickets | Fresh tickets |
|---|---|---:|---:|---:|---:|
| Agreement | Target | 503 | 503 | 511 | 512 |
| **Agreement** | **Other** | 447 | 447 | 0 | 0 |
| **Conflict** | **Target** | 79 | 83 | 506 | 511 |
| Conflict | Other | 18 | 10 | 64 | 58 |

On a balanced panel each saturated coefficient is the mean signed response times the corresponding product of signs. The match rate for a candidate product is half of one plus that coefficient. The largest coefficients are 0.833 and 0.837 for agreement on tables and 0.931 and 0.942 for name on tickets. Across the four panels the absolute intercept, single-variable and three-way coefficients are all below 0.056. See [all contrasts and reversed signs](contrasts.csv).

The table advantage for agreement over name is 35.94 points [33.11, 38.77] originally and 35.55 [31.84, 38.96] fresh. The ticket advantage for name over agreement is 49.41 [48.73, 49.90] and 49.90 [49.71, 50.00]. Their sum is 85.35 points [82.52, 88.28] and 85.45 [81.74, 88.96]. This sum ranges from −200 to 200 points. We paired both formats within 10,000 resamples of the 16 code blocks, seed 291529. [Intervals](intervals.csv), [block omissions](omissions.csv) and [house, block, listing, definition order and rule splits](strata.csv) keep repeated observations together.

The advantage persists separately under each listing, dictionary order and assignment direction. Even a lookup table that memorizes the most frequent response for each house, observed code, assignment direction and statistical listing, ignoring the dictionary, can match at most 1,195 of 2,048 answers in any panel. Memorizing the displayed code string alone matches at most 1,093. See [in-sample ceilings](competitors.csv). Gold and first position coincide in these archives. Their separate contributions remain unidentified.

## Forecast changes versus ranking reversals

Each exchange holds house, rule, listing and definition order fixed. There are 512 exchanges of ordered answer pairs and 1,024 individual code comparisons per panel. Together means both answers change from Yes to No as agreement becomes conflict. Toward the name means Yes/No becomes No/Yes from aligned to exchanged. Reverse directions and unresolved counts are all zero in these four panels.

| Panel | Together | Toward name | One changes | Neither changes | Individual replies changed |
|---|---:|---:|---:|---:|---:|
| Original tables | 368 | 0 | 117 | 27 | 853/1,024 |
| Fresh tables | 364 | 0 | 129 | 19 | 857/1,024 |
| Original tickets | 0 | 441 | 71 | 0 | 953/1,024 |
| Fresh tickets | 0 | 453 | 59 | 0 | 965/1,024 |

The [full matrices](matrices.csv) provide both orientations. Each pair is ordered A then B. U denotes an unresolved pair. Every two-answer change counts twice and a one-answer change counts once for the individual rate.

## After requiring correct bare replies

For a qualifying listing the model must answer both codes correctly under both rules before any definitions. Each qualifying listing contributes four exchanges. Requiring both listings is a separate, stricter check. The eligible groups differ by format.

| Panel | Listings of 128 | Houses and blocks | Preferred matches | Any change | Together | Toward name | Correct pairs in agreement | Correct pairs in conflict |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Original tables | 50 | 37 in 15 | 734/800 | 192/200 | 142 | 0 | 25/200 | 0/200 |
| Fresh tables | 48 | 35 in 15 | 691/768 | 182/192 | 125 | 0 | 27/192 | 0/192 |
| Original tickets | 8 | 6 in 5 | 125/128 | 32/32 | 0 | 29 | 32/32 | 0/32 |
| Fresh tickets | 8 | 6 in 5 | 126/128 | 32/32 | 0 | 30 | 32/32 | 0/32 |

Both listings qualify in 13 table houses per sample, spanning nine and seven blocks. Joint shifts remain 78/104 and 68/104. Only two ticket houses qualify per sample. The listing-level ticket filters leave 22 and 21 bootstrap samples empty. The both-listing filters leave 1,109 and 1,166 empty. Intervals use nonempty draws. These diagnostics support dependence in selected cases. The weak ticket baseline limits claims about overriding competent evidence use.

## Other protocols and work in progress

In BF16 comparative prose, Gemma’s short answers match correctness, name and agreement 1,479, 1,581 and 1,085 times out of 2,048. Qwen3.8 says Yes 2,046 times. The two alternatives offer little explanation of that response bias. On matched Gemma subsets, correct mapped answers rise from 180 to 256 of 256 with native reasoning and from 369 to 512 of 512 with explicit calculation. Qwen rises from 898 to 1,789 of 1,792 with native reasoning and from 257 to 493 of 512 with calculation, with 19 mapped outputs truncated. These are separately matched cohorts. They do not establish deliberative recovery on tables or tickets.

The [frozen 16 houses](../strict_baseline/sample.json) reproduce the short pattern with 470/512 agreement matches on tables and 499/512 name matches on tickets. Both FP32 reasoning modes were pending on Futurama at the scheduler check. The two original DeepSeek formats have only 172 and 171 observed mapped replies, respectively. Tables match agreement 96 times and name 98 times. Tickets match name 113 times and agreement 81 times. The interrupted sample provides a counterexample to assuming the same table pattern across models. The [separate hosted checkpoint](../deepseek_formats_1236/report.md) retains all missing positions. Hosted event questions use separate success and failure panels, reversing failure answers for analysis. Only eight mapped literal native event answers are available across those panels.

At the 14:53 UTC scheduler check on 30 December, seven common-protocol score jobs were pending on ICE. Llama 3.1 8B, OLMo 2 7B, Mistral 7B v0.3, Qwen3 8B and Qwen3.5 9B require the full score panel. Gemma and Qwen3.8 reuse their original order and await the other order. None of these jobs supplies short generations. Gemma prose reasoning continues on ICE. Two Qwen calculation batches were running on Futurama, with the final native batch pending. Hosted acquisition is paused. The archived alternative labels, numerical readouts, synonym and unrelated dictionary scores, and planned hosted comparison use different materials, questions or readouts.

[Prospective controls](design.md) are sealed separately for 6,784 new short responses. The controller waits for the earlier matched reasoning study to close. No new control outcome is included. No additional model was selected. For the manuscript, report the two distinct forms of forecast change and the limitations on baseline competence. Reserve claims of a mechanism, independent prospective confirmation, cross-model generality or sensitivity to gold for the relevant tests.

## Reproduce offline

Run the commands here with Python and NumPy.

```sh
python -B analyze.py
python -B competitors.py
python -B summary.py
```

[Compact manuscript table](compact.csv) · [Fits](fits.csv) · [Cells](cells.csv) · [Exchange counts](exchanges.csv) · [Conditional accuracy](conditions.csv) · [Coverage](coverage.csv) · [Random assignment](random.csv) · [Truth table](truth.csv) · [Control manifest](design.json)

The coded [local observations](observations.json.gz) and [hosted observations](hosted.json.gz) omit text. In the fits, use the resolved column as denominator and inspect unresolved counts. Threshold rows test the sign of candidate log odds separately from literal replies. Worked explanations have no final-boundary score. A zero candidate gap is unresolved. Contrast rows marked unbalanced are descriptive signed products only. The original and fresh groups are separate. Matched and paired rows reuse subsets. Random assignment is diagnostic only. In the compact file, one denotes qualification within the same listing. For the control release, [controls.py](controls.py) accepts the local archive, coded new observations and output directory.
