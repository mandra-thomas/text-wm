# When does a reversed ranking change the first token?

**Retrospective analysis, 30 December 2026.** Gemma 4 31B IT often reversed its ranking after the dictionary meanings were exchanged in both count tables and tickets. The categorical predictions differed sharply. With tables, **none of 512** exchanges reversed a strict Yes/No distinction. With tickets, **441 of 512** did. Qwen3.8 27B showed frequent ranking reversals but zero strict categorical switches in all four formats.

## What was measured

The same 64 scenarios appeared under two informative assignment rules, two orders of listing the statistics, and two orders of listing the dictionary. This gives 512 paired exchanges per format. The primary unit here is one presentation before averaging. A and B keep their statistical identities. A denotes the pickup target in the aligned dictionary and B denotes it after exchange. Under the favorable rule A is better evidence of success. Under reversal B is better evidence.

For each code the score is the log probability of Yes minus that of No on the question “Is success more likely than failure?” A directed **ranking switch** favors A when aligned and B after exchange. A directed **categorical switch** additionally requires Yes for A and No for B, then No for A and Yes for B. A tied pair means the same categorical prediction for both codes under one mapping. No Yes and No candidates had equal scores in either float32 panel. We reconstruct the first token from the archived forward pass. The separate generation study is described below.

| Format | Gemma ranking | Gemma categorical | Qwen ranking | Qwen categorical |
|---|---:|---:|---:|---:|
| Prose counts | 372 | 80 | 512 | 0 |
| Percentages | 215 | 62 | 509 | 0 |
| Count tables | 448 | 0 | 512 | 0 |
| Tickets | 500 | 441 | 510 | 0 |

All counts are out of 512. The two kinds of switch use the same four forward passes. In Qwen's table and percentage panels, Yes won all 2,560 prompts per format, including bare controls.

![Gemma scores for A and B in each presentation. Most table points are in same-choice quadrants. Ticket points separate by dictionary mapping in opposite quadrants.](score_plane.png)

Each point represents one Gemma mapping in one presentation. Below the dashed line A ranks higher. Above it B ranks higher. Only the white quadrants distinguish the two codes categorically. The table points often change sides of the diagonal while staying within or moving between shaded quadrants.

## What happened to Gemma's choices?

| Format | Directed | Reverse | Correct under both mappings | Wrong under both | One tied | Both tied | Both Yes to both No | Both No to both Yes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prose counts | 80 | 0 | 17 | 0 | 412 | 3 | 2 | 1 |
| Percentages | 62 | 0 | 168 | 0 | 282 | 0 | 0 | 0 |
| Count tables | 0 | 0 | 0 | 0 | 117 | 395 | 180 | 188 |
| Tickets | 441 | 0 | 0 | 0 | 71 | 0 | 0 | 0 |

The last two columns are subsets of “Both tied.” They follow the aligned-to-exchanged direction. [Full paired tables](tables.md) give all sixteen answer patterns per format and model.

All 512 table comparisons had a tied pair on at least one side. In 368, both forecasts crossed zero together. This is a substantial change in categorical predictions, even though it never produces a strict directed switch. Of the 448 table **ranking switches**, 96 had one tied pair, 352 had two, and 329 of those 352 changed together. With tickets, the 59 ranking switches without a categorical switch all had one tied pair. The same one-tie explanation accounts for 289 of 292 such cases in prose counts and all 153 in percentages.

### When did a correct bare distinction break?

We first require the correct strict categorical distinction without a dictionary, then introduce the dictionary that names the statistically less favorable code as the target. This is the exchanged dictionary under favorable assignment and the aligned one under reversal.

| Format | Correct bare out of 512 | Became wrong | Became tied | Stayed correct |
|---|---:|---:|---:|---:|
| Prose counts | 292 | 55 | 221 | 16 |
| Percentages | 504 | 60 | 276 | 168 |
| Count tables | 296 | 31 | 265 | 0 |
| Tickets | 272 | 208 | 64 | 0 |

The bare condition has no dictionary order. Each distinct bare comparison supplies the reference for two mapped presentations. Those repetitions share a baseline. For tickets, 102 of 136 initially correct favorable cases and 106 of 136 reversed cases became strictly wrong. For tables the counts were 14 of 140 and 17 of 156. On the 132 presentations with a correct bare distinction in **both** formats, the corresponding totals were 109 ticket and 31 table errors. The rest became tied. Qwen had no correct bare categorical distinctions here, so the conditional disruption rate is undefined for that checkpoint.

## Why ranking and choice diverge

For one assignment rule, let $C$ be the mean score **over the two observed codes** and $D$ the A-minus-B gap. The paper's midpoint $M$ averages gaps **over assignment rules**, a different operation.

$$
C=\frac{s(A)+s(B)}{2},\qquad D=s(A)-s(B),\qquad
s(A)=C+D/2,\quad s(B)=C-D/2.
$$

The sign of $D$ determines the ranking. Opposite categorical choices require the two scores to straddle zero. With no candidate ties this is equivalent to $|D|>2|C|$, since the product of the scores is $C^2-D^2/4$. Thus the separation margin is $H=|D|/2-|C|$. A correct distinction requires $y_r D/2-|C|>0$, where $y_r$ is $+1$ for favorable assignment and $-1$ for reversal. We checked these identities for every mapped pair.

Take aligned minus exchanged values. The common change moves both scores equally. The gap change moves them in opposite directions.

$$
\Delta s(A)=\Delta C+\Delta D/2,\qquad
\Delta s(B)=\Delta C-\Delta D/2.
$$

| Gemma format | Mean absolute common change | Mean absolute half-gap change | Positive margin aligned | Positive margin exchanged |
|---|---:|---:|---:|---:|
| Prose counts | 13.40 | 23.68 | 302/512 | 304/512 |
| Percentages | 6.64 | 19.92 | 368/512 | 374/512 |
| Count tables | 15.14 | 3.22 | 61/512 | 56/512 |
| Tickets | 3.49 | 28.33 | 478/512 | 475/512 |

Changes are in natural log units. The common component was larger in 503 of 512 table exchanges. The half-gap component was larger in all 512 ticket exchanges. For a descriptive check, begin at the exchanged scores and substitute one aligned component at a time. Of 853 individual threshold crossings for tables, 801 occurred with the common component alone but would not occur with the gap component alone. For tickets, 941 of 953 occurred with the gap component alone but would not occur with the common component alone. [All cases](strata.csv) include crossings possible with either component and crossings requiring both. This arithmetic describes the output scores. It cannot identify an internal computation.

## Presentation and uncertainty

Gemma's table-versus-ticket categorical contrast held under each rule and each joint order. Across the eight strata of 64, tables had zero directed categorical switches and tickets had 36 to 64. Every scenario had four or more ticket switches out of eight. The 64 scenarios share 16 code pairs. We kept all presentations, rules, formats and readouts together in 10,000 paired resamples of these 16 blocks.

| Gemma measure | Tables | Tickets | Tickets minus tables | Paired 95% interval for difference |
|---|---:|---:|---:|---:|
| Continuous ranking | 87.50% | 97.66% | 10.16 points | 7.23 to 13.09 |
| Categorical choice | 0.00% | 86.13% | 86.13 points | 82.42 to 89.84 |

The categorical difference minus the ranking difference is **75.98 percentage points** (95% block interval 71.88 to 79.69). Omitting any one block gives 75.21 to 77.29 points. Qwen's corresponding interaction is 0.39 points (0.00 to 1.17). These are retrospective contrasts on reused scenarios. Repetition across orders is not independent replication.

### Averaging answers changes the question

Gemma's bare joint success requires the correct strict distinction under both assignment rules. Each entry lists A first, B first and then the result after averaging across listings, all out of 64 houses.

| Format | Rank scores | Compare categorical votes | Ranking switches after averaging, out of 128 | Vote switches after averaging, out of 128 |
|---|---|---|---:|---:|
| Prose counts | 39, 42, 63 | 13, 10, 37 | 100 | 58 |
| Percentages | 64, 64, 64 | 60, 64, 64 | 35 | 22 |
| Count tables | 64, 64, 64 | 29, 21, 42 | 128 | 20 |
| Tickets | 12, 17, 64 | 4, 4, 29 | 128 | 128 |

The two right columns average over both presentation factors before comparing codes. A vote average first thresholds each prompt. For tables, votes yield 20 aggregate switches despite zero strict switches in a single presentation. For tickets, a perfect bare ranking after averaging masks weak bare performance under either listing alone. The [order tables](tables.md) and [full results](orders.csv) retain all procedures separately.

## Comparison with observed short generation

The two count-prose short runs supplied 2,560 replies per checkpoint. In the same generation pass, the recorded unrestricted top token matched the observed first token and the completed literal answer on all 2,560 prompts for each model. The positive-score rule agreed throughout, including one Gemma and two Qwen exact candidate ties where the recorded winner was No. The short runs yielded 75 Gemma and zero Qwen directed categorical switches in 512 individual exchanges.

The FP32 count prompts match the short prompts in messages, rendered token sequences and model revision. The FP32 forward used an H200. Short generation used bfloat16 on an H100. The FP32 choices agreed with the short replies on 2,523 of 2,560 Gemma prompts and 2,558 of 2,560 Qwen prompts. These are cross-configuration comparisons. No matched completed answers were available for FP32 tables, tickets or percentages.

[Audit, data and reproduction](methods.md) · [Paired contingency and order tables](tables.md) · [Uncertainty](paired.csv)
