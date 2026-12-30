# Does a code's meaning change DeepSeek's prediction when the evidence stays fixed?

30 December 2026. In a separate 64-house replication, DeepSeek V4 Pro with thinking disabled followed the target name in 123 of 128 averaged comparisons under both dictionary orders. The player is exploring and proposes the same pickup throughout. We exchange which of two codes names the target object while keeping the observation and the probabilities unchanged. A switch toward the name means that whichever code denotes the target gets the higher predicted success score.

## Original 32 houses

The effect held in the 24 houses added after the initial eight. In 153 of 192 individual comparisons the predicted ordering followed the target name. There were no opposite switches. Of the remaining comparisons, 32 stayed correct across both dictionaries and seven stayed wrong. The directed fraction was 79.7% with a descriptive 95% code-block interval of 75.5% to 84.4%.

| Population | Individual switches toward the name | Opposite switches | Ties | Stable correct | Stable incorrect | Directed after averaging |
|---|---:|---:|---:|---:|---:|---:|
| Initial eight | 49/64 | 0 | 0 | 10 | 5 | 16/16 |
| Additional 24 | 153/192 | 0 | 0 | 32 | 7 | 48/48 |
| All 32 | 202/256 | 0 | 0 | 42 | 12 | 64/64 |

Individual comparisons keep the question wording and count listing fixed. The last column averages both wordings and both listings before taking the ranking. There are two informative rules per house. The last row combines the preceding two cohorts.

When both rules must be ranked correctly in a house, the averaged scores passed in 11 of 32 houses with bare codes and zero with either dictionary. Averaging across the two dictionaries before ranking raised that count to 26. This last calculation combines opposing definitions and does not describe what the model answered on any single prompt.

The score gap compares the two cards. Its midpoint across the favorable and reversed rules measures persistent preference, while half the difference measures response to evidence. Exchanging meanings moved the midpoint more in absolute value than it changed the evidence response in every one of the 32 houses. The mean excess in absolute magnitudes was 2.570 nats (95% interval 2.281 to 2.854). The signed aligned-minus-exchanged difference was 3.002 nats for the midpoint and 0.198 for the evidence response. The smaller response shift also differed from zero in the descriptive interval (0.024 to 0.405 nats).

## Completed replies

An ordering of scores need not produce different binary replies. All 2,304 original prompts completed, and 2,280 replies were literal Yes or No. Under exact parsing, 235 of 256 individual exchanges involved a tie, 13 were unavailable, five followed the name, one stayed correct and two stayed incorrect. Allowing minor formatting differences recovered the 13 missing comparisons, all as ties. A single reply per prompt cannot estimate response frequencies.

## Independent replication in 64 houses

The replication varies dictionary order within the same house. The two rows reuse each house and its bare-code observations. Each row averages both count listings and question polarities only in the final column.

| Entry order | Individual directed | Opposite | Ties | Stable correct | Stable incorrect | Directed after averaging |
|---|---:|---:|---:|---:|---:|---:|
| Original | 433/512 | 4 | 0 | 60 | 15 | 127/128 |
| Flipped | 427/512 | 3 | 0 | 63 | 19 | 124/128 |

After averaging, 123 of 128 comparisons followed the name under both entry orders. The [corresponding immediate-score analysis](../replication/cross_model_results.md) found 31 of 128 directed switches for Gemma-4-31B-it and 128 of 128 for Qwen3.8-27B in the original entry order. These counts compare ordering across model interfaces. Their log-odds scales can differ.

| Entry order | Bare joint | Aligned joint | Exchanged joint | Joint after averaging mappings | Houses with larger absolute midpoint change |
|---|---:|---:|---:|---:|---:|
| Original | 25/64 | 0/64 | 1/64 | 47/64 | 64/64 |
| Flipped | 25/64 | 2/64 | 2/64 | 43/64 | 64/64 |

With the original order, the mean excess of absolute midpoint change over absolute evidence-response change was 2.890 nats (95% interval 2.697 to 3.080).

With the flipped order, the mean excess of absolute midpoint change over absolute evidence-response change was 3.024 nats (95% interval 2.826 to 3.229).

| Entry order and completed-answer parser | Individual directed | Ties | Missing | Directed after averaging | Ties after averaging | Missing after averaging |
|---|---:|---:|---:|---:|---:|---:|
| Original, strict | 16 | 456 | 30 | 18 | 74 | 27 |
| Original, relaxed | 16 | 485 | 1 | 25 | 91 | 1 |
| Flipped, strict | 13 | 452 | 38 | 28 | 61 | 32 |
| Flipped, relaxed | 15 | 485 | 2 | 31 | 85 | 2 |

The individual columns each use 512 comparisons and the averaged columns use 128. Remaining cases are opposite switches or unchanged strict rankings. The [metrics](metrics.json) give the full breakdown. A reply tie and a missing reply are distinct.

Of 7,680 distinct replication prompts, 7,677 generations completed and three reached the length limit. All 7,680 supplied usable first-token scores. Exact parsing yielded 7,554 complete answers and relaxed parsing yielded 7,676. The individual score-switch rates were 84.6% (81.4% to 87.5%) with original dictionary order and 83.4% (79.9% to 86.7%) with flipped order. Under random selection the averaged ranking followed the name in all 64 houses in either order, even though both cards implied the same success probability.

## Interpretation and limits

In both populations, exchanging object meanings altered which observation received the higher forecast. This effect survived reversing the dictionary entries. The shift in persistent preference exceeded the change in evidence response in every house after averaging. A completed binary prediction often failed to distinguish the two cards. Thus the prevalence of ranking switches does not by itself imply that a pair of generated answers would switch.

These are exploration scenarios with thinking disabled. This comparison cannot establish how assigning a retrieval goal or enabling native reasoning changes the effect. The earlier rule-direction diagnostic missed its criterion. The results establish sensitivity to exchanged definitions without establishing full comprehension of the assignment rule.

See [measurement and replay](methods.md) for the population definitions, diagnostics, missingness, uncertainty procedure and a reproducible analysis of the 9,984 unique prompt observations.

See [paired losses under conflicting definitions](contrast.md) for the follow-up restricted to correct bare rankings, including presentations where both rules were initially ranked correctly.
