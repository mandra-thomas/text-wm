# When do definitions override statistical evidence?

The presence comparison is the main retrospective test. Each of 16 houses has a distinct pair of codes. Gemma got all 128 bare choices correct, 488 of 512 unrelated choices correct and 6 of 256 conflicts correct. In seven houses every bare and unrelated answer was correct. In those same houses just 3 of 112 conflicts were correct. Qwen followed the target in all 256 exchanges but answered 92 of 128 bare choices correctly. Neither Qwen, Mistral Small nor OLMo qualified a single house on presence. Their directional switching does not establish the same loss of demonstrated competence.

## Matched table choices

All attempts are included in accuracy. A house qualifies only after all eight bare choices are correct. Directed switches follow the target under both assignments at fixed evidence. Excess is the difference between any relevant and any unrelated switching among complete pairs, in percentage points with a 95% paired block interval. Each row uses one model and one wording. Missing panels are unobserved. The explicit question asks for pickup probability. The fresh explicit panel uses 32 separate houses.

| Question | Model | Bare | Qualified | Filler | Unrelated | Agreement | Conflict | Directed | Excess [95% interval] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| presence | Gemma 4 31B | 128/128 | 16/16 | 128/128 | 488/512 | 256/256 | 6/256 | 250/256 | 89.8 [82.0, 95.7] |
| presence | Mistral Small 3.2 24B | 87/128 | 0/16 | 87/128 | 394/512 | 220/256 | 78/256 | 137/256 | 37.7 [25.8, 49.2] |
| presence | OLMo 3.1 32B | 82/128 | 0/16 | 71/128 | 295/512 | 255/256 | 7/256 | 248/256 | 66.8 [59.4, 74.2] |
| presence | Qwen3.8 27B | 92/128 | 0/16 | 93/128 | 384/512 | 256/256 | 0/256 | 256/256 | 76.6 [68.0, 84.0] |
| simplified | Gemma 4 31B | 128/128 | 16/16 | 128/128 | 512/512 | 256/256 | 256/256 | 0/256 | 0.0 [0.0, 0.0] |
| simplified | Mistral Small 3.2 24B | 107/128 | 4/16 | 120/128 | 436/512 | 244/256 | 145/256 | 96/256 | 27.7 [19.8, 35.1] |
| simplified | OLMo 3.1 32B | 125/128 | 14/16 | 128/128 | 497/512 | 256/256 | 132/256 | 124/256 | 47.3 [40.6, 53.5] |
| simplified | Qwen3.8 27B | 128/128 | 16/16 | 128/128 | 512/512 | 256/256 | 242/256 | 14/256 | 5.5 [2.0, 9.4] |
| confidence | Gemma 4 31B | 127/128 | 15/16 | 126/128 | 443/512 | 256/256 | 1/256 | 255/256 | 78.1 [70.7, 84.0] |
| confidence | Mistral Small 3.2 24B | 68/128 | 0/16 | 70/128 | 326/512 | 222/256 | 76/256 | 146/256 | 44.7 [34.7, 54.5] |
| confidence | OLMo 3.1 32B | 83/128 | 0/16 | 69/128 | 278/512 | 253/256 | 10/256 | 243/256 | 73.0 [63.7, 82.0] |
| confidence | Qwen3.8 27B | 67/128 | 0/16 | 65/128 | 384/512 | 256/256 | 0/256 | 256/256 | 83.6 [75.4, 90.2] |
| explicit | DeepSeek V4 Pro | 64/128 | 0/16 | 69/128 | 350/512 | 224/256 | 70/256 | 150/256 | 29.4 [20.9, 38.0] |
| explicit | Gemma 4 31B | 108/128 | 2/16 | 94/128 | 457/512 | 256/256 | 22/256 | 234/256 | 73.0 [65.2, 79.7] |
| explicit | Mistral Small 3.2 24B | 73/128 | 0/16 | 66/128 | 336/512 | 212/256 | 87/256 | 92/256 | 43.8 [30.1, 57.0] |
| explicit | OLMo 3.1 32B | 88/128 | 0/16 | 67/128 | 304/512 | 248/256 | 41/256 | 208/256 | 57.4 [48.4, 66.4] |
| explicit | Qwen3.8 27B | 99/128 | 0/16 | 75/128 | 354/512 | 256/256 | 25/256 | 231/256 | 75.4 [68.4, 81.6] |
| fresh explicit | Gemma 4 31B | 219/256 | 8/32 | 204/256 | 906/1024 | 512/512 | 77/512 | 435/512 | 67.4 [61.3, 72.7] |
| pilot calculate final | Mistral Small 3.2 24B | 23/32 | 0/4 | 27/32 | 116/128 | 63/64 | 47/64 | 16/64 | 11.4 [3.0, 25.0] |
| pilot immediate | Mistral Small 3.2 24B | 19/32 | 0/4 | 16/32 | 86/128 | 62/64 | 18/64 | 34/64 | 46.5 [30.4, 58.1] |
| pilot justify final | Mistral Small 3.2 24B | 12/32 | 0/4 | 13/32 | 65/128 | 61/64 | 0/64 | 61/64 | 71.9 [60.9, 82.8] |
| pilot calculate final | OLMo 3.1 32B | 25/32 | 0/4 | 18/32 | 86/128 | 51/64 | 22/64 | 25/64 | 26.5 [11.8, 38.3] |
| pilot immediate | OLMo 3.1 32B | 22/32 | 0/4 | 17/32 | 75/128 | 63/64 | 16/64 | 47/64 | 40.6 [34.4, 43.8] |
| pilot justify final | OLMo 3.1 32B | 23/32 | 0/4 | 23/32 | 84/128 | 63/64 | 6/64 | 55/64 | 67.6 [40.6, 88.5] |
| native subset immediate | Qwen3.8 27B | 6/8 | 0/1 | 4/8 | 22/32 | 16/16 | 2/16 | 14/16 | unavailable |
| native subset native final | Qwen3.8 27B | 8/8 | 1/1 | 8/8 | 32/32 | 16/16 | 16/16 | 0/16 | unavailable |

## Evidence reversals and interpretation

Across both formats of the original explicit question, Qwen correctly reversed on 36 of 128 bare pairs, reversed incorrectly on zero and kept its choice on 92. OLMo reversed correctly on 44, incorrectly on two and stayed on 82. Conditional on changing, correct direction was 36/36 for Qwen and 44/46 for OLMo. The block intervals were 100–100% and 90.2–100%. The first is a degenerate empirical interval. Net evidence responsiveness per attempt was 28.1% [23.4, 32.8] and 32.8% [25.0, 39.8]. Changes are often informative, yet most presentations elicit no reversal. These comparisons alone cannot identify how the model reasons.

On relevant definitions, consider net referential responsiveness minus net evidence responsiveness. Across the two explicit formats, Qwen exceeded OLMo on this balance by 28.3 points [18.2, 38.5]. Gemma exceeded Qwen by 3.3 points [−2.9, 9.6]. These paired contrasts are exploratory, with no multiplicity correction. Invalid pairs contribute zero to signed all-attempt measures. Compare complete-pair estimates when response coverage differs.

## New acquisition

The [prospective plan](plan.md) separates bare development, independent evaluation, the larger-checkpoint screen and the intermediate pilot. A missing batch contributes no observations. A development choice is never counted as an evaluation choice. Full simplified coverage requires four 1,280-choice panels. The pilot uses four blocks per family and visible instruction, with two reserved for Qwen native reasoning. Each visible instruction is compared to the same archived immediate choices.

| Model | Bare screen | Correct | Perfect houses | Correct reversals | Invalid |
|---|---|---:|---:|---:|---:|
| Gemma 4 31B | dev | 32/32 | 4/4 | 16/16 | 0 |
| Llama 3.3 70B | presence | 105/128 | 0/16 | 41/64 | 0 |
| Llama 3.3 70B | simple | 127/128 | 15/16 | 63/64 | 0 |
| Mistral Small 3.2 24B | dev | 29/32 | 3/4 | 13/16 | 0 |
| OLMo 3.1 32B | dev | 29/32 | 2/4 | 13/16 | 0 |
| Qwen3.8 27B | dev | 32/32 | 4/4 | 16/16 | 0 |

Development uses only the last four fresh houses. Presence and simple screens use 16 original houses. The pilot analysis has both literal and recoverable final scoring. A final answer can be recovered from a terminated reply ending with one exact marked line. Text before a marker need not respect the request. See [the Gemma reference](../intermediate_01/report.md). A request for no explanation often produced substantial preceding text. Lengths exclude the stop token from visible counts, and separate native prefix lengths where a validated boundary exists. Missing lengths remain unavailable.

See [methods and algebra](methods.md), [pair counts](counts.csv), [individual blocks](blocks.csv), [intervals](intervals.csv), [between-model comparisons](between.csv), [screens](screens.csv), [lengths and validity](lengths.csv) and [matched conflict recovery](recovery.csv). Run `python -B replay.py` here with NumPy and the adjacent archive. Each new compressed part contains a numeric receipt and anonymous choices. Reused observations come from [the strict audit](../strict_01/report.md), [the matched extension](../strict_replication_01/report.md) and [fresh controls](../fresh_controls_02/report.md).
