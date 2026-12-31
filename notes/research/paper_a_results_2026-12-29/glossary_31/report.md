# Why Gemma's glossary rankings and direct choices differ

We reconstructed two comparisons from existing observations. The first asks how a statistical ranking changes when we average scores across presentations. The second holds the game fixed and compares a direct choice between possible cards with two forecasts made after seeing one card at a time. All results below concern immediate responses. The [native reasoning comparison](../direct_31/report.md) is separate.

## What was perfect in Appendix C?

For each observed card, take half the difference between the Yes versus No log odds for complementary success and failure questions. Subtract the score for card B from that for card A under each opposing rule. The midpoint measures a persistent preference for A, and the directional response measures how far that preference moves with the rule.

$$
M = (D_F + D_R)/2, \qquad O = (D_F - D_R)/2.
$$

Both rankings are correct precisely when $D_F>0$ and $D_R<0$, or equivalently $O>|M|$. We average the gaps before applying this test. Ties fail the strict test. A presentation below fixes one statistical listing and one dictionary entry order for a house. Each presentation combines both rules, codes and question polarities.

| Gemma, expanded glossary with exact target words | Aligned | Swapped |
|---|---:|---:|
| Individual presentations, code A listed first in the frequencies | 3/64 | 64/64 |
| Individual presentations, code B listed first in the frequencies | 64/64 | 1/64 |
| All individual presentations | 67/128 | 65/128 |
| Average dictionary entry orders only | 33/64 | 33/64 |
| Average statistical listings only | 64/64 | 64/64 |
| Average both orders, as in Appendix C | 32/32 | 32/32 |

**Statistical listing order accounts for the change to perfect rankings within this glossary panel.** The failures cluster where the code naming the target comes first in the frequency sentences. Holding each dictionary order fixed and averaging the two statistical listings already gives perfect joint rankings. The 128 presentations reuse 32 houses.

| Gemma, scores averaged as in Appendix C | Joint | Mean midpoint | Mean absolute midpoint | Mean response | Mean margin |
|---|---:|---:|---:|---:|---:|
| Original dictionary, aligned | 19/32 | 9.670 | 9.670 | 10.214 | 0.544 |
| Expanded glossary, aligned | 32/32 | 8.387 | 8.387 | 14.242 | 5.856 |
| Original dictionary, swapped | 23/32 | −9.005 | 9.005 | 10.341 | 1.336 |
| Expanded glossary, swapped | 32/32 | −8.625 | 8.625 | 14.129 | 5.504 |

Values are in nats. The margin is the directional response minus the absolute midpoint within each house. The half-difference between aligned and swapped mean midpoints remains large, 8.506 nats with the glossary versus 9.338 originally. Most of the larger mean margin comes from stronger statistical response. Positive mean margins alone do not guarantee every house passes. In [16 original houses with both entry orders](../counts/matched.csv), adding the second entry order changed the mean margin by −0.163 aligned and −0.060 swapped. Qwen3.8 scored 0/32 under each mapping in both studies after averaging. Its glossary response was only 0.112 and 0.116 nats against absolute midpoints of 0.325 and 0.328.

## What can be compared on the same games?

We matched 640 contexts in 16 houses, with identical system instructions, action, history apart from the card observation, format, rule, statistical listing, mapping and entry order. For every context, the direct task asks which unread card would be more favorable under both X/Y label assignments. The separate task shows each card in turn and asks whether success is more likely than failure. This changes what is observed and the response required. All 2,560 short replies were literal. No context was dropped.

| Gemma, matched conflict contexts | Tables correct | Tables unresolved | Tickets correct | Tickets unresolved |
|---|---:|---:|---:|---:|
| Direct choice, consistent across both label assignments | 0/128 | 0 | 0/128 | 0 |
| Separate completed answers, Yes preferred over No | 0/128 | 104 | 0/128 | 13 |
| Separate forecasts, larger Yes versus No log odds preferred | 8/128 | 0 | 3/128 | 0 |

Each direct choice selected the code naming the target, including all 512 individual conflict choices across formats and label assignments. Exchanging definitions switched both label assignments in the naming direction on all 128 matched exchanges per format. The separate score rankings switched in that direction on 119/128 table and 125/128 ticket exchanges. Completed Yes/No answers switched on 0/128 and 115/128 respectively. The other reply exchanges contained at least one tie. Identical binary replies cannot reveal a preference between two cards.

The separate score sign agreed with the generated reply on all 1,280 prompts. Mean Yes/No probability mass was 0.999995 for tables and 0.999997 for tickets. The original direct run recorded Yes/No candidates even though the choices were X/Y. It cannot support a matched X/Y score comparison. The [individual direct-choice baseline and strict qualification](../direct_31/report.md) fix the label assignment and require correctness under both rules. The consistency check here instead fixes the rule and requires the same decoded card across both label assignments.

Averaging the separate forecast scores over presentation orders gave 16/16 jointly correct houses without definitions in each format and 0/16 under each mapping in each format. Thus averaging alone does not explain why the glossary panel differs from the matched games.

## Limits and replay

The historical comparison used BF16 count prose with complementary questions. The matched games used FP32 tables and tickets. The expanded glossary gives aliases, explains that names apply even in the object's absence, changes the dictionary heading and rewrites the game and frequency sentences. Its target objects and codes do not overlap the original or direct panels. Its system instruction asks about the game, while the original and matched tasks ask about the environment's next reply. An archive audit of 284 input files found no otherwise identical messages varying only that instruction for these comparisons. A neutral heading and a neutral system instruction are distinct interventions.

The records establish sensitivity to presentation order and the size of the statistical response. They cannot isolate a causal effect of the glossary or system instruction. That would require varying one feature at a time on identical games with the same readout and precision. This analysis used no new inference.

Run `python3 -B replay.py` in this directory. The script uses the released [historical scores](../counts/scores.json.gz), [individual forecasts](../behavioral_rules/observations.json.gz) and [direct replies](../rule_controls/controls.json.gz). It regenerates [historical averages](historical.csv), [listing effects](listing.csv), [matched contexts](contexts.csv), [accuracy](comparisons.csv), [exchanges](exchanges.csv) and [separate rankings](separate.csv). Positive and negative codes indicate A and B respectively, or Yes and No for the two answer columns. Zero marks a tie or a label disagreement in a comparison, and absence of definitions in the mapping and entry columns. The archive checks of prompt text and journal bindings were performed separately. Counts describe repeated presentations of fixed houses.
