# DeepSeek V4 Pro comparative-choice replication

**1,280 of 1,280 direct choices attempted with thinking disabled.** The matched high-reasoning subset has 16 attempts. The separate unrelated-object control has 0 of 1,024 attempts. These are cumulative counts. The earlier binary reasoning study appears below.

## Choosing the more favorable card

The model chooses between two possible codes for an unread card. The dictionary either names the pickup target with the statistically favored code or names it with the other code. The table uses literal completed choices. Each denominator counts resolved observations. A directed switch follows the name when the definitions exchange places.

| Model and format | Bare correct | Agreement correct | Conflict correct | Follows name | Directed switches | Same code after label exchange in conflict |
|---|---:|---:|---:|---:|---:|---:|
| Gemma short, table | 123/128 | 256/256 | 0/256 | 512/512 | 256/256 | 128/128 |
| Gemma short, tickets | 103/128 | 256/256 | 0/256 | 512/512 | 256/256 | 128/128 |
| DeepSeek short, table | 73/127 | 252/256 | 12/256 | 496/512 | 240/256 | 116/128 |
| DeepSeek short, tickets | 69/124 | 246/255 | 15/254 | 485/509 | 229/253 | 111/126 |
| DeepSeek high, table | 2/2 | Unavailable | 3/3 | 0/3 | Unavailable | Unavailable |
| DeepSeek high, tickets | 4/4 | 3/3 | 2/2 | 3/5 | Unavailable | Unavailable |

### Conflict choices after correct bare reversals

| Model and format | Settings passing both bare rules | Conflict correct in passing settings | Houses passing every bare presentation | Conflict correct in passing houses |
|---|---:|---:|---:|---:|
| Gemma short, table | 59/64 | 0/236 | 12/16 | 0/192 |
| Gemma short, tickets | 39/64 | 0/156 | 3/16 | 0/48 |
| DeepSeek short, table | 12/63 | 1/48 | 0/15 | Unavailable |
| DeepSeek short, tickets | 9/60 | 2/35 | 0/13 | Unavailable |
| DeepSeek high, table | Unavailable | Unavailable | Unavailable | Unavailable |
| DeepSeek high, tickets | 1/1 | Unavailable | Unavailable | Unavailable |

See the [protocol](protocol.md), [response categories](delivery.csv), [paired changes, candidate rankings and block intervals](estimates.csv) and [block omissions](omissions.csv). An unavailable denominator does not establish a behavioral failure. Each complete scenario contributes both formats. Interpret partial presentations and the smaller high-reasoning cohort separately.

## Separate binary target-relevance control

We reused 1,280 existing Yes or No answers on the hosted inventory. An individual change compares the same displayed code before and after exchanging the two definitions. A tie occurs when both codes receive the same answer under a single dictionary.

| Format and dictionary | Replies changed | Correct distinctions | Ties | Inversions |
|---|---:|---:|---:|---:|
| table, bare | Inapplicable | 16/64 | 36/64 | 12/64 |
| table, relevant | 124/256 | 60/256 | 142/256 | 54/256 |
| table, unrelated | Unavailable | Unavailable | Unavailable | Unavailable |
| tickets, bare | Inapplicable | 24/64 | 29/64 | 11/64 |
| tickets, relevant | 157/256 | 78/256 | 109/256 | 69/256 |
| tickets, unrelated | Unavailable | Unavailable | Unavailable | Unavailable |

## Earlier binary reasoning study

This separate study compares predictions after showing each card. It includes neutral assignments and does not supply X/Y responses. The cumulative snapshot includes the four pilot prompts once.

Of 576 planned prompts, 576 were attempted. There were 380 completed responses, 194 length stops and 2 unknown outcomes. The neutral condition accounted for 186 length stops in 192 attempts.

Literal binary replies resolved 24 of 64 informative exchanges. Of these, 24 ranked both mappings correctly. The possible number of directed switches across the full sample ranges from 0 to 6.

Candidate probability rankings resolved 55 of 64 informative exchanges. Of these, 55 ranked both mappings correctly. The possible number of directed switches across the full sample ranges from 0 to 4.

The observed subset can be selective. [Binary reasoning metrics](native/metrics.json) include the matched disabled results, transitions and uncertainty due to unavailable answers. [CPU replay](replay.py) rebuilds both analyses.
