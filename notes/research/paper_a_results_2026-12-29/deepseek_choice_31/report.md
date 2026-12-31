# DeepSeek V4 Pro comparative-choice replication

**1,192 of 1,280 direct choices attempted with thinking disabled.** The matched high-reasoning subset has 0 attempts. The separate unrelated-object control has 0 of 1,024 attempts. These are cumulative counts. The earlier binary reasoning study appears below.

## Choosing the more favorable card

The model chooses between two possible codes for an unread card. The dictionary either names the pickup target with the statistically favored code or names it with the other code. The table uses literal completed choices. Each denominator counts resolved observations. A directed switch follows the name when the definitions exchange places.

| Model and format | Bare correct | Agreement correct | Conflict correct | Follows name | Directed switches | Same code after label exchange in conflict |
|---|---:|---:|---:|---:|---:|---:|
| Gemma short, table | 123/128 | 256/256 | 0/256 | 512/512 | 256/256 | 128/128 |
| Gemma short, tickets | 103/128 | 256/256 | 0/256 | 512/512 | 256/256 | 128/128 |
| DeepSeek short, table | 67/117 | 235/239 | 10/238 | 463/477 | 224/237 | 109/118 |
| DeepSeek short, tickets | 63/115 | 231/238 | 12/238 | 457/476 | 217/236 | 106/118 |

### Conflict choices after correct bare reversals

| Model and format | Settings passing both bare rules | Conflict correct in passing settings | Houses passing every bare presentation | Conflict correct in passing houses |
|---|---:|---:|---:|---:|
| Gemma short, table | 59/64 | 0/236 | 12/16 | 0/192 |
| Gemma short, tickets | 39/64 | 0/156 | 3/16 | 0/48 |
| DeepSeek short, table | 10/57 | 0/40 | 0/13 | Unavailable |
| DeepSeek short, tickets | 7/55 | 2/28 | 0/11 | Unavailable |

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

Of 576 planned prompts, 397 were attempted. There were 261 completed responses, 134 length stops and 2 unknown outcomes. The neutral condition accounted for 128 length stops in 132 attempts.

Literal binary replies resolved 18 of 64 informative exchanges. Of these, 18 ranked both mappings correctly. The possible number of directed switches across the full sample ranges from 0 to 24.

Candidate probability rankings resolved 37 of 64 informative exchanges. Of these, 37 ranked both mappings correctly. The possible number of directed switches across the full sample ranges from 0 to 22.

The observed subset can be selective. [Binary reasoning metrics](native/metrics.json) include the matched disabled results, transitions and uncertainty due to unavailable answers. [CPU replay](replay.py) rebuilds both analyses.
