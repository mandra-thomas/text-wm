# Candidate coverage and responses to contrary evidence

These retrospective checks use two different samples. The analysis requires the archived score files described in its header. The public release contains only aggregates and code. No new generation was needed.

## Candidate coverage on 96 houses

For each original target-first instruction before inspection, we added the probabilities of Yes and No at the first answer position. Each house supplies two instructions and two questions, giving 384 prompts per rule and checkpoint. In mass.csv, law 2 is favorable, 0 random and −2 reversed. The median is over prompts. We also count houses where the combined probability is at least half on all four prompts. This descriptive restriction leaves qualification decisions unchanged.

Under reversal six checkpoints met this support threshold on every prompt. Qwen3.8 had median combined probability 0.832 and ranked zero of 96 pairs correctly. For Gemma the median was 0.940 and 69 prompts fell below half. None of the 44 retained Gemma pairs ranked correctly. Candidate coverage alone cannot establish what a longer reply would say. Under random assignment accuracy is undefined.

## Dictionary effects within each wording

We reproduced the [crossed card results](https://github.com/mandra-thomas/text-wm/tree/05f3c68c4bf15f98ec56aa4a40833d0f44e6034f/notes/research/dictionary_wording_matched_readouts_2026-12-28) before adding these counts. The same 32 houses and eight code blocks recur in each comparison. All gaps use averages over listing orders. The response is the favorable gap minus the reversed gap in nats. The absolute shift is the distance from the random gap to the reversed gap. Before and after indicate absence and presence of the dictionary line at fixed wording.

| Checkpoint | Wording | Jointly correct before | Jointly correct after | Stronger response among lost rankings | Smaller absolute shift out of 32 |
|---|---|---:|---:|---:|---:|
| Gemma | Original | 32 | 19 | 8 of 13 | 32 |
| Gemma | Revised | 32 | 7 | 4 of 25 | 32 |
| Qwen3.8 | Original | 30 | 0 | 7 of 30 | 29 |
| Qwen3.8 | Revised | 32 | 0 | 5 of 32 | 29 |

Gemma's mean response grew by 2.10 nats with original wording and fell by 4.49 with revised wording. Qwen3.8's fell by 0.123 and 0.129. The absolute shift from random to reversed assignment decreased more consistently. The dictionary adds a mapping, names and text. Two diagonal cells were collected earlier than the other two, so an interaction may include acquisition differences. All 24 replay anchors per checkpoint matched exactly. Intervals apply to the observed code inventory and fixed wordings.
