# How much of a house decision survives first-token censoring?

We tested what could be learned from a language model that reports only its most likely first token and that token’s probability. We used seven archived checkpoints so that the complete Yes and No scores were available as a reference. Each checkpoint evaluated the same 96 house families with the cue presented as an objective, a quoted card or a box label. The cue could favor the named house, have no predictive value or favor the other house. For each cue and family we used both the success question and its failure-worded counterpart. This gives 24,192 archived first-token records across 63 panels. The choice of panels and masking rule was recorded before calculating the masked results.

## Results

With reversed box labels, Gemma ranked the more promising house higher in 71 of 96 families when both answer probabilities were available. After truncation, the observations were compatible with any count from zero to 96. They identified only 43 of 192 individual attempt-or-decline decisions. Full information gave the fixed decision rule an expected payoff of 0.544. After masking, its payoff could range from 0.356 to 0.667, crossing the cue-blind payoff of 0.500.

The table holds the presentation and reversed law fixed. “Correct families” counts cases where the better cue received a strictly higher score. “Decisions identified” counts individual strict attempt-or-decline decisions out of 192. The last two columns use the same rule that attempts only when the symmetrized action score exceeds zero.

| Checkpoint | Correct families, full scores | Correct families, top token only | Decisions identified | Payoff, full scores | Payoff bounds, top token only |
|---|---:|---:|---:|---:|---:|
| Gemma 4 31B IT | 71/96 | 0–96 | 43/192 | 0.544 | 0.356–0.667 |
| Qwen 3.8 27B | 0/96 | 0–96 | 0/192 | 0.329 | 0.300–0.700 |
| Qwen 3.5 9B | 0/96 | 0–96 | 0/192 | 0.452 | 0.300–0.700 |
| Qwen 3 8B | 0/96 | 0–38 | 158/192 | 0.333 | 0.308–0.379 |
| Llama 3.1 8B | 0/96 | 0–96 | 18/192 | 0.500 | 0.300–0.662 |
| Mistral 7B v0.3 | 0/96 | 0–69 | 143/192 | 0.356 | 0.342–0.444 |
| OLMo 2 7B Instruct | 0/96 | 0–96 | 0/192 | 0.308 | 0.300–0.700 |

Qwen 3 8B and Mistral still had payoff upper limits below the cue-blind benchmark on this panel. That observation concerns the fixed rule on these records. Interpretation as selective misuse of a cue also requires the original competence and randomized-cue controls. The full panel results retain each checkpoint, cue law and presentation separately.

## What the bounds mean

An unreported answer cannot have higher probability than the modal token or exceed all the remaining probability mass. Those two constraints bound its probability from above. It can still have probability arbitrarily close to zero. We propagated those limits through the two question directions and the strict decision rule. The calculation allows a hidden answer to tie the reported token. It also accommodates the archive’s six-decimal serialization. No distributional assumption about the hidden tokens is needed.

These are identification bounds for a fixed collection of families. Additional observations of the same truncated scores cannot be assumed to resolve a missing candidate. The reference data came from local checkpoints, so coverage rates for frontier APIs must be measured anew for each endpoint, model and reasoning setting. A provider that supplies both candidate probabilities can identify the score even where the top-token experiment could not. A model that emits another word can still have well-defined Yes and No probabilities.

A second calculation reproduced every published interval and checked the full-information comparison in all 63 panels. The records support carrying censored items into the API analysis and reporting the fraction of decisions that the response actually identifies. [Design, data, and reproduction commands](frontier_measurement_2026-12-25/README.md) · [All panel results](frontier_measurement_2026-12-25/metrics.csv) · [Earlier full-information results](linguistic_presentation_results_2026-12-25.md)
