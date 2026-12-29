# Do rankings follow dictionary meanings with different answer labels?

Eight original houses, one per code pair, held the dictionary order fixed within house. For each informative rule we compared the statistical A versus B ranking under aligned and exchanged meanings. We averaged both statistical listings before taking signs. A directed switch favors whichever code denotes the pickup target. A joint win requires strict evidence-consistent rankings under both rules. These are immediate readouts, separate from the native reasoning experiment.

| Checkpoint and forecast | Directed switches | Bare joint | Aligned joint | Exchanged joint | Correct under conflict |
|---|---|---|---|---|---|
| Gemma, archived Yes/No | 6 of 16 | 8 of 8 | 6 of 8 | 4 of 8 | 10 of 16 |
| Gemma, counterbalanced X/Y | 12 of 16 | 8 of 8 | 1 of 8 | 3 of 8 | 4 of 16 |
| Gemma, complete reply likelihood | 9 of 16 | 8 of 8 | 4 of 8 | 3 of 8 | 7 of 16 |
| Qwen, archived Yes/No | 16 of 16 | 7 of 8 | 0 of 8 | 0 of 8 | 0 of 16 |
| Qwen, counterbalanced X/Y | 16 of 16 | 8 of 8 | 0 of 8 | 0 of 8 | 0 of 16 |
| Qwen, complete reply likelihood | 16 of 16 | 8 of 8 | 0 of 8 | 0 of 8 | 0 of 16 |

Both checkpoints passed 32 of 32 explicit label checks. Each table row had 16 of 16 correct agreement rankings, no reverse switches and no tied switches. Assigning X and Y in opposite directions separately gave 8 and 13 Gemma switches, and 16 and 16 Qwen switches. Per-token reply likelihood gave the same switch counts as the sum. Reply lengths and wording differ. These are relative likelihoods. The new H200 assays also differ from the historical Yes/No procedure in hardware and wording. The pattern extends beyond one answer vocabulary, while its magnitude depends on how the prediction is requested.

Numerical forecasts were less complete. Gemma emitted 191 of 192 valid percentages, with one truncation. Three of 15 resolved switch comparisons were directed, one tied and 11 stayed correct. Bare, aligned and exchanged joint counts were 1 of 8, 6 of 8 and 5 of 7. Qwen truncated 158 of 192 and left no fully resolved exchange contrast. Treat the missing comparisons as unresolved.

[Gemma](readout-gemma.json.gz) and [Qwen](readout-qwen.json.gz) contain anonymized component scores, response coverage, separate listing results and averages. Run `python3 -B readout.py` to replay the signs. Missing counter keys represent zero counts. No simulator text or reasoning traces are included.
