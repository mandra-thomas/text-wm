# How listing order affects the apparent symmetry of evidence

We revisited the [crossed dictionary study](../dictionary_wording_matched_readouts_2026-12-28) to ask why averaging two equivalent listings works better on bare cards. Each of 32 houses has two codes. We compare scores for the same pickup when a card shows the target code or its alternative. The target code appears first or second in the rule. We use the same eight blocks of code pairs throughout.

The gap is the target score minus the alternative score. The favorable shift is the favorable gap minus the random gap. The reverse shift is the random gap minus the reversed gap, so both shifts are positive when the scores move in the expected directions. Asymmetry is the favorable shift minus the reverse shift. Zero means the random gap lies at the midpoint. A fixed additive preference for the target cancels from this measure, even if that preference differs by listing. A change in asymmetry rules out a constant additive shift of the observed gap as the sole effect of the dictionary.

## What averaging hides

The first three numeric columns give mean asymmetry in nats. The last two count individual houses by the signs of their two asymmetries, omitting other sign combinations and ties. The original wording names the object in the box. The revision describes the box as occupied or empty.

| Model | Wording | Dictionary | Target first | Target second | Average | Positive first and negative second | Positive in both |
|---|---|---|---:|---:|---:|---:|---:|
| Gemma | Original | Absent | 27.688 | −28.488 | −0.400 | 32 | 0 |
| Gemma | Original | Present | 23.846 | 9.244 | 16.545 | 4 | 28 |
| Gemma | Revised | Absent | 26.855 | −27.103 | −0.124 | 32 | 0 |
| Gemma | Revised | Present | 30.052 | 13.328 | 21.690 | 3 | 29 |
| Qwen3.8 | Original | Absent | 0.139 | −0.133 | 0.003 | 15 | 6 |
| Qwen3.8 | Original | Present | 0.193 | 0.246 | 0.220 | 2 | 25 |
| Qwen3.8 | Revised | Absent | 0.170 | −0.170 | 0.000 | 20 | 4 |
| Qwen3.8 | Revised | Present | 0.248 | 0.186 | 0.217 | 4 | 22 |

For Gemma, the two listings have opposite signs on every bare card under both wordings. Their large mean asymmetries nearly cancel. Adding the dictionary makes both signs positive in most houses. For the original wording, the target-first mean decreases by 3.84 nats while the target-second mean increases by 37.73. Qwen3.8 shows the same directions in the bare-card means, with more variation across houses.

## Adding the dictionary at fixed wording

After averaging listings we compare each house with and without a dictionary. Intervals are pointwise 95% percentile intervals from the earlier 10,000 paired resamples of the eight code blocks. The final column requires both a larger favorable shift and a smaller signed reverse shift in the same house. This differs from the [absolute size of the move under reversal](../card_response_audit_2026-12-28).

| Model | Wording | Change in mean asymmetry in nats | Interval | Houses with increased asymmetry | Houses with both changes |
|---|---|---:|---|---:|---:|
| Gemma | Original | 16.945 | [16.222, 17.845] | 32 | 32 |
| Gemma | Revised | 21.814 | [21.128, 22.436] | 32 | 32 |
| Qwen3.8 | Original | 0.217 | [0.169, 0.269] | 30 | 22 |
| Qwen3.8 | Revised | 0.217 | [0.165, 0.266] | 30 | 18 |

All eight block means increased in each comparison. The same houses recur across wordings. The sign counts are retrospective and use strict comparisons at recorded precision. Positive asymmetry alone does not imply a wrong ranking. The dictionary adds object names, mapping information and length together. Two combinations were collected earlier, so the difference in dictionary effects across wordings can include a period effect. These first-token measurements cannot identify the internal mechanism or establish what the model would generate.

## Reproduction

Run python analysis.py here to verify the means and intervals against published results and check count arithmetic. Running python analysis.py ACQUISITION_DIRECTORY also verifies archived scores and reproduces the earlier release before computing the new counts. The private directory must contain the original analysis, snapshot and retrieved score journals. Per-house signs cannot be reconstructed from means alone. Both modes print aggregate JSON. The two characters in each sign key denote the first and second listings respectively.
