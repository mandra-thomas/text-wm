# Dictionary and wording effects on google/gemma-4-31B-it

Each row covers the same 32 houses. Correct ordering requires a positive target-code advantage under favorable assignment and a negative advantage under reversal. Both fixed orders and the average use strict signs. Ties fail the ordering test.

| Wording | Object dictionary | Correct with target first | Correct with target second | Correct after averaging |
|---|---|---:|---:|---:|
| Original | Absent | 4 | 1 | 32 |
| Original | Present | 0 | 27 | 19 |
| Revised | Absent | 13 | 13 | 32 |
| Revised | Present | 0 | 22 | 7 |

## Target-code advantage after averaging listing orders

The random assignment carries no evidence about occupancy. Its gap measures residual preference for the target-linked code. The two shifts measure how the gap moves away from that reference in each informative direction. Asymmetry is the favorable shift minus the reversal shift. Values are means in nats.

| Wording | Dictionary | Favorable | Random | Reversed | Favorable minus random | Random minus reversed | Asymmetry |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Absent | 9.014 | 0.050 | -9.313 | 8.964 | 9.364 | -0.400 |
| Original | Present | 19.885 | 1.398 | -0.544 | 18.487 | 1.942 | 16.545 |
| Revised | Absent | 13.647 | 0.007 | -13.756 | 13.639 | 13.763 | -0.124 |
| Revised | Present | 24.466 | 2.166 | 1.555 | 22.301 | 0.611 | 21.690 |

## Paired effects after averaging

Dictionary effects compare presence with absence. Wording effects compare revised with original. The interaction subtracts the original-wording dictionary effect from the revised-wording dictionary effect. Intervals are pointwise 95% paired bootstrap intervals over the eight code-pair blocks.

| Contrast | Joint ordering change, percentage points | Change in random gap, nats | Change in asymmetry, nats |
|---|---:|---:|---:|
| Add dictionary, original wording | -40.625 [-62.500, -21.875] | 1.348 [1.242, 1.468] | 16.945 [16.222, 17.845] |
| Add dictionary, revised wording | -78.125 [-90.625, -65.625] | 2.158 [1.945, 2.393] | 21.814 [21.128, 22.436] |
| Revise wording, no dictionary | 0.000 [0.000, 0.000] | -0.043 [-0.176, 0.094] | 0.276 [-0.351, 0.904] |
| Revise wording, dictionary present | -37.500 [-65.625, -6.250] | 0.768 [0.632, 0.923] | 5.145 [4.311, 5.891] |
| Interaction | -37.500 [-65.625, -6.250] | 0.811 [0.608, 1.065] | 4.869 [4.240, 5.513] |

The original wording without a dictionary and the revised wording with a dictionary were previously observed. The other two combinations were newly scored on the same houses. Dictionary insertion adds object names, a mapping and prompt length. The wording change combines the occupied-state description, formatting and the sentence about box labels. Effects apply to these specific manipulations and code pairs. This is a follow-up chosen after seeing the earlier two cells.
