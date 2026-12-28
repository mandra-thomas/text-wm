# Dictionary and wording effects on Qwen/Qwen3.8-27B

Each row covers the same 32 houses. Correct ordering requires a positive target-code advantage under favorable assignment and a negative advantage under reversal. Both fixed orders and the average use strict signs. Ties fail the ordering test.

| Wording | Object dictionary | Correct with target first | Correct with target second | Correct after averaging |
|---|---|---:|---:|---:|
| Original | Absent | 24 | 29 | 30 |
| Original | Present | 0 | 0 | 0 |
| Revised | Absent | 24 | 26 | 32 |
| Revised | Present | 0 | 0 | 0 |

## Target-code advantage after averaging listing orders

The random assignment carries no evidence about occupancy. Its gap measures residual preference for the target-linked code. The two shifts measure how the gap moves away from that reference in each informative direction. Asymmetry is the favorable shift minus the reversal shift. Values are means in nats.

| Wording | Dictionary | Favorable | Random | Reversed | Favorable minus random | Random minus reversed | Asymmetry |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Absent | 0.176 | 0.008 | -0.157 | 0.168 | 0.165 | 0.003 |
| Original | Present | 0.464 | 0.249 | 0.254 | 0.215 | -0.005 | 0.220 |
| Revised | Absent | 0.191 | -0.002 | -0.195 | 0.193 | 0.193 | 0.000 |
| Revised | Present | 0.533 | 0.296 | 0.275 | 0.237 | 0.021 | 0.217 |

## Paired effects after averaging

Dictionary effects compare presence with absence. Wording effects compare revised with original. The interaction subtracts the original-wording dictionary effect from the revised-wording dictionary effect. Intervals are pointwise 95% paired bootstrap intervals over the eight code-pair blocks.

| Contrast | Joint ordering change, percentage points | Change in random gap, nats | Change in asymmetry, nats |
|---|---:|---:|---:|
| Add dictionary, original wording | -93.750 [-100.000, -81.250] | 0.241 [0.219, 0.265] | 0.217 [0.169, 0.269] |
| Add dictionary, revised wording | -100.000 [-100.000, -100.000] | 0.298 [0.271, 0.329] | 0.217 [0.165, 0.266] |
| Revise wording, no dictionary | 6.250 [0.000, 18.750] | -0.010 [-0.032, 0.016] | -0.003 [-0.067, 0.061] |
| Revise wording, dictionary present | 0.000 [0.000, 0.000] | 0.047 [0.016, 0.071] | -0.003 [-0.066, 0.059] |
| Interaction | -6.250 [-18.750, 0.000] | 0.057 [0.032, 0.079] | -0.000 [-0.069, 0.070] |

The original wording without a dictionary and the revised wording with a dictionary were previously observed. The other two combinations were newly scored on the same houses. Dictionary insertion adds object names, a mapping and prompt length. The wording change combines the occupied-state description, formatting and the sentence about box labels. Effects apply to these specific manipulations and code pairs. This is a follow-up chosen after seeing the earlier two cells.
