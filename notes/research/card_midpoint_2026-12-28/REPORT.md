# Would symmetric responses suffice to rank both prospects correctly?

A wall card carries one of two codes. Under favorable assignment the target code indicates a better prospect than the other code. Under reversed assignment it indicates a worse prospect. Under random assignment neither code is informative. We average the two equivalent listings, then compute the target code's score minus the other code's score for each rule. Each comparison reuses the same 32 houses and eight code pairs per model. This retrospective calculation uses the [crossed cards](../dictionary_wording_matched_readouts_2026-12-28/) and [three representations of their scores](../card_score_precision_2026-12-28/REPORT.md).

Let the gaps be $D_F$, $D_R$ and $D_0$. The midpoint $M$, response $O$ and shift $E$ satisfy

$$
M=(D_F+D_R)/2,\qquad O=(D_F-D_R)/2,\qquad E=M-D_0.
$$

Centering the two gaps at $c$ gives $c+O$ and $c-O$. Both have the correct strict signs exactly when $O>|c|$. We keep each observed response fixed and vary the center. The observed center is $M$. A symmetric response around random assignment sets $E=0$ and thus $c=D_0$. Removing only the random gap leaves $c=E$. Removing both terms leaves zero. These calculations describe recorded scores. They cannot predict how the model would respond to a prompt edit.

## Counts out of 32 at recorded precision

| Model | Wording | Dictionary | Observed | Symmetric around random | Remove random gap only | Center at zero |
|---|---|---|---:|---:|---:|---:|
| Gemma | Original | Absent | 32 | 32 | 32 | 32 |
| Gemma | Original | Present | 19 | 32 | 27 | 32 |
| Gemma | Revised | Absent | 32 | 32 | 32 | 32 |
| Gemma | Revised | Present | 7 | 32 | 20 | 32 |
| Qwen3.8 | Original | Absent | 30 | 31 | 29 | 32 |
| Qwen3.8 | Original | Present | 0 | 0 | 15 | 32 |
| Qwen3.8 | Revised | Absent | 32 | 30 | 31 | 32 |
| Qwen3.8 | Revised | Present | 0 | 0 | 17 | 32 |

With the dictionary, symmetric shifts about the random gap would suffice for every Gemma house and no Qwen3.8 house. The smallest Gemma margins in the two wordings were 4.777 and 6.391 nats. The largest Qwen3.8 margins were −0.0625 and −0.046875 nats. The random gap alone exceeds the measured response in magnitude for Qwen3.8 on each such house. This comparison holds across all three score representations. On bare cards with revised wording, imposing symmetry would lose two Qwen3.8 rankings at recorded precision. The measured shift can also help.

Removing the random gap alone is more sensitive to precision. For Qwen3.8 with the dictionary, the counts are 15 and 17 at recorded precision, 17 and 21 before rounding the candidate log probabilities, and 14 and 14 from logits. These reassembled rankings do not establish that a common decision cutoff works across houses.

## Replay

Run `python -B analysis.py CROSS_DIR EARLIER_CARD_DIR` with NumPy and assertions enabled from this checkout. The arguments are the private crossed and earlier acquisition directories. The script verifies digests via the sibling precision analysis and checks observed counts against its metrics. Output is aggregate JSON. Each record gives the number of correct pairs, the number with a zero margin and both extremes of the margin in nats. The three alternative centers above are zero_shift, zero_random_gap and zero_midpoint, respectively.
