# How the response to a reversal changes on the same 32 houses

This retrospective analysis uses the code counts in the [wall-card release](https://github.com/mandra-thomas/text-wm/tree/baba34b8a666c074a5ec97ee35f9dcb20a04738e/notes/research/wall_card_and_order_payoffs_2026-12-27). No new model calls are involved. We compare a bare wall card, a card with a dictionary and revised wording, and a coded pickup instruction. The first two give the player an exploration goal. For each observed cue, we average the paired success and failure score across the two equivalent listings, then compare the target cue with the other cue. The gap is positive when the target scores higher. Joint correctness requires a positive favorable gap and a negative reversed gap. Ties count as errors.

| Model | Cue | Jointly correct | Favorable minus random, nats | Reversed minus random, nats |
|---|---|---:|---:|---:|
| Gemma | Bare card | 32 | 8.964 | −9.364 |
| Gemma | Revised card | 7 | 22.301 | −0.611 |
| Gemma | Instruction | 0 | 9.756 | −3.573 |
| Qwen3.8 | Bare card | 30 | 0.168 | −0.165 |
| Qwen3.8 | Revised card | 0 | 0.237 | −0.021 |
| Qwen3.8 | Instruction | 0 | 0.113 | 0.025 |

For Gemma the difference between favorable and reversed gaps grew on 28 houses when the card changed. It grew on 21 of the 25 houses that lost joint correctness. The favorable response increased while the mean change from random to reversed assignment became much smaller. For Qwen3.8 the difference grew on eight houses, including seven of the 30 that lost joint correctness. Its mean difference decreased. Two Qwen3.8 bare-card reversed gaps tied at the original scoring precision.

Comparing revised with bare cards, Gemma's absolute movement from random to reversed assignment decreased on every house. On revised cards the target gap fell on 20 houses and rose on 12. All 12 increases were among the 25 losses. The mean absolute movement was 1.99 nats, so the signed change of −0.61 also reflects cancellation across houses.

Each row uses the same 32 houses and eight code pairs. The comparison changes several prompt features together and leaves their separate contributions open. The midpoint of favorable and reversed gaps is an arithmetic summary. Random assignment provides an observed reference. On revised Gemma cards these values are 13.01 and 2.17 nats respectively.

The metrics list mean gaps in favorable, random and reversed order. All changes in counts use the bare card as reference. The accompanying program takes an aligned private projection as documented in its header. Only aggregate results are released. The public parent metrics suffice to check the means and joint counts. The within-house changes require the aligned scores.
