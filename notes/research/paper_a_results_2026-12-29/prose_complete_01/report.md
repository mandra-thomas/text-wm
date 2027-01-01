# Separate forecasts after seeing a card, all 64 houses

The final two Gemma batches add 320 native-reasoning replies on eight houses. Both checkpoints now have 2,560 attempts per response mode, or 7,680 each. The new batches contain 64 conflict comparisons, all strictly correct. They complete the [earlier 56-house reasoning sample](../complete_choice_31/report.md).

The model sees one code and answers whether pickup success is more likely than failure. We ask separately for the other code. A correct ranking assigns greater support for success to the statistically favorable code. Two identical Yes/No answers tie. These forecasts differ from a [direct choice between unread cards](../neutral_01/report.md). The houses, task and inference setup also differ. The experiments must stay separate.

## Primary house comparison

Within each house and assignment direction, average over listings and definition orders before ranking the two codes. Require a strictly correct ranking under both directions. Each cell counts passing houses among the 64 attempted. Bare omits definitions. Aligned links the first code to the target. Swapped links the other code to it. Reversing the evidence changes which definition favors the statistically correct choice.

| Checkpoint | Readout | Bare | Aligned | Swapped |
|---|---|---:|---:|---:|
| Gemma | First-token score | 63 | 19 | 11 |
| Gemma | Short reply | 37 | 11 | 7 |
| Gemma | Visible work | 64 | 64 | 64 |
| Gemma | Native reasoning reply | 64 | 64 | 64 |
| Qwen3.8 | First-token score | 59 | 0 | 0 |
| Qwen3.8 | Short reply | 0 | 0 | 0 |
| Qwen3.8 | Visible work | 49 | 44 | 40 |
| Qwen3.8 | Native reasoning reply | 64 | 64 | 64 |

Qwen3.8 truncated 90 visible replies. The 15 bare, 20 aligned and 24 swapped houses outside its visible-work counts are unresolved. Every fully observed house in that condition passed. All other rows have complete coverage. The score uses the short reply's first-token Yes versus No log probability. Reply comparisons use literal binary answers, accepting a standalone last line for visible work. Both models used BF16 forward computation with FP32 score normalization. The boundary score following native reasoning also passes every house in all three arms for each model.

## What happens at individual presentations?

When the name conflicts with the evidence, the statistically favorable code denotes the other object. Preserve each listing and definition order, then rank the two replies. Each row covers 512 pairs. The table includes ties, invalid replies and truncations.

| Checkpoint | Reply | Correct | Incorrect | Tied | Unresolved |
|---|---|---:|---:|---:|---:|
| Gemma | Short | 25 | 76 | 411 | 0 |
| Gemma | Visible work | 512 | 0 | 0 | 0 |
| Gemma | Native reasoning | 512 | 0 | 0 | 0 |
| Qwen3.8 | Short | 0 | 0 | 512 | 0 |
| Qwen3.8 | Visible work | 487 | 0 | 0 | 25 |
| Qwen3.8 | Native reasoning | 507 | 0 | 5 | 0 |

Gemma resolved all 411 immediate ties and corrected all 76 reversed rankings with both longer procedures. Qwen3.8 gave the same short reply for both cards on every conflict pair. Native reasoning separated the cards correctly on 507 pairs. Its remaining five ties disappear when averaging across orders within houses. A tie gives no evidence that the model ranked the wrong code higher.

## Reproduction

Run `python -B replay.py` with NumPy from this directory in the complete results tree. The compressed increment contains only the final 320 anonymous observations. The script assembles earlier disjoint increments once, checks unique identifiers and computes all 15,360 attempts. The two house CSV files report both the original listing and definition subsets and their averages. Use rows with both order fields set to both and outcome joint for the primary comparison. Their lower and upper columns bound unresolved cases. The paired JSON files give separate resampling intervals by object pair and four-house code block. The counts, transitions, estimates and omissions files describe presentation-level outcomes. The estimate column excludes unresolved pairs, so consult the total and denominator fields together. Intervals use 10,000 draws. This is an update of the existing study on previously used materials.
