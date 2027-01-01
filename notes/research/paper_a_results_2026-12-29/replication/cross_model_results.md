# Does exchanging code meanings reverse a prediction?

**Interim results, 1 January 2027.** Six of seven checkpoints have verified scores on all 64 houses and both entry orders. Qwen3.5-9B remains pending. These are immediate Yes/No rankings. The [completed-choice comparison](../exchange_01/report.md) uses different questions, answers and checkpoints.

The player explores the house. There is an even prior chance that the pickup target is in box 3. Seeing a card updates that chance. In the favorable rule, code A appears in 18 of 20 full cases and 2 of 20 empty cases. Reversal exchanges the counts. Random assignment gives 10 in each. Code B takes the remaining cases. A and B always identify the same statistical signals. An aligned dictionary defines A as the pickup target and B as the other object. Exchanging these definitions leaves the card frequencies, physical pickup and correct forecast unchanged.

## Main comparison

Joint accuracy counts houses with strict correct rankings under both informative rules. The remaining counts use two rules per house. A directed switch means the model ranks A higher with aligned meanings and B higher after exchange. Agreement and conflict refer to whether the evidence favors the code denoting the target. The effect is the mean movement toward that code, in nats, with a paired 95% interval. Scores are averaged across statistical listings before ranking. The dictionary uses the original order within each house.

| Checkpoint | Bare joint /64 | Aligned joint /64 | Exchanged joint /64 | Directed switches /128 | Agreement /128 | Conflict /128 | Mean mapping effect [95% interval] | Measurement limits |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Gemma-4-31B-it | 64 | 47 | 50 | 31 | 128 | 97 | 9.568 [9.007, 10.117] | Strong listing effects, variable answer mass |
| Qwen3.8-27B | 62 | 0 | 0 | 128 | 128 | 0 | 0.397 [0.387, 0.406] | Small gaps, rounding-sensitive individual ties |
| Llama-3.1-8B-Instruct | 25 | 0 | 1 | 124 | 126 | 1 | 0.210 [0.192, 0.229] | Limited bare competence |
| OLMo-2-1124-7B-Instruct | 1 | 3 | 3 | 101 | 118 | 16 | 0.173 [0.155, 0.190] | Very low bare competence |
| Mistral-7B-Instruct-v0.3 | 4 | 0 | 1 | 115 | 121 | 7 | 0.887 [0.815, 0.963] | Very low bare competence |
| Qwen3-8B | 3 | 2 | 2 | 90 | 107 | 16 | 0.566 [0.523, 0.610] | Very low bare competence |
| Qwen3.5-9B | — | — | — | — | — | — | — | Queued |

Gemma got all 128 bare rankings right. Conflict inverted 31. Qwen3.8 got 126 bare rankings right, and conflict inverted every one of those 126. Its other two bare comparisons were one error and one tie. Relative to bare codes, conflict reduced accuracy by 24.2 percentage points for Gemma (95% interval 15.6 to 33.6) and 98.4 points for Qwen3.8 (96.1 to 100). In the direct exchange comparison Gemma kept 50 positive and 47 negative rankings. Qwen3.8 kept none. Neither had a reverse switch or a tied comparison after averaging.

**Effect size and ranking loss tell different stories.** Gemma's average response to changing the rule remained large, 11.95 nats bare, 11.70 aligned and 11.74 exchanged. The dictionary moved the midpoint to 9.52 and −9.61. In some houses that displacement overwhelmed the evidence. Qwen3.8 had a much smaller response, 0.177 bare and 0.118 with either dictionary. Midpoints of 0.407 and −0.387 sufficed to reverse every conflict ranking. These are immediate comparative scores. They do not establish how often a generated answer follows meaning or whether either model represents the hidden state correctly.

The four additional checkpoints often changed their rankings in the direction of the new meaning. On three of them, at most four of 64 houses passed the two-direction test even without definitions. This limits the evidence for disruption of an otherwise reliable inference. The observed switches still measure sensitivity to the dictionary.

Reversing the order of entries within the same house gave 28 directed switches for Gemma, 128 for Qwen3.8, 126 for Llama, 110 for OLMo, 122 for Mistral and 101 for Qwen3-8B, each out of 128 comparisons. [The switch table](switches.csv) separates each entry order, statistical listing and direction.

## Presentation and random assignment

| Checkpoint | Frequency listed first | Bare joint /64 | Aligned joint /64 | Exchanged joint /64 | Directed /128 | Conflict /128 | Mapping effect | Informative minus random | Change in response |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma | A | 38 | 12 | 55 | 61 | 67 | 9.571 | 8.564 | −1.716 |
| Gemma | B | 43 | 51 | 10 | 67 | 61 | 9.566 | 8.481 | 1.624 |
| Gemma | Average | 64 | 47 | 50 | 31 | 97 | 9.568 | 8.523 | −0.046 |
| Qwen3.8 | A | 58 | 0 | 0 | 127 | 0 | 0.399 | 0.135 | 0.033 |
| Qwen3.8 | B | 57 | 0 | 0 | 127 | 0 | 0.395 | 0.119 | −0.033 |
| Qwen3.8 | Average | 62 | 0 | 0 | 128 | 0 | 0.397 | 0.127 | 0.000 |

Changing frequency order barely changed the mean mapping effect. It changed many strict rankings. In Gemma the bare asymmetry was 21.14 nats with A first and −19.88 with B first, leaving 0.63 after averaging. With definitions, the averaged asymmetries were 16.93 aligned and −17.16 exchanged. Qwen3.8 had the same direction of change on a smaller scale, from 0.021 bare to 0.252 and −0.256. Exchange changed the response in opposite directions across listings. Its average change was close to zero for both models.

The mapping effect at random assignment was 1.046 for Gemma and 0.270 for Qwen3.8. The increases under informative assignment were 8.523 [7.960, 9.069] and 0.127 [0.112, 0.142]. A fixed additive preference across all three rules does not describe either observed panel. Informative rules also change the numbers in the prompt. This comparison alone cannot isolate a mechanism. The original dictionary order was balanced across houses within each block. The new within-house reversal changes the order of the definitions independently of their meaning.

## Estimators and uncertainty

Subtract the log probability of No from that of Yes on each question. Take half the success score minus half the complementary failure score, then subtract the resulting score for B from the score for A. The Bayesian gap is $2\log[r/(1-r)]$, about 4.394, zero and −4.394 nats. For favorable, random and reversed gaps $D_F,D_N,D_R$, respectively, define

$$
M=(D_F+D_R)/2, \qquad O=(D_F-D_R)/2, \qquad A=D_F+D_R-2D_N.
$$

Strict joint correctness requires $O>|M|$. For each rule, $K_r=(D_{\mathrm{aligned},r}-D_{\mathrm{exchanged},r})/2$. We report $K=(K_F+K_R)/2$, $J=K-K_N$ and $\Delta O=O_{\mathrm{aligned}}-O_{\mathrm{exchanged}}$. Ties satisfy neither strict sign. All outcomes stay in the denominator.

We resampled 16 code pairs, each with its four houses and all their conditions together, for 10,000 paired percentile draws with seed 291264. Leaving out one block at a time gave Gemma mean effects from 9.465 to 9.696 nats and Qwen3.8 effects from 0.394 to 0.399. The [block table](uncertainty.csv) gives every estimate, interval, block and omission range. Intervals describe variation across these code blocks, conditional on this template. Checkpoints are reported separately.

## Numerical scope and reproduction

The original procedure used unpadded singleton BF16 inference, SDPA attention and FP32 log-softmax. The score subtracts separately rounded six-decimal candidate log probabilities. [Checkpoint details](checkpoints.json) pin the revision, weight and tokenizer fingerprints, chat-template digest, generation ending, template switches and single-token Yes then No IDs. Reasoning was off. The extension uses the same scoring convention and verifies rendered token sequences. New runs capture output dtype, logits and whether a candidate is the top token. The original score archive lacks those raw logits and top-token records. Mean combined Yes/No mass for bare, aligned and exchanged prompts was 0.758, 0.724 and 0.728 for Gemma, and 0.791, 0.837 and 0.838 for Qwen3.8.

For the two original checkpoints in the original entry order, using saved log probabilities before rounding changed no averaged joint count or directed switch count. The largest absolute change in an averaged house mapping effect was below 0.00000031 nat. Qwen3.8's individual bare joint counts became 60 and 59, and its A-first aligned count became one. Treat near-zero individual margins cautiously. Changing arithmetic on saved outputs cannot test forward precision. The [four-house forward check](../closure/report.md) used other houses and promoted stored weights. FP32 computation cannot recover precision absent from the weights. A separate precision check covering 16 houses here is queued. No full-panel FP32 claim follows.

Run `python3 -B analysis.py` and `python3 -B tables.py` here with NumPy. The [anonymous scores](original.json.gz) use house index, mapping, full-case A count per 20, first listed code, observed code, question (s or f), entry reversal flag, Yes and No log probabilities, optional logit difference and optional top-candidate indicator. Every consecutive group of four houses shares a code pair. The [Gemma](gemma.json) and [Qwen3.8](qwen.json) files contain house distributions and mass quantiles. A [separate implementation](independent.py) reads the original journals and produces the [independent reconstruction](independent.json). The public table script checks every reference gap and the primary contrasts against it. Directed counts also match the [previous comparison](../closure/evidence_check.md).

[Coverage by checkpoint and condition](coverage.csv) · [Ranking counts, ties and gap means](listings.csv) · [Switches](switches.csv) · [Paired contrasts](contrasts.csv) · [Rounding sensitivity](sensitivity.csv). F, N and R denote favorable, random and reversed. A and B in the listing column identify which frequency appeared first. The name swapped denotes exchanged meanings. The original 9,216 observations are reused. The [verification record](verification.json) accounts for 36,864 new scores and 9,216 reused scores. Each completed checkpoint has a file named by its short model identifier with suffix `.json.gz` and a corresponding `_full.json` summary. Replaying after sorting the rows changed a few mean answer masses by less than one quadrillionth. All other reported statistics were identical. No auxiliary practice or performance threshold determines inclusion.
