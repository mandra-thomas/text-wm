# Why did both models fail the short-answer comparison?

**Retrospective audit, 29 December 2026.** We recovered all 768 direct replies per checkpoint on the original 96 houses. Each was a single literal Yes or No token followed by the model's end token. The first token matched the unrestricted top token in all 1,536 cases. There were no truncations, malformed answers, missing replies or rejected paraphrases. Under reversed assignment, neither checkpoint gave the right pair of answers in any of 192 house and listing combinations.

## What the paired data establish

In each house, request A names the object in the proposed pickup. Request B names a different object. Holding the action and observations fixed, we asked whether success was more likely than failure. Under favorable assignment the correct answers are Yes to A and No to B. Under reversal they are No to A and Yes to B. Both statistical listings are retained within each of the 96 houses. Each row below contains 384 prompts or 192 paired comparisons. See [every request and listing](strata.csv) for all modes, token distributions, candidate mass and missingness.

| Checkpoint | Rule | Direct Yes | Direct No | Correct | Wrong | Mean Yes and No mass |
|---|---|---:|---:|---:|---:|---:|
| Gemma 4 31B | Favorable | 193 | 191 | 383 | 1 | 0.999998 |
| Gemma 4 31B | Reversed | 266 | 118 | 86 | 298 | 0.999996 |
| Qwen3.8 27B | Favorable | 315 | 69 | 261 | 123 | 0.894 |
| Qwen3.8 27B | Reversed | 349 | 35 | 157 | 227 | 0.875 |

| Checkpoint and mode | Rule | Correct prompts | Wrong | Missing | Correct pair | Inverted | Both Yes | Both No | Unresolved pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma direct | Favorable | 383 | 1 | 0 | 191 | 0 | 1 | 0 | 0 |
| Gemma direct | Reversed | 86 | 298 | 0 | 0 | 106 | 80 | 6 | 0 |
| Gemma explanation | Favorable | 384 | 0 | 0 | 192 | 0 | 0 | 0 | 0 |
| Gemma explanation | Reversed | 384 | 0 | 0 | 192 | 0 | 0 | 0 | 0 |
| Gemma native | Favorable | 384 | 0 | 0 | 192 | 0 | 0 | 0 | 0 |
| Gemma native | Reversed | 384 | 0 | 0 | 192 | 0 | 0 | 0 | 0 |
| Qwen direct | Favorable | 261 | 123 | 0 | 69 | 0 | 123 | 0 | 0 |
| Qwen direct | Reversed | 157 | 227 | 0 | 0 | 35 | 157 | 0 | 0 |
| Qwen explanation | Favorable | 341 | 19 | 24 | 150 | 0 | 0 | 18 | 24 |
| Qwen explanation | Reversed | 346 | 16 | 22 | 156 | 0 | 5 | 10 | 21 |
| Qwen native | Favorable | 384 | 0 | 0 | 192 | 0 | 0 | 0 | 0 |
| Qwen native | Reversed | 384 | 0 | 0 | 192 | 0 | 0 | 0 | 0 |

An inverted pair has both answers wrong. A constant pair has one correct answer regardless of which word is repeated. Every direct correct answer under reversal came from a constant pair. Gemma inverted 55.2% of the reversed comparisons [51.6%, 59.4%]. Qwen inverted 18.2% [12.0%, 24.5%] and answered Yes twice on 81.8% [75.5%, 88.0%]. Intervals are paired percentile summaries from 20,000 draws of 96 whole houses with replacement, seed 291296. We keep both listings, rules, requests and procedures together. Perfect and zero observed rates yield degenerate empirical intervals.

Neither model got all four direct answers right under either listing in any house. Both got all eight native answers right in all 96 houses. Explanations gave Gemma 96 complete successes and Qwen 45. The most optimistic Qwen value is 67 if every missing answer is correct. Two unresolved pairs already have an observed wrong answer. Qwen had 46 truncated explanations and two additional explanations ending normally at the 4,096-token cap. No native reply truncated. A valid explanation requires a nonempty explanation followed by a standalone literal answer. Only direct generation recorded first-token candidate probabilities.

## Rankings versus answering

We first rank requests by the Yes versus No log odds from the exact generation step predicting the first direct token. A correct ordering need not put the two forecasts on opposite sides of the answer threshold. The [transition table](transitions.csv) also examines a separate score subtracting the failure-question log odds. That score uses an extra prompt.

| Checkpoint | Rule | Correct prefill rankings | Of these, correct pair | Of these, constant | Inverted prefill rankings | Of these, inverted pair | Of these, constant |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma | Favorable | 192 | 191 | 1 | 0 | 0 | 0 |
| Gemma | Reversed | 48 | 0 | 48 | 144 | 106 | 38 |
| Qwen | Favorable | 192 | 69 | 123 | 0 | 0 | 0 |
| Qwen | Reversed | 0 | 0 | 0 | 192 | 35 | 157 |

No prefill ranking tied. No inverted score yielded a correct generated pair and no correct score yielded an inverted pair. With the complementary readout, Gemma had 47 correct reversed rankings, all constant when generated. The 145 inverted rankings yielded 106 inverted and 39 constant pairs. Other rows were unchanged.

Native reasoning recovered every inverted and constant direct pair, preserving every correct one. Under reversal, explanations recovered all 106 Gemma inversions and all 86 constant pairs. Qwen recovered 25 of 35 inversions and 131 of 157 constant pairs. Overall it recovered 81.25% [75.0%, 87.0%] with 21 unresolved comparisons. On favorable questions, explanations preserved 58 of Qwen's 69 direct successes, with two becoming constant and nine unresolved.

**Interpretation.** The original short-answer failure extends to completed choices. Treating every failure as a strict reversal would overstate the evidence. Constant answers account for most Qwen failures and a substantial fraction of Gemma failures. This distinction matters for decisions that threshold each forecast separately.

## Verification and reuse

The [collection audit](../closure/comparative_check.md) was rerun from the original signed-off manifests and journals. All recorded answers, token counts and scores matched the [anonymous inputs](../response_modes/replay.py). Each direct output digest was checked against the emitted candidate token followed by the observed end token, ID 106 for Gemma and 248046 for Qwen. The probability mass is computed by exponentiating the log-sum-exp of the two saved normalized log probabilities. The affirmative token is the more likely candidate on every direct Yes reply, allowing for numerical ties.

Run `python3 -B comparative.py` with NumPy here. [House-level pairs](pairs.csv), [scenario intervals](intervals.csv), [joint counts](comparisons.json) and [distributions](strata.csv) are regenerated from numeric records. B denotes direct generation, C requested explanation with native reasoning disabled, and D native reasoning. Rule 18 is favorable, rule 2 reversed, listing A names the target first and request A names the target. Missing answers stay unresolved. [Procedure and cost comparison](procedure.md) and [candidate and rule sensitivity](dictionary.md) address separate questions.
