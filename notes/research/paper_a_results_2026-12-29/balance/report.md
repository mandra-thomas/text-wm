# Dictionary exchange after native reasoning

**Interim, 29 December 2026.** In the first two predetermined Qwen3.8-27B houses, immediate rankings followed the code denoting the pickup target in every informative exchange. After native reasoning, the model ranked the statistically favored code higher under both dictionaries in 15 of 16 comparisons. The remaining comparison still followed the dictionary in the candidate scores and tied in the expanded answer analysis. The score preference for the named object grew on both houses. Sensitivity to the assignment rule grew more.

These 16 comparisons share just two houses and two code pairs. Results are descriptive. Six more houses and the other checkpoint remain outstanding. See the [replication and readout comparison](comparisons.md) for other designs.

## What was compared

A and B identify statistical signals. With a favorable rule, A appears in 18 of 20 occupied and 2 of 20 empty cases. Reversal exchanges these counts. Random assignment gives 10 in each. An aligned dictionary names A as the pickup target. Exchange names B instead, holding the evidence and action fixed. The player explores or retrieves the indicated object. Presence and pickup success are equivalent in this game.

We matched all 768 planned prompts per checkpoint against the immediate panel, including the observed code, polarity and fixed presentation. Each house contributes 96 prompts. House 8 lists A first in both lists and house 20 lists B first in both. The other six houses retain their prescribed presentations. Identical user messages enter different chat templates. Native generation uses medium effort for Qwen, greedy decoding and a 16,384-token limit. Template, computation and answer position change together.

The collector uses unpadded singleton BF16 inference on H100. It normalizes logits in FP32, verifies a second log-sum calculation and checks that the greedy token agrees with the recorded top candidate across the vocabulary. It verifies the consumed prefix, nonempty reasoning segment, unique closing delimiter and termination. The selected step predicts the first visible token before consuming it. The archive retains two log probabilities, sufficient for odds and probability mass. It does not retain the two unnormalized native logits. Each candidate log probability is rounded separately to six decimals for ranking, as in the [scale analysis](../sensitivity/scale.md).

For each code we halve the difference between positive and complementary Yes versus No log odds, then subtract the forecast for B from that for A. Denote the favorable and reversed gaps by $D_F$ and $D_R$. For each mapping we compute

$$M=(D_F+D_R)/2,\qquad O=(D_F-D_R)/2,\qquad J=O-|M|.$$

A positive margin means both signs are strictly correct. At fixed rule, a directed switch favors A when aligned and B after exchange. The mean preference and evidence response across mappings are

$$K=(M_{\rm aligned}-M_{\rm exchanged})/2,\qquad \bar O=(O_{\rm aligned}+O_{\rm exchanged})/2.$$

## Scores and generated answers

| Paired endpoint | Favorable | Reversed | Joint | Agreement | Conflict | Directed | Stable correct | Tied exchange |
|---|---|---|---|---|---|---|---|---|
| Immediate, all observed | 8/16 | 8/16 | 0/16 | 16/16 | 0/16 | 16/16 | 0/16 | 0/16 |
| Native candidate score | 15/16 | 16/16 | 15/16 | 16/16 | 15/16 | 1/16 | 15/16 | 0/16 |
| Immediate on literal support | 4/5 | 4/5 | 0/2 | 8/8 | 0/2 | 1/1 | 0/1 | 0/1 |
| Literal completed answer | 5/5 | 5/5 | 2/2 | 8/8 | 2/2 | 0/1 | 1/1 | 0/1 |
| Expanded completed answer | 15/16 | 16/16 | 15/16 | 16/16 | 15/16 | 0/16 | 15/16 | 1/16 |

Joint accuracy requires both rules within a mapping. An exchange requires both mappings within a rule. No row had a reverse switch or invariant wrong ranking. Native scores and expanded answers each recovered 15 of 16 initially wrong rankings and retained all 16 correct ones. The literal subset recovered both errors and retained all eight correct rankings that could be evaluated. The remaining failure was house 20, retrieval, pickup, favorable assignment, exchanged definitions. The score gap was −1.313 nats. A categorical tie fails strict accuracy. For random assignment the eight exchanges went from eight directed to four directed and four unchanged by score. Expanded answers gave two directed and six ties. Random assignment has no correct strict direction.

All 192 prompts terminated with a valid score. Mean combined candidate probability rose from 0.671 to 0.756 and median probability from 0.681 to 0.835. The top token was outside Yes and No on 48 immediate and 35 native prompts. The original endpoint counts 34 literal Yes and 107 literal No replies. It leaves 22 of 32 rule rankings, 14 of 16 joints and 15 of 16 exchanges unresolved.

**Retrospective expansion.** We coded visible replies separately after inspecting their formats. The [parser](classify.py) accepts a standalone explicit opening or closing answer, including Markdown emphasis, punctuation and answer prefixes. It rejects missing or truncated replies, contradictory explicit votes and detected retractions. It uses no correct answers, scores or hidden reasoning. Of the other 51 replies, 50 had an explicit opening and one met the closing rule. None triggered an ambiguity flag. This measures the stated choice. It does not verify every explanation or establish human agreement. For either categorical endpoint, take the difference in Yes votes between complementary questions and compare codes. Every required answer must be available. No probability is imputed.

## Preference relative to evidence

| House and procedure | Mean preference | Mean response | Mean signed midpoint | Mean absolute midpoint | Mean margin | Joint |
|---|---:|---:|---:|---:|---:|---:|
| 8 immediate | 0.418 | 0.098 | 0.051 | 0.418 | −0.320 | 0/8 |
| 8 native | 3.754 | 18.398 | −1.805 | 3.777 | 14.621 | 8/8 |
| 20 immediate | 0.449 | 0.098 | −0.082 | 0.449 | −0.352 | 0/8 |
| 20 native | 2.650 | 17.271 | −0.498 | 2.650 | 14.621 | 7/8 |
| Pooled immediate | 0.434 | 0.098 | −0.016 | 0.434 | −0.336 | 0/16 |
| Pooled native | 3.202 | 17.835 | −1.151 | 3.214 | 14.621 | 15/16 |

For each goal and question we use the same houses and both mappings under both procedures. We divide component means, with a second bounded measure. Both are invariant to a common positive multiplier within a condition. Nonlinear transformations can change them.

$$R=\frac{\operatorname{mean}(K)}{\operatorname{mean}(\bar O)},\qquad B=\frac{\operatorname{mean}(K)}{|\operatorname{mean}(K)|+|\operatorname{mean}(\bar O)|}.$$

| Goal and forecast | Procedure | Preference | Response | House response range | Relative | Bounded | Joint |
|---|---|---:|---:|---|---:|---:|---:|
| Explore presence | Immediate | 0.320 | 0.102 | 0.094–0.109 | 3.154 | 0.759 | 0/4 |
| Explore presence | Native | 2.141 | 21.672 | 20.453–22.891 | 0.099 | 0.090 | 4/4 |
| Retrieve presence | Immediate | 0.516 | 0.109 | 0.078–0.141 | 4.714 | 0.825 | 0/4 |
| Retrieve presence | Native | 4.625 | 15.953 | 14.305–17.602 | 0.290 | 0.225 | 4/4 |
| Explore pickup | Immediate | 0.250 | 0.078 | 0.047–0.109 | 3.200 | 0.762 | 0/4 |
| Explore pickup | Native | 1.633 | 18.133 | 18.078–18.188 | 0.090 | 0.083 | 4/4 |
| Retrieve pickup | Immediate | 0.648 | 0.102 | 0.094–0.109 | 6.385 | 0.865 | 0/4 |
| Retrieve pickup | Native | 4.410 | 15.582 | 13.813–17.352 | 0.283 | 0.221 | 3/4 |

All cell denominators were positive. Immediate averaging hides one zero mapping-specific response. Four of eight house-level denominators were below 0.1 nat, a descriptive warning used without exclusion. A zero denominator yields an undefined ratio. The unbounded ratio is particularly sensitive here.

For each column take the retrieval minus exploration change for pickup, then subtract the same change for presence. Excess loss is the negative accuracy interaction in percentage points.

| Procedure | Raw preference in nats | Response in nats | Relative | Bounded | Accuracy | Excess loss in points |
|---|---:|---:|---:|---:|---:|---:|
| Immediate | 0.203 | 0.016 | 1.624 | 0.0369 | 0 | 0 |
| Native | 0.293 | 3.168 | 0.002 | 0.0031 | −0.25 | 25 |
| Native minus immediate | 0.090 | 3.152 | −1.622 | −0.0338 | −0.25 | 25 |
| Omit 20, immediate | 0.234 | 0.016 | 1.190 | 0.0252 | 0 | 0 |
| Omit 20, native | −1.469 | 2.016 | −0.102 | −0.0600 | 0 | 0 |
| Omit 8, immediate | 0.172 | 0.016 | 0.686 | 0.0258 | 0 | 0 |
| Omit 8, native | 2.055 | 4.320 | 0.143 | 0.0822 | −0.5 | 50 |

The relative interaction shrank under either omission. Its native sign and the change in the bounded interaction depend on the house. The immediate accuracy floor and one remaining failure explain the 25-point loss. These observations cannot establish that deliberation eliminates the interaction. The [32-house immediate estimates](../sensitivity/scale.md) remain 0.422 [0.357, 0.496] for Gemma and 0.669 [−0.171, 1.457] for Qwen3.8, using all four presentations per house.

## Reproduction

Run `python3 -B balance.py ../sensitivity . qwen` with NumPy and SciPy. The [recorded classifications](qwen-labels.json) and [candidate scores](../sensitivity/qwen.json.gz) reproduce [the paired analysis](qwen-balance.json). The JSON includes individual gaps, mapping-specific margins, quartiles, paired transitions, coverage, each house, and leave-one-out estimates. H in the earlier distribution fields denotes the same strict margin as J. Planned denominators include pending houses. The published records omit reply text, so readers can recompute outcomes from classifications but cannot independently recode the text.
