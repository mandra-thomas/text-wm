# Paper A · Goal direction, wording, matched reasoning and fresh search decisions

31 December 2026. [Estimates and intervals](summary.csv) accompany the numerical records and replay scripts. The controls ask whether the preference follows the requested object, whether reasoning changes it and whether correcting for it helps a planner.

## Reversing the retrieval goal

Each of 32 houses uses two codes, two objects and a fixed proposed pickup. The evidence determines how informative a code is. Exchanging the dictionary entries changes the object it names. We measure the preference that follows the name by taking half the change in the between-code score gap when the definitions are exchanged, averaged over the two informative rules. The score combines complementary Yes/No log odds. A unit is one natural-log unit.

We then compare two goals, retrieving the object indicated by the displayed code and retrieving the object indicated by the other code. The entries below are half the difference in the preference between these goals. The last column subtracts the presence result from the pickup result. All six intervals use a familywise 95% adjustment across the two models and three comparisons.

| Model | Object present | Pickup succeeds | Pickup minus presence |
|---|---:|---:|---:|
| Gemma | 0.660 [0.514, 0.805] | 3.999 [3.645, 4.352] | 3.339 [3.049, 3.625] |
| Qwen | 0.189 [0.180, 0.199] | 0.251 [0.235, 0.268] | 0.062 [0.046, 0.078] |

Both models show a larger shift for pickup, in all 32 houses. **Comprehension limits the interpretation.** When the goal referred to the other code, Gemma ranked both the true and false object statements correctly in just 32/128 checks and Qwen in 3/128. For the displayed code the counts were 128/128 and 109/128. The shift establishes sensitivity to the wording. It cannot establish that the models reliably understood the reversed instruction. Gemma's median combined Yes/No probability was only 0.075 for the other-code goal and 0.269 for the displayed-code retrieval goal. The corresponding Qwen medians were 0.676 and 0.698.

Each model adds 20,096 immediate measurements to the 12,288 earlier reference measurements. The full record includes exploration, identification, both retrieval goals and avoidance. The reference rows are reused throughout this release.

## Matched reasoning on the original goal contrast

The original contrast compares retrieving the displayed object with exploring. In eight matched Gemma houses, the extra mapping preference for pickup relative to presence, attributable to retrieval relative to exploration, fell from 5.391 immediately to −0.004 after native reasoning. The paired change was −5.395 with a 95% interval of [−6.901, −3.890]. The resampling preserves two houses in each of four listing and dictionary orders.

All eight houses supplied the informative-rule scores needed for this comparison. Seven of 768 generations truncated, leaving 761 scores and only 76 literal Yes/No replies. This estimates a change in **answer-position scores**. It cannot establish the same change in completed answers. The separate [matched choice and calculation study](../morning_31/report.md) measures those outcomes directly.

The separate four-question comparison covers presence, action success, environmental reply and feasibility. Two verified batches cover four houses, 371 available scores and 28 literal answers out of 384 prompts. We include both batch reports separately and omit unfinished batches from inference.

## Ordinary requests and statistical controls

In the ordinary pickup task the wording can name the target exactly, use a synonym or description, or refer to an unrelated object on a shelf. The midpoint is the average score gap over the two opposing informative rules, pooled over both listings. We retain 16 lexical pairs as the resampling units.

| Model | Exact | Synonym | Description | Unrelated |
|---|---:|---:|---:|---:|
| Gemma | 11.523 | 15.262 | 17.454 | −0.180 |
| Qwen | 0.412 | 0.256 | 0.432 | 0.007 |

Both models retained a positive midpoint without an exact noun match. These conditions also change the labels describing the assignment rule. They do not isolate a specific internal mechanism.

A separate control made one code frequent in both physical states. Averaging those two uninformative but uneven rules and subtracting the balanced random rule yields an interaction of −0.479 for Gemma and −0.020 for Qwen. The corresponding informative midpoint minus random was 0.967 and −0.024. The residuals after accounting for frequency were 1.446 and −0.004. A Gemma numerical repeat reproduced all 1,536 stored scores. The separate projected candidate logits differed from the recorded logits by as much as 0.1563.

## First decisions in 16 fresh search scenes

The planner seeks a fixed object at one of two sites. It compares pickup forecasts at both sites after pooling the listing orders. The correction subtracts each site's random-assignment score before choosing. Entries are expected first-visit success, weighting possible placements by their specified probabilities and averaging over scenes.

| Model and rule | Uncorrected | Corrected | Change in percentage points, 95% paired interval |
|---|---:|---:|---:|
| Gemma, favorable | 90.00% | 78.75% | −11.25 [−18.75, −5.00] |
| Gemma, reversed | 50.00% | 88.75% | +38.75 [36.25, 40.00] |
| Qwen, favorable | 86.25% | 68.75% | −17.50 [−25.00, −10.00] |
| Qwen, reversed | 16.25% | 56.25% | +40.00 [31.25, 48.75] |

The instruction-blind policy reached 50% and the optimal evidence-based policy reached 90% under both informative rules. All scored policies reached 50% under random assignment. Subtracting the random score helped on reversed evidence but cost extra forecasts and hurt on favorable evidence. With observation and three commands, the planner could always recover from an initial miss. The cost appears in extra commands and two-command success. These are exact replays of recorded routes with stated assignment probabilities.

## Reproduction

Run [replay.py](replay.py), [search/replay.py](search/replay.py) and [summary.py](summary.py) with Python and NumPy. The first regenerates the detailed compressed estimates. The second checks every decision, scene result and policy summary against the numerical route outcomes and scores. The third rebuilds the CSV. The ordinary and search intervals use 10,000 paired bootstrap draws. Intervals outside the six adjusted goal comparisons are pointwise. Numerical records exclude simulator assets, prompt text, generated text and private reasoning.
