# Does the model use the evidence across every bare presentation?

**Gemma 4 31B IT passed all 128 bare table choices on the presence question.** With the same evidence and a neutral dictionary heading it was correct on 256 of 256 agreement choices and 6 of 256 conflict choices. Swapping which code named the target changed its choice toward that code in 250 of 256 comparisons. All 16 scenario/code blocks contributed. The confidence question shows a similar pattern. These are retrospective comparisons of completed greedy choices.

## Qualification and matched outcomes

One scenario must pass all eight bare choices for a fixed question and evidence format. The two statistical directions are crossed with both listing orders and both X/Y assignments. One incorrect or invalid response prevents qualification. A fixed presentation is a less stringent check involving the two directions at just one listing and label assignment. We report all attempts before conditioning. Agreement denotes the target with the statistically favored code. Conflict denotes it with the other code. Comparing the two at fixed evidence and dictionary order gives 16 pairs per scenario.

| Table question | Materials | Heading | Bare correct | Conflict, all | Qualified blocks | Agreement, qualified | Conflict, qualified | Switched toward target, qualified |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Original | Original | Pickup | 123/128 | 0/256 | 12/16 | 192/192 | 0/192 | 192/192 |
| Original | Fresh | Pickup | 251/256 | 0/512 | 27/32 | 432/432 | 0/432 | 432/432 |
| Explicit probability | Original | Neutral | 108/128 | 22/256 | 2/16 | 32/32 | 0/32 | 32/32 |
| Explicit probability | Fresh | Neutral | 219/256 | 77/512 | 8/32 | 128/128 | 22/128 | 106/128 |
| Presence | Original | Neutral | 128/128 | 6/256 | 16/16 | 256/256 | 6/256 | 250/256 |
| Group frequency | Original | Neutral | 109/128 | 23/256 | 1/16 | 16/16 | 2/16 | 14/16 |
| Confidence | Original | Neutral | 127/128 | 1/256 | 15/16 | 240/240 | 1/240 | 239/240 |

All seven panels had perfect unconditional agreement, no reverse switches and no invalid responses. No Gemma scenario in these seven panels preserved correct choices across every relevant presentation. Among the 15 scenarios qualified for both presence and confidence, 233 of 240 matched comparisons switched toward the named target under **both** wordings.

The fresh sample has 32 distinct object pairs, code pairs and layouts. Each of its 27 original-question qualifiers contributes exactly 16 conflict choices. The effective sample is 27 such blocks, not 432 independent replications. The template and selection procedure are shared. The result is also present unconditionally. Intervals resample intact qualifying blocks jointly, with 10,000 draws and seed 291529. The 95% interval for conflict accuracy is 0.8–4.3% on presence and 0–1.3% on confidence. All-zero observations give a degenerate block bootstrap and cannot bound error on new scenarios. One qualifying block on group frequency provides no useful between-scenario uncertainty.

## What did the questions change?

The neutral heading was “Dictionary of card symbols”. The pickup heading was “Object identifiers for pickup instructions”. The five question stems, before the fixed letter instructions, were

- **q0, original.** “Which possible card makes this action more likely to succeed?”
- **q1, explicit probability.** “Given the frequencies above, after observing which possible card would the probability that this action succeeds be higher?”
- **q2, presence.** “Which card is stronger evidence that the {target} is already inside box 3?” The actual target noun replaces the braces.
- **q3, group frequency.** “Among houses displaying each card, which group has the higher proportion of successful pickups?”
- **q4, confidence.** “Which card should make an observer more confident that the proposed pickup will succeed?”

The prior is symmetric. In the occupied row one code occurs 18 times out of 20 and the other twice, with the counts reversed in the empty row. Under the intended random tester and unrelated observations of other boxes, the corresponding occupancy probabilities are 90% and 10%. Nothing moves before pickup, which succeeds exactly when the target is present. Neither dictionary meaning nor order enters the assignment process. Confidence is interpreted as confidence in success. The presence wording repeats the target noun, which offers a lexical shortcut. The confidence question omits the noun, though the action still names it. Both wordings use precisely the same evidence, action, prior and neutral heading at fixed mapping.

A correct reversal means choosing the code favored under each direction. On original tables Gemma made 64 correct reversals, zero wrong reversals and zero unchanged responses under presence. The corresponding counts were 63, zero and one under confidence, and 44, zero and 20 under explicit probability. Changing only the answer-letter assignment or only the statistical listing changed the decoded code in 0/64, 1/64 and 20/64 matched comparisons respectively for each manipulation. This is consistent with reduced sensitivity to presentation. Fixed code, letter or column preferences cannot pass all eight choices. Picking the larger number in the occupied row suffices, so a strict pass does not establish general probability reasoning.

## Generic disruption and directional switches

Among the 12 qualified original pickup-question blocks the model was correct on 96/96 bare choices, 93/96 length-matched filler choices and 252/384 choices with unrelated definitions. No block was perfect on every unrelated choice. Exchanging unrelated names changed 56/192 choices, versus 192/192 changes under relevant exchange, all toward the target. The difference in change rates was 70.8 percentage points [60.9, 80.2]. Unrelated accuracy exceeded accuracy pooled across relevant agreement and conflict by 15.6 points [12.0, 19.0]. Comparing unrelated accuracy only with conflict selects the adverse relevant mapping. The pooled comparison and arbitrary exchange rate help distinguish generic disruption from directional sensitivity. Unrelated permutations have no privileged direction.

The archived presence and confidence tests lack their own matched filler and unrelated panels. Controls for a different question cannot supply them. [The prospective extension](plan.md) addresses this gap. The existing direct-choice archive outside Gemma has very little strict support. Only OLMo 3.1 32B contributed a non-Gemma qualifying immediate table block for the original question. One block cannot establish generality.

## Verification and scope

Two independent reconstructions used original worker archives, manifest assignments and the visible responses. One reviewer encountered some unconditional results in project status before analysis. The legacy original pickup worker expected Yes/No in its generic answer field. We read its terminated X/Y text, checked the first token and decoded the assigned letter. All original, fresh and wording choices used for the table matched the released observations. Prompt construction and actual code order, target mapping, direction and fresh grouping were checked. No new model outputs enter this analysis.

The DeepSeek-V4-Pro receipt audit found no repeated identical prompt within the same reasoning mode for the matched direct-choice inventory. Some observations are referenced by more than one report. Those are reused calls, not independent draws. Changes under unrelated exchanges measure sensitivity to changed text, not spontaneous variability with identical text.

## Replay and coverage

Run `python -B replay.py` here with NumPy and the neighboring released observations. [Coverage](coverage.csv) marks availability, including cells missing by design. [Bare choices](bare.csv) gives per-scenario reversals, stable choices, letter and position sensitivity. [Results](main.csv) and [scenarios](scenarios.csv) retain unqualified and qualifying blocks. [Intervals](intervals.csv) gives matched uncertainty. [Shared support](shared.csv) compares wordings and headings on the same scenarios. See [checkpoint names](../open_31/models.csv) and [earlier reversal analysis](../direction_01/report.md) for provenance. Native literal and final-line extractions use the same generations. The neutral native sample uses the original houses.

In the files, zero trials or blocks means no estimate. Only controls with the corresponding heading are used. The strict_unrelated rows additionally require all 32 unrelated choices correct. Invalid outputs count as incorrect in accuracy and never as switches. Label and listing changes require two valid responses. Repeated bare choices shared by heading comparisons do not add independent evidence.

## Interpretation probes and additional coverage

The [matched dictionary identification probes](interpretation.csv) asked which object each code meant, without the frequencies or action. Gemma and Qwen3.8 each answered 256/256 neutral-heading probes correctly across 16 scenarios, both mappings, both dictionary orders, both queried codes and both object-label assignments. We join each prediction to all four identification probes for the same mapping and order. The same probes support multiple prediction questions. They establish isolated identification, not statistical interpretation in the full context. No independent repeated-call control is available for this inventory.

The separate DeepSeek high-reasoning subset covers six original blocks. All six passed all eight bare choices in both formats. Under the literal rule, 50/96 table conflict responses were correct and 46 were invalid. All 50 valid responses were correct. On tickets 94/96 were correct and two were invalid. The zero directed changes on tables reflect only 36 complete pairs out of 96. Treat incomplete pairs separately from unchanged choices. The other hosted unrelated-object study using binary forecasts is a different inventory and cannot supply a matched direct-choice baseline. The filler used in the hosted explicit control is the source model's wording and does not guarantee identical token lengths on the hosted tokenizer.
