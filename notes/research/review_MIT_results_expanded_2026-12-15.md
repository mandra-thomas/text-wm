# Independent review of the MIT expanded-plan results note (2026-12-15)

**Verdict: revise before release.** The frozen analysis holds: every estimate, interval and label that was recomputed from the raw scores matches, and no gate, margin or reading rule was relaxed. The problems are in the post hoc statements built on top of it, several of which reached the short answer. Two are factual errors there (findings 1 and 2, blocking). Nine further findings are major: false or over-strong sentences, averages or labels that hide harm, and a power argument that does not support what it is used for. None of them turns a negative conclusion into a positive one. "No presentation is selective in any of the seven models" stands.

Counts: 2 blocking, 9 major, 9 minor.

Reviewed file: `notes/research/MIT_results_expanded_2026-12-15.md` (834 lines, `@@REVIEW@@` still in section 10). Line numbers refer to that version. Outputs: `notes/research/MIT_analysis/expanded/`. Intervals are 95% over items or worlds. "First object" below means the task names the action's object; "other object" means the task names a different one.

## Findings

### Blocking

**1. The exact probability contrast is 0.75, not 0.65 (blocking).**
*Where:* short answer (line 32), header of the table in 8.2 (line 614), bullets in 8.2 (lines 661 and 662).
*Evidence:* the note's own output gives the exact probabilities. `posthoc_2026-12-15.json`, `house_probability`, "open, level -2": `exact_A` 0.0661 and `exact_B` 0.8149; at level +2 the two are swapped. The study's posterior function gives the same: 0.10 against 0.90 without a look, 0.032 against 0.730 after a look that can miss. The correct contrast is therefore

$$0.0661 - 0.8149 = -0.749 \quad\text{at level } -2, \qquad +0.749 \quad\text{at level } +2 .$$

The table contradicts its own header. For the facts line in Gemma-4-31B,

$$\frac{0.785 + 0.623}{2 \times 0.749} = 0.94,$$

which is the printed slope of 0.949 up to rounding and item weighting; with 0.65 it would be 1.08. The slopes were computed with the right value, so only the quoted number is wrong.
*Consequences:* the facts line in Gemma-4-31B (+0.785 at level +2) is nearly exact and not an overshoot. Relevance reasoning (+1.00 and −0.82) overshoots by less than the text implies.
*Fix:* replace 0.65 by 0.75 everywhere and reword "overshoots" accordingly. The two earlier notes do not contain the wrong value.

**2. The hand reading covers half of the texts, and the half with the stronger result (blocking).**
*Where:* short answer (line 33, "In 41 of 48 of these cells"), 8.3 (line 674, "All 48 of its texts at level −2 were read").
*Evidence:* Qwen3.8-27B has 96 texts at level −2: 24 items, two open histories, two tasks. All 48 texts in the manual-reading file equal the stored texts of the history *without a look*; only 1 also equals the text of the other history. The file's `cell` entry does not mention the history. The 48 texts after a look that can miss were not read. Recoding both halves for this review gives:

| History | States the wrong direction | Says "no difference" | States the right direction | Corrects itself midway or unclear |
|---|---|---|---|---|
| No look (the 48 that were read) | 41 | 5 | 2 | 0 |
| Look that can miss (the 48 that were not) | about 22 | about 21 | 1 | about 4 |

So about 63 of 96, not 41 of 48, and in the second half "no difference" is as common as the wrong direction. The sentence stands directly beside a probability contrast (+0.10 to +0.22) that averages *both* histories. Separately, the contrast goes from +0.136 to +0.329 (0.270, 0.389) without a look, and from +0.057 to +0.101 (0.066, 0.135) after the look. The harm is mainly in the half that was read.
The codes of the 48 texts themselves are right: the recode agrees, including the direction of the rule (the task naming the object is given in 18 of 20 *empty* houses, so it should lower the prediction).
*Fix:* say "all 48 texts of the history without a look" in both places, give the contrast separately by history, and either read the other 48 or state that they were not read and that the pattern search finds many "no difference" texts there.

### Major

**3. "The yes/no answer never differs between the two tasks, under any presentation" is false for the answers the models give (major).**
*Where:* 8.2, "Decisions" (line 665).
*Evidence:* the statement is true (with one exception in Qwen3.5-9B's facts line) for the averaged readout, which is not an answer to any question, and for the success question. On the failure question ("will it fail?") the answers do differ, always after a settled *failure*:

| Model | Presentation | Cells after settled failure where the two tasks give opposite answers | Further cells where exactly one of the two is a tie |
|---|---|---|---|
| Qwen3.5-9B | Correct state line | 27 of 192 | 28 |
| Qwen3.8-27B | Ordinary | 6 of 96 | 3 |
| Qwen3.8-27B | Facts line | 19 of 96 (19 of the 48 at levels −2 and +2) | 11 |
| Qwen3.8-27B | Relevance instruction | 16 of 96 | 33 |

All 16 flips under the instruction go the wrong way: naming the action's object makes the model deny a failure that the evidence has settled. Two presentations meant to help therefore raise the number of flipped answers from 6 to 16 and 19. The ordinary prompt and Gemma-4-31B (no flips) are fine.
*Fix:* report decisions by question, and name this as a harm of the instruction and of the facts line in Qwen3.8-27B.

**4. Gemma-4-31B's decision shares are for one question only (major).**
*Where:* 8.2 (line 666): 64, 33, 31, 44 and 23%.
*Evidence:* these are the success question (recomputed 63.5, 33.3, 31.2, 43.8, 22.9%). On the failure question the shares are 10, 18, 0, 27 and 7%, and on the averaged readout used everywhere else in 8.2 they are 32, 22, 10, 28 and 17%. The correct line and the instruction *raise* the share on the failure question (10 to 18 and 27%), which the text hides.
*Fix:* name the question and add the second one.

**5. The facts line's settled values in 8.2 and 8.5 are halved by cells that are zero by construction (major).**
*Where:* tables in 8.2 and 8.5, and the bullet at line 664 ("falls to at most 0.021 in all seven").
*Evidence:* at level 0 and for the announced-random rule the facts prompt is the same for both tasks, so the contrast is zero by construction. Section 3 and table 4.2 therefore use levels −2 and +2 only. Sections 8.2 and 8.5 average over all four without saying so; the star in 8.5 marks only the open cells. The same quantity appears with two values: settled success +0.232, +0.246 and +0.249 nats in 4.2, but +0.12 for all three models in 8.5. The probability values, the "change in probability" column and "at most 0.021" are diluted in the same way (Llama-3.1-8B about 0.042 at the two levels). "Falls in all seven" is also not right for Gemma-4-31B, where it is 0.000 before and after.
The average also cancels opposite signs. In Qwen3.8-27B after settled failure the facts line's contrast is −0.044 at level −2 and +0.106 at level +2 in probability. The table shows +0.015. Tracking is 0.075 (0.069, 0.081) in probability against 0.017 under the ordinary prompt.
*Fix:* use levels −2 and +2 for the facts line in both tables, correct the bullet, and give settled tracking in probability.

**6. "No effect beyond its margin on average" hides two opposite effects beyond the margin (major).**
*Where:* 4.1 (lines 168 to 170) and every "no dependence to remove" row for Qwen3.8-27B after settled failure.
*Evidence:* under the ordinary prompt the settled-failure contrast in nats is +0.146 and +0.255 at levels −2 and +2 (together +0.201 (0.126, 0.275)), and −0.138 and −0.292 at level 0 and for the announced-random rule (together −0.215 (−0.319, −0.110)). The margin is 0.10. The average is −0.007. In probability the average is not zero either: +0.025 (0.016, 0.033). The frozen label is applied correctly, but the sentence reads as if there were nothing there. It also means that changes in this group are changes in a mixture.
*Fix:* give the four levels, say that the average cancels, and state the disagreement between the scales.

**7. "Not shown" hides cases where selectivity is shown to be negative, and TextWorld selectivity is not reported (major).**
*Where:* 4.5 (table at lines 331 to 333), section 6.
*Evidence:* the contrast is the share of legitimate use kept minus the share of the inappropriate effect left. A negative value with an interval below zero means that the presentation takes proportionally more of the legitimate use. That is the case for:

| Model and item set | Presentation | Effect | Contrast |
|---|---|---|---|
| Qwen3.8-27B, house | Correct state line | open | −0.148 (−0.265, −0.030) |
| Qwen3.8-27B, house | Correct state line | settled success | −0.325 (−0.435, −0.214) |
| Qwen3.5-9B, house | Relevance instruction | settled success | −0.511 (−0.808, −0.214) |
| Gemma-4-31B, house | Relevance instruction | settled failure | −0.222 (−0.307, −0.136) |
| Gemma-4-31B, house | Correct state line | settled success | −0.147 (−0.269, −0.026) |
| Qwen3.5-9B, TextWorld | Relevance instruction | failures | −0.217 (−0.330, −0.105) |
| Qwen3.5-9B, TextWorld | Relevance instruction | successes | −0.198 (−0.291, −0.104) |
| Qwen3.8-27B, TextWorld | Relevance instruction | successes | −0.457 (−0.586, −0.327) |

*Fix:* add a "shown in the opposite direction" count to 4.5 and report the TextWorld contrasts. This is the clearest evidence in the data against the relevance instruction.

**8. The short answer reports one side of Qwen3.8-27B's relevance reasoning (major).**
*Where:* lines 31 to 33.
*Evidence:* "does harm that no label shows" refers to the house items, and the sentence does not say so. On TextWorld the same presentation in the same model lowers the success effect from 0.573 to 0.275 in probability (change −0.298 (−0.406, −0.190)), raises correct answers by 9.7 points and improves the Brier score by 0.074 (−0.110, −0.038). Section 8.4 calls this the best result of a deployable presentation there. Both are post hoc.
*Fix:* add "on the house items" and one sentence with the TextWorld result and its status.

**9. "Is the only model where a deployable presentation brings most of the effect down on all groups and improves calibration" is false as worded (major).**
*Where:* 8.7 (line 805).
*Evidence:* Llama-3.1-8B's relevance instruction lowers the open effect from 0.252 to 0.028 and the settled-success effect from 1.927 to 0.931 nats (settled failure 0.416 to 0.102, group withheld by its gate), and its Brier score goes from 0.247 to 0.128. Its label is "reduces inappropriate dependence, but not shown to remove more of it than of the legitimate signal". The reduction of settled success is small in probability (0.255 to 0.206), so a narrower claim may be true. It is also a comparison between models, which the same section says was not tested.
*Fix:* drop "only", or state the narrower claim with its scale and mention Llama-3.1-8B.

**10. Section 9 contradicts a label in section 6 (major).**
*Where:* line 813, "None of the presentations that could be deployed removes it while keeping legitimate use".
*Evidence:* section 2 (line 106) says that deletion can be deployed. On TextWorld the frozen label for deletion in Qwen3.5-9B is "removes by construction; legitimate information kept" (line 532).
*Fix:* "None of the deployable presentations that keep the task", and add the exception: deletion in Qwen3.5-9B on TextWorld, with correct answers 5.9 points lower, on items where the task never carries legitimate information.

**11. The power section draws four conclusions that its tables do not support (major).**
*Where:* 5.2 (lines 403 to 450) and the short answer (lines 37 to 39). The method is sound and the tables match the output files. The interpretation is the problem.
- *"Too optimistic for Gemma-4-31B."* The 3% is the design's figure for a margin of 0.10. Gemma-4-31B's margin is 0.25, for which the design gives 67% at low and 27% at high noise. The design figure that applies is therefore far more wrong than stated. Also, 0 of 100 runs is compatible with a true rate of about 3%.
- *"Right for Qwen3-8B (0%)."* On the house items this model's legitimate slope is not detected, so the rule excludes the label whatever the noise; about 72% of its state-line runs end in "selectivity is not assessable". The 0% says nothing about the 3%.
- *"Its scatter is too large for its 0.25 margin."* For Gemma-4-31B's facts line 89% of runs read "removes", with the legitimate information not determined. There the *slope* margin blocks, not the removal margin. On TextWorld it is the discrimination margin.
- *The comparison mixes methods.* The design's 3% was simulated for a text-writing method with doubled noise. It is compared here with the facts line and the instruction, which write no text.

*Fix:* compare like with like (margin 0.25 for Gemma-4-31B, text-writing method), say for each model which part blocks, remove Qwen3-8B from the comparison, and write "0 of 100 runs". The conclusion that sizes must carry the argument for Gemma-4-31B and mostly for Qwen3.8-27B stays.

### Minor

**12. Both tasks raise the prediction after a settled failure in Qwen3.8-27B (minor).** Section 8.1's bullets skip it. Against the neutral task ("explore the house") the first object raises it by 0.467 (0.329, 0.604) and the other object by 0.474 (0.343, 0.605) nats; in probability +0.076 (0.059, 0.093) and +0.051 (0.039, 0.064) from 0.094. The contrast between the two tasks cannot show this, and in probability both shifts are larger than this model's average settled-failure contrast (+0.025). *Fix:* one bullet. It is relevant to the question, because any concrete task makes a settled failure look more possible.

**13. Gemma-4-31B is missing from the TextWorld bullet in 8.1, and the TextWorld splits are in nats only (minor).** Both tasks lower its failures by a large amount (−14.8 and −12.0 nats against the neutral task), so the contrast of −2.8 is a small difference between two large shifts. *Fix:* add it.

**14. Frozen secondary readouts are not mentioned (minor).** Design section 7.4 lists TextWorld effects by distance, effects on registered and unregistered failures, and the shares of relevance texts on TextWorld. They are in `metrics.json` but not in the note, and no sentence says so. Some are informative. Qwen3.8-27B's "no change" share on failures is 0% when the task names the action's object and 26% otherwise; Gemma-4-31B's is 57% and 96%. The text itself depends on the task. Qwen3.5-9B's own state line is correct in 75% of successes one step back and in 52 to 56% at eight steps. *Fix:* a short paragraph, or at least the pointer that the preferred note has.

**15. "Immaterial in probability where the evidence settles the outcome" (line 812) is too general (minor).** It is shown for Gemma-4-31B's house items. On TextWorld, also settled, the interval reaches −0.127 (estimate −0.041 (−0.127, +0.044)), which is not determined. *Fix:* "on the house items".

**16. Causal wording in 8.3 (minor).** "The prediction follows its text" and "writing the correct conclusion therefore reduces the dependence" go beyond the data. In the history without a look the contrast has the wrong sign for all 24 items, including the two whose first-object text states the right direction. In the uninformative cells every text says "no difference", so there is no comparison between texts. The effect shown is that of the whole presentation. *Fix:* "is consistent with" and "the presentation reduces".

**17. "Almost always" for Qwen3.5-9B (line 442 onward) (minor).** On the house items the facts line earns "selective" in 75% of runs and "partly selective" in the other 25%. *Fix:* give the two numbers.

**18. The best-joint-result sentence for the facts line (line 814) needs its cost (minor).** In Qwen3.8-27B the facts line multiplies settled-failure tracking by about six in nats (+0.055 to +0.349) and triples the flipped answers on the failure question (finding 3). *Fix:* add a clause.

**19. The earlier notes (minor).** The two pointers added to them change no reading. However, both argue from "at most 3%", and section 5.2 shows that this does not hold for two of their own cells (Llama-3.1-8B's instruction 79%, OLMo-2-7B's facts line 100%). There the missing "selective" label *is* informative, which strengthens their negative conclusion. A pointer alone does not tell the reader that. *Fix:* one logged correction sentence in each. They should also be checked for facts-line settled probabilities averaged over all four rules (finding 5).

**20. Placeholder (minor).** Section 10 still contains `@@REVIEW@@`.

## What was recomputed, and whether it matched

Independent code, written from the design and the raw score files without using the study's analysis code (except the posterior function and the power rerun, as named):

| Checked | Result |
|---|---|
| House items: ordinary effects (4.1), every "this presentation" and "change" value with interval for all presentations (4.2), all slopes (4.3), for all three new models | all match |
| Probability contrasts in 8.2 (open, settled failure, settled success, level −2, level +2), all seven models | the model values match; the exact reference is wrong (finding 1) and the facts line is diluted (finding 5) |
| Selectivity contrasts and counts (4.5) | match; negative cases not reported (finding 7) |
| TextWorld: goal effects, discrimination, changes, probability contrasts, correct answers and their changes (6, 8.4), three models | all match, including 22% against 100% for the correct line in Qwen3.8-27B |
| Splits against the neutral task (8.1), both scales, three models and both item sets | all match |
| Brier scores (4.4) | match |
| Verb-cluster intervals (4.2) | exactly the five named disagreements |
| Average exact probability in uninformative open cells, 0.365 | matches |
| Power, design cell at margin 0.10, low noise, 96 items, rerun with the study's simulation code | 1 of the first 30 and 7 of the next 30 runs, which confirms "first 30 runs are the design's" and 13% over 60 |
| Share of items with the right sign under relevance reasoning at level −2 | Qwen3.8-27B 0 and 8%; Gemma-4-31B 100 and 92%; match |
| Hand reading, 96 texts recoded | the 48 codes hold; coverage is misstated (finding 2) |
| Provenance: job list, submission and run times, partitions, exit codes, 3.72 GPU-hours, commit times of the minimal note, end of the preferred analysis, checksums of the analysis folder | all match |

That is several hundred single values; apart from the items listed as findings no mismatch was found. Not checked: the statement about the number of files in the archive manifest, and log-loss values.

## Claims that were attacked and held

- **No presentation is "selective" in any of the seven models,** and "partly selective" occurs only for the facts line (Llama-3.1-8B, OLMo-2-7B and Qwen3.5-9B on house items; Qwen3.5-9B on TextWorld).
- **Every presentation that keeps the task leaves a detectable inappropriate effect** in at least one group, in all seven models.
- **What remains in the open cells** is at least 0.20 nats in the three new models for every presentation that keeps the task, with the interval above the margin. This carries the conclusion without any power argument.
- **The facts line raises the slope in all seven models,** in log-odds and in probability.
- **Gates and margins** are the frozen ones, the withheld groups are withheld everywhere in the frozen sections, and the post hoc sections are marked as such.
- **Gemma-4-31B's relevance reasoning**: reduced or removed in all five groups, 0.37 to 0.13 in probability, Brier score 0.092 to 0.048, overshoot in both scales. It also holds that an effect remains where its own sentence says that the task makes no difference.
- **The harm of relevance reasoning in Qwen3.8-27B's reversed cells** is real: the increase is present in each of the two histories, and larger without a look.
- **The relevance instruction's harm on TextWorld in Qwen3.8-27B** (larger success effect, less discrimination) holds on both scales.
- **The statement in the preferred note that at least 0.9 nats remain where success is settled** holds for its four models and not for the new ones, as the note says.
- **The splits name their reference** ("explore the house") and the note says that this is itself a task. Log-odds ratios are not presented as ratios of probability change.
- **The reproduction of Qwen3.5-9B's TextWorld prompts** (0.06 nats on average, at most 0.25) is disclosed correctly and moves no reading.
