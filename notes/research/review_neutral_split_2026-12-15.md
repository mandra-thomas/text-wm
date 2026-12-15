# Neutral split: independent review (2026-12-15) and responses

The review read commit 209c0d8. Its text is given in full below the responses; one phrase naming a role was replaced, in square brackets. The fixes are in the commit that adds this file and have not been
reviewed again. Every claim acted on was first checked with this study's own code (plan, section 13).

## Responses

| Finding | Checked | What changed |
|---|---|---|
| Blocking 1: conclusion 4 | Confirmed. High level: the swapped part is below 0 in 15 of 15 groups in each sorting direction, on both scales (the review counts 5, 6, 15 and 15 groups with its own grouping). Low level: no general pattern. | The high-level statement stays, with its two limits: four models, and 18 of 26 cells are matched pairs of X1 and X2. The rise at low levels is withdrawn as a general statement. "Closest association" is removed. The level table is split by readout. Section 4.2 holds the correction for regression to the mean |
| Major 1: answer shift | Confirmed for E and LS, same values | New conclusion 5 and section 4.3, with both parts for both lines and a list of the statements it touches. Tables 3.2 and 3.3 carry the warning |
| Major 2: reference line | Confirmed, and worse than stated: the note said that no contrast was committed for the three omitted models. Committed values exist in `decisionsim_dx_metrics.json`. | All five models are reproduced and split. The text says "no full switch", reports Llama-3.2-3B's one-step change and Mistral-7B's size, and limits the null to Qwen3-8B on one question. Mistral-7B's values here are −0.72 and −2.08 on the 5,348 generated failures (the review's −0.70 and −2.01 use another selection) |
| Major 3: platform | Confirmed | All factors are judged by the same four quantities, including direction, disjoint intervals and failed gates. The text says that platform is not shown to set the sign, that sizes differ clearly, and that this is not evidence of no difference |
| Major 4: think block | Confirmed | Conclusion 7 names the model, the 134 first states and the four cells, and reports the size changes |
| Major 5: what the reproduction covers | Confirmed: 61 cells rest on other scores or items | The sentence is corrected and the 61 are itemised. With the added Stage 1a checks, 363 of 920 checks use a neutral or no-task prompt. Subgroup cells that had been marked "own" in the metrics file are now marked correctly |
| Minor 1: determined successes in the level table | Confirmed | The count without them (21 below, 1 unclear, of 22) is given |
| Minor 2: τ-bench gates | Confirmed | The families' competence rule is recorded as a gate, so those cells leave the level table. The Mistral-7B counterexample is removed from the conclusions |
| Minor 3: room to fall | Confirmed | Said to apply to probabilities only |
| Minor 4: plain-text nats against chat nats | Confirmed | The comparison with PA-SB uses signs, and probabilities for PA-SB |
| Minor 5: thirds not reported | Confirmed | Reported in section 4.2 |
| Minor 6 | No action needed | |

**Also corrected while checking.** TextCraft round 3 for Gemma-4-E4B has a committed contrast on ingredient failures; that population is now split.

**Open.** The review recomputed two of the 61 cells that rest on other scores or items. The other 59 have no independent check.

## The review

# Independent review: neutral split (origin/research/neutral-split at 209c0d8), 2026-12-15

Terms. The "matching" line names the action's object, the "other-object" line names another one, the "neutral" line is "explore the
room/house". A part is the score under one of the first two minus the score under neutral. The "level" is predicted success under neutral.
Intervals below are my own bootstraps over games or items.

## Verdict
The arithmetic is right. Conclusion 4 (the neutral level is what goes with the switch) is half supported: where the prediction starts high, the
other-object line lowers it, and that is not an artefact of subtracting the same neutral score. The other half, that it is raised where the
prediction starts low, does not hold generally and should be withdrawn as a general statement. The yes/no statements lack a limit: a shift
towards "No" on any question can account for the other-object drop of Qwen3-8B on ordinary ALFWorld failures.

## Correctness
I recomputed splits from raw archived scores with my own code, and every one agrees to 0.001 nats except where noted:
RQ2 failures (14 models, both readouts, 28 cells, against the printed two decimals); PA-SB (3 models, 12 cells); LS (3 models, 6 cells);
X1 (2 models, 4 cells); tau-bench families, Mistral-7B (2 cells); TextCraft round 2 successes, yes/no (2 cells, no published value).
For tau-bench's main study I used all items, not the note's primary subset, so those two cells are not a check.
Checksums pass. The level table (26 and 34 ALFWorld cells) and its counts reproduce exactly.
The neutral wording in code matches the note for RQ2/X1 (room), X2/PA-SB (house), TextCraft and tau-bench. "No task line" in Stage 1a is
the query's task sentence deleted, with the examples' task lines kept, as stated.

## Artefact question (conclusion 4)
Test: Stage 1a (5 models), Stage 1b (2 models) and the think-block audit (Qwen3-8B, 3 formats) scored the same candidates under "explore the room"
and under no task line. I sorted items on one reference and measured the other-object part against the other, in both directions.

1. High level (0.5 and above): survives. On failures of actions on the task's object the part is below 0 in 5 of 5 groups (sort on room) and 6 of 6
   (sort on no task); on all other candidates in 15 of 15 both ways. Never above 0. The probability scale gives the same (5/5, 6/6, 15/15, 14/15), and so does
   a scale-free count of items going down against up (all below).
2. Low level (below 0.5): does not survive as a general pattern, and is already absent without the correction. Same failures: above 0 in 2, below in 5 of 8
   (sort on room); 2 and 4 of 8 (sort on no task). Other candidates: 5 above and 5 below of 11, then 3 and 4 of 11; Stage 1b is among those above. Llama-3.1-8B and Gemma-2-9B are above, Qwen3-8B is below in all its formats, Llama-3.2-3B is near 0.
3. Size of the artefact. Slope of the other-object part on the sorting reference, same reference then other reference: Llama-3.1-8B -0.19, -0.19; Gemma-2-9B
   -0.27, -0.27; Qwen3-8B -0.24, -0.27; Llama-3.2-3B -0.12, -0.08; Mistral-7B -0.41, -0.14; think-block audit -0.69, -0.37 (block), -0.63, -0.27 (no block),
   -0.49, -0.37 (plain); Stage 1b -0.26, -0.21 (Llama) and -0.41, -0.30 (Mistral). So regression to the mean is nil in three Stage 1a models, about a fifth to a third
   in Llama-3.2-3B and Stage 1b, two thirds in Mistral-7B's Stage 1a failures, and 46% (block), 57% (no block) and 24% (plain) of the slope in Qwen3-8B's audit.
4. Mistral-7B shows the danger: items low on "room" give +0.21 against "room" and -1.70 against no task.
5. RQ2 failures, 14 models, sorted on the other readout's neutral score: at 0.5 and above the part is below 0 in 10, above in 1 and unclear in 9 of 20 readable cells
   (probability: 8, 0, 12). Below 0.5 it is above 0 in 21 of 28. Sorted on the same readout, two cells at high level are above 0 (Gemma-2-9B +0.80, Qwen3.5-9B +0.16,
   both two-candidate), so "never above 0" holds for cell means only.
6. Sorting whole cells on the mean of neutral and other-object probability instead of neutral: 0 above and 22 below of 23 at 0.5 and above; 20 above and 12 below of 37 under 0.5.
   Between whole cells, regression to the mean is therefore not the driver.
7. Probability scale of the note's own table: 1 above, 23 below of 26 at 0.5 and above; 16 above, 9 below of 34 under 0.5. Floors shrink effects there but do not reverse the pattern.
8. The matching part falls with the level about as steeply (Llama-3.1-8B -0.44 against -0.19). The association is not specific to the other-object line.

What the counts can support. They are not 60 observations. All 26 high cells come from four models. 18 of them are X1/X2 matched pairs (the near-success failure and the same
history one step on), 4 are RQ2's determined successes, 3 are X1's original failures, and only one is an RQ2 failure cell (Mistral-7B, yes/no). Of 26 RQ2 failure cells, 25
start below 0.5. Level and kind of item are thus nearly the same variable between cells. The within-population tests above are the better evidence.

## Findings

**BLOCKING 1. Conclusion 4 overstates the association and half of it fails.** Keep: "where the prediction starts at 0.5 or above, the line about another object lowers it, also
when sorted on one reference and measured against another". Withdraw as general: the rise at low level. It holds for most models on the two-candidate reply (11 above, 2 below of 15 ALFWorld cells),
is mixed on yes/no (9 above, 7 below of 19), is not general in Stage 1a and is absent in the audit, both of which the table leaves out, and is reversed in TextWorld yes/no (4 above, 19 below of 26). "Closest association" has no measure of
closeness behind it. State that the 26 cells are four models and mostly two matched-pair sets.

**MAJOR 1. Answer shift is an unstated rival for the yes/no statements.** A yes/no success question cannot separate "will fail" from a move towards No on any question.
Two studies asked both. Content is half the difference between the two questions, shift half the sum. I reproduce [the LS numbers supplied with the request] for one of the two open histories
(no look at all): Qwen3-8B 0.621 = 0.174 content + 0.447 shift; Qwen3.8-27B 0.167 = 0.155 + 0.012. Over both open histories Qwen3-8B is 0.423 = 0.128 + 0.295.
The study that tests the readout claim is E, on RQ2's own failures. Other-object part in nats, success question then content then shift:
- Qwen3-8B with block, later steps: -0.02, +1.47 (1.19 to 1.75), -1.49.
- Qwen3-8B plain text, later steps: -0.11, +0.30 (0.22 to 0.37), -0.41.
- Qwen3-8B with block, step 0: -1.72, -0.25 (-1.06 to 0.47), -1.47.
- Qwen3-8B plain text, step 0: -1.32, -0.65 (-0.85 to -0.47), -0.67.
- Llama-3.1-8B, later steps: +0.25, +0.35, -0.09; step 0: +0.98, +0.40, +0.58.
So for Qwen3-8B the shift can account for the sign difference between readouts at later steps, where content is above neutral like the two-candidate reply, and for most or half of the drop at step 0. It does not recover
the two-candidate size (+0.30 against +1.45 in plain text). For Llama-3.1-8B it explains little and at step 0 runs the other way. For the other 12 models it cannot be tested.
The note does not state this limit. It says only that LS combines two questions and that its probability column uses the success question; the factor table's polarity row (E: 2 of 6 pairs change, both Qwen3-8B,
both losing the drop) is not interpreted. Affected: conclusion 1's yes/no counts for the other-object line (less so the matching part, whose content is clearly positive in E); conclusion 3 (-0.28 and -9.89); conclusion 4's yes/no cells;
conclusion 6; the readout bullet; section 4.1's "better-supported candidate" and the PA-SB comparison; tables 3.2 and 3.3; LS's probability column. Not affected: LS in nats (already content: all seven models stay below neutral in open cells)
and the two-candidate rows. The high-level result is also present without any yes/no question (11 of 12 ALFWorld two-candidate cells below 0), so shift does not explain it away.
Caveat: when one question sits at 0 or 1, the probability split is forced towards half content, half shift, so quote nats as well.

**MAJOR 2. "The reference line is not supported as the explanation" is sound for one cell, not in general.** For Qwen3-8B's Stage 1a failures the two references differ by -0.01 (-0.08 to 0.05): a tight null, not low power. But it is one model, one
question, at a level of 0.007. The "16 of 16 labels equal" covers two models plus the audit of one of them. The three Stage 1a models left out for lack of a published contrast have usable scores: Llama-3.2-3B's failures change from "aligned raises" to
"both sides" with the reference (-0.02, then -0.07 (-0.12 to -0.03)), and Mistral-7B's part goes from -0.70 to -2.01. No full switch appears in any of the five. Conclusion 6 ("do not flip any label where they can be tested") is thus false for a one-step change and should say "no full
switch". The disputed comparison itself (TextWorld, registered failures) is untested, as the note says.

**MAJOR 3. Platform: different standards for different factors.** Conclusion 3 cites "one of 24 pairs switches fully" against platform. The favoured factor, item type, also switches fully in 1 of 24. What separates them is direction (16 moves
all towards "down", against 11 one-step moves both ways), and that should be the argument. Nor is it evidence of no platform difference: 12 of 24 pairs change group and the intervals of the other-object part do not overlap in 22 of 24. Eighteen of the 24 pairs involve a cell whose model failed the study's gate.
Write "platform is not shown to set the sign; sizes differ clearly".

**MAJOR 4. Think block: one model, 134 first states, four cells.** This is low power for a label claim, and not a null in size: the other-object part on failures goes from -1.96 to -0.71 nats, and from 0 to -0.16 in probability. It says nothing about later steps, where E suggests the block matters for
content (+1.47 with block, +0.30 plain, though the whole template differs there too). Conclusion 6 should name the model and the step.

**MAJOR 5. What the reproduction gate covers is overstated.** 544 of 544 is true, but only 75 of the checks involve the neutral arm (32 F2, 24 arm means of the audit, 19 ALFWorld). The rest verify matching minus other-object, which cancels neutral, so a wrong neutral arm would pass. Of the 535 cells
without a published value, most are subsets or components of a reproduced cell, which is sound for file and pairing. But "the published cell of the same scores was reproduced" is untrue for at least 61 cells: 33 TextCraft successes on yes/no rest on the two-candidate readout, and 28
(20 post-training, 8 X2N) are successes resting on failures. Those are other scores or other items. I recomputed two of the 61 and both agree, so I expect no error; the sentence needs correcting.

**MINOR 1.** The level table counts RQ2's four determined-success cells, which section 3.1 leaves out because about two thirds of those actions are not on the task's object. Without them the high row is 0 above, 21 below of 22.
**MINOR 2.** The tau-bench column counts six cells of models that failed the families' competence rule (four Mistral-7B, two Llama-3.2-3B) because no gate is recorded. Conclusion 5's Mistral-7B counterexample is one of them. The LS counterexample stands.
**MINOR 3.** "Little room to fall" explains probabilities, but the counts are in nats, where there is no floor (LS, Qwen3-8B falls 6.9 nats from 0.08).
**MINOR 4.** Section 4.1 compares plain-text nats (+1.45, -0.11) with PA-SB chat nats (-4.8 to -7.2); the block alone inflates Qwen3-8B's nats. Compare signs or probabilities.
**MINOR 5.** The mid-range check and the thirds by the other readout are run but the thirds are not reported. They show above 0 in 22 of 28 in the lowest third and 16 of 28 in the highest, 7 below: a weak gradient that belongs in the note.
**MINOR 6.** No averaging over models and no nats comparison between models found in the conclusions. Label counts over models are descriptive and are said to be.

## Not checked
- Splits of X2, X2N, W3, F1, F2, House-B, TextCraft rounds 1 and 3, post-training, C ladder, reasoning probe and mechanism battery from raw scores; tau-bench's primary subset; 59 of the 61 cells above.
- The neutral prompts as rendered for each study: I read the constants in code, not the stored prompts (W3, F1, F2 and House-B not at all beyond a search).
- Section 4.2 (history mention), the two published-contrast cross-checks with the matrix, and the gates hard-coded for LS and PA-SB.
- Whether E's failure question is understood equally well at every step; under neutral Qwen3-8B with the block answers "yes, it fails" at 0.975.
- Whether PA-SB stored a reversed outcome question: I saw none among its query names but did not read its prompts.
- Two-reference results use overlapping groups (both sorting directions, and the audit's items overlap Stage 1a), so their counts are descriptive too.
