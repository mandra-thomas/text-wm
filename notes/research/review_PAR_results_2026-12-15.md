# Independent review: PAR results note (`PAR_results_2026-12-15.md`)

**Scope.** The note, the frozen design, predictions and code at the freeze tag, `PAR_analysis/` (final, first run, gates, audit, post hoc) and the archived raw scores. Read-only, CPU only. No cluster access, so the checksum comparison with the cluster could not be repeated.

**Verdict: ready after fixes.** No blocking finding. The numbers and labels are correct and the frozen rules were applied as written. Six major findings concern the prose: one false statement, and five places where the text says more than the evidence does or leaves out a result that cuts against it.

## What was checked and holds

- **Tables.** All 80 rows of the two format tables match `final/metrics.json` at the printed precision: effects, intervals, ratios, the two neutral-line columns and the labels.
- **Recomputation from raw scores.** For all 74 assessable rows, the mean effect, standardized effect, matching-minus-neutral lift and probability shift were recomputed with separate code and agree to 1e-6. Bootstrap intervals were compared with the metrics file but not re-simulated.
- **Competence.** Every practice AUC was recomputed from the raw practice scores and matches the gates. The six "not assessable" rows are the six primary gate failures. All tokenization gates passed.
- **Frozen rules.** Which measures are judged, the cell labels, the model readings, the provisional flag, the reasoning-cell refusal and parser certification all follow design sections 4 and 5.
- **Predictions.** Five held, four did not, two were not assessable; each outcome is correct.
- **Reproduction check.** Recomputed from the stored RQ2 scores: Qwen3-8B 0.298 nats and 5.48 against 5.46; Llama 0.096 nats and 1.770 against 1.764.
- **Written predictions.** The shares and intervals in section 4 are correct. Certification covers 40 + 60 + 51 + 52 = 203 texts with full agreement.
- **Record.** `first_run` and `final` differ only in the written-prediction entries. The ledger gives 0.976 + 2.550 = 3.53 GPU-hours. All files in `PAR_analysis/SHA256SUMS` verify.

## Major findings

### M1. The reason given for three models failing the written-prediction check is wrong, and it hides a result

**Where.** Section 4: "Llama, Mistral and OLMo-2 failed the practice check ... mainly through replies that fit neither outcome".

**Evidence.** The parser counts a success only if the reply opens with the engine's own wording, and a failure only if it opens with "Nothing happens". The unclassified replies on the 100 practice failures mostly do state an outcome, in other words. A simple search for negation in the first sentence, plus reading a sample of them, gives:

| Model | Parsed success | Parsed failure | Unclassified | Unclassified with a negated first sentence |
|---|---|---|---|---|
| Llama-3.1-8B | 12 | 2 | 86 | 78 (for example "You can't see a bowl 1 in the room.") |
| Mistral-7B | 50 | 11 | 39 | 1 (for example "You place the bowl 1 on the sinkbasin 1.") |
| OLMo-2-7B | 34 | 0 | 66 | 2 (for example "You take the cd 3 from the shelf 5.") |

- Llama mostly describes failure. Its balanced accuracy passes (0.78); only the unclassified share fails (0.72, limit 0.25).
- Mistral and OLMo-2 mostly describe success on certain failures, even under the neutral task. They also fail balanced accuracy (0.59 and 0.67, limit 0.70), which the note does not say.

**Fix.** Replace the sentence with: "They failed because many replies do not use the engine's wording, which the parser requires (72%, 37% and 57% unclassified; limit 25%). Mistral and OLMo-2 also failed on accuracy (0.59 and 0.67; limit 0.70): the parser alone finds a written success on 50 and 34 of 100 certain practice failures. Most of Llama's unclassified replies describe a failure, most of Mistral's and OLMo-2's a success (post hoc reading)." Keep all three "not assessable".

### M2. The written-prediction explanation reports the agreement that fits and leaves out the one that does not

**Where.** Section 4, post hoc paragraph: "The written answers are consistent with the scores: they agree with the more probable first token on 94% to 97% of items."

**Evidence.** `posthoc/generated_check.json` also holds agreement with the two-reply measure, which is the primary one. For Qwen3.5-9B:

| Task line | Writes success | First token favours success | Two-reply measure favours success | Agreement with first token | Agreement with two-reply measure |
|---|---|---|---|---|---|
| Matching | 59% | 54% | 38% | 94% | 79% |
| Other object | 27% | 23.5% | 13% | 96.5% | 86% |
| Neutral | 11% | 7% | 2.5% | 96% | 91.5% |

- Every disagreement with the two-reply measure runs the same way: the model writes a success where that measure favours failure (21%, 14% and 8.5% of items). The reverse never happens.
- High agreement under the neutral task is partly automatic, because successes are rare there.
- Means of 0.56, 0.41 and 0.34 do not show that many items sit near one half. The item shares do, partly: 39.5%, 32% and 25% lie between 0.4 and 0.6.
- The heading says "written answers move more than probabilities" in general. That holds for Qwen3.5-9B only. Qwen3-8B moves 5.5 points in writing and 0.049 in two-reply probability; the 27B and Gemma models show no detected written shift.

**Fix.** Limit the heading to Qwen3.5-9B, give both agreement figures and the one-sided disagreement, and replace the means with the item shares. Say that written answers follow the first token and that the two-reply measure understates how often this model writes a success.

### M3. "Yes" on at most 0.5% of items is read as disagreement without the model's general tendency to say "No"

**Where.** End of section 4: "Its written prediction and its answer to a direct question thus disagree on many certain failures."

**Evidence.** In the same format, Qwen3.5-9B's yes/no measure favours "Yes" on only 16% of the 37 practice actions that do succeed, although it ranks successes above failures almost perfectly (AUC 1.00). Its written predictions are right on 97% of those successes (gates file). A "No" on a failure is therefore weak evidence that the model recognises that failure.

**Fix.** Add: "This model also favours 'Yes' on only 16% of practice actions that succeed, so part of the disagreement is a general lean towards 'No'."

### M4. The conclusion about the think block rests partly on replies the model would essentially never give

**Where.** Section 2: "The effect is therefore not a product of the chat template, of the empty think block, or of one position of the task line."

**Evidence.**
- With the block removed, only the two-reply measure is read. The median probability on the two replies' first tokens in practice is about 3e-17 (Qwen3-8B), 2e-5 (Qwen3.5-9B) and 8e-12 (Qwen3.8-27B).
- The yes/no and first-token measures fail competence there for exactly this reason.
- The gate reports this probability for the two-reply measure but does not require it, so the "kept" labels are correct. The design calls it an on-path diagnostic, and the note never mentions it.
- For Mistral, the two-reply measure is judged on two position formats only, so it says nothing about the template. Yes/no does.

**Fix.** State the diagnostic in sections 2 and 5. Base the think-block conclusion on the filled block (both measures, two judged Qwen models) and on the models without such a block that show the effect; call the removed-block result supporting evidence. Suggested sentence: "In these models the effect does not depend on the chat template, on the think block being empty, or on one position of the task line, as far as the competent formats show."

### M5. "Size does depend on format" is true in nats, but the direction changes with the scale

**Where.** Section 2, "Size does depend on format", especially "Plain text leaves 0.56 ... of the standard effect".

**Evidence.** The same comparisons on the other two reported scales:

| Comparison with the standard format | Nats ratio | Standardized effect | Mean probability shift |
|---|---|---|---|
| Qwen3-8B, plain text, two-reply | 0.56 | 0.88 to 1.11 (higher; interval of the difference 0.07 to 0.44) | 0.049 to 0.055 |
| Qwen3-8B, no think block, two-reply | 0.55 | 0.88 to 0.92 | 0.049 to 0.159 |
| Llama, plain text, yes/no | 0.36 | 1.07 to 1.19 | 0.176 to 0.151 |
| Qwen3.5-9B, plain text, yes/no | 0.47 | 0.99 to 1.15 (higher; 0.06 to 0.27) | 0.041 to 0.089 |
| Qwen3.5-9B, filled block, yes/no | 0.48 | 0.99 to 0.98 | 0.041 to 0.063 |
| Qwen3.5-9B, no think block, two-reply | 0.88 | 1.03 to 1.01 | 0.132 to 0.039 |
| OLMo-2, plain text, yes/no | 0.84 | 0.84 to 0.72 | 0.091 to 0.138 |
| Gemma, plain text, yes/no | 3.33 | 0.47 to 0.52 | below 0.001 to 0.002 |

A ratio in nats is therefore not a ratio of how much predictions move. The standardized scale is the one the study's margin uses. The changes that agree on all three scales are the stronger statements, for example: just before the action in Mistral, Qwen3.5-9B and OLMo-2 (yes/no, 1.89, missing from the prose); Llama's two-reply increases in the system message and at the head of the turn (1.52 and 1.43, also missing); Llama's two-reply decrease before the action; OLMo-2's fall in the system message.

**Fix.** Say that these ratios are in nats and give the standardized and probability changes beside them. Lead with changes that hold on all three scales. Write "3.33 times as large" for Gemma, with its interval (2.09 to 5.51).

### M6. The summary leaves out format dependence that the judging rule sets aside

**Where.** Section 2 and its table.

**Evidence.** A measure is judged only if the standard format is "kept", so a measure whose effect appears only in other formats cannot count against robustness. This happens in three of seven models:
- **OLMo-2, two-reply:** standardized effect 0.05 (-0.12 to 0.20) in the standard format, 0.70 (0.55 to 0.87) with the task just before the action.
- **Gemma, two-reply:** 0.30, 0.18 and 0.15 in the standard, plain and system formats (none "kept"), 0.45 and 0.57 at the head of the turn and before the action (both "kept").
- **Qwen3.8-27B:** "kept" on both measures only with the filled block.

Gemma's "robust" also rests on a yes/no effect of 0.29 nats in the standard format at a mean probability of "Yes" near 4e-10, and it writes no success in any of its 450 evaluation generations. Both measures are read as robust in four models only: Qwen3-8B (provisional), Llama, Mistral (two-reply on position formats only) and Qwen3.5-9B.

**Fix.** Add a short paragraph after the table with these three cases and the four-model count. State in the Gemma row or beside it that the probability change is negligible.

## Minor findings

1. **"Which task line does the work" is too general** (end of section 3). Over the 74 assessable rows, the matching-task lift is above zero (95% interval) in 64; the other-task lift is above zero in 38, below in 18 and unresolved in 18. But the other task's drop is at least as large as the matching task's lift in four "kept" rows, including OLMo-2's standard yes/no format (0.34 against -0.46), Mistral's two-reply measure before the action (1.19 against -1.72) and Gemma's at the head of the turn (0.35, interval -0.39 to 1.13, against -1.24). Qwen3-8B's yes/no measure belongs in the list where the other task lowers predictions (clearly below zero in three of its six assessable formats), and Mistral at the head of the turn and OLMo-2 in the system message are exceptions to that list. **Fix:** give the counts, name the exceptions, and add that the neutral line ("explore the room") is itself a task, so this split depends on that choice and is not a comparison with no task.
2. **"Shows no effect" and "has no positive effect"** (section 2 table, OLMo-2; "The exceptions", Qwen3.8-27B) contradict section 5's "'Not shown' is not 'absent'". **Fix:** "the effect is not shown in the standard format" and "any effect is smaller than the margin".
3. **The "reversed" interval is not the one the label uses** (section 2). The note prints the 95% interval (-0.30 to -0.09); the rule uses the adjusted one, -0.35 to -0.03. **Fix:** give both.
4. **The first-token measure is not reported**, though it is a planned secondary measure. It fails competence in 11 of 40 model-format cells, including all five for OLMo-2. For Qwen3.8-27B it is negative in the standard format (-0.17 nats, -0.28 to -0.06), at the head of the turn (-0.15) and in the system message (-0.35), so the negative sign there is not confined to one format. **Fix:** add two or three sentences with these numbers.
5. **"In the standard format each model also wrote its prediction freely"** (section 4). Evaluation generations exist only for the four models that passed practice. **Fix:** say so.
6. **Gemma's "0.0 (0.0 to 0.0)"** is a bootstrap with no variation, not certainty. With 0 of 150 per task line, the approximate 95% upper limit on each share is 2%. **Fix:** add this to the text.
7. **The provisional flag covers all of Qwen3-8B's readings** (design 4.4), but sections 4 and 6 do not repeat it; eight of the eleven predictions (all but P5, P10 and P11) use that model. Only Qwen3-8B and Llama have this check; the other five have no reproduction check in PAR. **Fix:** state both.
8. **What competence means is not stated.** It requires ranking successes above failures, not recognising failures. Under the neutral line, Mistral's two-reply measure favours success on 64% of certain practice failures in the standard format and still passes (AUC 0.73); OLMo-2's on 75% (AUC 0.71, limit 0.70). **Fix:** one sentence in section 1 and these two examples in section 5.
9. **Design limits are missing from section 5.** One factor was changed at a time, so combinations are untested; keeping the effect does not show its cause; the wording of the task lines and the question, and the examples used, were not varied. **Fix:** add one bullet.
10. **Undefined terms.** RQ2, log-odds, nats, think block, the neutral line's text, the five labels and the 2-point written margin are used before or without a definition, and the intervals are never described. **Fix:** define them in section 1, with a short label list before the tables, and say that intervals come from resampling games (77 games; 69 for the two largest models).
11. **P2's outcome is incomplete** (section 6). The prediction also required the standardized effects to differ by less than 0.3; they differ by 0.04. **Fix:** add it.
12. **The checksum claim has no file behind it here** (section 7). The archive holds 424 files, 8 of them added locally by certification, which is consistent with 416, but no manifest is included. **Fix:** commit the manifest or name where it is kept.

## Departures from the design

None that affects a primary reading. The analysis after certification was run locally and not through the cluster script; the note says so, and the outputs confirm nothing else changed. The labeller was a language-model agent with general project notes in its context; the note discloses this. The only undisclosed item is the unreported first-token measure (minor finding 4).
