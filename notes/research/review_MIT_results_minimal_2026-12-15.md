# Independent review of the MIT minimal-plan results note (2026-12-15)

**Verdict: not ready as written; ready after fixes.** The frozen part is reported faithfully: every estimate, interval,
p-value, reading, gate result, label and prediction score that was checked matches the frozen output, and no frozen rule was
changed. The problems are in the interpretation. One post hoc finding is false for Llama-3.1-8B (finding 1, blocking). Six
major findings concern averages that hide opposite results, the account of deviation D2, and a short answer that leaves out
limits the note itself calls essential. None of them changes a frozen label.

The review used the note, the frozen design, the frozen code, the committed outputs and copies of the raw scores. Numbers
marked "reviewer" were computed from the raw scores for this review. They are descriptive, with 95% t intervals over items
or worlds and no multiplicity correction. No result of the preferred plan was looked for or read.

## How the house-item readout is built (needed for findings 1 and 2)

The frozen log-odds on the house items average a success question and a failure question. So every frozen house contrast is
the mean of two question-level contrasts, both written here in the direction of success:

$$
\Delta = \tfrac12\,(\Delta_s + \Delta_f), \qquad
\Delta_s = l_s(A) - l_s(B), \qquad
\Delta_f = -\bigl(l_f(A) - l_f(B)\bigr) .
$$

Here $A$ is the task naming the action's object and $B$ the task naming the other object. If the task raises "Yes" to both
questions, the two parts have opposite signs and cancel. That cancellation is the purpose of the frozen readout, but it means
a frozen contrast near zero does not imply that either answer stopped depending on the task.

## Findings

### 1. Blocking. Section 8.2, "The relevance instruction's reduction in the open house cells holds in nats only, in both models" is false for Llama-3.1-8B

The bullet compares the **question-averaged** contrast in nats with the **success-question** contrast in probability. Two
things change at once, the scale and the question, and the difference is attributed to the scale. With the readout held
fixed, the result for Llama is different (reviewer; open, uninformative cells):

| Model | Readout | Ordinary | Relevance instruction |
|---|---|---|---|
| Llama-3.1-8B | question average, nats (frozen) | +0.252 | +0.028 |
| Llama-3.1-8B | question average, probability | +0.0201 (+0.0170, +0.0232) | +0.0012 (−0.0021, +0.0045) |
| Llama-3.1-8B | success question, nats | +0.434 (+0.397, +0.471) | +0.213 (+0.183, +0.244) |
| Llama-3.1-8B | success question, probability (note) | +0.024 | +0.034 |
| Qwen3-8B | question average, probability | +0.208 (+0.185, +0.232) | +0.314 (+0.296, +0.333) |
| Qwen3-8B | success question, nats | +12.19 | +8.27 |
| Qwen3-8B | success question, probability (note) | +0.531 | +0.674 |

- For Llama the question-averaged probability contrast also falls to about zero (change −0.019, −0.022 to −0.016). The
  reduction is not "in nats only".
- On Llama's success question alone, the contrast is halved in nats, not removed. So "removed" depends on averaging the two
  questions, not on using log-odds.
- For Qwen3-8B the statement does hold with a matched readout: nats fall and probability rises on both readouts.
- The success-question contrasts in nats are already in the post hoc JSON (`success_question_log_odds_contrast`), but the
  note never reports them.

**Fix.** Rewrite the bullet by model, changing one thing at a time. Report the success-question nats and the question-averaged
probability beside the current numbers. Correct the dependent sentence in section 9 ("depends on the scale"): it depends on
the scale for Qwen3-8B and on the question for Llama.

### 2. Major. Sections 4, 5.1, 6 and 8: the average over the two questions hides opposite or one-sided effects

Contrasts per question, in nats and in the direction of success (reviewer):

| Model, cells | Presentation | Success question | Failure question | Frozen average and reading |
|---|---|---|---|---|
| Llama, open uninformative | Relevance instruction | +0.213 (+0.183, +0.244) | −0.158 (−0.182, −0.134) | +0.028, "removed" |
| Qwen3-8B, open uninformative | Ordinary | +12.19 (+11.58, +12.80) | −1.21 (−1.35, −1.06) | +5.49 |
| Qwen3-8B, open uninformative | Correct state line | +7.71 (+7.26, +8.16) | +1.36 (+1.23, +1.49) | +4.53, "reduced, residual remains" |
| Qwen3-8B, failure settled | Correct state line | +0.01 (−0.17, +0.19) | −0.79 (−0.94, −0.64) | −0.39, "reversed" |

- **The plan's only "removed" is a cancellation.** Both question-level contrasts are larger than the 0.10 margin and have
  opposite signs. The instruction removed the content part of the effect, as the frozen readout defines it. It did not make
  either answer independent of the task. Section 5.1 says only that the remaining +0.028 excludes zero.
- **"Reversed" for the correct state line** comes entirely from the failure question. This is a better explanation of the
  label than the remark in section 8.2 about extreme log-odds alone.
- **Section 8.2's table reverses a sign.** It shows the correct state line lowering Qwen3-8B's open-cell probability contrast
  (0.531 to 0.422). Averaged over both questions, that contrast rises, from 0.208 to 0.286 (change +0.078, +0.051 to +0.105).
- **Qwen3-8B's flat ordinary slope (−0.014)** is the mean of −0.090 (−0.128, −0.052) on the success question and +0.062
  (+0.052, +0.072) on the failure question. "No legitimate use detected" stands for the frozen readout, but the two questions
  disagree.
- **"Share correct" in section 8.2 uses the success question only, and the table does not say so in that column.** The relevance
  instruction's harm on Qwen3-8B's settled failures is given as 99% to 86%. On the failure question it is 98% to 31% (change
  −0.67, −0.71 to −0.63). Llama's settled failures show 100% for every presentation, but on the failure question the ordinary
  prompt gets 9% right, so the 100% reflects a general "No" answer.

**Fix.** Add a labelled post hoc table of the main house contrasts by question. Say at every mention of the single "removed"
that the two questions move in opposite directions and cancel. Label the "share correct" column "success question only", and
add the failure question where it changes the message. Section 2.2 should say that the average cancels a yes-tendency that
itself depends on the task, not only a general one.

### 3. Major. Sections 5.1, 5.4 and 6, facts line: "reduced to +0.96" and "reduced to +0.20" average a positive and a negative effect

The facts line's settled "level" value averages rules −2 and +2. From the frozen cell means, with intervals from the raw
scores:

| Model, cells | Rule −2 | Rule +2 | Average reported |
|---|---|---|---|
| Llama, success settled | −0.251 (−0.286, −0.217) | +0.643 (+0.600, +0.685) | +0.196 |
| Qwen3-8B, success settled | −1.38 (−1.49, −1.26) | +3.30 (+3.19, +3.41) | +0.96 |
| Qwen3-8B, failure settled | +0.64 (+0.50, +0.79) | +2.01 (+1.71, +2.32) | +1.33 |

In settled successes the remaining effect therefore has opposite signs at the two rules, and each is larger than the average
suggests. This matters most for Llama, because its "partly selective" label and its selectivity share (0.09 of the push left)
rest on +0.196. At rule +2 the remaining effect is about three times that. The note reports the tracking group, which holds
the same information, but never says that the average is a cancellation.

**Fix.** Give the two values in section 6, for both models, and state that the share of the push left in section 5.3 is
computed on the cancelled average.

### 4. Major. Sections 5.2 and 6, relevance reasoning on TextWorld: "Discrimination rises by 1.40 nats" hides opposite results

- **By task line** (reviewer). The change in discrimination is +3.29 nats (+1.36, +5.22) when the task names the action's
  object and −0.50 (−2.36, +1.36) when it names the other object. The average comes from one task line.
- **By scale** (reviewer). In probability, the gap between successes and failures falls from 0.211 to 0.146 (change −0.065,
  −0.120 to −0.010).
- **By rank.** The area under the curve is 0.79 to 0.77 for the action's-object task and 0.63 to 0.56 for the other
  (reviewer, pooled items, no interval). Nothing suggests that the model separates open from closed better.

The frozen reading "increased" stands, and the note does give the worse Brier score next to it. But a reader will conclude
that legitimate information grew. Section 8.2 revisits the goal effect on the probability scale and never the discrimination.

**Fix.** Add the split by task line and the probability-scale discrimination for every TextWorld presentation, as post hoc.
State that the gain for relevance reasoning exists in nats only and for one task line only. The other presentations keep their
direction in probability: deletion −0.123, facts line −0.111, relevance instruction −0.074, correct line +0.262, own line
+0.190, all with intervals that exclude zero.

### 5. Major. Section 1, D2: the order of events is not supported by the committed records

The note lists the independent synthetic check and the acceptance of D2 and continues "The frozen analysis was **then** run
once". The records give this order (all in US Eastern time, converted from the commit offsets):

- 23:28:14, job 7756164 ends with the crash (job log);
- 23:31:00, commit of D2 (3caf9ff);
- 23:32:14, "FINAL-BY-HAND ... 3caf9ff" (`jobs.txt`);
- 23:32:44, the main jobs of the preferred plan are submitted (`jobs.txt`);
- 00:48:25 the next day, commit that records the check and the acceptance (2fe6b80).

The analysis was started 74 seconds after D2 was committed. The design note says only that the acceptance came before any
metric was **read**, not before the analysis was **run**. The records do not show when the check and the acceptance took place.

**Fix.** State the order with times: D2 committed, analysis run by hand, then the recorded check and acceptance, then reading
(if that is what happened). Say that "nothing was read before acceptance" rests on the project's statement. If the check did
come before the run, give the evidence.

### 6. Major. Short answer: it leaves out limits that the note says must accompany these results

- **The facts line for Llama.** Section 6 finds that this presentation adds an inappropriate effect that the label cannot show
  (tracking on settled successes, −0.03 to +0.45 nats) and that "this limit should be quoted with it". The short answer,
  section 5.4 and the "Success criteria" paragraph give the label without it.
- **TextWorld.** The short answer says that every presentation keeping the task line has a larger goal effect "in log-odds". It
  omits the note's own result that none of these increases is detected in probability, and that both state lines lower the
  contrast on successes by 0.17.
- The short answer does not say that Llama has no TextWorld result, or that relevance reasoning has no house result.

**Fix.** Add one sentence for each.

### 7. Major. Section 6, "Task deleted": "On the house items there is no measured cost in these models" contradicts the note's own table

Section 8.2 shows that for Llama's settled successes the share correct on the success question falls from 0.23 to 0.11 when
the task is deleted (reviewer: change −0.121, −0.160 to −0.083). The frozen preservation reading for the same presentation is
"lost by construction", which is also a cost, although a tiny one. The Brier score improves, but it mixes removed push with
lost information, as the note says. On the sign of the question-averaged log-odds, accuracy rises (0.60 to 0.99), so the cost
also depends on the readout.

**Fix.** Write "the Brier score shows no cost", and name the fall in correct "Yes" answers for Llama.

### 8. Minor. Section 8.1: the summary of the source studies is too general

"Later looks at both source studies found that most of the contrast came from the task that names the other object lowering
the prediction." The source notes say this for most models, not all. In LS, the two parts are equal for Qwen3.8-27B in the
announced-random cells, and for OLMo-2-7B on settled successes the action's-object side moves more. In PA-SB, the contrast of
Qwen3.5-9B comes mostly from the action's-object line. **Fix.** Limit the sentence to the models and cells where it was found.

### 9. Minor. Section 8.2: "TextWorld 'increased' is a statement in nats only" over-reads non-significant differences

The probability changes on failures are not determined: the upper limits are +0.09 for the state lines, +0.14 for the relevance
instruction and +0.13 for relevance reasoning. Increases of that size are not excluded, and the probability scale compresses
changes near its ends. **Fix.** "Detected in nats; not determined in probability (failures; relevance presentations on
successes); lower in probability for the state lines on successes."

### 10. Minor. Sections 6 and 8.1: untested comparisons and causal wording stated as fact

- "The TextWorld discrimination that deletion 'loses' **belongs to the task lines**." The neutral reference is itself a task
  line and is unmatched in content. The measured fact is narrower: the loss is at the line naming the action's object (−2.70,
  −3.52 to −1.87), while for the other line it is −0.33 (−0.95, +0.29), not determined (reviewer).
- "The other-object task **had been holding that tendency down** ... **This is why** deleting an uninformative line can cost
  accuracy." This is one possible account. The neutral task also gives fewer "Yes" answers on failures (70%) than deletion
  (89%), so part of the change is not specific to the other-object task.
- "Moves the two sides by **similar** amounts" (Llama, correct state line) was not tested. Give the two numbers only.
- The TextWorld accuracy percentages have no intervals. Reviewer, change from ordinary in points: relevance instruction −3.8
  (−6.2, −1.4); relevance reasoning −3.1 (−6.3, +0.1), not determined; facts line −5.5 (−8.6, −2.4); deletion −7.3 (−10.7,
  −3.9); correct line +13.5 (+10.4, +16.7); own line +9.9 (+6.3, +13.5).
- "The model's stated judgement itself depends on which object the task names" rests on a keyword classifier and has no
  interval. Say so.

### 11. Minor. Section 6, relevance reasoning: "The effect more than doubles" does not hold at every distance

With the deciding step one step back, the failure effect goes from +6.15 to +8.80 (change +2.64, −2.19 to +7.48, not
determined) and the success effect from +10.19 to +17.78. The doubling comes from distances 4 and 8. The table in section 6.1
shows this, but the text does not. **Fix.** Add "on average over distances", and name the exception.

### 12. Minor. Frozen secondary readouts left out without a statement

Design section 7.4 lists the slope relative to the label's slope. For Llama, where the label control passed, `metrics.json`
gives 10.60 (8.90, 12.95) for the facts line, 0.05 (−0.08, 0.19) for the correct state line and 0.01 (−0.14, 0.17) for the
relevance instruction. The label's own slope on the evaluation items is also missing: +0.012 for Llama, and **−0.066 (−0.081,
−0.051)** for Qwen3-8B. The second number matters. Qwen3-8B responds in the wrong direction to a non-goal cue with the same
information, so the house items could not test preservation in this model for any cue. The truncation check of section 7.4
raised no flag and could be mentioned in one line. **Fix.** Report these, or state that they were omitted.

### 13. Minor. Section 7, prediction 9: the confirmation for Qwen3-8B was guaranteed once the ordinary slope was not detected

By the frozen code, no presentation can be labelled "selective" on the house items for this model (section 4 of the note says
so). Counting prediction 9 among the six confirmed ones gives it weight it does not have. The score itself is correct.
**Fix.** Add one sentence. For prediction 3 ("reversed"), also note that the effect became smaller in size (1.02 to 0.39). It
is "not confirmed" because of the sign rule, so "failed" should not be read as "the line had no effect".

### 14. Minor. Section 2.4: the summary of the rules is incomplete where it matters

- "Selective" and "partly selective" accept a legitimate quantity that is kept **or increased**. Llama's label rests on
  "increased", and the note says "kept".
- "Introduces dependence" also needs a Holm-rejected, material change and a new effect larger than the margin.
- The rules for "mixed", "overcorrects" and "does not remove" are not given, although eight of the labels in section 5.4 use them.
- Design section 7.3 warns that equivalence readings are uncorrected, so a single "removed" is weak evidence. The plan has
  exactly one "removed", and the warning should be repeated there.

### 15. Minor. Sections 8.1 and 8.2: Llama's settled-failure rows carry no gate flag

These cells are "not assessable" in the frozen analysis. Section 4 marks them, but the post hoc tables print them like the
others. Also, in the facts-line rows "share correct" covers two rules while the ordinary row covers four, so the two are not
directly comparable. **Fix.** Mark both.

### 16. Minor. Section 8, description of the script's check

"The script first reproduces **each** frozen contrast in metrics.json and stops if one differs." It checks the open, settled-failure
and settled-success level contrasts and the two TextWorld goal effects. It does not check the tracking groups, the slope or
the discrimination. **Fix.** Name what is checked.

### 17. Minor. Section 10: details of the preferred plan visible in the committed job list

Per `jobs.txt`, the preferred extension of Qwen3-8B on TextWorld first went in at D2, was refused by the commit check, and was
resubmitted at D1 by hand, while the Mistral and OLMo job runs at D2. The list also shows that the preferred main jobs were
submitted 30 seconds after the minimal analysis was started. The note should say this, since it bears on whether the extension could
depend on minimal results. It should also say that Llama's TextWorld part stays withheld in the preferred plan if the same
practice gate applies.

### 18. Minor. Section 11 still holds a placeholder

It must be replaced before the note is committed.

## Answers to the review questions, in brief

- **Departures from the frozen rules:** none found in readings, thresholds, gates, families, prediction scores or labels. The
  post hoc material is labelled as such. The incomplete rule summary is finding 14.
- **Equality or ordering claims:** the note avoids ranking presentations. Small exceptions are in finding 10.
- **Averages hiding opposite results:** the main weakness (findings 2, 3, 4 and 11).
- **Non-significant differences:** handled well in general. Exception: finding 9.
- **Effective because all goal use was removed:** not claimed. Deletion is described as zero by construction. Removal,
  preservation and accuracy are kept apart, except in finding 7.
- **Numbers:** no mismatch found.
- **Scales:** nats, probability and decisions are labelled, but the change of question between them is not (findings 1 and 2).

## Checked and found correct

- **Frozen output.** Rerunning the frozen analysis on the raw copies gives `report.md` exactly, and the 3,198 values of
  `metrics.json` that can be computed from them agree to within 1e-14. The other 14 are run states and the agreement with the
  source studies' scores. Those scores were not available to this review, so the agreement claim was checked only against
  `metrics.json`.
- **Tables.** All 1,613 numbers in the tables of sections 5.1, 5.2, 5.3, 6.1, 8.1 and 8.2 were compared by script with
  `metrics.json` and the post hoc file, with no mismatch. The estimates and intervals of section 4 were checked as well. Every
  removal, preservation and selectivity reading and every overall label in section 5.4 matches.
- **Independent recomputation from raw scores** of the house contrasts (open, settled failure, settled success), the slope, the
  TextWorld discrimination and its changes, and the accuracies: all agree with the note.
- **Families:** 23, 11 and 16 tests. **Verb-level intervals:** all 34 house tests agree with the Holm decision, as stated.
- **Margins:** 0.10 and 0.25 nats for removal, 0.03 for the slope, 0.272 nats for the discrimination.
- **Gates:** Llama's TextWorld value of 0.687; the format shares of 69%, 69% and 65%; the settled-failure and label-control
  failures. What was withheld is stated correctly, and the failures are not read as evidence about the presentations.
- **Predictions:** the text is unchanged since the freeze, the frozen check passes, and all 17 scores and the count (6
  confirmed, 5 not confirmed, 6 void) follow the hashed rules.
- **Post hoc script:** rerun on the raw copies, its output is byte-identical to the committed file. It computes what the tables
  say, including the comparison at rules −2 and +2 for the facts line.
- **Own state lines:** on all 384 TextWorld failure prompts the model's text equals the correct line and the scores are
  identical. On the house items, 664 of 768 settled-failure texts read "Not known for certain.", and 9% are correct.
- **Keyword shares** of the relevance texts (21%, 21%, 5%, 0%) and the accuracy percentages of section 8.2.
- **D1:** one shell statement in the submit helper, committed before the main job was submitted. **D2:** the code change only converts
  values before writing. The crash, the empty folder and the meaning of `final_after_resubmission` agree with the log and the
  code (the empty folder itself could not be inspected).
- **Checksums:** every file in `SHA256SUMS` verifies. Identity with the cluster copies could not be checked.
- **Section 10:** the overlap of items between the plans, the lack of independence, and the statement that the design does not
  say which plan's reading stands are accurate.
- **Section 9:** the limits on generality, on mechanism and on preservation are stated properly.
