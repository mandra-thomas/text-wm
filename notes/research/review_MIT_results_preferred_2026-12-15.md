# Independent review: MIT preferred-plan results note, and re-check of the fixes to the minimal-plan note (2026-12-15)

**Part A, `MIT_results_preferred_2026-12-15.md`: not ready as written; ready after fixes.** The frozen analysis is reported
faithfully. No estimate, interval, p-value, reading, label, gate or prediction score differs from the frozen output. There is no
blocking finding. Five major findings concern the interpretation, the account of timing, and the short answer. None changes a
frozen label.

**Part B, `MIT_results_minimal_2026-12-15.md` after its fixes: ready after one correction and small edits.** Of the 18 earlier
findings, 16 are resolved and 2 are resolved in part. The fixes introduced one incorrect summary sentence in section 9
(finding B1, major).

The review used both notes, the frozen design and code, the committed outputs, both post hoc scripts and copies of the raw scores.
Numbers marked "reviewer" were computed from the raw scores with separate code. They are descriptive, with 95% t intervals over
items or worlds and no multiplicity correction. No result of the larger plan was looked for or read.

## A definition needed for findings A1, B1 and B2

The frozen house contrast is the mean of a contrast on the success question and one on the failure question, both signed so that
positive means "more likely to succeed". Its change from the ordinary prompt is therefore also a mean of two changes:

$$
\delta = \tfrac12\,(\delta_s + \delta_f) .
$$

If the two changes have opposite signs, the average can be small, or have the sign of the larger one, without describing either
answer. Both notes print the per-question contrasts but never the per-question changes.

# Part A: preferred-plan note

### A1. Major. Sections 4.2, 5.1, 8.2 and 9: averages over the two questions hide opposite changes, and "harm on every scale" is not correct

Changes from the ordinary prompt, in nats (reviewer):

| Model, cells | Presentation | Success question | Failure question | Frozen average and reading |
|---|---|---|---|---|
| Mistral-7B, success settled | Relevance instruction | +2.21 (+1.76, +2.66) | −0.48 (−0.65, −0.30) | +0.87, "increased" |
| Mistral-7B, open uninformative | Relevance instruction | −0.40 (−0.65, −0.15) | +0.75 (+0.60, +0.89) | +0.17, "not determined" |
| Mistral-7B, open uninformative | Model's own state line | −0.90 (−1.26, −0.53) | +0.16 (+0.01, +0.30) | −0.37, "reduced, residual remains" |
| Mistral-7B, success settled | Correct state line | −2.92 (−3.47, −2.37) | −0.11 (−0.32, +0.09) | −1.52, "reduced, residual remains" |
| OLMo-2-7B, success settled | Relevance instruction | −0.54 (−0.59, −0.48) | +0.20 (+0.17, +0.24) | −0.17, "reduced, residual remains" |

- **"Mistral-7B's relevance instruction does harm on every scale where success is settled" (8.2) is too strong.** On the failure
  question the contrast falls in nats (+7.78 to +7.30). The "increased" reading comes from the success question alone. In
  probability both questions do get worse (+0.066 and +0.329), and accuracy falls on both. So the harm is supported in
  probability and in decisions; in nats it holds for one question.
- **"Mistral-7B's open-cell readings depend on the scale" (8.2) mixes two causes.** For the correct state line the success question
  does show a scale effect: nats rise by 0.27 (+0.02, +0.52) and probability falls by 0.127. For the relevance instruction it does
  not: on the success question the contrast falls in nats and in probability (−0.135). The averaged nats fail to fall because the
  failure question moves the other way. The explanation given ("both predictions move to lower probabilities, where the same nats
  matter less") does not account for this and was not tested.
- **The cross-model contrast in sections 5.1 and 9** (the instruction raises the settled-success effect in Mistral-7B and lowers it
  in the other three) is correct for the frozen average. In nats, the failure-question contrast falls in Mistral-7B and rises in
  OLMo-2-7B, the reverse of their averages.

This is the weakness that the first review of the minimal note named as the main one. The note has the per-question table but draws
none of these conclusions from it.

**Fix.** Add the per-question changes to the post hoc output. State the opposite signs beside the five readings above. Rewrite the two
bullets of section 8.2, and add "on the question average" to the sentences in sections 5.1 and 9.

### A2. Major. Section 8.4: "One statement changes" between 64 and 96 worlds is wrong; three do

Comparing every interval of the two post hoc files shows three quantities that the minimal note calls "not determined" and that
exclude zero with 96 worlds:

| Quantity | 64 worlds | 96 worlds | In the preferred note |
|---|---|---|---|
| Relevance instruction, change in the probability contrast on failures | +0.065 (−0.012, +0.142) | +0.084 (+0.022, +0.146) | reported as the one change |
| Relevance reasoning, change in correct answers, points | −3.1 (−6.3, +0.1) | −3.0 (−5.6, −0.3) | in the next bullet, not called a change |
| Deletion, discrimination minus the neutral task's, nats | +0.39 (−0.01, +0.79) | +0.45 (+0.13, +0.78) | not mentioned |

The third matters for the statement that "the rest of the minimal note's TextWorld picture holds". The minimal note says in section
8.1 that this difference is "not determined, not shown to be zero".

The note should also say that these intervals come from a second look at overlapping data, with no correction. The estimates hardly
move; mostly the intervals get narrower. For the relevance instruction the increase is larger in the 32 added worlds alone: +0.122
(+0.014, +0.230) (reviewer).

**Fix.** List all three, with one sentence on the uncorrected second look.

### A3. Major. Short answer: one statement is wrong for Llama-3.1-8B, and an earlier omission has come back

- **"In both an effect that depends on the stated rule remains after success is settled."** This fits OLMo-2-7B (tracking falls from 0.20
  to 0.11). For Llama-3.1-8B nothing "remains": the facts line creates the effect (−0.03 to +0.45 nats), and the frozen label cannot show it.
  Section 5.1 says this correctly.
- **The TextWorld sentence** says that every presentation keeping the task line has a larger goal effect "in log-odds" and stops
  there. Finding 6 of the first review asked for the probability result next to this claim. With 96 worlds, the two state lines
  *lower* the contrast on successes (by 0.15 and 0.17), and on failures only the relevance instruction has a detected increase.
- **Mistral-7B's facts line** is summarised only by "that effect grows". The same line takes the settled-success level from +10.52 to
  +0.35 nats and raises the slope from 0.080 to 0.514. The label comes from a tracking change of +0.28. Qwen3-8B's label for this line
  ("introduces dependence") is not mentioned.

**Fix.** Write "remains in OLMo-2-7B and is added in Llama-3.1-8B"; add the probability result; add half a sentence each for
Mistral-7B and Qwen3-8B.

### A4. Major. Section 1, "What was known when": most of OLMo-2-7B was also scored after the minimal results had been read and pushed

The note says this only of the 32 added TextWorld worlds. The log of job 7759057 shows that OLMo-2-7B started at 01:02:39 and
scored 96 items at about 22 seconds each, until shortly before 01:39:49. The minimal results were committed at 01:07:57. So at least 80 of
OLMo-2-7B's 96 house items were scored after that commit. Mistral-7B was finished before it. OLMo-2-7B supplies the new "partly
selective" label in the short answer, so the omission matters.

Nothing suggests an influence on the result. The items, code and rules were frozen and the job was submitted at 23:32:45. But a
paragraph with this heading has to be complete.

"Before anyone read a result" also rests on the project's written statement; the files show only that the minimal analysis had been
run (23:32:14) before the preferred jobs were submitted (23:32:44, 23:32:45 and 23:46:16). The minimal note says this and the
preferred note does not.

**Fix.** Add OLMo-2-7B with the times, and mark which part is a statement and which part is in the logs.

### A5. Major. Sections 4.3, 5.1 and 9: the one meaningful "lost" reading is a borderline case, and this is not said

Mistral-7B's slope under the correct state line reads "lost", and section 5.1 presents it as the only such reading where there was
a detected slope to lose. The change is −0.0235, smaller than the margin of 0.03. The reading requires the 90% interval to leave the
margin. That interval is −0.0302 to −0.0169, so it does so by 0.0002. About 70% of the slope is still there (section 4.5). The
model's own state line has almost the same estimate (−0.024) and a wider interval, and reads "not determined".

So the fall itself is clearly detected, but its classification as material is decided in the fourth decimal. A reader would conclude
that the two state lines differ in preservation; that difference was not tested.

The margin has a further consequence for this model: 0.03 is more than a third of the ordinary slope of 0.080. "Kept" therefore
allows a substantial loss here too, although section 4.1 says that "kept" and "lost" mean the most there.

**Fix.** Keep the frozen reading. Give the 90% interval and the share kept, and say that the correct line and the own line are not shown
to differ.

### A6. Minor. Sections 2, 4.2 and 4.5: three limits of the facts line are missing

- The facts line's two prompts are identical in the open uninformative cells, so that contrast is zero by construction. The tables of
  section 4.2 leave the row out without saying so. The note mentions zero by construction only for deletion. A reader cannot see that
  "partly selective" for OLMo-2-7B says nothing about the open-cell push of 1.47 nats, and that this removal is not a finding.
- "Levels −2 and +2 only" is not explained.
- Section 4.5 prints a share of push left of 0.03 for both models. It is computed on an average of opposite effects at the two
  rules (section 5.1). The minimal note gives this warning in its section 5.3; this note does not.
- The line states the result of the inference, so the gain in slope can come from the easier inference (design, section 4). The
  minimal note says so. Section 9 of this note does not, although it calls this "the only presentation that raises legitimate use".

**Fix.** One sentence each.

### A7. Minor. Short answer and section 9: "no presentation is selective in any of the four models" needs two qualifications

- For Qwen3-8B on the house items no presentation could have earned the label, because its ordinary slope is not detected. This is in the
  minimal note but not here. The count also covers parts that were never scored (relevance reasoning in all models, the own state line in
  Llama-3.1-8B).
- The design's own power table (section 10) shows that the label is very rare at the 0.10 margin, the margin of all four models. A
  truly selective method was labelled "selective" in 3% of simulations at low noise and in none at high noise, and "partly
  selective" in 63% and 30% (simulated with the larger noise of a generating method). On TextWorld with high noise the figures for "selective" are 0% (64 worlds) and 7% (96 worlds). Neither
  note mentions this.

The conclusion does not depend only on the label, because most remaining effects are many times the margin. That is the argument to
give.

**Fix.** Add both points, and support the headline with the size of the remaining effects.

### A8. Minor. Section 9: "leaves it within the margin in OLMo-2-7B"

"It" refers to the effect, which is +2.31 nats. Only the *change* is within the margin (−0.045). **Fix.** "Changes it by less than the
margin in OLMo-2-7B, where 2.31 of 2.36 nats remain."

### A9. Minor. Section 1: job 7759216 was submitted by hand, outside the submit helper

`jobs.txt` says so. The design (section 8) allows one main submission per plan through the helper, then only `resubmit` and
`final`. The rerun at D1 is sensible and documented in the job list, but it is not in the design's list of deviations (section 14) and this
note does not mention that it was done by hand. The minimal note does. **Fix.** Say it here, and state that it is not logged as a
deviation, or log it.

### A10. Minor. Section 6: some frozen secondary readouts with 96 worlds are left out without a statement

Missing: the goal effect by distance (only one post hoc change by distance is given), the accuracy of the own state lines on
successes (80% to 92%, by distance and task), the keyword shares of the relevance texts, and the effect on unregistered failures. For the last, only the
registered column is reported, although the unregistered one is precise: ordinary +5.68 (+5.17, +6.19), relevance reasoning +14.71
(+12.66, +16.77). On the house items OLMo-2-7B's label slope is not given: −0.0014 (−0.0027, −0.0001), slightly in the wrong
direction. **Fix.** Add them or state that they are only in `metrics.json`.

### A11. Minor. Section 8.2: accuracy statements without intervals, and an incomplete remark on "No"

- The falls in Mistral-7B's accuracy under the relevance instruction are in the post hoc file with intervals: −3.4 points (−5.0, −1.7) and
  −20.7 (−23.8, −17.6). They should be given.
- The remark that OLMo-2-7B's 100% on settled failures reflects a general "No" applies equally to its 100% on settled successes for the
  failure question, where "No" is the correct answer. The table invites reading that column as competence.
- The "share of correct answers" table has no gate flag on its settled-failure rows, unlike the other tables.

### A12. Minor. Section 10 holds a placeholder

It must be replaced before the note is committed.

# Part B: minimal-plan note after its fixes

### B1. Major. Section 9: "The open-cell reductions are less secure: for Qwen3-8B they depend on the scale" is wrong for two of the three presentations

This sentence was written in response to findings 1 and 2. Changes in Qwen3-8B's open, uninformative cells (reviewer; the
success-question probability changes are also in the note's section 8.2):

| Presentation | Success question, nats | Success question, probability | Failure question, nats | Failure question, probability | Average, probability |
|---|---|---|---|---|---|
| Correct state line | −4.48 (−5.02, −3.94) | −0.109 (−0.155, −0.062) | +2.57 (+2.42, +2.72) | +0.265 (+0.242, +0.287) | +0.078 (+0.051, +0.105) |
| Model's own state line | −2.55 (−2.92, −2.19) | −0.033 (−0.059, −0.008) | +0.20 (+0.11, +0.29) | +0.011 (−0.004, +0.025) | −0.011 (−0.025, +0.002) |
| Relevance instruction | −3.92 (−4.36, −3.49) | +0.143 (+0.104, +0.183) | +0.89 (+0.77, +1.00) | +0.069 (+0.052, +0.085) | +0.106 (+0.085, +0.127) |

- Only the relevance instruction reverses with the scale when the question is held fixed.
- For the correct state line, nats and probability agree on each question. What differs is the question.
- For the own state line, nothing reverses. The success question falls on both scales and the averaged probability change is not
  determined.

It is the same confusion of scale and question that finding 1 corrected elsewhere. Section 8.3 words each case correctly; only the
conclusion generalises.

**Fix.** "For Qwen3-8B the relevance instruction's reduction holds in nats and reverses in probability; the correct state line's depends on which
question is asked; the own state line's is seen on the success question only, and is not determined in averaged probability."

### B2. Minor. Sections 5.1, 6 and 8.3: two more readings are averages of opposite changes

- Llama-3.1-8B, correct state line, open cells: "not changed" (−0.014). The success-question contrast falls by 0.13 (−0.16, −0.10) and the
  failure-question one rises by 0.10 (+0.08, +0.12). Both are detected and as large as the margin (reviewer). Section 6 says "not
  changed in the open cells" without comment.
- Qwen3-8B, correct state line, open cells: "reduced" (−0.95) averages −4.48 and +2.57 (table above).

The contrasts in section 8.3 allow a reader to find this; the text does not say it. **Fix.** Add one bullet to section 8.3.

### B3. Minor. Section 6, relevance instruction, Llama-3.1-8B: "Removed in the open cells" still stands without the caveat

Finding 2 asked for the cancellation to be stated at every mention of the single "removed". Sections 5.1, 8.3 and 9 do so; this
bullet does not. **Fix.** Add "(a cancellation between the two questions, section 8.3)".

### B4. Minor. Section 1: the recorded hash of the TextWorld scores no longer matches the live file

`posthoc_2026-12-15.json` stores the SHA-256 of the 64-world file. The preferred plan has since appended 32 worlds to that file. The first
64 lines still have exactly the recorded hash, but the whole file does not. A later check against the archived study would appear to
fail. **Fix.** Say that the hash refers to the first 64 lines.

### B5. Minor. Section 8.3: the accuracy table is not flagged

Finding 15 asked for gate flags on Llama-3.1-8B's settled-failure rows and a note on the facts-line rows. Both were added in sections 8.1
and 8.2. The new table "Share of correct answers" has neither: its Llama column is not marked, and its facts-line rows use two of the four
rules without saying so. **Fix.** Add a sentence above the table.

### B6. Minor. The headline should mention the design's power table

As in finding A7: at the 0.10 margin the design's simulations give "selective" to a truly selective method in at most 3% of cases,
and on TextWorld with 64 worlds and high noise in none. "No presentation meets the criterion" should rest on the size of the remaining
effects and not on the label alone.

### B7. Minor. Text that the preferred plan or this review has overtaken

- Section 10 says that the preferred plan adds Mistral-7B and OLMo-2-7B "on both item sets". Both were withheld from TextWorld. "Planned for"
  would be accurate.
- The short answer's "those increases are not determined" in probability is correct for 64 worlds. The pointer to the other note could
  say that one of them is detected with 96 overlapping worlds.
- Section 11 says "The fixes have not been reviewed again".

## Status of the 18 earlier findings

| Finding | Status | Evidence |
|---|---|---|
| 1 (blocking) "nats only, in both models" | resolved | Claim withdrawn; section 8.3 separates scale and question per model, and its numbers reproduce. A related error is in section 9 (B1) |
| 2 (major) averaging over two questions | resolved in part | Tables and the statements in 2.2, 5.1 and 9 are correct; one mention of "removed" lacks the caveat (B3), and two further cancellations are not named (B2) |
| 3 (major) facts line averages two rules | resolved | Section 6 gives both values for settled successes in both models; 5.3 carries the caution; 2.2 explains it |
| 4 (major) relevance reasoning's discrimination | resolved | Section 8.4 and the text in section 6; all numbers reproduce |
| 5 (major) order of events around D2 | resolved | The times match the job log, the job list and the commits; the limit of the records is stated |
| 6 (major) limits missing from the short answer | resolved | All three limits are there |
| 7 (major) "no measured cost" of deletion | resolved | Reworded; the fall from 23% to 11% is named |
| 8 (minor) source-study summary | resolved | "For most models and cells but not all" |
| 9 (minor) over-read null in probability | resolved | Upper ends of the intervals are given |
| 10 (minor) untested comparisons, causal wording | resolved | Discrimination by task given; "one possible account ... not tested"; "similar amounts" removed; intervals for accuracy |
| 11 (minor) doubling by distance | resolved | Exception named with its interval |
| 12 (minor) omitted secondary readouts | resolved | Ratios to the label slope, label slopes and the cut-off check are in section 6.1 and match `metrics.json` |
| 13 (minor) predictions 9 and 3 | resolved | Both remarks are in section 7 |
| 14 (minor) rule summary | resolved | Section 2.4 agrees with the code, including the order of the overall labels; the multiplicity warning is in 5.1 |
| 15 (minor) gate flags, facts-line rows | resolved in part | Done in 8.1 and 8.2 and in the contrast table of 8.3; missing in the accuracy table of 8.3 (B5) |
| 16 (minor) what the script checks | resolved | The description matches the code |
| 17 (minor) how the extension was run | resolved | Section 10 matches the job list |
| 18 (minor) placeholder | resolved | Section 11 is filled in |

# Checked and found correct

**Both notes**

- **Frozen output.** The frozen analysis, rerun on the raw copies, gives both `report.md` files exactly. It also gives 3,198 of 3,212
  values (minimal) and 5,691 of 5,715 (preferred) of `metrics.json` to within 1e-12. The rest are run states, one flag and the agreement with the
  source studies' scores. Those scores were not used here, so the agreement claims were checked only against `metrics.json`.
- **Tables.** A script compared 4,092 numbers (2,021 in the minimal note, 2,071 in the preferred note) with the frozen metrics and the
  post hoc files. It covered every table of estimates, changes, p-values, probabilities, accuracies and calibration. No
  mismatch was found. Every removal, preservation and selectivity reading in those tables also matches. Overall labels, gates and
  predictions were compared by eye with the reports and gate files.
- **Prose.** A broad sample of the numbers in running text was checked against the outputs. All agree up to rounding; the problems
  are in the statements listed above.
- **Post hoc scripts.** Both were rerun. The preferred output is byte-identical. The minimal output is identical except for the input hash
  explained in B4, so the later change to that script did not alter its results. Separate code reproduced the per-question
  contrasts and their changes, the probability contrasts, and the TextWorld changes for 64, 32 and 96 worlds. Nats, probability and decisions are labelled
  as such in the tables.
- **Frozen rules.** The check of frozen inputs and predictions passes. Margins, family sizes (23, 11, 15, 15 and 16 tests) and thresholds follow the
  design. Nothing beyond the frozen analysis was found unlabelled.
- **Checksums.** Every file listed in both `SHA256SUMS` verifies, and the 83 raw copies match their list. Identity with the cluster
  and the archive count of 128 files could not be checked.
- **Deletion** is never presented as an effective fix. Both notes call it zero by construction and report its cost.

**Preferred note**

- **Exact repetition.** The house-item blocks of Qwen3-8B and Llama-3.1-8B are identical in the two `metrics.json` files, and the first 64
  TextWorld lines are byte-identical. The note rightly calls this a check of the pipeline and no new evidence.
- **64 and 96 worlds.** They are presented as overlapping, not as a replication, and neither is preferred. All 16 tests are rejected
  in both, with the same readings and labels. The 32 added worlds are described properly: all changes have the same sign as in the first
  64, and three intervals include zero.
- **Provenance.** Job numbers, commits, durations (1 h 14 min, 9 min, 173 s), the cause of the stopped job and the end of the analysis
  match the logs. D1 and D2 differ in the analysis file, one test and the design note only.
- **Gates and withheld parts.** All values match, including 0.845, 0.687, 0.676 and 0.455 for TextWorld and the format shares. Failures are not
  read as evidence about the presentations.
- **Verb-level intervals.** 28 of 30 tests agree; the two exceptions are the ones named.
- **Predictions.** The scores on 96 worlds follow the hashed rules. The count stays at 6 confirmed, 5 not confirmed and 6 void, and
  the warning against adding the two counts is right. The own and the correct state line are the same text with the same scores on all
  576 failure prompts.
- **Mistral-7B's gate sensitivity.** The source study's note and the gate code support the account: only the share condition fails (8 of 12
  items, 10 required). The rerun gives the four labels in the table, and it is marked as not the frozen reading.
- **Opposite effects of the facts line at the two rules** in section 5.1, and the truncation flag (99.5% against 94.4%).

**Minimal note**

- The new tables in sections 8.3 and 8.4 and the new numbers in sections 2, 5.1, 5.3, 6, 6.1, 7 and 8.1 all reproduce.
- The conversion in D2 leaves all 3,198 recomputed values equal, as section 1 says.
- The statement that the note was written before the preferred analysis existed agrees with the commit times (01:07:57 and 01:08:12
  against 01:39:49).
- The later edits (pointers to the preferred note) change no result.
