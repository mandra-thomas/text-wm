# Confirming review of the revised Paper A evidence matrix, with responses (2026-12-15)

**What this file is.** Part 1 is the second review, by the same reviewer, of the changes between 2a52d41 and f9eb15d. It is verbatim
except for the name of one table. The unaltered text is kept locally, outside the repository, as for the first review. Part 2
answers every point.

# Part 1. The review

## Confirming review of the revised Paper A evidence matrix (2026-12-15)

**Reviewed:** f9eb15d against 2a52d41, changes only, same reviewer as the first review. Nothing was edited. Line numbers are lines
of `notes/research/paperA_evidence_matrix.md` at f9eb15d. Figures marked **[computed here]** are post hoc, from the archived X1 and
X2 scores and item files.

**Verdict: not ready. No blocking point; four major points, all introduced or left by the edits, all fixable in text plus one small
change to the split script.** Both earlier blocking findings are resolved, and so are the fifteen major ones as they were
stated. The checker passes (295 of 295) and the split script reproduces its committed output byte for byte.

### Remaining major points

#### C1. The X1/X2 split: the numbers reproduce, but the history-naming pattern is not supported as written
Lines 27-28, 271-285, and "Found while responding" (1).

1. **One row mixes two kinds of item.** "X2 TextWorld, failures" has 554 items: the 331 `take` failures that pair with the
   mention-matched ones, plus 223 `put` failures (X2's "completing" stratum, population label `stratum`, not `primary`). The
   script keeps every `item_set == "failure"` and the note does not say so. The mention-matched row has only the 331 takes.
   **[computed here]** on the 331 paired takes, matching minus neutral then other minus neutral:

   | Model | As printed (554) | Paired takes (331) | Mention-matched (331) |
   |---|---|---|---|
   | Qwen3-8B | +3.78, +0.08 | +3.05, -0.41 | +8.16, -5.33 |
   | Llama-3.1-8B | +0.73, -0.15 | +0.65, -0.16 | +0.11, -0.16 |
   | Mistral-7B | +1.50, +0.08 | +1.52, +0.19 | +0.58, -0.38 |
   | OLMo-2-7B | +0.83, -0.08 | +0.61, -0.00 | +0.12, -0.18 |

   Llama's paired difference is +0.00 (-0.09 to +0.08). So "in all 12 cells, one of them by 0.01" becomes 11 of 12. The quoted
   "5% to 20%" also comes from the puts: 42% of them name the object, against 4% of the takes.
2. **The largest confound is not named.** The neutral line's own level changes between the groups. For Qwen3-8B it goes from -26.1
   to +10.9 (X1), -27.9 to +9.3 (X2 ALFWorld) and -23.8 to -4.4 (X2 TextWorld); for Llama from -5.0 to +1.8 twice and -2.5 to
   +4.4. In the ALFWorld sets these two models already predict success on the mention-matched failures before any object is named. "The
   other line falls further" may only mean there is further to fall. On the probability scale, in the script's own output, the
   direction reverses for Mistral in X1 (-0.12 to -0.007) and Llama in X2 TextWorld (-0.013 to -0.003).
3. **A better comparison exists and is weaker.** Among plain failures only, named against not named, the other line's shift is:
   TextWorld (108 against 446) Qwen -1.22 against +0.39, Llama -0.21 against -0.14, Mistral -0.26 against +0.16, OLMo -0.24 against
   -0.05. Same direction, mostly small. In ALFWorld only 14 and 7 items name it and the signs are mixed. Interp section 13.2 gives
   Qwen3-8B on RQ2 later steps as -0.03 (not named) and -1.31 (named), but **-1.58 at step 0**, where nothing is named. So a fall
   also occurs without naming.
4. **The gate is narrower than stated.** Section 10 says the script "stops unless every contrast reproduces the study's committed
   estimate". For X1 and X2 only the mention-matched contrast is checked. The plain-failure and twin groups, half of the new
   table, are unchecked, which is how the population error passed.

**Fix:** restrict the row to the 331 takes (or label the mix), check all groups, print the neutral levels, say 11 of 12, and take
the pattern out of section 1 point 2. Keep it in E3 as a hypothesis confounded with the neutral level.

#### C2. E3 states the LS result without its scope and omits the settled cells the script computed
Line 264: "In the stated-rules house the contrast came mostly from the line naming the other object ... in six of seven
models". That holds for the **announced-random open** cells only. The same JSON holds the settled cells, and they differ:

| LS cell | Model | Matching minus neutral | Other minus neutral |
|---|---|---|---|
| Success settled | OLMo-2 | +2.01 | -0.39 |
| Failure settled | Qwen3.8-27B | +0.67 (0.62 to 0.73) | +0.58 |
| Failure settled | Gemma-4-31B | +1.00 (0.94 to 1.05) | +2.25 |
| Failure settled | Qwen3-8B | -6.56 | -6.87 |

On settled failures, in the two larger models that pass LS's registration gate, **both** lines raise the log-odds above neutral,
the matching one included. The shifts are about zero in probability, and the neutral line is unmatched. This bears directly on
section 1 point 4 (a model "becoming more optimistic about a failure it has registered"), where only Qwen3.5-9B's "small post
hoc hint" is mentioned, and on the ranking sentence "the split leaves no rise under the matching line" (line 566), which is true
of Qwen3-8B in PA-SB only. LS's note shows the same cue means (its section 4.1), so they were available.

**Fix:** scope the sentence, add the settled cells, and correct point 4, gap 3 and line 566.

#### C3. "Where failure is settled the goal never moves them more than the label" is false for Gemma
Lines 31-32, 311-313, 524-526. The contrast is signed. Gemma's goal contrast is -1.250 and its label contrast -0.082, so the goal
moves Gemma about fifteen times as much, downward. It also exceeds the equal-words card there (-0.239). Gemma is therefore
evidence **for** a goal-specific effect on settled failures, of the opposite sign. Qwen3-8B is the only one of the three where the label
moves more (+1.463 against +0.310); Qwen3.8-27B is equal (+0.097 each). My first review said the goal contrast is not *above* the
label's, which is right; "never moves them more" is not the same statement.

Likewise "its role adds to equal words in only one of them" (line 526): LS's frozen reading for the other two is "goal role adds
(lowers)". And line 565, that the settled contrasts "point the same way as the open ones", fails for Gemma and, against the
label, for Qwen3-8B (+2.583 open, -1.154 settled).

**Fix:** "the goal never raises them more than the label does; in Gemma it lowers them far more". Reword gap 2's reason.

#### C4. "Mostly an effect of naming any task" is not established for decisions, and a frozen null is missing
Lines 38, 128, 446. The support for "any task" is HC section 4, which is about **scores**. At the decision level:

- Stage 1b, Qwen3-8B: any task +1.53 points, this object +0.38. Supports it.
- Stage 1b, Llama: any task +0.04, this object +0.27. Mistral: +0.31 and -0.11. None reliable.
- Option C's yes/no loop: any task +0.30, this object **+0.70** (0.07 to 1.46). Points the other way, and the source says not to read it
  as attribution.
- Prework D2, the source of the headline +0.60, +0.40 and +0.30, scored no swapped arm in that analysis.

Also, Stage 1b's frozen, Holm-corrected verdict on this very outcome (any failing choice, natural states, log-odds 0) is "**no
reliable difference**" for both Llama and Mistral (+0.17 points each). D1b cites Stage 1b only for Qwen's +2.29, and section 3.2
says there is "no confirmatory test" without mentioning it. Part of this is my own doing: my first review wrote "mostly an any-task effect (HC
section 4)" and cited only the Qwen figure.

**Fix:** "on scores mostly any task; for decisions shown only for Qwen3-8B in Stage 1b", and add the two frozen nulls.

### Earlier findings

| Finding | Status |
|---|---|
| B1 | Resolved. The LS table is reproduced |
| B2 | Resolved; see C4 for what D1b now overstates |
| M1, M3, M4, M5, M6, M7, M9, M10, M11, M12, M13, M14, M15 | Resolved |
| M2 | Resolved for RQ2 and PA-SB. The extension to X1 and X2 brings C1 |
| M8 | Contrasts added correctly; the sentence drawn from them is C3 |
| Minor 1 to 12 | Resolved |

### The four qualifications

- **B2: right, and slightly understated.** Extra goal-object failures do appear under the best-scored-action rule (Llama, Mistral,
  Qwen3.5-9B). But "seen under one planner rule" (line 127) is wrong. natcons also has unadjusted p below 0.05 for Llama and Mistral
  under the natural threshold (0.023, 0.031), for Llama and Qwen3.5-9B under the product rule (0.031 each) and for Qwen3.5-9B at
  log-odds 0 (0.002). Prework has intervals above zero for all three of its models at some threshold. Say "under several rules".
- **M2: right in principle** (the stored scores do hold a neutral line), wrong in one population (C1).
- **M7: right.** LS's goal contrast is positive at level 0 and under the matched sentence in all seven models.
- **M15: right for RQ2; one condition is missing for PA-SB.** Its design says a predictor "that knows the generator" should not
  move. "For any predictor" (line 290) should read "for any predictor that knows how the items were generated, whether or not it tracks
  the state".

### Does the new ranking follow?

The order is defensible; two of its stated reasons are not. Gap 1 is right. Gap 2 can stay second, on the open-outcome
evidence and the mixed signs, but not because settled contrasts "point the same way" (C3). Gap 3 can stay third for the thin
evidence, but not because no rise is left (C2). Gap 5 and gap 6 follow. Gap 4's move up is reasonable, with one overstatement:
the note says three things are missing (a pre-specified test, the split between any task and this one, and a cost), then
names HCX as the remedy. By the note's own section 2 HCX has no analysis plan yet, covers Llama and Mistral but not Qwen3-8B,
where the decision changes are largest, and its costed design scores the task-aware and task-blind prompts only. It can help
with cost. It does not supply the other two.

### Minor

1. Line 274's "(object rarely named before)" and line 282's "5% to 20%" need correcting with C1.
2. Section 10 should say that the plain-failure and twin splits are not checked against committed values.
3. Line 113's "a rise under the matching line, no" should be "not shown": the note itself reports Qwen3.5-9B's +0.54 and F3b's rises.

### Not checked

- Text that did not change between the two commits, beyond what the edits touch. The table of implications (section 3.3) was
  read, not verified line by line.
- The wording of the published copy of the first review was compared with my file only for cuts near the start; it says what was cut.
- MX's design beyond its neutral lines, models and environment; HCX beyond its deviation note and HC's costed design.
- PA-SB's registered-item split was compared with its README, not recomputed.
- MIT and FU results were not read. No cluster access.

# Part 2. Responses

Every point was checked at its source first. All were accepted. C1 has one reservation about an added comparison.

| Point | Check made | Response |
|---|---|---|
| C1 item mix | The item file has 331 paired "take" and 223 unpaired "put" failures in X2's TextWorld set | Accepted. The split script now reads matched pairs only, and the corrected row equals the reviewer's |
| C1 confound | Neutral levels computed for every group | Accepted. The levels are printed in E3 and stored in the split file. The pattern is out of section 1 and the ranking, and is called an unexplained, confounded observation. 11 of 12 cells, with reversals in probability for Mistral (X1) and Llama (X2 TextWorld) |
| C1 better comparison | Counted actions among the 108 named TextWorld failures | Partly used. 94 of the 108 are "put" actions and only 14 are "take", so named against not named is also mostly put against take. It is not cited as a cleaner test. The step-0 fall without any naming is cited |
| C1 gate | The script checked one group only | Accepted. It now checks every group it reports in nats (and the failure groups in probability) against the studies' committed values, and section 10 says that only the sum can be checked |
| C2 scope of the LS split | LS cells in the split file | Accepted. The sentence is limited to announced-random open cells, the settled cells are added, and section 1 point 4 and the ranking reason are rewritten |
| C3 "never moves them more" | LS's signed label and goal contrasts | Accepted. "Never raises them more", with Gemma's larger downward effect stated as goal-specific. Gap 2's reason is rewritten with the evidence on both sides |
| C4 any task | Stage 1b's decomposition and verdicts, Option C section 6.2, HC section 4 | Accepted. The any-task reading is limited to scores, and for decisions to Qwen3-8B in Stage 1b. The two frozen nulls are in section 1, the D1b row and section 4.6. Added while checking: Option C's other yes/no loop shows no reliable difference in invalid actions |
| B2 "one planner rule" | natcons section 8.1 | Accepted. "Several rules", listed |
| M15, PA-SB | PA-SB section 1 | Accepted. "Any predictor that knows how the items were generated, whether or not it tracks the state" |
| Gap 4 and HCX | HCX's deviation note and HC's costed design | Accepted. HCX is credited with the cost only; its models, missing plan and missing other-object arm are stated |
| Minor 1 and 2 | | Accepted with C1 |
| Minor 3 | | Overtaken by FU-NREG, which reads a rise over no task in Qwen3-8B; the row now says that the direction depends on the setting |

**Changed for another reason in the same revision.** The FU results (followups-2026-12 @ 96f6875) are included. All their frozen
readings are from Qwen3-8B. Consequences and registration changed places in the ranking because of them.

This revision has not been re-reviewed.
