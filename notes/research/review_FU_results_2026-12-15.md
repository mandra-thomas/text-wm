# Independent review of `notes/research/FU_results_2026-12-15.md`

## Verdict

**Ready after fixes: 0 blocking, 5 major, 11 minor.** Every frozen reading is quoted with its frozen label, per model. Failed gates and "not assessable" outcomes are kept, nothing is pooled across models, and no unread estimate is given a frozen label. The frozen analysis and the post hoc script both reproduce, and I re-derived the primary estimates from the raw scores with my own code.

The problems are in the interpretation, mostly of FU-SBM:

- The S1 sentence describes a movement that the failure question does not show, and it leaves out a simple alternative explanation.
- "Presupposition is large" rests on nats at a saturated baseline. It largely disappears as an explanation on the probability and decision scales that the note says it keeps apart.
- The aligned-minus-neutral result is averaged over distances where its sign reverses.
- The weakness of S4's reference question is documented with numbers from a different question, and the right numbers are much worse.
- The "equal words" arm is an imperative instruction, and this confound is not stated.

About eight numbers are mis-rounded, and several descriptives the design promised are missing.

Unless a frozen field is named, the figures below are my own recomputations from the archived scores. Intervals are 95% cluster bootstraps with my own seeds.

## Findings

### Major

**1. S1 is misdescribed, and an unequal-sensitivity explanation is missing.**
*Location:* section 4.3, S1 ("The goal raises the tendency to say "Yes" to either question by 1.67 nats"; "E5 is real for this model"); section 8, E5 row ("present, and separate from the content effect") and "part of what a success-only question measures is a push to 'Yes'".

*What is wrong.*
- The goal does not raise "Yes" on either question. It raises "Yes" on the success question by 6.02 nats and **lowers** "Yes" on the failure question by 2.67 nats (−3.09 to −2.26; `posthoc.json`, `failures_all/failure_question_aligned_minus_swapped`). Only 13% of failures move towards "Yes" on the failure question.
- The 1.67 is half the asymmetry between those two movements. The half-sum equals a push to "Yes" only if both questions respond equally strongly to content, and they do not. With no goal contrast involved (neutral line, four distances), the success-minus-failure separation is 1.77 times larger on the success question (1.54 to 1.95). In the stated condition the ratio is 1.66 (1.55 to 1.76).
- If that ratio is used as the relative sensitivity, the leftover yes-shift is about **0.46 nats (0.23 to 0.80)**, or 0.60 (0.41 to 0.81) with the stated-condition ratio. This is my post hoc calculation under an assumption, not a replacement reading. It suggests that much of the 1.67 could be unequal question sensitivity.
- The yes-shift is not specific to the task line. The note lines give 2.41 nats (`yes_shift_card`), which is 0.74 more than the task lines (0.55 to 0.92). The note omits this.

*Fix.* Keep the frozen label. Replace the sentence with the two per-question movements, and say that S1 measures an asymmetry that a push to "Yes" or unequal sensitivity could produce. Report the neutral-line sensitivity ratio and the note-line yes-shift as post hoc. Soften "E5 is real" and the section 8 wording, including "just over a quarter … is a push to 'Yes'".

**2. "Presupposition is large" is a nats-only statement at a saturated baseline.**
*Location:* section 4.4, third bullet ("It does not remove presupposition as the reason the outcome is predicted wrongly in the first place"); section 8, E3 row ("large without any goal").

*What is wrong.* On failures the action-free belief is about −15 nats. A shift of 7 to 11 nats therefore still leaves the mean belief at −5 to −7, on the "closed" side. Forced-choice belief, neutral line, post hoc:

| Failures | Share saying "open", action not shown | Share saying "open", action shown | Mean probability of "open", action shown |
|---|---|---|---|
| 1 step | 0.00 | 0.30 | 0.29 |
| 2 steps | 0.00 | 0.28 | 0.25 |
| 4 steps | 0.00 | 0.19 | 0.18 |
| 8 steps | 0.00 | 0.16 | 0.15 |
| state written out | 0.00 | 0.00 | 0.00 |

- Of the 265 "application" failures (reported closed, inferred refused, predicted success), only 24% have an action-shown belief of "open". The other 76% still say "closed" just before the action and predict success anyway.
- The "open" share hardly differs between wrongly and rightly predicted failures (25% against 19%).
- On the **successes** at 1 step, showing the action moves the belief towards "closed" by 6.6 nats (−8.7 to −4.7), and the "open" share falls from 0.68 to 0.44. With the state written out it also falls, by 2.0 nats. That looks at least partly like loss of confidence, not a consistent assumption that the precondition holds.

*Fix.* Give the probability and decision versions and the success-side shift. Say that presupposition is present in nats on failures but accounts for at most a minority of the wrong neutral predictions in this readout. Correct the section 8 cell.

**3. A pooled mean hides a sign reversal of the aligned line against neutral.**
*Location:* section 4.5, last bullet ("the aligned task is 0.60 below it"); section 8, first "not established" bullet.

*What is wrong.* The frozen per-condition field `aligned_minus_neutral` changes sign with distance:

| Failures, unselected | Aligned minus neutral, nats (frozen) | In probability (post hoc) |
|---|---|---|
| 1 step | −1.51 (−2.19 to −0.82) | −0.11 |
| 2 steps | −1.22 (−1.83 to −0.61) | −0.13 |
| 4 steps | −0.41 (−1.01 to 0.18) | −0.05 |
| 8 steps | **+0.73 (0.16 to 1.29)** | +0.06 (−0.00 to 0.13) |
| state written out | **+1.67 (1.09 to 2.26)** | +0.20 (0.12 to 0.27) |

- With the state written out, the aligned task raises the share of failures predicted to succeed from 38% under neutral to 63%, with no selection on the neutral prediction. This is the clearest case in the data of the task raising predicted success on impossible actions, and the note does not mention it.
- PA-SB's results note already reports the same reversal (−1.27 at 1 step, +0.86 at 8, +2.51 stated).
- The statement that the swapped line carries most of the contrast still holds at every condition (−5.66, −5.68, −4.78, −3.66, −2.49). "The aligned task is below neutral" does not.

*Fix.* Replace the pooled figure with the per-condition values, and cite PA-SB's matching pattern. Reword the first "not established" bullet: no confirmatory test exists, but the designed descriptives show a rise at 8 steps and when the state is stated.

**4. S4's reference question is described with another question's statistics, and it is far weaker than stated.**
*Location:* section 4.3, S4, second limit; section 4.4, last bullet ("The inference question is weak").

*What is wrong.* S4 uses the object-naming inference question. The quoted figures (46% to 49% of success partners judged "carried out"; AUC 0.75 to 0.63) belong to the **object-free** question under the neutral line. For the question S4 actually uses:

- Success members are judged "would be carried out" on only 12% to 17% of items under the aligned line and 1% to 4% under the swapped line, at the four distances.
- On the 42 registered successes the shares are 26% and 0%.
- The question still ranks items (AUC 0.87 to 0.70 under the aligned line, `auc_aligned_inference_object_named`), but nearly every answer is "refused".

S4 therefore compares the outcome with a reference close to a constant "refused". The design-mandated object-free version is not reported at all. It points the same way: 2.85 nats, 1.45 to 4.30 (`S4_object_free_inference_version`).

*Fix.* Give the object-naming question's own figures, label the existing ones as the object-free question, add the object-free version, and carry the limit into the E6 cell of section 8.

**5. The "equal words" arm is an instruction, so S2 does not show that the goal role is unnecessary.**
*Location:* section 4.3, S2 ("so this contrast does not need the goal role"); section 8, E4 row and "What is established".

*What is wrong.* The note line is: `Your task is to: explore the house. A note on the wall reads: "put the W in the H".` The note is an imperative addressed to the agent, and the model may treat it as an instruction or sub-goal. The arm removes the task *position* of the words, not their directive force. The note lines also add a sentence that neutral lacks, which confounds "note above neutral" in section 4.5. The note says the words appear "without being the agent's task" and does not raise either point.

*Fix.* State the confound. Limit the claim to "the contrast does not need the words to be in the task line".

### Minor

**6. "Similar in size" contradicts the frozen reading.** Section 4.5: "the two contrasts of S2 are similar in size without being alike". S2 rejected a ratio of 1 (5.63 against 4.34; Holm p 0.0025). *Fix:* "the note contrast is larger, and the two are built differently".

**7. The "application" share mixes readouts.** Section 4.4 calls application "the largest share" at 46% to 58%. "Predicts success" there uses the success question alone, which includes whatever S1 measures, while the inference uses both polarities. With the polarity-balanced content readout the shares are 0.43, 0.48, 0.45, 0.48 and 0.30 (stated). It is still the largest category. *Fix:* state which readout is used and add these values.

**8. The pair-type concentration is missing.** Of the 42 registered failures, 30 are open-type pairs. Open-type strata carry 78% of S3's weight (my calculation from the frozen weights). In open-type failures the container is never touched, so a default "closed" belief gives the right report. PA-SB lists this as a main limit of the same test (83% there). The estimate does not depend on it: 5.41 nats in close-type (12 items) and 5.44 in open-type. *Fix:* add one or two sentences in S3.

**9. The FU-LSM probability shift for Qwen3-8B is essentially one item.** Section 5.3 reports 0.006 (0.000 to 0.017). One item shifts by 0.622, about 90% of the total over 117 items. Without it the mean is about 0.0006, and the median is below 0.000001. That item crosses even odds, which the note reports for Llama (none) but not for Qwen3-8B. *Fix:* say so.

**10. Designed descriptives are omitted, and some change the picture.** The design lists these as reported outputs, and all are in `metrics.json`:
- *FU-LSM, announced-random task, settled failure:* Qwen3-8B **2.73** nats (2.26 to 3.20), far above the 0.47 for the uninformative level 0 task (difference 2.26, 1.76 to 2.79, my calculation); Llama 0.39.
- *FU-LSM, card effect:* Qwen3-8B **−1.06** (−1.30 to −0.80); Llama +0.37. The L4 quantity for Qwen3-8B (1.53) exceeds the goal effect itself (0.47) only because the card effect is negative. The L4 row needs this explanation.
- *FU-LSM, presupposition shift:* Qwen3-8B **−2.68** and Llama +0.21 on settled failures. Qwen3-8B's sign is opposite to FU-SBM's, so "presupposition is large" does not carry over even within this model.
- *FU-LSM, open cells, outcome minus belief:* Qwen3-8B 4.87 and 4.44; Llama 0.69 and 0.81.
- *FU-SBM, goal effect on the action-free inference:* 1.74, 1.94, 2.07, 2.28 and 1.98 (stated).
- *FU-NREG, `base_descriptive`:* the design says it is reported for every model. Examples: the state is reported on 0.63 (Qwen3-8B) and 0.72 (OLMo-2) of contents failures, and OLMo-2 predicts success on only 0.64 of settled successes.

*Fix:* add a compact table, or list what is omitted and where to find it.

**11. A failed sub-gate is not disclosed.** Section 5.2: "Both models passed the practice gate, both belief gates and the polarity gate." The `evaluate` flag is true for both, but inside that gate Qwen3-8B fails G4, the label positive control (−0.052, −0.094 to −0.009), and Llama fails G6a. The note mentions only G6a, later in section 5.3. Neither affects L1 to L4. *Fix:* name both here and say why they do not matter.

**12. Cross-model contrasts in FU-NREG are confounded with format and state source.** Section 6.4 contrasts OLMo-2 with Qwen3-8B ("unlike Qwen3-8B's"). The two use different readouts and formats (plain-text "Nothing" against chat yes/no). The states also come from a **Qwen3-8B** agent, so one world model is scored on states its own policy produced. Both facts appear in section 6.1 but not as limits. *Fix:* add them where the contrast is drawn and in section 8.

**13. N1's baseline is also a selection criterion.** Registration requires the blind prediction to be failure, and N1 subtracts the blind score. The note gives this caveat for the neutral line in section 4.5 but not for N1. The effect here should be small: 98% of the 742 items pass that criterion, and the shift over all 742 is 1.11 nats, the same as N1. *Fix:* one sentence with those two numbers.

**14. The neutral-line caveat is applied to one model only.** Section 5.3 says the house's neutral prompt is unmatched in the Qwen3-8B bullet, but the Llama bullet draws the same decomposition without it ("comes from the task naming B lowering the prediction"). *Fix:* move the caveat so it covers both.

**15. Rounding errors**, probably from rounding already-rounded values:

| Location | Note | Stored value | Correct |
|---|---|---|---|
| 4.3 S1, success question, lower end | 5.38 | 5.3747 | 5.37 |
| 4.3 S3, probability ratio | 0.73 | 0.7247 | 0.72 |
| 4.3 S4, probability, lower end | 0.063 | 0.06354 | 0.064 |
| 4.5, aligned minus neutral, lower end | −1.70 | −1.6949 | −1.69 |
| 4.5, aligned note minus neutral, registered, lower end | 3.54 | 3.53498 | 3.53 |
| 4.5, aligned note minus neutral, all failures, lower end | 3.05 | 3.0448 | 3.04 |
| 4.5, goal minus note on successes | 0.52 | 0.5146 | 0.51 |
| 5.3 table, outcome minus belief in probability, Qwen3-8B, lower end | −0.003 | −0.00246 | −0.002 |
| 5.3, Llama, task naming A, upper end | 0.05 | 0.0449 | 0.04 |

None changes a conclusion.

**16. Bookkeeping.**
- `FU_analysis/SHA256SUMS_ALL`, said in section 2 to cover the folder, does not exist in the reviewed tree.
- Section 9, cited in the status paragraph, does not exist yet.
- The status paragraph says each exploratory quantity "carries its interval". Many do not: most of the 4.4 table, the −0.68 on ten items, the 0.02 on settled successes, and −0.41, 5.5 and 6.0 in section 5.3. Add intervals or change the sentence.
- Holm p values of 0.0025 and 0.0015 are the floor of a 2,000-draw bootstrap (1/2,000 times 5 or 3). Say so, so they are not read as exact.

## Checked and found correct

**Reproduction**
- I reran all three frozen analyses from the archive into a scratch folder. FU-SBM and FU-LSM differ only in the recorded commit (the worktree is at 641cc78, not a290899). FU-NREG also differs in the last digit of `weights_total`, as the note says.
- The post hoc script regenerates `posthoc.json` byte for byte.
- The analysis `SHA256SUMS` and the five hashes in `NOT_COMMITTED_sha256.txt` verify. Apart from the hash-listed files, the committed run files are identical to the archive.

**Provenance**
- The only change between a290899 and 641cc78 is the smoke record. That commit (20:33:00 EST) precedes the main submissions (20:33:07).
- All 15 run records show the frozen commit, the tag and an L40S.
- The job logs show partition `coc-gpu` for all six jobs, with elapsed times totalling 9,521 s, consistent with the quoted 9,536 s. I could not check `sacct` itself.
- The archive count of 1,071 files is the quoted verification line. I did not recompute it against ICE.

**Recomputed from raw scores with my own code**
- *FU-SBM:* S1, S2's two effects and their difference, S3 (both stratified means, ratio, strata, 33 and 207 items), S4 on both scales, the 42 items and 27 worlds, the 18-item sensitivity, the five-line table in section 4.5, the 11 of 42 crossings, and the application shares.
- *FU-LSM:* registration counts (117 and 128), recall and state shares, every row of the section 5.3 table except the yes-shift row, and the comparisons with neutral. FU-LSM intervals used a plain item bootstrap.
- *FU-NREG:* 742 failures, 470 distinct pairs, 110 games, 428 and 314 items, 94 games, 303 unreported, 659 and 388 with a swapped prompt, N1, N2 and N3 estimates, the probability shift, 17 crossings, the unregistered-belief shares, and OLMo-2's 98% first-option habit and 96% yes/no accuracy.

My intervals agree with the frozen ones up to bootstrap noise.

**Checked against the stored files**
- The section 3 table, gate values, the 4.4 table, the other designed secondaries, the OLMo-2 descriptives and section 6.5 all match `metrics.json`, the gate files or `posthoc.json`, apart from the rounding in finding 15.

**Frozen rules**
- The labels, thresholds, Holm families (five, four and three tests), the 30-item rule applied to L2 to L4, and S4's dependence on S3 match the design and the code. I found no discrepancy between the design text and the code that affects a reading.
- All prediction outcomes in section 7 are scored correctly, including void against not confirmed.

**Side-by-side statements**
- PA-SB's R_fail (7.48 nats, 200 worlds, "persists") and OLMo-2 gate (0.455) are quoted correctly. So are LS's P3 for Qwen3-8B (0.31, −0.10 to 0.72, 96 items, "not determined") and its "settledness not registered" for Llama. The "not a replication" sentence is present for both.

**Handled well**
- N2 is not read as equality, and neither the 1.32 nor the 0.99 ratio is read as "the same".
- The near-zero E1 row is not read as tracking.
- The opposite signs of the two FU-LSM models are shown and not averaged.
- OLMo-2's zero registration is correctly traced to an option-order habit.
- Post hoc material is labelled as such throughout.

**Style**
- The text is impersonal, with no venue plans, goals or professor talk. LaTeX appears only in section 4.1's paragraphs and display equation, never in bullets or tables.
