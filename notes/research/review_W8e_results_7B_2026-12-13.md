# Review of W8e_results.md (1B and 7B), 2026-12-13

One independent adversarial review of the first draft of the updated `W8e_results.md` (adding the 7B phase, job
7721154), by a fresh agent given the note, the frozen design, the deviation record, the run record, the earlier reviews,
the analysis and runner code, the aggregation script, the run's outputs and logs, and W8d's results note, together with
the commissioning requirements, but not the author's conclusions. The review is reproduced verbatim below, followed by
the author's responses. The reviewer's scratch scripts were kept outside the repository.

---

**Verdict.** The note is accurate on nearly every number and meets the hard requirements. T1 and its reading are quoted verbatim from the analysis. The decision-timing statement, the timing statement, the 1B reproduction check and the two-checkpoints qualifier are all present and correct. I found no blocker.

I recomputed the following from the archive and they match:
- every per-model row (all 24);
- every per-size and cross-size aggregate;
- every "aggregated for this note" number, from both the committed and the modified readouts script;
- both post hoc checks.

The 1B per-model entries, per-size aggregates, P-minus-PR contrasts, deployed bound and attribution are identical in the two analyses. The problems are about presentation and interpretation, not arithmetic:
- One prediction is marked "consistent" when the 7B interval excludes it.
- W8d's confirmatory S3 is called a "secondary test".
- The test is described as run "against a 2-point margin".
- One 1B interval was silently corrected.
- Some 1B interpretive content that had been adopted after the earlier review was dropped. This includes PR's 1B 90% interval lying above zero, which matters because both halves of the replayed-action control sit close to their thresholds and the note flags only one.
- The synthesis sections (11 and 12) drift from the design's required wording for a positive reading, toward causal phrasing.

Everything is fixable by editing the text. No reading changes.

---

**F1 (major). Sections 11 and 12 paraphrase T1 outside the design's required wording and toward a causal claim.**
- *Locations:* section 11 ("W8e shows that the 7B checkpoint's lower settled-take optimism does lower the cost those predictions would impose"); section 12, first bullet ("it does: the confirmatory test reads 'difference (positive)'"); section 12 again ("W8d finds the deployed line cost not shown to differ").
- *What the design requires:* section 5 says every positive reading is worded "the line's effect on settled predictions costs less at 7B", with no claim that the shortcut is weaker. Section 6 requires sign disagreement to be named first.
- *Problem 1:* section 11 credits the result to "lower settled-take optimism". That is W8d's descriptive mediator, measured at W8d's first decision and pooled over all settled kinds. It implies a mechanism T1 cannot establish (T1 cannot separate R from Rg, design section 5).
- *Problem 2:* the note's own section 8.2 shows that on retries the line's log-odds effect is larger at 7B, not smaller: minus 0.77, interval minus 1.42 to minus 0.13.
- *Problem 3:* section 12 quotes the reading as "difference (positive)" and drops the leading "seeds disagree in sign"; seed 3 is mentioned only later.
- *Problem 4:* W8d's own reading for S3 is "no difference", meaning the 90% interval lies inside the margin. That is stronger than "not shown to differ". Section 11's first paragraph quotes it correctly; the later paraphrases do not.
- *Fix:*
  - In both sections, use the design's sentence: "in the counterfactual planner, the line's effect on settled predictions costs less with the 7B checkpoint".
  - Quote the reading in full, starting with "seeds disagree in sign".
  - Replace "lower settled-take optimism does lower the cost" with a non-causal statement.
  - Write W8d's S3 as "no difference" wherever it is paraphrased.

**F2 (major). The plain wording rests on two near-threshold intervals; the note flags only one and has dropped a 1B caveat.**
- *Location:* section 5 (conditions table and the paragraph after it), section 12 ("The control"), section 6.1.
- *First half of the replayed-action control:* PR's 1B isolated harm has a 95% interval of minus 0.006 to plus 0.215 (p = 0.059). Its lower limit misses the trigger (above zero) by 0.006 points.
- *Second half:* the P-minus-PR difference-in-differences has lower limit plus 0.12. The note discusses only this half's closeness and calls it "the weakest of the conditions met".
- *Dropped caveat:* the 1B-only note (fc4ae6f, section 10, adopted in response to the earlier review's F6) said PR's 1B harm has a 90% interval of plus 0.02 to plus 0.19, "just above zero", about 2% of P's. That sentence is gone from the new note. Section 12 now says PR "pays almost nothing … so in this counterfactual the cost belongs to the privileged-data models".
- *Sign-flip check:* T1's exact sign-flip p is 0.0625, above 0.05. It is correctly "reported, not used", but the summary sections do not mention it.
- *Fix:*
  - In section 5, say that both halves of the control are near their thresholds (lower limits minus 0.006 and plus 0.12).
  - Restore PR's 1B 90% interval and the "about 2% of P's" sentence in section 6.1 or 12.
  - In section 12, add one sentence that the sign-flip check does not reach 0.05.

**F3 (minor). The prediction table marks the 7B deployed simulation "Consistent" when the 7B interval excludes it.**
- *Location:* section 9, last row of the table.
- *Evidence:* the simulated deployed settled-route harm at 7B is 0.3 to 0.4 points (low bracket). The observed 7B value is plus 0.104, 95% interval minus 0.009 to plus 0.217. The whole simulated range lies above the upper limit. At 1B, the simulated 0.5 to 0.7 mostly lies inside minus 1.36 to plus 0.67.
- *Fix:* change the result to "1B consistent; 7B lower than simulated (upper limit 0.22 against 0.3 to 0.4)".

**F4 (minor). W8d's S3 is called a "secondary test".**
- *Location:* section 8.1, table row "Whole line cost (a recomputation of W8d's secondary test …)" and the paragraph below it ("W8d's secondary test of P's line cost").
- *Evidence:* W8d_results.md at 743450f says "Questions 1 and 2 are the primary tests S1 and S3", with Holm adjustment over the two (its section 3, "confirmatory"). The note's own section 11 calls them "confirmatory findings".
- *Fix:* say "W8d's confirmatory S3".

**F5 (minor). Section 1 describes T1 as a t test "against a 2-point margin".**
- *Location:* section 1, line 87.
- *Evidence:* the test is of the mean against zero. Recomputing: the mean of 2.892 over a standard error of 1.880 divided by the square root of 6 gives t = 3.77, p = 0.013, which is what the analysis reports. The 2-point margin enters only the "negligible" and "no difference" readings. (The 1B-only note had a looser version of the same wording.)
- *Fix:* "a two-sided one-sample t test of the mean against zero; the 2-point margin governs the 'negligible' and 'no difference' readings".

**F6 (minor). A 1B number was changed without saying so, in a note that says its 1B results are unchanged.**
- *Location:* section 6.1, "PR at 1B: +0.10 points (−0.01 to +0.21)"; header, "kept here unchanged".
- *Evidence:* fc4ae6f had "−0.01 to +0.22" (sections 6.1 and 5). The stored upper limit is 0.21497, so the new value is the correctly rounded one. This is a correction of the old note, not a difference in the analysis. W8e-D2 says "any difference is reported".
- *Other changes I checked:* apart from F2's dropped interpretation (and F7's mention of the dropped "meets settled boxes as options" sentence), the remaining edits to section 6 are labels and line wrapping.
- *Fix:* add one line saying the old note had rounded PR's 1B upper limit to 0.22 and the correct value is 0.21.

**F7 (minor). Other 1B interpretation adopted after the earlier review was dropped without comment.**
- *Location:* section 12, compared with fc4ae6f section 10.
- *Dropped:*
  - that the deployed planner "meets settled boxes as options in most episodes" (57% of retry and 80% of locked-box queries with the line lie on its own deployed path; the earlier review's F1 response);
  - the design's untested account of why live boxes outrank settled ones;
  - that W8's 0.01 to 0.04 settled takes per episode is consistent with the count here;
  - that the settled route does not explain the deployed 1B line cost.
- *Why it matters:* the commission asks that the 1B results be kept as written unless the new analysis differs. Section 12's "rarely chooses a settled box" sits better with the on-path evidence beside it.
- *Fix:* restore these sentences or summarise them, at both sizes. At 7B the with-line on-path shares are 58% for retries and 76% for locked boxes.

**F8 (minor). "Forced takes contribute almost the same" and "T1's whole difference is in first-step threshold takes" are claims about means that hide per-seed spread, and section 12 drops the "descriptive" label.**
- *Location:* section 8.1, "Where T1's difference sits"; section 12, "Where the counterfactual cost arises".
- *Evidence (recomputed from metrics.json attribution):*
  - Per-seed forced contribution, 1B minus 7B: minus 0.30, plus 0.51, minus 1.18, plus 1.07, minus 0.19, plus 0.14. Mean plus 0.01, 95% interval minus 0.80 to plus 0.81.
  - The step-0 threshold difference is plus 2.89 (plus 0.95 to plus 4.82).
  - So the forced share of T1 is not shown to be zero. It could be about a quarter of T1 either way, and in seeds 5 and 6 it is about plus or minus 1.1 points.
- *Fix:* in section 12, add "(descriptive; mean contributions, no test)" and give the forced-difference interval.

**F9 (minor). Explanation L is never evaluated, and "as predicted" for the locked-box fall is generous.**
- *Locations:* sections 9 and 12.
- *What L predicted:* T1 small, the isolated harm similar at both sizes and carried by locked-box takes, which the design's premise said were barely reduced at 7B.
- *What happened:*
  - The locked-box contribution halves, from plus 1.81 to plus 0.86. The per-seed difference is plus 0.95 (plus 0.27 to plus 1.63), about a third of T1.
  - The line's locked-box log-odds effect falls by 1.0 nat (a difference).
  - Locked-box takes fall by 43% in relative terms, against 65% for retries. Their contributions fall by 52% against 63%.
- *So:* L is contradicted. Retries do fall more in absolute terms, but "much less" is not clearly met in relative terms.
- *Fix:* add a sentence in section 12 on L (and on G: PR's 1B 90% interval above zero, see F2). In section 9, say "smaller in absolute terms; in relative terms 43% against 65%".

**F10 (minor). W8e-D2's statement that the 1B smoke would be rerun is contradicted by the run, and the note does not flag this.**
- *Location:* section 2, "Job 7721154"; W8e_runs.md.
- *Evidence:*
  - W8e-D2 says "the 1B gate and smoke are rerun".
  - The log of job 7721154 shows "skip …/lm1B/smoke/P/seed3" and "skip …/smoke/PR/seed3".
  - lm1B/gate.json's smoke criterion re-reads the scoring results stored by job 7717986.
- *What the note gets right:* it describes this correctly, and it flags D2's clock-time inaccuracy.
- *Fix:* add one sentence that D2's "smoke rerun" did not happen, and why (the resume rule skips DONE units at the same commit).

**F11 (trivial). "The plan restored is the frozen design's, unchanged" is not literally true.**
- *Evidence:*
  - The resource settings changed: limit 3 h 45 min against 3 h; stop 200 min against 160; reservation 3.75 GPU-hours.
  - The design's approval cap was 3.0 GPU-hours. W8e-D1 and W8e-D2 reserved 4.92 between them.
  - 1.21 GPU-hours were used.
- *Fix:* say "unchanged in code, tests, gates and readings; job limit, stop time and reservation as set by W8e-D2", and state the reserved total against the approved 3.0.

**F12 (trivial). Small numeric and wording slips.**
- Section 7.1, "in 11.4%": the mean is 0.11349, which the report prints as 0.113. Use 11.3%.
- Section 5, "within 0.04 points of it at 1B": the largest seed is 0.043.
- Section 5, "about half of the 3.7 to 5.2": 1.88 is 0.51 and 0.36 of those. Say "about a third to a half".
- Section 7.4, PR at 7B "not at all at the decision point": the shares move by 0.001 to 0.002. Say "barely".
- Section 2, "not by the 1B results": this is a statement of motive that cannot be checked. Say "W8e-D2 gives the corrected cost estimate as the reason".
- Section 3: the per-size isolated harms in the headline are not labelled "exploratory (pre-specified)" there. Section 6 does label them.
- "Realised success" is never defined.
- Section 8.2 omits the analysis's "all kinds" estimates. Mean with the line: plus 0.064 (plus 0.027 to plus 0.101). Share beating the best live box, with the line: plus 0.107 (plus 0.037 to plus 0.177); without the line: minus 0.008 (minus 0.017 to plus 0.002). Share off the deployed path: plus 0.009.
- Section 7.5 omits 7B PR's deployed count without the line: about 0.001 per episode, all locked-box takes.
- Section 1, "Four conditions qualify the wording but never the reading": this copies the design, but a failed precondition does change the reading to "not interpretable" (design section 7 and the code).
- Section 13 and W8e_runs.md link review_W8e_results_7B_2026-12-13.md, which does not exist yet. Make sure this review is saved there.

---

**Checked and found correct**

*T1 and conditions.* Section 5 and the headline match metrics.json exactly, and the reading is verbatim:
- estimate 2.892, 95% interval 0.919 to 4.865, 90% interval 1.346 to 4.439;
- t = 3.77, p = 0.0130, sign-flip p = 0.0625;
- seed-level SD 1.880, d_z = 1.54;
- per-seed values minus 0.54, 2.43, 3.09, 3.87, 3.54, 4.95.

The conditions are evaluated as the design and the code specify: precondition 4.91 (3.37 to 6.45); regret contrast 2.90 (0.93 to 4.88); without-the-line 0.013 (90% interval minus 0.004 to plus 0.029); PR at 1B 0.10 (minus 0.006 to plus 0.215); difference-in-differences 2.38 (0.12 to 4.63) on seeds 3 to 7. The outcome-table row and the "not negligible" call (90% interval not inside plus or minus 2) are correct.

*Per-size and cross-size quantities.*
- Every 7B per-size reading, value and interval in sections 3 and 7.1 to 7.5 matches metrics.json: isolated, deployed, line cost, regrets, counts, decision changes, cap, P minus PR, and the deployed bounds (0.669 and 0.217, both below 1).
- Every row of the section 8.1 and 8.2 tables matches.
- The attribution (1B and 7B) matches, including every per-seed step-0 value and seed 5's 1.41 forced.

*Tables and post hoc checks.*
- The section 4 table, all 24 rows, matches metrics.json, check.json and run_meta.json except for the Unicode minus sign. So do the scoring-check and KL ranges at both sizes and the gate contents (1B gate rewritten 10:35:03; 7B gate 10:39:59; smoke rows 246 and 182; medians 0.030 and 0.026).
- The modified readouts script reproduces the committed script's 1B output exactly; I diffed the outputs on both metrics files. Its 7B output matches every "aggregated for this note" 7B number and both 7B post hoc checks (neutral-higher shares 0.6% to 9.7% for retries and 19% to 53% for locked boxes; 7B cap split 0.12 and 0.06).
- The 7B PR seed 3 post hoc check reproduces: 20 differing episodes, equal expected success, 13 with one and 7 with two non-avoidable settled takes. Seeds 4 and 8 show the same pattern (15 and 23 episodes).
- *Robustness check I ran (post hoc):* I restricted the 1B-minus-7B log-odds readouts to settled keys that both sizes answered under both lines. The 8.2 pattern holds:
  - retry baseline plus 2.04 (1.04 to 3.04);
  - retry line effect minus 0.91 (minus 1.51 to minus 0.30);
  - locked line effect plus 0.84 (0.13 to 1.55);
  - locked baseline minus 0.15 (minus 0.36 to plus 0.06);
  - no neutral-line prediction sits at the 1e-6 clamp.

*Reproduction, decision timing and run timing.*
- The 1B reproduction claim holds. All 12 1B per-model entries, every 1B per-size aggregate, both 1B P-minus-PR contrasts, the 1B deployed bound and the 1B attribution are identical between analysis_job7717986_1Bonly and analysis.
- SHA-256 values match (809e4ac2…, a1f40d8d…, 86c5bfd6…, 73f62cca…).
- Decision timing: fc4ae6f 05:02:22, c170123 05:47:13, submission 05:47:27, 7B gate start 10:35, first 7B model done about 10:44. W8d's resume job 7717985 started at 09:03:47, after D2, so its faster timings were not available when D2 was decided. This supports "on the information available then".
- Timing statement:
  - W8d job 7711190 ran its units in 1,119 to 1,224 s on 017-30-0, and job 7717985 in 356 to 393 s on 017-16-0, both at commit 9c6fb54 on an H200.
  - W8e's 7B models took 222 to 230 s (about 31,800 to 32,900 queries) and its 1B models 60 to 68 s, a ratio of about 3.3 to 3.8.
  - Job 7721154 ran 55:09 (0.92 GPU-hours) on 017-9-0; the total of 1.21 GPU-hours is right.
- W8d is cited descriptively, with its S1, S3 and mediator numbers quoted correctly. W8e's line-cost per-seed values are within 0.10 points of W8d's (largest difference: 1B P seed 3, 5.84 against 5.94).

*Style and labels.* There is no LaTeX or math symbol in any bullet or table. The scale qualifier is in the first lines. "Not determined" readings are kept, and 7B PR's line cost is kept as "negligible".

*Not verifiable here:* the ICE clone being clean (no dirty flag in job_meta), and the order in which the coordinator actually performed the reproduction check.

**Scratch scripts** (all in /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/):
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/run_old.py (runs the committed readouts script, saved as readouts_old.py)
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/dump_own.py
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/table.py
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/repro.py
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/attr.py
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/pr3.py
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/common_keys.py

Outputs:
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/readouts_new.txt
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/readouts_old_on_old.txt
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/readouts_old_on_new.txt
- /private/tmp/claude-501/s/713173697456/scratchpad/w8e7b_review/table_out.txt

---

## Responses

| Finding | Response |
|---|---|
| F1 | Adopted. Section 11 now uses the design's wording ("the line's effect on settled predictions costs less with the 7B checkpoint"), quotes T1's reading from "seeds disagree in sign", and states that W8d's lower settled-take optimism is a descriptive mediator not shown to make T1 positive, noting the larger retry line effect at 7B. Section 12 quotes the full reading and the design's sentence, and W8d's S3 is written "no difference" wherever paraphrased. |
| F2 | Adopted. Section 5 has a paragraph saying both halves of the replayed-action control are near their thresholds (PR at 1B: 95% lower limit −0.006, 90% interval +0.02 to +0.19; cross-size contrast: lower limit +0.12, five seeds, seeds disagreeing). Section 6.1 restores PR's 90% interval and "about 2% of P's"; section 12 ("The control") says the cost is largely not shared and repeats the narrow margins, and adds that the exact sign-flip check (0.0625, the smallest possible with one of six seeds negative) does not reach 0.05. |
| F3 | Adopted: "1B consistent; 7B lower than simulated: +0.1, 95% upper limit 0.22, below the simulated 0.3 to 0.4". |
| F4 | Adopted: "W8d's confirmatory S3" in the table and the paragraph. |
| F5 | Adopted: the test is of the mean against zero; the margin governs the "negligible" and "no difference" readings. |
| F6 | Adopted: section 6.1 says the 1B-only note printed +0.22, the stored value is 0.215, so +0.21 is the correct rounding, and the analysis did not change. |
| F7 | Adopted. Section 12 restores, at both sizes, that the deployed planner meets settled boxes as options (on-path shares 57% and 80% at 1B, 58% and 76% at 7B) but rarely chooses them; the design's untested account of why; W8's 0.01 to 0.04 settled takes per episode as consistent; and that the settled route does not explain the deployed line cost (+5.2 at 1B, +4.4 at 7B). |
| F8 | Adopted. Section 8.1 gives the step-0 threshold difference with its per-seed interval (+0.95 to +4.82), the per-seed forced differences and their interval (−0.80 to +0.81), and the kind contributions' falls with intervals; section 12's paragraph is labelled "descriptive; mean contributions, no test" and states that a forced share of up to about a quarter of T1 is not excluded. |
| F9 | Adopted. Section 12 has a paragraph on the design's explanations: L contradicted (locked-box contribution roughly halves, per-seed fall +0.95, +0.27 to +1.63; locked-box line effect falls by about 1 nat); N's prediction of no isolated harm contradicted; R against Rg split by kind; G not supported as an account of T1, with PR's 1B 90% interval just above zero noted. Section 9 says the locked-box fall is smaller in absolute terms, while in relative terms the falls are 43% and 65%, so "much less" holds only in absolute terms. |
| F10 | Adopted in section 2 and in `W8e_runs.md`: W8e-D2 said the 1B smoke would be rerun; it was not, because the frozen resume rule skips units done at the same commit, and the gate's smoke criterion re-checked the stored units. |
| F11 | Adopted. Section 2 says the plan is unchanged in code, tests, gates and readings, with the job limit, stop time and reservation set by W8e-D2; section 2's ledger paragraph and `W8e_runs.md` state the 3.0 GPU-hour approval cap, the 4.92 reserved under the two deviations by the owner's decisions, and the 1.21 used. |
| F12 | Adopted: 11.3%; 0.043; "about a third to a half"; "barely at the decision point"; "W8e-D2 gives that estimate as its reason"; the headline labels the per-size harms and counts as exploratory (pre-specified) and the bound as the secondary question; realised success defined at first use (section 6.1); section 8.2 gives the all-kinds estimates; section 7.5 gives 7B PR's deployed count without the line; section 1 notes that a failed precondition changes the reading to "not interpretable"; this file is saved at the linked path. |

The reviewer's post hoc robustness check (log-odds contrasts restricted to keys both sizes answered under both lines)
supports the pattern in section 8.2; it is not added to the note, which reports the pre-specified readouts.
