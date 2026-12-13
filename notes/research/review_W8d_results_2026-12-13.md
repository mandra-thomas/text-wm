# Review of the W8d results note (2026-12-13), verbatim, with responses

One independent adversarial review of `W8d_results.md` and the new "Job records" section of `W8d_runs.md`, by a fresh
agent given the files (design, deviations, run record, proposal summary, `W8d_analysis/metrics.json` and report, the
analysis code, W8c's design, results and metrics) and the requirements, but not the author's conclusions. The review is
reproduced verbatim below, followed by the author's response to each finding.

---

# Adversarial review of `notes/research/W8d_results.md` and the new "Job records" section of `W8d_runs.md` (branch research/W8d, review date 2026-12-13)

## What I did

I read the frozen design (`W8d_design.md`), deviation W8d-D1, the run record, the proposal summary, the automatic report and `metrics.json`, the analysis code (`wf/research/w8d/analysis.py`, and `wf/research/w8c/analysis.py` for `test`, `reading` and `_reading`), and W8c's results and `metrics.json`.

I recomputed the following from the per-seed values in `metrics.json` with scipy, using two-sided one-sample t tests, t-based 90% and 95% intervals, exact sign-flip p-values and Holm:

- S1 and S3, which are the two primary (confirmatory) tests;
- the S1 attribution gap, the S3 size gap without the line, the regret contrast and the 1B precondition;
- S2, the realised-success contrast, V1, V2 and V3, the threshold planner on the paired configuration, and the per-arm rows.

I also checked these against outside records:

- The 1B threshold units on W8's configuration against W8c's `metrics.json`.
- The timing, software, node, batch-size, query-count, calibration-map and `base_id` statements against the archived unit metadata (`text-wm-runs-archive/research_2026-12/W8d/run1/lm/*/seed*/*/run_meta.json`, `lm/job_meta_*.json`) and the two planner logs.
- W8c's per-seed settled-take figures against W8c's archived unit files.

I opened neither `analysis_7711190/`, the partial analysis from the first planner job, nor any other blinded material.

**What checks out:**

- **Primary tests.** Every number for S1 and S3 reproduces exactly:
  - S1 is +4.542 points. Its 95% interval is 4.025 to 5.060, its 90% interval 4.137 to 4.948, p is 3.17e-6, the Holm-adjusted p is 6.3e-6 and the sign-flip p is 0.031.
  - S3 is +0.812. Its 95% interval is −0.383 to 2.007, its 90% interval −0.125 to 1.749, p is 0.141, the Holm-adjusted p is 0.141 and the sign-flip p is 0.156.
  - The Holm sequence (S1 judged at half of 0.05, then S3 at 0.05) is correct.
- **Conditions.** All reproduce: the S1 gap without the line (+0.107, 90% interval −0.176 to 0.389), the S3 size gap without the line (+1.174, 90% interval 0.846 to 1.502), the regret contrast (+1.986, 95% interval 1.117 to 2.854) and the 1B precondition (+5.204, 95% interval 4.177 to 6.230).
- **Secondaries and tables.** Every secondary row, the per-seed table, the per-arm table, the mediator table, the settled-route-by-kind figures, the probe-layer figures and the descriptive ratio match `metrics.json` to the printed precision.
- **Line-cost identity.** The identity "line cost equals regret with the line minus regret without it" holds exactly in every unit.
- **1B units.** The 1B threshold units on W8's configuration are bit-identical to W8c's `metrics.json`, seeds 3 to 8, both arms.
- **Owner/coordinator requirement 7 (timing).** It is present and correct:
  - first planner job units took 1,118.9 to 1,223.6 s; resumed job units 356.4 to 392.9 s;
  - same commit 9c6fb54, not dirty; torch 2.14.1+cu126, transformers 5.23.0, peft 0.22.0; batch 384; H200 with driver 615.71.09;
  - nodes atl1-1-03-017-30-0 and atl1-1-03-017-16-0.
- **Requirement 8 (`base_id`).** It is present and correct. Every unit's `run_meta.json` has `base_id: allenai/OLMo-2-0425-1B`, but its `base` is the `OLMo-2-1124-7B` snapshot 7df9a825; `metrics.json["bases"]` agrees.
- **W8c figures quoted in the note.** W8c's +7.0 (11 seeds, median +5.8) and 0.118 settled-failing takes per episode are correct. The per-seed values (seed 12 at 1.088, seed 9 at 0.179, seeds 3 to 8 averaging 0.0198) are also correct, but they come from W8c's archived unit files, not from W8c's `metrics.json`.

## Findings

**1. Blocking: the "no difference" readings for the first-action take share are vacuous, and the note builds a confirmed prediction and its U-versus-G adjudication on them.**

- **Quotes:** table row "First planner action a take, with the line, P, 1B minus 7B (share of episodes) | … | −0.06 to +0.05 | seeds disagree in sign; no difference". Also "Prefix with a look that found nothing: P's first action a take with the line … | −0.08 to +0.08 | … no difference". Section 5: "−0.005, no difference (confirmed)". Section 6: "the first-action take share is equal" and "7B does not take first less often".
- **What is wrong:** the analysis applies `MARGIN = 2.0`, defined in points of expected success, to a share stored as a fraction between 0 and 1. In `analysis.py`, `unadjusted()` is called on the `first_take_with` pairs. Any 90% interval on a fraction lies inside ±2, so these rows can only ever read "difference" or "no difference"; "not determined" is impossible. Read as 2 percentage points (the only meaningful reading of "the same margin" for a share), the intervals do not fit inside the margin:
  - overall share: 90% interval −5.6 to +4.7 points, 95% interval −7.0 to +6.1;
  - empty-look stratum: 90% interval −8.0 to +7.5 points;
  - both would read *not determined*.
- **Consequences in the note:**
  - It cannot say the share is "equal" or that 7B "does not take first less often". G predicts a positive 1B-minus-7B value, and up to about 6 points is not excluded.
  - It cannot mark U's "about 0" prediction "confirmed".
- **Evidence:** `metrics.json["secondary"]["named"]["First planner action a take, with the line, P, 1B minus 7B"]` gives ci90 [−0.0561, 0.0465] and ci95 [−0.0703, 0.0606]. The empty-look version gives ci90 [−0.0803, 0.0751]. `analysis.py` line 33 and `unadjusted()` show where the margin is applied.
- **Fix:**
  - State the unit mismatch.
  - Report both intervals in percentage points.
  - Give the readings at a 2-percentage-point margin (*not determined*), keeping the automatic reading beside them labelled as a units artefact.
  - Change the prediction verdict to "consistent with about 0 but not established (not determined at a 2-point margin)".
  - Remove "equal" and "does not take first less often" from sections 4 and 6.
  - Log the units problem as an analysis issue in the deviations file or the run record. No code change is needed after the fact; the issue just has to be recorded.

**2. Blocking: the note misstates the frozen predictions about the regret contrast, and it reads a non-significant S3 as zero.**

- **Quote (section 6):** "One result none of the explanations predicted: the regret contrast is positive (+2.0) not through the line but mostly through the 7B models' smaller cost without the line (+1.2)."
- **First problem, the predictions:** design section 5 has G predicting a *positive* regret contrast and Sd a *small positive* one. Only U predicted "about 0" (H predicted negative). So "none of the explanations predicted" a positive regret contrast is false. What none of them anticipated is a positive regret contrast without a demonstrated line-cost reduction.
- **Second problem, "not through the line":** this treats S3 (+0.8; 90% interval −0.1 to +1.7; 95% interval −0.4 to +2.0) as zero, which requirement 2 forbids. The line component may be anywhere up to about 1.7 to 2.0 points.
- **Evidence:** the explanation table in design section 5 (regret column: U "about 0", G "positive", Sd "small positive", H "negative"); `metrics.json["primary"]["S3"]`.
- **Fix:** say that the positive regret contrast contradicts U's prediction and matches the sign G and Sd predicted. G and Sd expected it to come with a line-cost reduction, which S3 does not show. By the identity, the contrast equals S3 plus the size gap without the line: +0.8 (not shown to differ from zero) plus +1.2. The line's share of it is not determined.

**3. Should fix: the three-fifths decomposition and "mostly because" are unlabelled post hoc arithmetic and are unstable across seeds.**

- **Quotes:** section 4 heading "Regret: P's cost with the line is lower at 7B, mostly because the 7B models are better without the line." Also "About three-fifths of the lower cost with the line at 7B comes from the 7B models being closer to the oracle without the line." Section 7: "mostly because the 7B models are closer to it without the line too."
- **What is wrong:** the identity is in the design, but the share is not pre-specified. It is a ratio of means (1.174 divided by 1.986, about 0.59). Per seed, the share runs 0.30, 0.94, 0.86, 0.24, 1.43 and 0.58, so in seeds 3 and 6 the without-the-line gap is under a third of the contrast. Because S3's interval spans −0.4 to +2.0, the share is compatible with anything from about 0 to more than 100%.
- **Evidence:** per-seed `regret_contrast` and `size_gap_without_line` values in `metrics.json["primary"]["S3"]`.
- **Fix:**
  - Label the decomposition "post hoc, descriptive".
  - Keep the exact identity and its two terms.
  - Drop "mostly because" and "three-fifths", or give the per-seed range and say the split is not determined.

**4. Should fix: the note claims equality from non-significant mediator differences (requirement 2).**

- **Quotes:**
  - Section 4: "Their optimism about open takes, the route that carries this planner's harm, is not reduced (about +0.37 against +0.38 in probability, …)".
  - Section 6: "the mediators show that open-take optimism at the planner's first decision is not reduced while settled-take optimism is".
  - Section 7: "the 7B models are as optimistic as the 1B models about open takes".
- **What is wrong:** these are unadjusted descriptive secondaries with no margin and no reading. The open-take error difference is +0.019 (95% interval −0.013 to +0.050). The wrong-crossing share difference is +0.038 (95% interval −0.027 to +0.103), so 7B could be up to about 10 points lower on crossings.
- **Fix:** use "not shown to be reduced (unadjusted; the interval allows a reduction of up to 0.05 in probability and 10 points in crossings)". Remove "as optimistic as".

**5. Should fix: one sentence attributes the S3 null to settled-retry reading, which the design says is not tested.**

- **Quote (section 7):** "The 7B models' better reading of settled retries, which B7Bt found at the probe level and which also shows at the planner's first decision here, does not protect this planner by 2 points or more."
- **What is wrong:** the design's meaning for this cell is "The settled-outcome reduction found by B7Bt has no material route in this planner and is not tested here". Its expected-result wording refers to "better reading of evidence", not to retries. The note's own "Not shown" list then says the literal question "is not tested here", so the two sentences conflict.
- **Fix:** follow the design's wording: "the 7B models' differences, including their better reading of settled retries, do not reduce this planner's line cost by 2 points or more; whether reducing settled-retry distortion reduces harm is not tested here."

**6. Should fix: section 6 says U fits "every primary-level signature" without mentioning that U's regret prediction failed.**

- **Quote:** "The results fit U on every primary-level signature: S1 is +4.5 and attributable, S3 is no difference, the first-action take share is equal, and the mediators show …".
- **What is wrong:**
  - U predicted the regret contrast "about 0", and it is a difference (+2.0, not negligible).
  - The first-action share and the mediators are secondaries, not primary-level, and finding 1 applies to the first of them.
  - U also predicted "wrong crossings about equal", which is not established (finding 4).
  - The summaries of Sd and H leave out their regret predictions ("small positive" and "negative").
- **Fix:**
  - Say U fits both primaries.
  - State that U's regret prediction failed.
  - Mark the first-decision signatures as not determined.
  - Give every explanation's full prediction row from the design.

**7. Should fix: unadjusted, post hoc inference on a condition is not labelled.**

- **Quote:** "The gap is nonetheless consistently positive: all six seeds are positive (from +0.7 to +1.8) and its 95% interval (+0.8 to +1.6) excludes zero."
- **What is wrong:** the frozen condition asks only whether the 90% interval is inside ±2. The significance statement is extra and post hoc. Read by the study's general rules, the gap would be "difference (positive, within the margin: negligible)", not "no difference". The automatic text "the sizes do not differ without the line" is wording specific to the condition.
- **Fix:**
  - Keep the frozen condition sentence verbatim.
  - Label the seed signs and the 95% interval "post hoc, unadjusted".
  - Note that by the general reading rules this gap would be a negligible difference.

**8. Should fix: the interval behind "a reduction of up to about 1.7 points is not excluded" is unstated, and the 95% interval reaches past 2.**

- **Quote:** "the upper end of the 90% interval, +1.7, is in that range, so a reduction of up to about 1.7 points is not excluded". Section 7 repeats it.
- **What is wrong:** the bound 1.75 is from the 90% interval, which amounts to a one-sided 5% test. S3's 95% interval upper end is 2.007, so at the two-sided 95% level a 2-point reduction is not excluded. The "Readings at the edge" caveat lists S2 and the regret contrast but not S3.
- **Fix:** write "(90% interval; the 95% interval reaches +2.0)" and add S3 to the edge caveat.

**9. Should fix: the archive statements are out of date, in both the note and the run record.**

- **Quotes:**
  - Note section 8: "at the time of writing that archive did not yet contain `lm/` or `analysis/`".
  - Run record: "These still need to be copied off ICE."
- **What is wrong:** `text-wm-runs-archive/research_2026-12/VERIFY_W8d_2026-12-13_1040.txt` reads "2026-12-13 10:49 EST W8d: 1225 of 1225 files identical to ICE by SHA-256". The archive now holds:
  - `run1/lm/`, `analysis/`, `analysis_7711190/`, `analysis_7717985/`, `gate.json` and `smoke/`;
  - both planner logs.
  The note's file time is 10:48:29, so it was written while the copy was being verified. I checked that the archived `analysis/metrics.json` and `W8d_report.md` match the committed copies' SHA-256.
- **Fix:** update both files to cite the 10:49 verification (manifest `MANIFEST_W8d_2026-12-13_1040.sha256`) and drop "still need to be copied".

**10. Should fix: the question as stated leaves out the design's third sub-question.**

- **Quote:** "W8d therefore asks: (1) … and (2) …".
- **What is wrong:** design section 1 has a third part: "does the probe-level absence of improvement on uncertain outcomes carry over to the planner's own histories?" The mediators answer it, but the answer is never stated as such, and it has to be worded as in finding 4.
- **Fix:**
  - Add the third sub-question.
  - Answer it explicitly: descriptive and unadjusted. Settled-take optimism is lower at 7B (interval excludes zero). Open-take optimism and wrong crossings are not shown to differ.

**11. Should fix: the claim that PR's calibration maps are "close to the identity" rests on the most favourable seed and on a source outside `metrics.json`.**

- **Quote:** "PR's fitted maps are close to the identity (for example, slope 0.91 and intercept 0.02 for 7B PR seed 3)".
- **What is wrong:** the slopes and intercepts are not in `metrics.json`; they come from `run_meta.json`, which conflicts with the rule that every number traces to `metrics.json`. Across the 7B PR seeds the maps are:
  - seed 3: slope 0.91, intercept +0.02
  - seed 4: slope 0.80, intercept −0.39
  - seed 5: slope 1.12, intercept +0.33
  - seed 6: slope 1.03, intercept +0.03
  - seed 7: slope 0.92, intercept −0.12
  - seed 8: slope 0.93, intercept −0.19

  Seed 3 is the closest to the identity. The explanation is also post hoc. The calibrated PR pass rescored almost nothing (0.4 to 1.0 s, against 138 to 180 s for P), which is consistent with identical decisions, but the note does not establish why.
- **Fix:**
  - Report "0.0 in every seed" as the finding.
  - Either give the full range of maps, citing `run_meta.json`, or drop the explanation; in either case label it post hoc.

**12. Should fix: numbers with sources outside `metrics.json` are not cited.**

- **Affected numbers:**
  - the timing values (1,119 to 1,224 s; 356 to 393 s; 538 to 544 s);
  - the software versions, batch size and nodes;
  - the query counts;
  - the calibration map in finding 11;
  - W8c's per-seed values "seeds 12 and 9, at 1.09 and 0.18".
- **What is wrong:** all are correct (I verified them), but they come from archived `run_meta.json`, `job_meta_*.json` and W8c's unit files, not from either `metrics.json`. Separately, "recomputed by hand from the per-seed values in `metrics.json`" overstates the scope: `metrics.json["per_seed"]` holds only the line cost, the costs with and without the line, the realised line cost and the decision-change share. The calibrated, first-action and stratum secondaries can only be rebuilt from the `values` lists under `["secondary"]`.
- **Fix:** add a source line for each such group, and reword the recomputation claim to match what was actually recomputed.

**13. Minor: the exposure minima are rounded up while worded "at least".**

- **Quote:** "at least 88% … at least 25% … at least 73% and 9%".
- **Evidence:** `metrics.json["gate"]["criteria"]` gives availability minima of 0.875 (W8's configuration) and 0.728 (paired). Consequence minima are 0.249 (W8's configuration), 0.088 (value-of-information planner, paired) and 0.092 (threshold planner, paired).
- **Fix:** write 87.5%, 24.9%, 72.8% and 8.8%.

**14. Minor: two numbers in the timing paragraph are slightly off.**

- **Quote 1:** "21,400 to 21,700 without". The P units without the line scored 21,390 to 21,588 queries, so the range should read 21,400 to 21,600.
- **Quote 2:** "the resume's units fall at the top of that range". The slowest unit took 392.9 s, above the 392 s ceiling. Better: "in the upper half of the range, the slowest just above it".

**15. Minor: the first "Shown" bullet mixes two quantities and rounds PR's cost to nothing.**

- **Quote:** "the threshold planner still pays about 4.5 points … for showing the task line to models trained on the privileged player's data, and nothing for models trained on the same actions replayed".
- **What is wrong:** P's own line cost at 7B is +4.4; +4.5 is P minus PR. PR's cost is −0.2, which reads as a negligible negative difference: the line slightly helps.
- **Fix:** "+4.4 for P and −0.2 for PR (a negligible difference); the difference, +4.5, …".

**16. Minor: "about half" is used where one of the two ratios is about a third.**

- **Quote:** "about half the 1B models' (predicted success 0.10 against 0.22, and 7% against 19% …)".
- **What is wrong:** 7% against 19% is about a third.
- **Fix:** say "about half the predicted success and about a third of the crossings".

**17. Minor: the caveat on reading a 1-point reduction overstates how even the chances are.**

- **Quote:** "At these spreads the design's simulation gives a true 1-point reduction roughly even chances of reading 'difference', 'no difference' or 'not determined'."
- **What is wrong:** at the realised spread of 1.14, interpolating the design's table gives about 0.43, 0.37 and 0.20.
- **Fix:** quote the design's wording ("similar chances") or give these interpolated values.

**18. Minor: the V3 sentence gives the wrong reason for "not determined".**

- **Quote:** "is not determined: two seeds are negative."
- **What is wrong:** the reading is "not determined" because p is 0.09 and the 90% interval (+0.07 to +3.53) is not inside ±2, not because two seeds are negative.
- **Fix:** give the interval as the reason and mention the sign disagreement separately.

**19. Minor: the regret verdict in the predictions table is too soft.**

- **Quote:** "+2.0, difference (positive), not negligible (not confirmed)".
- **What is wrong:** the outcome contradicts the "no difference" prediction, and section 4 itself says "this prediction failed".
- **Fix:** write "(contradicted)".

**20. Minor: the confounds paragraph leaves out two details from design section 4.**

- **What is missing:** the checkpoint release dates (the 1B base, April 2025, is newer than the 7B base, November 2024), and the fact that a learning rate of 3e-4 also passed calibration at 7B.
- **Fix:** add both; one clause each.

**21. Minor: clarity for a reader without the code names (requirement 5).**

- **Undefined names:** B2, B7Bt, W8, W8b, W8c, W8e/W8e-D1, DR, DR2, FAM, LoRA and R3 are never defined.
- **Forward references:** U, Sd and G appear in section 3 ("U; Sd and a weak G are also compatible") before section 6 defines them.
- **Fix:**
  - Add a short glossary paragraph in section 1, for example: "B2: the study that trained the 1B models", "B7Bt: the 7B training-recipe study".
  - Point section 3 forward to section 6 for U, Sd and G.

**22. Minor: formatting (requirement 6).**

- **What is wrong:** the math symbol "±2" appears in a table cell (predictions table, S3 row: "within ±2 points") and inside bullets (section 3, the "Cost without the line" bullet). Everything else is fine: no LaTeX sits in bullets or tables, and the display equations are correctly placed.
- **Fix:** write "within plus or minus 2 points" in cells and bullets.

**23. Minor: one pre-specified mediator is left out of the note.**

- **What is missing:** design section 6 lists "open log-odds error" among the first-decision mediators. The note's mediator table does not include it. It is in the report's layer table: 1.88 for 1B P against 1.76 for 7B P with the line.
- **Fix:** add a row, or a sentence pointing to the report.

**24. Minor: borderline negative-control result.**

- **Quote:** "The one non-negligible PR result is 1B PR under the value-of-information planner … −1.2 points (95% interval −2.4 to −0.0)".
- **What is wrong:** p is 0.0497, unadjusted, among about 25 unadjusted secondary readings.
- **Fix:** say it is borderline and unadjusted.

**25. Minor, run record ("Job records" and the W8d-D1 entry): two timestamps need a note.**

- **Owner's decision:** "Owner's decision at about 00:25 EST on 12-13". Job 7711190 reached its 145-minute stop at about 00:55 and ended at 00:57:59, so the decision came about 30 minutes before the stop it responds to. Fix: state that it was taken while the job was still running, on the projected outcome.
- **Approval versus submission:** the record says approval at 18:40 EST, but `sacct` shows the chain submitted at 18:39:04. Fix: reconcile, for example "approved about 18:38 to 18:40".

**26. Minor: GPU use is not related to the cap.**

- **Quote:** "GPU use: 6.02 GPU-hours … The design's request was 4.92; the resume was funded under W8d-D1."
- **What is missing:** 6.02 GPU-hours exceeds the owner's 5 GPU-hour planning reserve, which the owner authorised through D1. Also, 10.17 GPU-hours were reserved (4.92 plus 5.25), and the record does not say whether the unused 4.15 was released in the ledger. That release is not verifiable from the files.
- **Fix:** state the total against the cap, and record the release.

**27. Minor: one statement is unverifiable from the files.**

- **Quote:** the claim that the partial analysis `run1/analysis_7711190/` "was not opened, neither by the coordinator nor for this note".
- **What is wrong:** it cannot be checked from the files. The record also changed after D1, which said the partial analysis "will be overwritten"; it was in fact kept.
- **Fix:** attribute the statement to the coordinator.

## Overall verdict

Every number in the note is right. The primary tests, Holm adjustment, intervals, frozen readings, S1 attribution condition, S3 conditions and 1B precondition all reproduce exactly from `metrics.json`. The design's wording for the S1 "Positive, attributable" cell and the S3 "No difference" cell is quoted verbatim. The two statements the owner and coordinator required, on the timing and on `base_id`, are present, and I verified them against the archived unit metadata. The 7B-versus-1B framing as two checkpoints with their own recipes is consistent throughout.

The note should not be accepted as is, for two blocking problems:

1. **First-action take share (finding 1).** Its "no difference" readings rest on a 2-point margin applied to a 0-to-1 share, which makes them vacuous. The note uses them to mark a prediction "confirmed" and to call the 1B and 7B shares "equal".
2. **Interpretation of the regret contrast (finding 2).** The note says no explanation predicted a positive regret contrast, which misreports the design (G and Sd did), and its "not through the line" reads a non-significant S3 as zero.

Several should-fix items share one pattern: claims of equality or attribution go beyond what the intervals support (findings 3 to 8). Others are unlabelled post hoc material (findings 7, 11 and 12) and out-of-date archive statements (finding 9). Once these are fixed, the headline reading stands as written:

- **S1:** a difference, attributable.
- **S3:** no difference at the 2-point margin.
- **Regret contrast:** contradicts the prediction.
- **Value-of-information planner (V3):** not determined.

---

## Responses (author, 2026-12-13)

Every finding was accepted. No primary reading changed. The analysis code was not changed.

| Finding | Response |
|---|---|
| 1 (blocking) | Accepted and confirmed in the code: `unadjusted()` applies `MARGIN = 2.0` (points of expected success) to `first_take_with`, a 0-to-1 share. This is a departure of the analysis from the design's "same margin" for two secondary readings. The note now states the issue at the top, gives both rows in percentage points, gives the automatic reading labelled a units artefact and beside it the reading at 2 percentage points (*not determined* for both), changes the prediction verdict to "consistent with about 0 but not established", and removes "equal" and "does not take first less often". Recorded in `W8d_runs.md` as an analysis issue found after the results were read; the code was not patched, and the issue was reported to the coordinator. |
| 2 (blocking) | Accepted. Section 6 now gives every explanation's full prediction row, says the positive regret contrast contradicts U and has the sign G and Sd predicted, and that both expected it with a line-cost reduction S3 does not show. "Not through the line" is removed; the split between the two terms is "not determined". |
| 3 | Accepted. "Mostly because" and "three-fifths" removed everywhere; the decomposition is labelled post hoc, the per-seed share range (0.24 to 1.43) is given, and the split is stated as not determined. The identity is kept. |
| 4 | Accepted. Open-take optimism and wrong crossings are now "not shown to be reduced", with the reductions the intervals allow; "as optimistic as" removed. |
| 5 | Accepted with the reviewer's wording. |
| 6 | Accepted: "U fits both primaries"; U's regret prediction stated as failed; first-decision signatures marked not determined; full prediction rows given. |
| 7 | Accepted. The frozen condition sentence is kept; the seed signs and 95% interval are a separate post hoc, unadjusted paragraph, which notes that by the general rules the gap would be a negligible difference. |
| 8 | Accepted. Both bounds given (90% to +1.7, 95% to +2.0); S3 added to the edge caveat; the "Shown" bullet now says a reduction of up to about 2 points is not excluded. |
| 9 | Accepted. Both files cite `VERIFY_W8d_2026-12-13_1040.txt` (1,225 of 1,225 files at 10:49) and the manifest; the archived analysis was re-hashed and matches the committed copy. |
| 10 | Accepted. The third question is stated in section 1 and answered, descriptively and unadjusted, in the mediator paragraph of section 4. |
| 11 | Accepted. The finding is "0.0 in every seed"; the full ranges of the PR and P maps and the calibrated-pass times (re-read from `run_meta.json`; P's range is 49 to 180 s, since the resume's P units were faster) are given in a parenthesis labelled post hoc, without an explanation of why the decisions do not change. |
| 12 | Accepted. The recomputation claim now says what was recomputed from `per_seed` and what was checked against the stored `values`; sources outside `metrics.json` are named at the top and at the timing paragraph, the calibration maps and W8c's per-seed values. |
| 13 | Accepted: 87.5%, 24.9%, 72.8%, 8.8%. |
| 14 | Accepted: 21,400 to 21,600; "upper half of that range, the slowest (393 s) just above it". |
| 15 | Accepted with the reviewer's wording. |
| 16 | Accepted. |
| 17 | Accepted. The caveat gives the design's table values at spreads 1.0 and 1.4 and says the realised spread lies between them, rather than interpolating. |
| 18 | Accepted. |
| 19 | Accepted: "contradicted". |
| 20 | Accepted. |
| 21 | Accepted. A "Names used below" paragraph opens section 1; section 3 points forward to section 6 for U, Sd and G. The status paragraph says DR, DR2 and FAM are earlier studies; R3 is self-describing in its row. |
| 22 | Accepted for tables and bullets; "±" remains only in ordinary paragraphs, where the formatting rule allows it. |
| 23 | Accepted: a row with the open log-odds error (1.88 against 1.76 nats), marked as from the report's layer table and not tested. |
| 24 | Accepted. |
| 25 | Accepted. The run record now says the owner's decision was taken while 7711190 was still running, on its projected outcome, and notes the submission time (18:39:04) beside the recorded approval time. The earlier approval entry is left unchanged. |
| 26 | Accepted in part. The note and run record now state the total against W8d's cap of 9.75 after the owner's decision (the coordinator's log) and that releasing the resume's unused reservation is the coordinator's ledger action. The ledger figures are the coordinator's, not checked here. |
| 27 | Accepted: attributed to the coordinator; the run record notes that D1 expected the partial analysis to be overwritten and that it was kept. |
