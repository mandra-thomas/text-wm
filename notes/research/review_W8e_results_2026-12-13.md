# Review of W8e_results.md, 2026-12-13

One independent adversarial review of the first draft of `W8e_results.md`, by a fresh agent given the note, the frozen
design, the deviation record, the earlier reviews, the analysis code and the run's outputs (not the author's
conclusions). The review is reproduced verbatim below, followed by the author's responses. The reviewer's scratch
scripts (`cap_split.py`, `neutral_higher.py`) were folded into `scripts/research/W8e_results_readouts.py`.

---

# Review of W8e_results.md (1B phase only), 2026-12-13

**Verdict.** The note is faithful to the run. I checked every numeric claim against `metrics.json`, the per-model `check.json` and `run_meta.json` files, `lm1B/gate.json`, the job log, or a recomputation. All but one match; the exception is a single per-seed value that is off by 0.01. Every reading is quoted exactly as the analysis gives it, and no null or "not determined" reading has been upgraded. T1 and every cross-size item are correctly reported as "not computed" for the right reason, the deviation, and not as a failed gate, the stop time or low power. The note makes no claim about scale or about 7B. The headline the design requires is met: both halves are quoted together, with the settled-take counts and the analytic cap.

The problems are in interpretation and definition, not in the numbers:
- The headline says the deployed planner "rarely reaches" settled takes. The saved data contradict that: it meets them often and rarely chooses them.
- The analytic cap is described as resting on retry and locked-box takes only, but the code also counts takes from a box after the object was seen elsewhere. These are about a fifth of the cap at 1B P.
- Section 8's explanation of why the simulation differed is post hoc, unlabelled, and partly wrong.
- Some pre-specified per-arm items for PR are missing.

## Findings

**F1 (major). The headline and section 10 misdescribe the deployed mechanism.**
- *Location:* Section 3, "but the deployed planner rarely reaches those takes". Section 10, "the deployed planner rarely reaches a settled take at all".
- *Evidence:* `run.py` sets the `on_path` flag when a query was asked in the model's plain (deployed) run under that line. With the line, P's deployed run asks:
  - 57% of P's roughly 4,360 settled-retry queries per model, so the off-path share is 0.43. That is about 2,500 settled-retry options per 1,000 episodes.
  - 80% of its locked-box queries.
- *Further evidence:* The gate's exposure availability is 0.875 to 0.921. The planner meets settled takes as options in most episodes; it only takes them rarely (0.019 per episode). The note itself then cites the design's account that live boxes outrank settled ones. That account needs the settled boxes to be present, so it contradicts "rarely reaches".
- *Fix:* Change "reaches" to "takes" or "chooses" in both places. Optionally add: "it meets settled boxes as options in most episodes, but live boxes rated higher win."

**F2 (minor). The analytic cap is defined inconsistently, and it departs from the design's take set.**
- *Location:* Section 3 ("the best live-box success forgone at those takes"); section 6.2 ("at each avoidable settled take … It rests on 0.019 avoidable retry or locked-box takes"); section 9 ("so the difference is negligible here").
- *Evidence:* `deployed_cap()` sums over every goal take whose exact success is 0. Settled takes with no live box contribute 0, so in effect it covers all avoidable settled takes, including takes from a box after the object was seen elsewhere. I replayed it (scratch `cap_split.py`) and reproduced every per-model cap exactly.
- *Split at 1B P:*
  - The elsewhere takes contribute 0.08 of the 0.43 points on average.
  - In seed 3 they contribute 0.32 of 0.39, and in seeds 4 and 6 they contribute 0.08 each.
  - A cap limited to retry and locked-box takes is 0.35 points (95% interval 0.13 to 0.58).
- *What is and is not affected:* The section 9 claim that the elsewhere takes add about 0.001 takes per episode is correct for the count. It is not correct for the cap. The design defines the cap "at each avoidable settled take" and defines settled-take counts as excluding elsewhere takes, so the code's take set is at best an ambiguous reading of the design. The conclusion (the cap is well below 1 point) is unchanged.
- *Fix:*
  - In sections 3 and 6.2, state that the cap covers all avoidable settled takes, including elsewhere ones.
  - Give the retry-and-locked-only value (0.35) beside the reported one.
  - Record the take-set difference as an analysis-versus-design discrepancy, not only as a post hoc observation.
  - Replace "negligible here" with the numbers.

**F3 (minor). Section 8's account of the simulation shortfall is post hoc, unlabelled and partly inaccurate.**
- *Location:* Section 8, last paragraph ("The simulation planted settled predictions spread modestly around the probe means, which rarely reach 0.5, so its cost came from forced commits. The real 1B P models have … a heavy upper tail").
- *Evidence on how often the planted predictions reach 0.5:* `W8e_scoping_sim.py` plants logit-normal predictions with noise SD 1. I recomputed how often they reach 0.5:
  - Low bracket: 2% of retry queries and 23% of locked-box queries.
  - Probe bracket: 10% of retry queries and 54% of locked-box queries.
- *Evidence from the real 1B P models:* 8% of retry queries and 37% of locked-box queries reach 0.5. These lie between the two brackets.
- *Evidence on forced takes:* The methodological review's instrumented run (M2) found that only 48% of the probe bracket's 1B isolated harm came from forced takes. The "about 80%" figure applies to the low bracket only.
- *What this means:* "Rarely reach 0.5" is wrong for locked boxes in both brackets. A "heavier tail" holds only against the low bracket at a similar mean.
- *Fix:* Label the paragraph post hoc. State the planted and observed shares. Say that the reason the threshold rule dominates in the real data was not tested.

**F4 (minor). One per-seed value in section 6.3 is wrong.**
- *Location:* Section 6.3, "3.24 of 3.94".
- *Evidence:* Seed 4's isolated harm is 3.931, and its attribution sums to 3.931.
- *Fix:* "3.24 of 3.93".

**F5 (minor). PR's line effect on settled predictions is softened.**
- *Location:* Section 6.4, "For PR the line changes the settled predictions little (+0.15 and +0.45 nats), and the shares hardly move."
- *Evidence:*
  - PR's locked-box line effect is +0.45 nats (95% interval +0.27 to +0.62). The whole interval lies above the 0.25-nat margin the design uses for these log-odds readouts.
  - PR's locked-box share beating the best live box rises from 0.029 to 0.053.
  - Both changes are small in probability but not negligible on the study's own scale.
- *Fix:* Say the retry effect is small (+0.15, interval −0.08 to +0.38). Say the locked-box effect is beyond 0.25 nats but moves few queries past the decision point.

**F6 (minor). Two section 10 comparisons overstate or blur what was measured.**
- *Location:* Section 10, "about as much as P's whole deployed line cost (5.2 points)" and "this counterfactual cost is not shared by the model trained on the same actions".
- *First comparison:* It sets a counterfactual quantity (the isolated planner) beside a deployed one (the whole line cost). It was not pre-specified, and it is unlabelled. Read together, the two can suggest that the settled route explains the line cost, which the deployed result (under 1 point) rules out.
- *Second comparison:* PR's isolated harm reads "no difference", correctly. But its 90% interval (+0.02 to +0.19) excludes 0, and its p is 0.059.
- *Fix:* Label the first comparison descriptive and add "in a different planner". Write "largely not shared (PR +0.10, about 2% of P's)".

**F7 (minor). Some pre-specified per-arm items are not reported, and the analysis omits two.**
- *Location:* Sections 6.1 to 6.5.
- *What the design asks for (section 6):* each size's and arm's own costs, line cost, regrets, "avoidable settled takes in every run", and the direction of decision changes.
- *Missing from the note:*
  - P's deployed count without the line: 0.0095 per episode (per seed: 0.012, 0.006, 0, 0.007, 0.013, 0.019).
  - PR's deployed count with the line: 0.039 per episode (−0.011 to +0.088), higher than P's.
  - PR's counts in the route-removed run (0.030) and the isolated run without the line (0.005).
  - PR's decision-change direction: more settled takes with the line in 0.007 of episodes, fewer in 0.0006.
  - PR's isolated regrets: with the line 0.20 (0.05 to 0.35), without it 0.10.
  - PR's analytic cap: 0.85 (−0.15 to +1.85).
- *Analysis gap:* The analysis's aggregation (the `own` block) never pools the count for the without-the-line run or the regret for the route-removed run across seeds. The note aggregated the latter itself, but not the former.
- *Fix:* Add a short PR paragraph or a summary row covering these, and add P's without-the-line count. Note the analysis omission as a minor departure.

**F8 (minor). The provenance of the section 9 check is not reproducible, and the check is selective.**
- *Location:* Section 9, "For about half of the retry keys … (in seeds 3 and 7, checked for this note)"; also the header's claim about where every number comes from.
- *Evidence:* I recomputed the check from `settled_preds.jsonl.gz`:
  - Retry keys where the without-line prediction is higher: seed 3 50.4%, seed 7 51.8%. The figures are right.
  - The other P seeds: 12% to 33%.
- *Selectivity:* In seed 3 the extra takes in the route-removed run are mostly locked-box takes (0.042 of 0.047), not retries. For seed 3's locked-box keys the without-line prediction is higher in 31%. So the retry-based explanation does not fit seed 3.
- *Provenance gap:* The header says every number comes from the analysis or from `W8e_results_readouts.py`. This check, and the gate, check-file and log figures, come from elsewhere.
- *Fix:* Add the check to the script and report it for all seeds and both kinds. Say that seed 3's excess is locked-box takes. Widen the header's provenance sentence.

**F9 (minor). The linked run record is stale.**
- *Location:* Header, "Run record: W8e_runs.md"; section 2, "The GPU job was rerun with PHASES=1B".
- *Evidence:* `W8e_runs.md` lists only job 7711755 (3-hour limit, afterok W8d-train). It does not record that job's cancellation, job 7717986, the 1-hour-10-minute limit, `STOP_MIN=55`, or the 1.17 GPU-hour reservation. Also, job 7711755 never ran, so "rerun" is inaccurate.
- *Fix:* Update the run record. Change "rerun" to "a new job was submitted".

**F10 (trivial). The W8 comparison omits that W8 used different models.**
- *Location:* Section 6.5, "W8 reported +5.6 on its own episodes".
- *Evidence:* W8's +5.6 (+3.9 to +7.2) came from B's three 1B P models (seeds 0 to 2) on 1,500 episodes, not B2's models.
- *Fix:* "on its own models and episodes".

**F11 (trivial). Some code names are used without definition.**
- *Location:* Section 6.4 ("registration account Rg from R"); section 9 ("R's", "review M8"); section 7 ("W8d's S3").
- *Fix:* Define each in words at first use, or drop it.

**F12 (trivial). The author's formatting rules are broken in a few places.**
- *Location and evidence:*
  - Section 5 table: "within ±2" in a cell, and "(P − PR)" in cells.
  - Section 7 bullets: "(P − PR)".
  - Section 6 intro: "±2" in prose, not in LaTeX.
  - Sections 6.1 and 6.1's P-minus-PR paragraph: p-values written as plain "p = 0.0004" and "p = 0.002".
- *Fix:* In tables and bullets, use words ("within 2 points either way", "P minus PR"). In prose, put p-values and ± in LaTeX.

**F13 (trivial). The query-count sentence applies to P only.**
- *Location:* Section 6.4, "about 3,700 retry and 470 locked-box keys under both lines".
- *Evidence:* Those counts are P's. PR's are about 3,950 and 610.
- *Fix:* Mark the counts as P's and add PR's.

## Checked and found correct

- **Checksums.** SHA-256 of `metrics.json` (86c5bfd6…) and `W8e_report.md` (73f62cca…) match `SHA256SUMS` in the local archive.
- **Tags.** `research-W8e-design-frozen-2026-12-12` points to 99c6d34 and `research-W8e-design-frozen-2026-12-13-r1` points to d1e3045. The only code changed between the tags is `W8e_gpu.sbatch` (the `PHASES` switch).
- **Job.** Job 7717986: one H200, wall time 00:17:13 (0.29 GPU-hours), "20 passed", PHASES 1B, "7B phase not run" logged. Per-model times are 60 to 68 s.
- **Software.** torch, transformers, peft, Python, bf16, batch size 384 and the base snapshot a1847dff all match `run_meta.json`.
- **1B gate.** Every criterion is as stated:
  - Exposure availability is 0.875 to 0.921, planted-bias consequence 0.249 to 0.288, oracle success rate 0.418 to 0.450, and the references were written at W8d's commit 9c6fb54.
  - All three routing checks pass.
  - The smoke saved 260 and 222 settled-query rows, with median absolute differences 0.031 and 0.016 and Pearson 0.9999.
- **Section 4 table.** All 12 rows match `metrics.json` and `check.json`: harms, line cost, the three settled-take counts, cap, oracle, largest scoring difference with Pearson, the KL values, and status. The constant-predictor KL is 0.053 and 0.028. Median and 95th-percentile scoring differences are 0.000 for all 12. PR seed 8 takes about 0.276 elsewhere takes per episode.
- **Headline and 1B readings.** Every estimate, 95% and 90% interval, p-value, sign-flip p (0.031), seed-level SD (1.47) and reading in sections 3, 6.1, 6.2 and 6.5 matches `metrics.json`. This covers P's and PR's isolated harm, deployed harm, line cost, regrets, decision changes (25.8% changed, 24.4% more settled takes, none fewer), P minus PR (isolated and deployed), and the deployed bound (upper limit 0.67, "below 1" true).
- **Aggregated numbers.** Every number marked "aggregated for this note" reproduces with the note's script, run with `-I` on the archive copy: realised isolated harm 4.7 (3.3 to 6.0), regret with the route removed 7.53, the kind splits (0.010 and 0.009; 0.204 and 0.094), and all section 6.4 table cells.
- **Attribution.** Step, rule, kind and origin means match. Per seed, the step-0 contribution equals the threshold contribution in every seed (step 0 can never be forced). The shares are about 91% and 9%. Retry and locked-box shares are about two thirds and one third.
- **Section 8 comparisons.** The simulation values quoted match design section 5. Every seed's isolated harm is below its own low-bracket simulated value.
- **Section 9 numbers.** The route-removed count is 0.036 (−0.009 to +0.080), and the per-seed values 0.047 and 0.117 are correct.
- **Readings wording.** All readings are verbatim from the analysis, including "seeds disagree in sign; no difference". Nulls are not upgraded. The automatic report's "below 1: False" for 7B is correctly explained as an artefact.
- **Pre-specified items.** T1, its four conditions, the reporting items and every 1B-minus-7B or 7B exploratory item are listed as not computed, with the correct reason. The N7 missing-control flag is explained correctly.
- **No size claims.** There is no claim about scale or 7B, and no cross-size claim. The qualifier is in the first lines.
- **Labels.** Post hoc material in section 9 is labelled. The 1B readings carry the design's "exploratory (pre-specified)" label, and the deployed bound is stated by the design's rule.
- **Equations.** The display equations are in LaTeX, in their own paragraphs.

Scratch scripts used for the recomputations are in /private/tmp/claude-501/s/713173697456/scratchpad/w8e_review/scripts/: cap_split.py and neutral_higher.py.

---

## Responses

| Finding | Response |
|---|---|
| F1 | Adopted. Section 3 now says the deployed planner "meets settled boxes as options in most episodes, rarely chooses them"; section 10 gives the on-path shares (57% of retry and 80% of locked-box queries with the line). The design's account of why is kept and marked as not tested by W8e. |
| F2 | Adopted. Sections 3 and 6.2 say the cap covers every avoidable settled take, including elsewhere takes; section 6.2 gives the split by kind (retries 0.20, locked boxes 0.15, elsewhere 0.08) and the retry-and-locked-only cap, 0.35 (0.13 to 0.58), recomputed by the same replay in `W8e_results_readouts.py`. Recorded under "Where the frozen analysis and the design differ" (section 11) as an ambiguity in the design's wording; section 9's "negligible" replaced by the numbers. The analysis code was not changed. |
| F3 | Adopted. The paragraph is split: the design's statement and the 80% (low bracket) and 48% (probe bracket) figures, then a paragraph labelled post hoc with the planted and observed shares, saying the reason was not examined. The planted shares are cited as recomputed in this review. |
| F4 | Fixed: 3.24 of 3.93. |
| F5 | Adopted with the reviewer's wording: the locked-box effect is beyond the 0.25-nat margin but moves few queries past the decision point (0.029 to 0.053). |
| F6 | Adopted. The comparison with the whole line cost is marked descriptive, in a different planner, with the statement that the deployed result shows the settled route does not explain it; PR's isolated harm is given with its reading and its 90% interval, "about 2% of P's", "largely not shared". |
| F7 | Adopted. P's deployed count without the line (0.0095) added to section 6.2; a PR paragraph in section 6.5 gives the counts in every run, decision-change direction, isolated regrets, the route-removed cost and the cap. The analysis's aggregation gaps are recorded in section 11. |
| F8 | Adopted. The check is in `W8e_results_readouts.py` (second argument: the `lm1B` folder) and reported for every P seed and both kinds in section 9, with seed 3's excess identified as locked-box takes. The header's provenance sentence now covers the gate, check, metadata and log files. |
| F9 | Adopted. `W8e_runs.md` now records the hold and cancellation of 7711755, the D1 submission of 7717986 (limits, stop time, reservation), its outcome and GPU time. Section 2 says a new job was submitted. |
| F10 | Adopted: "with B's three 1B P models (seeds 0 to 2) on its own episodes". |
| F11 | Adopted. The registration and distortion accounts are described in words in section 6.4 and section 9; "W8d's S3" replaced by a description; "review M8" replaced by a reference to the design's section 5. |
| F12 | Adopted. Tables and bullets use words ("within 2 points either way", "P minus PR"); the ± signs in section 6's introduction and the p-values in section 6.1 are in LaTeX. Signed numbers and intervals elsewhere in prose (for example "+4.9 (+3.4 to +6.4)") are kept as plain numbers, as in the earlier results notes. |
| F13 | Adopted: P's and PR's query counts both given. |
