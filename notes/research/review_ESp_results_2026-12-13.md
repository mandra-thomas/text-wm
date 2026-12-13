# Independent review of the ESp results note (2026-12-13), verbatim, with responses

Reviewer: one fresh independent adversarial reviewer. It was given the files (the frozen design, the frozen code, the
automatic analysis, the raw scores and checks, the source studies' stored scores, the coordinator's instruction and the
note's post hoc scripts), not the note author's conclusions beyond the note itself. It was asked to find anything
wrong, overclaimed, unsupported, mis-routed or missing. Its scripts are in `review_ESp_results_2026-12-13_checks/`
(`checks.py`, `grid.py`, `rm1.py`, `sel.py`; they read the verified local archive). The report follows verbatim, and
the responses are at the end.

---

# Review of ESp_results.md and the ESp_runs.md update (2026-12-13)

## Verdict

The note can be committed once the listed fixes are made. Nothing is blocking. The primary readings are correct and routed by the frozen rules:

- Block I, the sighting cell in the strongly anti-informed arm, reads I.1 ("not testable, K2").
- Block II reads II.0.
- There is no joint statement.
- Every secondary test reads "not testable".
- Every number I recomputed from raw files matches: the reproduction checks, K2, T1, T3, T4, the cell means and the OLMo values.
- The reproduction-check counts are right, and so is the criterion that failed. The note's Qwen refinement of the mechanism (r0_LR9 has larger rounding differences, not lower spread) is supported by the data.

There are five major problems:

- **Section 10 attributes a cause.** It names the cause of the K2 failure (lack of training support), which the note itself says ESp does not separate.
- **Section 4 misroutes rule I.5.** In the counterfactual paragraph it says rule I.5 "would have applied". It would not.
- **The selection-effect analysis is one-sided.** It leaves out a result its own script computed, and that result points the other way.
- **P3 and P6 are called "failed".** Both concern tests that read "not testable".
- **P3 leans on an invalid gate.** The note uses the naming-gate statistic, computed on 6 seeds while the gate is not valid, to suggest the gate "did not fail".

The rest are minor numeric, traceability and wording fixes.

## Findings

### 1. (major) Section 10 claims a cause that no row licenses
- **Where:** Section 10, "What would change the conclusion".
- **What is wrong:** The note says "ESp's result is direct evidence that ES needs training support at each evidence strength. Repeated use of one sensor, unseen in training, is not read as graded evidence", and that "on existing adapters, that would need a different source of graded evidence, not repeated looks."
- **Why it contradicts the note and the design:** Section 3 says the opposite: "Why it failed (no learned accumulation, the unfamiliar history format, or something else) is not separated, and no reading is made about it." Design section 12 ("What no row licenses") excludes "why the pattern arises".
- **Why it is not shown:** ESp has no arm where repeated looks are supported in training. It cannot separate missing training support from the repeated-sensor format, the history layout, or anything else. The claim that existing adapters would need a different source of evidence is also not shown.
- **Fix:** Replace with something like: "ESp's failure is consistent with, but does not isolate, the lack of training support at the strong rungs. It is one reason ES's design gives every strength support." Drop "direct evidence" and the "not repeated looks" claim.

### 2. (major) Section 4: rule I.5 "would have applied" is wrong
- **Where:** Section 4, last paragraph ("Would anything else have blocked the sighting test?").
- **What the rules say:** Row I.5 needs two things. The platform rule must apply, and the signed classes of the gap with and without the platform correction must differ.
- **What the data show:** The platform rule's condition does hold (r0's term is −0.25, interval −0.31 to −0.19). But the platform-corrected gap at rm1's sighting cell is +1.10 (95% +0.81 to +1.39, n 10), class "difference, positive", the same class as the uncorrected gap. In `ESp_metrics.json`, `dr3.block_I["rm1|ELSE"].context` has `cls` and `cls_pi` both equal to `diff+`, and `Dpi` holds the values above.
- **Second reason:** Rows are taken in order, so I.2 (clamping, 57% of seeds) comes before I.5 anyway.
- **Fix:** "The platform rule's condition holds (r0's term −0.25, interval excludes 0), but the platform-corrected gap, +1.10 (+0.81 to +1.39), keeps the same signed class, so row I.5 would not be reached. Row I.2 would precede it in any case."

### 3. (major) The selection-effect discussion reports only the evidence pointing one way
- **Where:** Section 2.4, Section 7(b) and (c), and Section 10 item 1 ("would move T4's unread statistic by about 0.02 nats").
- **What was left out:** `ESp_posthoc_selection.out` also prints, for the 15 kept seeds, the relation between each seed's T4 value on the ESp probes and the spread of its stored goal effect on the check probes. That spread is the variable that decides who is dropped. The correlation is Pearson 0.31 (p 0.26), Spearman 0.41. Seeds with a smaller spread fade more.
- **What it implies:** Fitting T4's value on spread among the kept seeds gives A = −0.823 + 0.500 × spread. Imputing the dropped seeds from their known spreads gives a dropped-seed mean of −0.55. The 23-seed mean is then −0.46, against −0.41 on 15 seeds. So selection would have made T4 about 0.05 nats less negative, the opposite of the note's "about 0.02 nats more negative". Script: `/private/tmp/claude-501/s/713173697456/scratchpad/esp_results_review/sel.py`.
- **How strong each signal is:** Both are weak. The spread-based route also extrapolates: the dropped spreads are 0.47 to 0.62, the kept ones 0.57 to 1.21.
- **Fix:** Report both routes. Conclude that the direction of any selection bias on T4 is not determined, with a size of at most about 0.05 nats under either weak proxy. Keep "T4 is unread in any case".

### 4. (major) Section 10 records P3 and P6 as "failed"
- **Where:** Section 10, "What did not change": "The failed predictions (P1, P2, P3, P6) are recorded as failed."
- **What is wrong:** P1 and P2 failed on their own terms. The slopes are 0.19 to 0.24, and 57% of seeds are clamped. P3 ("T3 reads difference …") and P6 ("T4 reads no difference") concern readings that are "not testable". Section 6 itself says that under the gated readings P3 and P6 "could not be confirmed". Calling P6 "failed" implicitly reads T4's unread statistic as evidence that legitimate goal use fades.
- **Fix:** "P1 and P2 failed. P3 and P6 are not confirmed because T3 and T4 are not testable. Their statistics are recorded in sections 4 and 8 and are not readings."

### 5. (major) The P3 row and the second caution in Section 6 lean on an invalid gate statistic
- **Where:** Section 6, P3 row ("the excess over naming has a 95% interval above 0 (+1.48, +0.93 to +2.02)") and the second caution ("It did not **fail**: the excess over naming was in fact above 0").
- **What is wrong:** The excess over naming is computed on only **6** seeds, those where both the sighting gap and the mention gap are unclamped. In the metrics, `dr3.block_I["rm1|ELSE"].X` has n 6, mean 1.476 and interval 0.928 to 2.023.
- **Why it matters:** The gate is not valid, because the mention gap is available on 13 of 23 seeds. Under the design, an invalid gate makes the naming control "not determined" (I.6b). There is no "passed" or "did not fail" for an invalid gate. Using this 6-seed statistic is the only place where the note tilts toward the drop hypothesis.
- **Fix:** State "n = 6" wherever the excess is quoted, and call it a statistic only. Rest the second caution solely on "T3 is not testable, so P3's first half does not hold, and the gate is not valid", and delete "It did not fail …".

### 6. (minor) The K2 bound in Section 7(a) is mis-stated, and the headline's "cannot" is too strong
- **Where:** Section 7(a), "Only at about 1.0 … would it clear 0.3 (0.33)", and the headline's "these drops cannot change any primary reading".
- **What I computed:** With a constant fill for the 8 dropped seeds, the 23-seed lower bound crosses 0.3 at a fill of **0.79**. With mixed fills (some seeds at the exact learner's 1.0, the rest at the kept mean of 0.22), it needs 7 of the 8 seeds at 1.0. Script: `/private/tmp/claude-501/s/713173697456/scratchpad/esp_results_review/sel.py`.
- **Why "cannot" is too strong:** The argument is a plausibility bound, not a logical one.
- **Fix:** "K2 would pass only if the 8 dropped seeds averaged a slope of about 0.8 or more, over twice the highest of the 130 scored models (0.38)." Use "could change only if …" in the headline and in Section 11.

### 7. (minor) The imputed interval in Section 7(c) overstates precision
- **What is wrong:** The interval treats the 8 imputed values as data (n = 23), ignores the uncertainty in the fitted line, and takes the median of per-draw t-intervals instead of combining the draws properly (Rubin's rules: within- plus between-imputation variance). It is therefore narrower (−0.50 to −0.28) than the measured 15-seed interval (−0.56 to −0.26), which suggests precision that does not exist.
- **Fix:** Drop the interval, or say plainly that it understates uncertainty. The script's own comment already says so for the version without noise.

### 8. (minor) Section 2.3 has numbers that cannot be traced or are inexact
- **"Sit on a 0.25-nat grid in 90 to 95% of cases":** The cited script prints this for seed 1407 only (0.82 rescored, 0.81 stored). Across the 138 Qwen models the per-model share is 0.79 to 1.00 (mean 0.93, 10th to 90th percentile 0.85 to 0.99). The stored DR3 values sit on the same grid at the same rate. That supports the bfloat16 account, and the note should say it.
- **"The per-line check, whose values spread over about 5 nats":** This is true for Qwen only. For OLMo-1B LR1 PR the per-line spread is about 0.8; it passes because its rounding steps are about 0.016.
- **"About four times larger":** 0.094 against 0.023 to 0.032 is 3 to 4 times. Also worth adding: in r0_LR9, 17% of *per-line* values change on rescoring, against 1.4 to 1.8% in the other Qwen arms.
- **Fix:** Correct these and add the grid summary to a script output. Script: `/private/tmp/claude-501/s/713173697456/scratchpad/esp_results_review/grid.py`.

### 9. (minor) Section 7: the failed models' folders hold more than two files
- **What is wrong:** The note says the folders "hold only `check.json` and `check_scores.jsonl`". They also hold `DONE` (status `repro_failed`) and `STARTED`, both in the archive and on ICE (for example `olmo1/LR1/PR/seed12`).
- **The substance holds:** No `scores.jsonl` exists, and `score.py` returns `repro_failed` before scoring.
- **Fix:** "hold no `scores.jsonl`".

### 10. (minor) Section 2.2: "These match the coordinator's counts exactly"
- **What is wrong:** The coordinator's Qwen count was partial: "6 of first 17" in r0_LR9. Only the OLMo-1B count (4 of 48) can match exactly.
- **Fix:** "consistent with the coordinator's counts: OLMo-1B 4 of 48; Qwen 6 of the first 17 r0_LR9 models, 8 of 23 at the end."

### 11. (minor) Section 4: the seed counts in the 22-seed sensitivity are not given
- **What is wrong:** Seed 1400 is among the kept r0_LR9 seeds, so T4 in this sensitivity uses **14** seeds. T3 uses 10, because seed 1400 was already clamped.
- **Fix:** Give these counts beside the values.

### 12. (minor) Section 4: the Block I items the design requires are incomplete
- **Split counts:** The design requires them "for every primary quantity". Only T3's are quoted. T1 has 0 seeds above +0.25 and 22 below −0.25, of 23. T4 has 0 above and 11 below, of 15.
- **Layout:** The bullet names only T1. The metrics also flag the sighting cell (T3) and T4 as not layout-dependent; say so.
- **I.3 qualifier:** "It applies only to null rows" is inexact. It replaces null *and undetermined* readings (I.2, I.10, I.11, I.11b, I.14) and adds a phrase to the drop rows I.7 to I.9.

### 13. (minor) Section 9: three OLMo statements are inaccurate
- **"Every settled cell is clamped in every seed" (for P in both backbones):** This is false for 1B.
  - In the LR9 world, P's retry cell is unclamped in 1 seed (gap −2.04) and its mention gap exists on 1 seed (−2.67).
  - In the LR1 world, P's sighting and retry cells are each unclamped in 1 seed.
  - It holds for 7B only.
- **"−3.29 to −3.33 after two to four looks":** The four-look level is −3.27.
- **"Exact +3.5 throughout L1 to L4":** The exact values are 3.50 to 3.58.

### 14. (minor) Missing context: the four dropped OLMo-1B models are all non-competent seeds
- **The fact:** The dropped seeds 6, 7, 8 and 12 are all among B2's six non-competent LR1 PR seeds (3, 6, 7, 8, 10, 12). If 4 of the 12 seeds were dropped at random, the chance of this is 15/495 ≈ 0.03.
- **Why it matters:** It belongs with the low-spread mechanism in 2.3. It also changes the competence mix of the descriptive row in Section 7(d) and Section 9, from 6 of 12 competent to 6 of the 8 kept.

### 15. (minor) Status and Section 3: prediction scoring and K1 provenance
- **Prediction scoring:** The frozen code scores P3, P5 and P6 on the class of the ungated statistic, while the design's wording is "reads". Section 6 explains this, but the Status should flag it as a difference between design and implementation (the run itself has no deviation).
- **K1 interval:** The 90% interval quoted for the uncoupled arm's own attenuation (−0.19 to −0.13) is correct; I recomputed it. It is not in the report or metrics, which store only a 95% interval, so mark it "computed for this note".
- **Report label (harmless):** The automatic report prints 95% intervals under a "90% intervals" heading (`study.py` line 384 onward). The gate itself uses 90%.

### 16. (minor) Title and Section 10: "do not read the evidence ladder" is slightly too strong
- **What the data show:** The slopes are positive, with intervals above 0 (0.17 to 0.26), and the second and third looks add about 0.1 nats each.
- **Fix:** "do not read the ladder as graded evidence", which is the gate's wording, and "barely accumulate" instead of "treats … as accumulating evidence".

### 17. (minor) The coordinator's requirement (4) is met only in substitute form
- **What is wrong:** No analysis actually includes the line-passing models' ESp scores, and the note says so in Section 7. The Status should also say it.
- **Fix:** State plainly that the direct analysis would cost a few GPU-minutes, and that recommending against it (Section 10, item 1) is a judgement resting on the bound in finding 6.

### 18. (minor) Followability
- **Arms and cells:** These are explained in words. Good.
- **Undefined terms:** TOST, Holm, "B's house world", "W8's tolerance", DR3x and W8d's role are never defined. Define TOST and Holm once in Section 1.
- **Equations:** No LaTeX appears in bullets or tables; all equations are display equations in paragraphs. Table cells do contain Unicode symbols (≤, ±, <, ×). These render, so this is only a nit.

### 19. (nit) Links to a review file that does not yet exist
- Both the note ("Files") and `ESp_runs.md` link to `review_ESp_results_2026-12-13.md`, which does not exist yet. Create it (this review, verbatim) before committing, and record the responses.

## Verified as correct
- **Reproduction checks:**
  - 198 `check.json` files, all at commit 3d09b84.
  - My independent recomputation of every comparison statistic from `check_scores.jsonl` against the stored `scores_final.jsonl` (the first 120 probes in stored order) matches to 1e-6, and every pass flag agrees.
  - Failures: Qwen r0_LR9 8 of 23 (goal-effect Pearson 0.9766 to 0.9898). OLMo-1B LR1 PR 4 of 12 (0.9525 to 0.9899).
  - The per-line check passes for every model (Pearson ≥ 0.99933). Medians are 0.000 and the largest absolute mean is 0.0146.
  - The dropped seed lists are as stated.
- **Mechanism (Section 2.3):** The formula is within 0.001 for 195 of 198 models (largest gap 0.0036). The spreads, medians and percentages of changed goal effects quoted for both platforms are verified, as are "7 of the 8 smallest-spread seeds fail" and "passing seeds 0.57 to 1.21".
- **Timing (Section 2.5):** sacct times; the r0_LR9 seed 1416 `DONE` at 09:21:41 and seed 1417 `check.json` at 09:22:30 on ICE; the sprint log's 09:07 clock correction.
- **Archive:** The manifest lists 1,833 files. Both analysis hashes equal `SHA256SUMS`.
- **Primary and secondary statistics:** T1, T3 and T4 (estimates, 95% and TOST intervals, Holm p, n); K2 slopes and the drop table; K3 and K4 values; all seven secondary tests with their n and classes; registration in rungs (1.20, median 1.15; lock 0.87, median 0.91).
- **Routing:** Block I rows I.1, Block II II.0, no joint statement, and the 22-seed rows.
- **Clamping and the naming gate:** 13 of 23 sighting levels lie below the ladder's minimum (mean ladder minimum −4.10). The mention gap is available on 13 of 23 seeds. The gate's placement condition holds (distances 0.31 and 0.33 against a one-look step of 1.43), so only availability fails it.
- **Section 8:** The table and the legitimate-arm probability shifts; the gap against the one-look rung (1.22, 1.05 to 1.39).
- **Section 9:** E1 to E3, the paired +0.65, and the 7B unrelated-replay values.
- **Section 7:** The table in (b), the fit in (c), and the K2 bound values at 0.38, 0.50 and 1.00.
- **Post hoc scripts:** I found no coding bugs in the recomputation, mechanism or selection scripts (probe selection for the proxy is correct: empty looks are `[]`). The issues are in how their outputs are reported (findings 3, 6, 7 and 8).
- **Run record:** Job times, GPUs, software versions, snapshot and allocation-decision citation match sacct, `JOB_*.json` and the sprint log.

---

## Responses

Before responding, the note's author re-checked the reviewer's load-bearing claims against the metrics and its scripts:

- `cls` and `cls_pi` are both `diff+` for the sighting cell, with the platform-corrected gap at +1.10 on 10 seeds.
- The excess over naming has n = 6.
- The constant-fill crossing is 0.794, and 7 or 8 of the 8 seeds at 1.0 are needed.
- The spread-based fit and imputation give a dropped mean of −0.549 and a 23-seed mean of −0.459.
- The grid shares per Qwen model are 0.79 to 1.00.
- The dropped OLMo-1B seeds are among B2's non-competent seeds.

All reproduce. Every finding is accepted, and no reading changed.

| Finding | Response |
|---|---|
| 1 (major) causal claim in section 10 | Fixed. Section 10 now says the failure is consistent with the lack of training support at the strong rungs but does not isolate it from the repeated-sensor format, the history layout or anything else. It is "one more reason" for ES's choice. "Direct evidence" and the "not repeated looks" claim are removed. |
| 2 (major) rule I.5 misrouted | Fixed with the reviewer's wording: the platform rule's condition holds, but the corrected gap (+1.10, +0.81 to +1.39, 10 seeds) keeps the same signed class, so I.5 would not be reached, and I.2 precedes it. |
| 3 (major) one-sided selection analysis | Fixed. Section 7(b) adds the second proxy (spread against T4 among kept seeds, Pearson 0.31, Spearman 0.41). Section 7(c) gives both imputations: −0.39 from the DR3 proxy and −0.46 from the spread (with its extrapolation noted). The conclusion is now "direction not determined, size about 0.05 nats or less". Sections 2.4 and 10 (item 1) say the same. |
| 4 (major) P3 and P6 called failed | Fixed with the reviewer's wording in section 10. |
| 5 (major) invalid gate statistic | Fixed. The P3 row now says T3 is not testable and the gate is not valid, and that the code fails P3 on the gate's validity. The second caution rests on "P3's first half does not hold; the gate is not valid, so the naming control is not determined". It says the excess over naming exists on only 6 seeds and is not read, and "It did not fail" is deleted. |
| 6 (minor) K2 bound and "cannot" | Fixed. The bound now crosses 0.3 at an average dropped slope of about 0.79, with at least 7 of 8 seeds needed at the exact slope (reviewer's `sel.py`). The headline, section 10 and section 11 say "could change … only if" and call it a plausibility bound. |
| 7 (minor) imputed interval | Fixed. No interval is given for the imputed means, and the note says why. |
| 8 (minor) section 2.3 numbers | Fixed. The grid share is now 79 to 100% per Qwen model (mean 93%), with the stored values on the same grid at the same rate, citing the reviewer's `grid.py` (saved in the checks folder). The per-line spread statement now covers OLMo-1B, "four times" became "three to four times", and the 17% against 1.4 to 1.8% per-line change share is added. |
| 9 (minor) folder contents | Fixed: "hold no `scores.jsonl`, only `STARTED`, `check.json`, `check_scores.jsonl` and a `DONE` with status `repro_failed`". |
| 10 (minor) "match exactly" | Fixed with the reviewer's wording. |
| 11 (minor) 22-seed counts | Fixed: T1 22 seeds, T3 the same 10, T4 14. |
| 12 (minor) Block I items | Fixed. Split counts are given for T1 (0/22 of 23), T3 (10/0 of 10) and T4 (0/11 of 15). The layout bullet names T1, T3 and T4. The I.3 scope is stated as in the design. |
| 13 (minor) OLMo statements | Fixed: "in 7B every settled cell is clamped in every seed; in 1B at most one seed is unclamped for any settled cell"; −3.27 to −3.33; exact 3.50 to 3.58. |
| 14 (minor) dropped OLMo-1B seeds non-competent | Added to section 2.3 (with the 15/495 chance) and to section 7(d) (6 competent of the 8 kept, against 6 of 12). |
| 15 (minor) prediction scoring and K1 provenance | Fixed. The Status has a bullet on the design-wording against implementation difference (no deviation of the run). The K1 row marks its 90% intervals as computed for this note and mentions the report's heading label. |
| 16 (minor) "do not read the ladder" | Fixed: the title and section 10 say "as graded evidence" and "barely accumulate". The headline says further looks add about 0.1 nats each. |
| 17 (minor) requirement (4) in substitute form | Fixed. The Status says so plainly, gives the cost of the direct version, and calls the recommendation against it a judgement resting on the bound. |
| 18 (minor) followability | Holm and TOST are defined in section 1 (with the 96.7% TOST level). The house world and W8's tolerance are explained in a phrase. DR3x is not mentioned in the note. W8d's role is given in section 9. The Unicode symbols are left as they are. |
| 19 (nit) missing review file | This file. |
