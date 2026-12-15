# Review of notes/research/theory_lowdose_results.md

**Verdict: accept after minor revision. No blocking findings, two major.** The frozen result stands. My own script, run from the raw score files, reproduces every number I recomputed, the rule was applied exactly, and the record was pushed before the job started. The main problems are three:
- The note leaves out prior knowledge that the record itself disclosed.
- It never states the decision rule, and it misdescribes the possible outcomes.
- It leaves out its strongest discriminating evidence, so section 5.4 under-claims against the "uniform fraction" rival.

"Suggested fix" wording below is mine. "Recomputed" means by my script on the raw scores.

## Findings

**1. MAJOR. Omission: linear dilution was already in trouble before the test.** (Section 4 "What this does and does not establish"; section 1 "The open question was…")
- Evidence: the record's "Already known (disclosed)" paragraph says B's three-seed mixtures at 25 to 75% lay at or above the exact curve. For M25 in LR1 the relative excess was about 0.80, against an exact 0.68 and a linear 0.25.
- So the author had already seen a steep, concave dose curve in the same model and world. Excluding linear dilution was close to expected. What was new is the quantitative match at 5% and 10%.
- The note only says that the 25 to 75% shares "come from an earlier three-seed study" (section 6). "The open question was whether a fine-tuned language model follows it" reads as if nothing was known.
- Fix: add two sentences to section 1 or 4 that state this and give the M25 numbers.

**2. MAJOR. The frozen rule is never stated, and the outcome count is wrong.** (Section 4; "The test had two named outcomes")
- Evidence: the record and `reading()` have four outcomes. They are "Proposition D supported", "linear dilution supported", "neither prediction" and "not determined". The note quotes labels but never says what earns them.
- Fix: before the table, write that the reading is "Proposition D supported" if the 95% interval contains the source-posterior value and excludes the share. List the other three outcomes. Replace "two named outcomes" with "two rival predictions and four possible readings".

**3. MINOR (substantive). The uniform-fraction rival is rejected more strongly than section 5.4 says.**
- 5.4 says the separation from the trained privileged models' own pattern is "weaker", and that in LR1 the two correlations are about equal. That is true of the correlations. But 5.3's own table already contradicts a uniform fraction of the trained privileged excess: in LR1 at 10% the ratio falls from 0.515 at length 0 to 0.351 at length 2.
- I subtracted the overall ratio-of-means fraction of the trained privileged excess, per seed. This is post hoc.

| World, arm | Residual at length 0 | Exact account's value | Residual at length 2 | Exact account's value |
|---|---|---|---|---|
| LR1, 5% | +0.36 (0.28 to 0.44) | +0.41 | −0.24 (−0.36 to −0.12) | −0.03 |
| LR1, 10% | +0.20 (0.09 to 0.31) | +0.20 | −0.25 (−0.41 to −0.10) | −0.22 |
| LR9, 5% | +0.53 (0.44 to 0.61) | +0.53 | −0.17 (−0.26 to −0.09) | −0.24 |
| LR9, 10% | +0.70 (0.61 to 0.78) | +0.67 | −0.25 (−0.33 to −0.16) | −0.30 |

- All eight intervals exclude 0, the value under a uniform fraction. Length 1 is also negative and excludes 0 in all four cases. The exact account predicts this pattern in three of the four cases. LR1 at 5% is the exception, because that arm falls short at lengths 1 to 3.
- Fix: add one sentence to 5.4 pointing to the length table, and soften "the separation is weaker" to "weaker in the correlations".

**4. MINOR (substantive). The length-5 test omits its informative half.** (Section 5.3, last paragraph)
- The note reports only mixture minus privileged, which is undetermined because the privileged runs are noisy. The committed post hoc JSON also holds mixture minus same-information at length 5 (`excess_over_S_by_length`, key 5).

| World, arm | Mixture minus S at length 5 | Exact learner |
|---|---|---|
| LR1, 5% | 0.146 (0.106 to 0.185) | 0.219 |
| LR1, 10% | 0.242 (0.195 to 0.289) | 0.301 |
| LR9, 5% | 0.100 (0.013 to 0.186) | 0.123 |
| LR9, 10% | 0.127 (0.044 to 0.210) | 0.176 |

- The exact privileged excess there is about −0.03 to −0.05. Any fraction of that pattern, including linear dilution, therefore predicts about 0. All four intervals exclude 0.
- Fix: report this as the main length-5 result.
- The 5% arm's mixture-minus-privileged values are not reported either: +0.068 (−0.290 to 0.426), 6 of 12 positive, and +0.058 (−0.210 to 0.327), 7 of 12. Add them, or say why only 10% is shown.
- Also, "neither dilution nor a uniform fraction would pass" needs the size stated. Applied to the exact values, linear dilution predicts +0.02 to +0.04 for mixture minus privileged, so the *sign* alone does not discriminate.

**5. MINOR. "In nats the models match the exact excess with no history" is not true in LR9.** (Section 5.3)
- Evidence: LR9 at 10% is 2.467 (2.373 to 2.562) against an exact 2.361. LR9 privileged is 4.795 (4.633 to 4.958) against 4.575. Both intervals exclude the exact value from above, so the models *overshoot*. The note cites only LR1.
- "All in the direction of learning less" holds for the starred ratios only.
- Fix: say "match in LR1 and slightly exceed it in LR9".

**6. MINOR. The pooled result depends heavily on the no-history probes, and the note does not say so.** (Sections 4, 5.3 and 6)
- Evidence: length-0 probes are 115 and 104 of the 900. They supply 46%, 39%, 52% and 52% of the mixtures' excess over S (LR1 5%, LR1 10%, LR9 5%, LR9 10%).
- They are only 12 distinct queries, all with the same exact value, so "within 0.01" at length 0 is effectively one prediction per dose, not 115.
- The agreement does not rest on them alone. On lengths 1 to 5 only, the same per-seed statistic gives 0.272 (0.198 to 0.347) against an exact 0.277, and 0.425 (0.327 to 0.524) against 0.391. Both still exclude the linear value.
- Fix: add this check. It strengthens the note.

**7. MINOR. The pooled ratio-of-means is not reported.** (Section 5.1)
- Only the per-world versions are given, and LR1 at 5% fails there. A reader will ask whether the 5% frozen reading survives.
- It does. The mean of the two worlds' ratios of means, with a jackknife over seeds, is 0.281 (0.243 to 0.320) against 0.308, and 0.421 (0.381 to 0.460) against 0.428.
- Fix: add these two numbers.
- Also in 5.1, "comes largely from the privileged runs in the denominator" holds for three of the four cases. For LR9 at 5% the denominator and numerator contribute equally (SD 0.054 and 0.051).

**8. MINOR. Undefined terms for a reader who has not seen the theory note.** (Throughout)
- "B2" is never explained ("B2, stored", "B2's recipe", "B2's competence rule"), nor is "Workstream B".
- "Probe" and "uncertain probe" are undefined. A probe is a fixed history plus one take action, scored under each task line. Uncertain means the history does not settle the outcome.
- "Competence rule" is undefined. It requires mean predicted success after a sighting of at least half the exact value. The run removed is P, seed 12, LR1 (0.388 against a threshold of 0.40).
- "Task-line shortcut" appears in the short version before any definition.
- The theory note is mentioned but not linked.
- Fix: one sentence for each.

**9. MINOR. The heading "checked before any contrast was read" is not supported by the files.** (Section 3)
- Evidence: the analysis job printed both readings at 00:20:44 EST. The reproduction comparison is produced by that same script. The local copies I could see are dated 06:23 CET, which is 00:23 EST.
- The checks may have been done earlier on the cluster, but nothing committed shows it. "Run once" also cannot be verified.
- Fix: cite the evidence, or retitle to "Completeness, anchor and deviations".

**10. MINOR. The practical implication is slightly too strong.** (Section 6)
- "The size can be computed in advance from how much more likely the informed agent is to make each choice" is incomplete. It also needs each source's exact outcome conditional, which is available here only because the world is simulated. It also assumes a common learned fraction, which 5.2 shows fails at 5% in LR1.
- "About 30% of the full distortion remains" should say it is an average over this probe set.

**11. MINOR. Section 5.2 compares different shares.**
- B's impression came from shares of 25 to 75%. These runs are at 5 and 10%, so "is not repeated" should read "is not seen at these lower shares; the 25 to 75% range was not re-tested".
- B's fractions were also raw ratios, not net of the same-information arm.

**12. NIT. Regression wording.** (Section 5.4)
- "About zero" is fair in size, but the 10% slopes are determined to be slightly negative: −0.019 (−0.024 to −0.013) and −0.028 (−0.038 to −0.018), with 0 of 12 seeds positive in each world.
- Disclose the collinearity as well. The source-posterior pattern correlates 0.92 and 0.93 (LR1) and 0.87 and 0.89 (LR9) with the trained privileged pattern. That is why LR1 separates poorly.

**13. NIT. "5% replaced" is approximate.** (Section 2)
- The mixing code picks each episode independently with probability 0.05 or 0.10, so the realised share varies by roughly 0.15 to 0.2 points (one SD).
- Both players also act at random 20% of the time, which is worth a clause.

**14. NIT. A stronger linear rival is available.**
- Dilution could also be linear in *probability* (a constant source weight equal to the share). I computed its relative excess as 0.108 and 0.187 in LR1, and 0.090 and 0.160 in LR9. The means are 0.10 and 0.17.
- The frozen intervals (lower ends 0.255 and 0.392) exclude this as well. One post hoc sentence would head off an obvious objection.

**15. NIT. Dates and stale pointers.**
- Give the times in the Status paragraph: record last changed and pushed at 15:05 EST, tag at 17:20:47 EST, job start at 17:43:11 EST.
- The section 7 table of `theory_agent_experience.md` still says "GPU job written, not submitted", as does `theory_HANDOFF.md`. Both should point to this note.

## What I verified

**Numbers**
- **Frozen table:** pooled and per-world relative excess, intervals, seed ranges, mean nats for all four arms, and 48 of 48 runs positive and above their share, all recomputed.
- **Post hoc section:** every length-table cell, the correlations, regression slopes, fractions learned, length-5 differences and the seed-4 outlier (0.966 nats) were recomputed and match. I checked the jackknife intervals and the competent-seed figures against the JSON and by re-running the authors' script, not with separate code.
- **Predicted values:** 0.359, 0.492, 0.257 and 0.364 rederived from the probe references, with means 0.308 and 0.428.
- **Re-running the authors' scripts:** the post hoc JSON is byte-identical. The frozen JSON agrees to within 6e-17. The committed frozen JSON has the same SHA-256 that the cluster job printed.

**Rule and timing**
- The rule is applied exactly and the labels are quoted verbatim.
- The frozen script, launcher, job file and `wf/` are unchanged since the tag.
- The local push log shows bc25851 pushed at 15:05:24 EST. The tag is on origin. The job log records theory commit bc25851 and B2 commit 611b4ea. The first low-dose run started at 17:48 EST.

**Runs**
- All 48 new runs have the DONE marker and 9,360 finite rows, with no RETRY or FAILED line in the log. The job took 2 h 32 min on an H100.
- All 48 comparison runs are present and used H100s with the same torch version and commit.
- Each new run's configuration differs from B2's S run only in the arm name.
- The probe file hash matches, and the reproduction score file is byte-identical.

**Post hoc soundness**
- It is clearly labelled and separated from the frozen part.
- The shared subtraction of the S runs does not drive the correlations: a split-half version over disjoint seeds gives nearly the same values.
- The per-probe correlations are not just a length effect: within a length they are 0.80, 0.87, 0.84 and 0.89.

**Deviations:** I found none beyond the output folder that the note already discloses.

## What I could not verify
- That the analysis was run only once, and that the checks came before the readings were seen.
- The scheduler's own accounting record (I used the job log).
- That the archived B2 copies are identical to the cluster files the job read. Agreement to within 6e-17 makes a difference very unlikely.
- The training data itself. I read the mixing code but did not regenerate the episodes.

I changed nothing in the repository. My scratch scripts are `/private/tmp/claude-501/s/817369473670/scratchpad/review_tld/a.py` and `/private/tmp/claude-501/s/817369473670/scratchpad/review_tld/b.py`.
