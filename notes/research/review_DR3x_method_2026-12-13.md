# DR3x: independent methodological review (2026-12-13), verbatim

Reviewer: a fresh agent, given the proposal (commit b087ce7), DR3's design, results and results review, the CPU
analyses and their outputs, the power simulation, the code paths and the program's rules (shared brief, addenda 4 to
6). It was not given the author's conclusions beyond what the proposal itself states. The responses are in
`DR3x_design.md`, section 7.

---

**Review of `notes/research/DR3x_design.md` (branch research/DR3x, commit b087ce7): independent adversarial methodological review, 2026-12-13**

**What I checked.** I read the proposal, DR3's design, results note and results review, and the program rules: the shared brief and addenda 4, 5 and 6, including the 06:05 log entry in addendum 5 that created DR3x. I also read the post hoc script and its JSON, the power script and its JSON, `DR_datastats.json`, the seed-1400 exposure file, `family.py`, the DR3x configuration, the runner (diffed against DR3's), and `DR3x_analysis.py`.

I recomputed from the committed per-run values and from DR3's raw archive:
- every number in section 2.2;
- the section 2.3 table;
- the section 2.5 correlations;
- the exposure ratios;
- the runtime inputs, from 115 `train_log.jsonl`, `val.json`, `run_meta.json` and `train_meta.json` files.

I also ran four short read-only checks, all on DR3's existing data:
- Q1 without its extreme seed;
- Q1 by registration level;
- the half-widths in the power simulation's resampling;
- the history dependence of the open goal effect at step 156.

**Summary.** The section 2.2 numbers are correct. The runtime is costed honestly, from the same code path on the same GPU type.

The central problem is the interpretation of the proposed test. At step 156 the anti-informed models carry a task-line offset that largely ignores history. On average the retry difference equals the open-twin difference. That is DR3's own account A4′ ("the same offset on settled and open probes"), which DR3 listed separately from spread (A6). So the primary contrast mostly restates the manipulation check. Its expected outcome, E1, is close to certain from data already in hand, and E1 does not bear on the end-of-training conclusion it is said to change.

---

**1. FATAL. The primary contrast cannot tell spread (A6) from a history-blind early offset (A4′). The existing data already indicate A4′ at step 156, so the test has near-zero information gain.** (Sections 3 option C, 4.1, 4.2, 4.6 outcome E1, 2.2 and 2.6.)

*The problem.* Section 4.2 folds "a constant task-line offset that ignores the history" into "Spread (any form)". DR3's design (section 3, account table) lists it as a separate account: A4′, a task-conditional base rate that puts "the same offset on settled and open probes". DR3 used a separate rule to tell it apart from A1. The existing step-156 data show that offset:
- The rm1-minus-rmh retry difference (−0.411) equals the open-twin difference (−0.406). Per seed, the retry difference minus the twin difference averages −0.006 (SD 0.43).
- Within rm1, the per-seed retry effect tracks the twin effect: r = 0.65, and 0.84 without seed 1414. The ratio without seed 1414 is 0.93.
- My check of history dependence at step 156 regressed each seed's open goal effect on the arm's exact data log-odds difference across items. The slope is 0.28 in rm1 and 0.15 in rmh at step 156, against 0.95 and 0.89 at the end. In the informed arms it is already 0.72 to 0.73. The anti-informed exact values vary little across items, so this slope is noisy, but it points the same way: at step 156 the anti-informed arms have mostly learned a history-blind offset.

So "Q1 negative" mostly follows from "the open coupling differs at step 156", which is the manipulation check. The power file shows this: E1 has probability 1.00 at the DR3 values. The post hoc evidence is also not fragile:
- 22 of 23 seeds are negative;
- the Wilcoxon p is 4.5e-6;
- without the extreme seed the mean is −0.31, p 9.5e-6;
- among seeds where both arms register at least 5 nats, the mean is −0.34;
- it is corroborated at step 156 by rm1 minus r0 and by rmh minus r0 (each 22 of 23 negative).

A fresh replication is therefore near-certain to read E1, and E1 adds little.

*The interpretation overreaches as well.* E1's text says the coupling "carries over to failed retries the models register", and that DR3's end-of-training "no reversal" is "then read as a later state, not as absence of spread". DR3's T5 and its results note are about end-of-training models. A step-156 offset on top of about −9 nats of registered failure changes nothing about the trained models. It also has no probability or decision consequence.

*The live ambiguity has moved.* The end-state exposure-matched contrast (rm1 minus rmh = +0.49, 95% interval +0.22 to +0.77) already contradicts both exposure (about 0 predicted) and spread (negative predicted). So "exposure against spread" is no longer the open question. The open question is what produces the end state, and the proposal says it cannot address that.

*Fix.* Do not run option C as framed. Either:
- (a) spend nothing (option E), and correct section 2 as below; or
- (b) redesign around a contrast whose outcome is actually uncertain, then get a confirming review.

Before any GPU spend, compute on CPU from DR3's existing step-156 and step-313 scores:
- DR3's pre-specified log-ratio history rule, per arm and checkpoint;
- the retry-minus-twin difference per arm and checkpoint.

These say directly whether step 156 is in the A4′ regime. Then restate the section 2.6 claim as: "early in training, the anti-informed arms' goal effect is a largely history-blind offset that reaches settled retries; retry exposure does not produce it. A4′ and A6 are not separated."

**2. MAJOR. rm1 and rmh are matched only on the retry exposure ratio. They differ in the marginal task-conditional base rate, which predicts Q1.** (Sections 2.2 "At matched exposure", 4.1 and 4.2, the "Retry exposure" row.)

*The problem.* In `DR_datastats.json`, the retry log ratios are matched: 0.090 against 0.067. Other data features differ by factors of 2 to 3:
- successful aligned takes: 222 against 531 per 20,000-episode set;
- aligned take success rate: 0.0111 against 0.0264;
- carried-object log ratio: −1.85 against −0.89.

A model that learns the base rate of goal-take success given the task line, without conditioning on history, predicts an aligned-line offset proportional to the difference in log-odds between those success rates. That difference is about −0.88 nats between the arms:

$$\operatorname{logit}(0.0111) - \operatorname{logit}(0.0264) \approx -0.88.$$

At step 156 the observed open-twin difference is −0.41, about 47% of that, and Q1 equals it. "Exposure cannot produce that difference" is true only of retry exposure. A data-level base-rate account predicts the difference.

*Fix.* Add the base-rate account to the 4.2 table and say that E1 does not separate it from spread. Report the arms' differences on every relevant data feature beside "matched exposure", from DR3's own seeds if the exposure job runs.

**3. MAJOR. Section 2.2 and 2.6 overstate the "early spread, later removal" reading, and the explanation offered for anomaly 1 is a redescription.** (Section 2.2 heading and "What this shows"; section 2.6 anomalies 1 and 2.)

*The problem.*
- **Removal.** The absolute retry effect falls only in the strong arms: rm1 −0.58, −0.34, −0.05, and rp1 +0.79, +1.02, +0.46. In the mild arms it grows: rmh −0.17, −0.44, −0.55, and rph +0.37, +0.65, +0.64. The falling spread ratio comes mostly from the denominator growing; rm1's twin effect goes from −0.53 to −2.00. "Removed, most in the strongest arms" therefore misdescribes rmh and rph.
- **An unaddressed alternative.** A history-blind offset early (A4′) may give way to the history-conditional coupling (A1), which correctly gives about 0 on retries. A stronger coupling would make the history-dependent signal stronger, so the strong arms would move further from A4′. That produces the same non-monotone end state without any "removal" process. The design cannot separate this from active suppression, and "removal" suggests suppression, which is ESp's topic.
- **Registration.** "The models register these retries strongly by then (5.7 to 6.5 nats)" uses arm means and hides a wide seed range. The smaller registration of each seed's two arms runs from 2.4 to 7.7 nats; 6 of 23 seeds are below 4.
  - The extreme seed, 1414, contributes about a quarter of Q1's mean (−0.41 with it, −0.31 without). Its registration is weak: 3.3 nats in rm1 and 2.4 in rmh at step 156, with neutral retry log-odds about −5. Its rm1 retry effect (−2.89) is three times its twin effect, the pattern expected where the outcome is not registered.
  - Among seeds where both arms register at least 5 or 6 nats, Q1 is −0.34 and −0.28, and the retry difference is 0.13 to 0.20 nats smaller than the twin difference: partial gating by registration. That question belongs to ESp.

*Fix.*
- Give absolute changes beside the ratios.
- Replace "removal" with "decline of the retry-to-twin ratio".
- State the A4′-to-A1 alternative.
- Report Q1 without seed 1414 and by registration stratum.
- Change "Anomaly 1: explained" to "described".
- Hand the registration-gating pattern to ESp explicitly.

**4. MAJOR. The power simulation is dominated by one seed, and its precision figures are unstable.** (Section 4.7; `DR3x_power.py`; `DR3x_power.json`.)

*The problem.* Q1's SD is 0.53 with seed 1414 and 0.25 without it. A 32-draw resample includes that seed with probability 0.76, so the 90% half-width is bimodal: about 0.07 without it, about 0.18 with it. The JSON shows the instability directly:
- The median half-width at n = 16 is 0.144 in the "as DR3" cell and 0.256 in the "shrunk 0.75" cell, yet the two cells differ only by a constant shift, which cannot change the SD.
- Across n the medians are not monotone: 0.144, 0.181, 0.143, 0.144.

The headline figures depend on how often a 1-in-23 outlier recurs:
- E2 under the exposure account, 0.65;
- E1 at half the effect, 0.54;
- "median half-width 0.14".

With the outlier-free SD of 0.25, a true mean of 0 gives E2 almost always at 32 seeds. A single new outlier in the fresh data would flip readings between E2 and E4.

Three further distortions:
- Shrinking "by a share of the mean" uses a mean inflated by the outlier; the median is −0.29.
- In the shrink scenarios the twin difference is not shrunk, although under A4′ the two move together.
- Step 156 was chosen as the point of largest post hoc disagreement, so the winner's curse applies.

*Fix.*
- Add parametric sensitivity runs: normal and t with 3 degrees of freedom, at SD 0.25 and 0.53.
- Report the scenarios with and without seed 1414.
- Shrink Q1 and the twin difference together.
- Pre-specify how a single extreme seed is handled. Either make a robust estimator the primary (Hodges–Lehmann with the Wilcoxon test, or a 10% trimmed mean), or keep the t test and state its sensitivity in advance.

**5. MAJOR. The outcome table's interpretations are not licensed, and rows are missing.** (Section 4.6 table; `OUTCOMES` and `outcome()` in `DR3x_analysis.py`.)

*The problem.*
- **E1.** See finding 1.
- **E2.** It says "the DR3 note's exposure reading stands for the anti-informed side". It cannot: at the end, the exposure-matched contrast (+0.49, post hoc) already contradicts exposure, and a step-156 null says nothing about the end state.
- **E1 without the manipulation.** E1 does not require the manipulation check to pass. A negative Q1 with no open-twin difference would contradict both A4′ and spread, yet it would be labelled "spread".
- **E3.** It has no candidate account. Registration loss (A7) or arm-specific registration are obvious candidates.
- **Missing row: low-registration driver.** Q1 negative but carried by weakly registering seeds, as in DR3's seed 1414.
- **Missing row: registration differs by arm.** The pooled reading condition can pass while the arms differ in registration, and the arm-level registration difference is not reported beside Q1.

*Fix.*
- Rewrite E1 as "a negative offset at step 156 on settled retries, not produced by retry exposure; A4′ and A6 not separated; no bearing on the end of training".
- Rewrite E2 so that it is confined to step 156.
- Make E1 conditional on the manipulation check, and add an "E1 without the manipulation" row.
- Add the registration-dependent rows, and print the rm1-minus-rmh registration difference beside Q1.

**6. MAJOR. The reading condition is too lax for a claim about outcomes the models register.** (Section 4.6 "no reading"; `analyse()`, the registration condition `R_retry >= LN2`.)

*The problem.* A registration bar of ln 2 (0.69 nats) admits models like DR3's seed 1414 at step 156 (2.4 to 3.3 nats). Yet the interpretation rests on the models "registering" the failures. And because the condition is pooled over both arms, a registration difference between the arms cannot affect the reading at all.

*Fix.* Pre-specify per-run registration as a covariate: report Q1 among seeds with both arms at or above a threshold set now (for example 4 nats), and Q1 regressed on the paired registration difference. Do not move the primary threshold after data.

**7. MINOR. Mislabelled or imprecise numbers in section 2.**
- **Section 2.5, "rank correlation −0.01 … 0.59".** These are Pearson r. The Spearman values are 0.09 (from 1/4) and 0.44 (from 1/2).
- **Section 2.5, "The deepening of all settled log-odds during training (about −9 to −11 nats)".** The change from step 156 to the end is −2.4 to −3.3 nats. The levels move from about −9 to about −11 or −12.
- **Section 2.2, "not supported … at any checkpoint, because the exposure-matched contrast differs from 0 in both directions".** At 1/2 it does not differ (+0.10, p 0.52; not determined). Name the checkpoints.
- **"Outputs committed: `DR3x_posthoc.json` holds every number in section 2".** The checkpoint-wise paired contrasts and their p-values are derivable from `per_run` but are not stored, and the exposure-by-length numbers are in a different file. Store them, or reword.
- **Section 4.9, "about 3 s between runs".** The measured gap in job 7711143 is a mean of 4.3 s (max 14). This is immaterial to the limit but should be corrected.

**8. MINOR. Calling anomaly 3 "settled" is too strong, and the mixture account cannot discriminate between accounts.** (Sections 2.3 and 2.6; prediction X4.)

*The problem.*
- **The mixture account.** The inferred share c is only 0.04 to 0.10, so the account predicts a certain-probe shift of 90 to 96% of the sighting shift. Any account in which the two sets are "scored alike" predicts the same. Its match within 0.02 is therefore not evidence for the mixture as such.
- **Seed-level correlations.** The across-seed correlations of 0.97 to 0.98 reflect how strong each seed's coupling is. They do not show that the two sets are equivalent item by item.
- **Composition.** The two sets differ in history length: certain probes have lengths 2 to 5.
- **A real reduction.** rm1's reduction of 0.12 nats (SD 0.09), largest on the shortest histories, shows the check is partly used. That bears on ESp.
- **Inconsistency.** Section 2.6 calls anomaly 3 settled, yet X4 re-tests it.

*Fix.* Say "described; consistent with open-case coupling on outcomes barely distinguished from sightings". Compare at matched history lengths. Drop the mixture framing or call it a restatement. Flag the length-dependent reduction to ESp.

**9. MINOR. The exposure-by-length check and the exposure bound are weak.** (Section 2.4.)

*The problem.*
- **One seed is too noisy.** In a single seed, per-length counts run from about 129 to 637, so the standard error of a per-length log ratio is about 0.06 to 0.12. Variation of ±0.1 is noise. At the stated upper sensitivity of 5 nats per unit, an undetectable exposure difference of 0.1 could produce 0.5 nats. The one-seed table cannot rule out a length-related exposure pattern.
- **The bound's assumption.** The 1-to-5 nats-per-unit bound comes from informed-side arm means. It assumes spread and exposure do not act in opposite directions there.
- **Ambiguous wording.** "Exposure by step" can be read as training step.

*Fix.* Compute the expected counts by history length exactly from the generator (DR's family posterior), or pool many seeds in the ICE CPU job. State the bound's assumption. Rename to "by history length".

**10. MINOR. The rejection of option B uses reasoning that applies equally to option C.** (Section 3 table, rows B and C.)

*The problem.* B is rejected as "likely positive, uninformative if not". C has the same profile: E1 has probability 1.00 at the DR3 values, and X2, X3 and X5 are equally near-certain given the step-156 data. Meanwhile B's "can never confirm its rival" mostly reflects the existing end-state data, which already contradict exposure (+0.49).

*Fix.* Compare the options by how likely each outcome is to change a stated conclusion, and say plainly that "spend nothing" wins on that criterion (see finding 1).

**11. MINOR. The definition of a usable seed differs from the text.** (Section 4.6 "never drops a run from one arm"; `analyse()`, which keeps only seeds that are usable in both arms.)

*The problem.* An unusable run in one arm silently drops the whole seed from Q1 (pairwise deletion).

*Fix.* State this, and report the dropped seeds and arms.

**12. MINOR. Runtime and cost.** (Section 4.9.)

*What checks out.* The figures are measured on the same runner, model and GPU type, and they match the logs:
- training log at step 160: 50.0 s (max 56.4);
- training log at step 140: 33.4 s, which implies about 37 s to step 156;
- final scoring: 23.8 s;
- data generation: 17.1 s;
- full-run wall time: 220 s.

A stopped run is about 88 to 92 s plus about 4 s between runs. The 2:10 limit holds even at the worst case.

*What does not.* The "H100 about 15% slower" figure is not measured. DR3's calibration job 7709979 ran this runner on an H100 and should be used. On an H100, a time budget that completes fewer seeds lowers power. State the minimum seed count and the power at 24 seeds for that case.

**13. MINOR. Compliance with the program rules.**
- **The fuller version exceeds the envelope.** At 3.08 GPU-h it is above the "at most one GPU experiment ≤ 2.4 GPU-h" set for DR3x in the 06:05 entry of addendum 5. Addendum 6 pools the hours, but DR3x is not one of the owner's five sprint items, so it competes with DR3p, ESp and W2s2 for the 6 GPU-h. Recommend the fuller version not be offered.
- **The presentation summary is missing.** Addendum 5 requires `DR3x_proposal_summary.md`, and it is absent.
- **CPU analyses ran on the laptop.** Addendum 5 says "Run CPU analyses as ICE CPU jobs". The runs took 17 s and 41 s, but they were analyses, not tests.
- **Overlap with ESp.** ESp's topic (registration against suppression) is touched beyond option A, by the "removal" narrative and by any registration-stratified Q1 (findings 3 and 6). Flag this.
- **Fresh seeds and probe seed.** Seeds 1500 to 1539 and probe seed 2033: I found no collision in the local research refs. The labels "exploratory, post hoc in origin" are correct throughout.
- **Planning, scale, deadlines.** There is no planning content and no scale claim. The deadlines are compatible with the addendum 6 timetable.

---

**Verdict: do not run as proposed.** Spend nothing (option E) and correct section 2 per findings 1, 3 and 7 to 9. If the owner still wants GPU work from DR3x, redesign it around a contrast that separates A4′ from A6, or that addresses the end state, and get a confirming review before any freeze.
