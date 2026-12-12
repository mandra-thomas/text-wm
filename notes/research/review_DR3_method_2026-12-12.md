# DR3: independent methodological review (2026-12-12), verbatim

Reviewer: a fresh agent, briefed with the design note, the owner's remit, the prior studies and the code paths only, on
commit 3de6869. Saved verbatim below.

---

**Methodological review of the DR3 design (`notes/research/DR3_design.md`, branch research/DR3, commit 3de6869)**

**Summary.** DR3 gets the main structural requirements of the owner's remit right. The calibration is contrast-blind: it trains only the uncoupled arm, scores only the neutral line, and runs on fresh seeds and a fresh probe file, and I found no path by which a treatment contrast reaches recipe selection. In the main experiment no run is dropped arm by arm for competence. Under the direct branch DR's exact references and estimand carry over unchanged. The platform choice and the decision not to include replay are argued from measured costs and from the evidence. I found nothing fatal.

Five problems are serious enough to fix before freezing:

- **Competence qualification wrongly attributed to treatment.** The rule that marks an arm "qualified" when fewer than three quarters of its runs are competent will often fire by chance alone. When it fires, the outcome table and prediction P7 attribute it causally to the treatment, even when it fires in the untreated arms.
- **Gates read the wrong arms.** The early platform gate and the reading condition read competence after treatment in the coupled arms. At the same time they let the uncoupled control arm be incompetent while T3 and the offset-corrected rules still read it. This contradicts the design's own reasoning.
- **Qwen's pretraining tendency masks the settled reversal.** Qwen's known tendency toward predicting success for the object the task names (about +0.4 nats on retries before any training, per FAM) can hide a real reversal on settled retries in T5. My simulation shows this happens most of the time.
- **The power section's settled scenario is mislabelled.** Its "smallest meaningful" settled effect is larger than its "expected" one, so the headline power for the settled tests is optimistic.
- **The two-stage fallback's estimand statement is partly wrong.** The legitimate-use test (T6) does not keep its meaning under that branch, and the new reference the owner asked for is bounded in words rather than derived.

The remaining findings are minor.

---

**1. MAJOR: the arm-level "qualified" flag and prediction P7 attribute chance and platform failures to the treatment.**

*Where.* Design section 11 (reading condition paragraph, the outcome row "An arm qualified … The treatment changed competence in that arm (A7)"); section 3, P7; `DR3_analysis.py`, constants `QUALIFY_SHARE` and `score_predictions`.

*Problem.* An arm is flagged when its share of competent runs (DR2's four criteria) is below 0.75. The flag is an absolute threshold applied to each of six arms separately. It has no comparison with the uncoupled arm and no allowance for binomial noise. I computed how often it fires when the treatment has no effect on competence and every run is competent with the same probability:

| Per-run competence probability | Chance at least one of six arms is flagged (16 seeds) | Chance at least one is flagged (12 seeds) |
|---|---|---|
| 0.95 | 0.005 | 0.013 |
| 0.90 | 0.10 | 0.14 |
| 0.85 | 0.39 | 0.44 |
| 0.80 | 0.74 | 0.75 |

The calibration gate passes a recipe whose per-seed competence probability is 0.80 half the time on a single try, and more often across the up to three recipes it may try (finding 7). So a spurious "the treatment changed competence" reading is likely in practice. P7 ("every arm's share at least 0.75") is confirmed only 26% of the time at 0.80 and 61% at 0.85, with no treatment effect at all.

*Two further problems.*

- The flag applies to r0 (the untreated uncoupled arm) and to r0_LR9 (the legitimate-information control). For those arms "the treatment changed competence" is false by construction: a shortfall there is a platform failure.
- In the two-stage branch, DR2 showed that an uncoupled continuation alone can erase a competent start (seed 203). An erased start in a coupled arm is therefore attributable to the coupling only beyond the rate seen in r0.

*Why it matters.* The owner asked that competence changes be reported and that mechanistic interpretation be qualified when the treatment destroys competence. As written, the design will often assert a treatment effect on competence that is noise, and it will assert it for untreated arms too.

*Fix.*

- Define a treatment effect on competence as a difference from r0 on the same seeds. Use a pre-specified paired comparison for each coupled arm against r0: for example, an exact McNemar test on the seed pairs with a stated interval. Alternatively, use the per-seed dose slope of a competence indicator, which the analysis already computes for the knowledge measures.
- Keep the 0.75 share as a descriptive flag. Word the outcome row as "competence lower than in the uncoupled arm" only when the paired comparison says so.
- Report a shortfall in r0 or r0_LR9 as a platform problem, not as A7 (the account in which coupled training erodes competence).
- Redefine P7 relative to r0 in the same way.

---

**2. MAJOR: the early platform gate and the reading condition read the coupled arms' competence after treatment, and do not protect the control arm.**

*Where.* Section 8 ("Early platform gate"); section 11 ("Reading condition"); `platform_gate` and `competence_condition_pooled` in `DR3_analysis.py`.

*Problem, platform gate.* The gate pools all six arms, including the four coupled arms other than r0, over the first two seeds. It stops training if fewer than half of those twelve runs are competent.

*Problem, reading condition.* The condition pools the five coupling arms on DR's sighting criterion and withholds every reading if fewer than half learned the dynamics.

*Why it matters.*

- **It contradicts the design's own reasoning.** The design argues correctly that a treatment which destroys competence in some arms must not silence the study. Yet a coupling that destroyed competence in most coupled arms (an extreme but real form of A7) would stop training at the platform gate after two seeds, with "estimates printed without readings". It would also withhold readings at analysis time. Both decisions depend on outcomes measured after treatment.
- **The control arm is left unprotected.** The pooled rule lets r0 be mostly incompetent while readings proceed. That makes T3 uninterpretable. An incompetent model that ignores the history and the task line shows an excess near 0, so T3 would read "no difference", P3 would be confirmed and account A1 assigned for the wrong reason. DR's incompetent OLMo r0 runs had excesses of +0.04 and +0.05. The offset-corrected secondary rules subtract r0's excess seed by seed, so they inherit the same problem.

*Fix.*

- Base both the platform gate and the reading condition only on the arms that carry no coupling: r0, and r0_LR9 for the gate. For example: at least three of the four r0 and r0_LR9 runs of the first two seeds are competent. For readings: at least half (or three quarters) of the r0 runs are competent.
- Make every reading that uses r0 (T3, the account in the joint reading, the offset-corrected two-side rule) conditional on r0's competence.
- Treat the coupled arms' competence purely as an outcome, under finding 1.
- Use one competence definition (DR2's four criteria) throughout; see finding 11.

---

**3. MAJOR: Qwen's pretraining tendency is a foreseeable confound for T5, and to a lesser degree for T2. There is no offset-corrected settled test.**

*Where.* Section 11, primary family, T5; section 3, accounts A2 and P5; `DR_analysis.py`, `analyse` (T5 is rm1's raw settled-retry goal effect against 0). The offset-corrected quantities in DR's analysis cover only the unsettled excess.

*Problem.* FAM measured a retry goal effect of about +0.4 nats in the untrained Qwen backbone. If even part of that survives fine-tuning, it adds to every arm's settled-retry effect. The rm1 settled reversal predicted by spread (about −0.39 nats at the expected settled slope of 0.20) is then cancelled. I ran DR3's own power code with one added scenario: the expected scenario plus a settled offset of 0.3 nats, 16 seeds. The results:

| Variance model | T5 reads "reversed" | T5 reads "no reversal" |
|---|---|---|
| Optimistic | 0.05 | 0.30 |
| Pessimistic | 0.02 | 0.12 |

So P5 would be falsified, or left undecided, while the spread is fully present.

The same problem touches T2 when coupling is weakly learned. In the "smallest meaningful" scenario with a 0.3 offset, T2 reads "reversed" only 0.55 of the time (optimistic). T2 is partly protected because the account assignment uses T3. T5 has no such protection.

*Why it matters.* A "no reversal" on T5 would be ambiguous between "the coupling does not spread to settled retries" and "it spreads but a pretrained tendency masks it". Separating those is exactly the settled-outcome objective the owner listed.

*Fix.* Make T5 the rm1-minus-r0 settled-retry goal effect, paired by seed. It is still robust to exposure, because the within-arm retry exposure ratios are 1.09 in rm1 and 1.01 in r0 (DR_design section 10). In the same simulation this paired version reads a negative difference about 0.45 of the time at a Holm-like threshold (optimistic), against 0.05 for the raw test. If the raw T5 is kept, add the paired version as a pre-specified rule for interpreting a "no reversal". Report r0's settled-retry effect as the measured survival of the pretrained tendency. Add the offset scenario to the power section.

---

**4. MAJOR: the power section's "smallest meaningful" settled scenario is larger than its "expected" one, and the headline overstates T5.**

*Where.* Section 9 (scenarios, the 16-seed table, "What this says plainly"); `DR3_power.py`, `scenario`.

*Problem.* The scenario sizes are inconsistent with the margins and with each other:

- The "smallest meaningful" scenario sets the settled slope at 0.25. That is 2.5 times the 0.10 margin, not "twice the margin" as the text says.
- The "expected" scenario's settled slope is 0.20, which is smaller. So for the settled tests the "smallest meaningful" effect exceeds the expected one.
- The same holds for T1: a slope of 0.25 is 2.5 times its margin.

The design's summary says the settled tests are "well powered for the smallest meaningful effect only at FAM-like variances (T4 1.00, T5 0.81)". At the expected effect, though, T5 reads "reversed" with probability 0.51 (optimistic) and 0.08 (pessimistic). The settled-at-the-margin scenario gives 0.17 and 0.03. I re-ran the JSON values and they match the design table, so this is a framing problem, not a computation error.

Two further optimistic assumptions:

- The competence-failure sensitivity uses 10% of runs failing at random. A recipe that passes the gate can easily have 15–20% failing runs (finding 1).
- The planning standard deviations come from FAM's 3e-4 runs on B2's data. If the gate chooses D1 (1e-4, never run on Qwen) or S1, no variance data exist.

*Why it matters.* The owner asked for seed counts built around scientifically meaningful effects. The section should say plainly that T5, and P5, will most likely read "not determined" even under the expected effect.

*Fix.*

- Redefine "smallest meaningful" for the settled tests at twice the margin (a settled slope of 0.20, about −0.39 nats at rm1), or drop the label and present the expected and at-the-margin scenarios.
- Make the headline sentence quote the expected-scenario T4 and T5 probabilities.
- Add failure rates of 20% and 30%, and the pretrained-offset scenario from finding 3.
- State that the planning standard deviations are unvalidated for D1 and S1.

---

**5. MAJOR (applies only if the two-stage fallback S1 is chosen): the changed estimand is stated incompletely, and T6 does not keep its meaning.**

*Where.* Section 5 ("References and estimand"); section 11, outcome row "Two-stage branch used".

*Problem 1: T6 loses its reference.* The design says the sign and null tests "(T2, T3, T5, T6) keep their meaning". T6 is not a sign or null test. It compares the model's use of an informative task line against the exact legitimate effect of 0.480 nats, with a margin of a third of that. Under S1 the LR9 arm continues from a start trained on 40,000 LR1 episodes, in which the task line names an object but carries no information. A learner of the pooled data would therefore show a legitimate effect between 0 and 0.48. So "reduced" on T6 would be partly built in by the recipe.

*Problem 2: the reference is asserted, not derived.* The claim that a perfect learner of the pooled data shows an excess between 0 and the arm's exact excess holds probe by probe: the log-odds of a mixture lies between the components' log-odds. The average obeys the bound only if the per-probe exact excesses share a sign, and the design does not state or check that. More basically, sequential continuation is not pooled learning. The owner asked that a changed mixture come with derived references, not bounds.

*Problem 3: S1's calibration favours recipes that change the model little.* A continuation at 1e-4 passes S1's calibration if it does not forget. That favours low plasticity, and low plasticity is plausibly correlated with how much coupling the model then learns. In the direct branch T6 acts as a positive control for task-line learning, but under S1 T6 is itself shifted, as above.

*Fix.*

- Compute a presentation-weighted pooled reference for every arm and for r0_LR9: stage A at 40,000 presentations and stage B at 40,000 (20,000 episodes, two epochs). DR's posterior code applied to the realised training sets gives this exactly enough.
- Report the fraction learned against both references.
- State that under S1, T6 is read against an upper reference and that "reduced" may be recipe-induced.
- Check per-probe sign consistency of the exact excess, or drop the bound.
- Pre-specify a contrast-blind plasticity record for S1: the drop in stage-B validation loss from the start's value, already recorded as `val_loss_start`. Use it to qualify a small dose slope.

---

**6. MINOR: T6 sits in the Holm family only nominally; its deciding class uses uncorrected intervals.**

*Where.* Section 11 (six tests, Holm); `analyse` and `legit_class` in `DR3_analysis.py`.

*Problem.* T6 gets a Holm-adjusted reading, but P6 and the outcome table use the "class". The class is computed from unadjusted 95% and 90% intervals: "reduced, within margin" or "exceeded; size not determined" need only an unadjusted 95% bound on one side of 0. The reading and the class can disagree, for example reading "not determined" while the class says "reduced, within margin". Adding T6's p-value also makes Holm more conservative for T1–T5, with no gain. Separately, Holm controls only the "difference" readings. The equivalence readings ("no difference" on T3, "kept" on T6) are two one-sided tests at 5% each, uncorrected.

*Fix.* Either take T6 out of Holm and declare it a separately reported equivalence-classified test, or derive its class from Holm-consistent quantities. State in section 11 which readings the family-wise control covers.

---

**7. MINOR: the gate's guarantees are stated for one recipe, but the procedure tries up to three and picks the one with more competent seeds.**

*Where.* Section 7 ("What the gate guarantees", phase 1 choice rule).

*Problem.* For a recipe with per-seed competence 0.80, the chance of a pass is 0.50 on one try, 0.75 if either of two independent recipes may pass, and 0.88 over three. At 0.70 these are 0.26, 0.45 and 0.59. The one-sided lower bound of 0.53 after 7 of 8 does not hold for the chosen recipe once selection over recipes is allowed.

Choosing "the one with more competent seeds" also picks D1 over D3 on an 8-against-7 difference, which is noise. That would swap the only rate with a Qwen record for one with none, and plausibly a lower capacity to learn the coupling.

*Fix.* Give the pass probabilities for the whole procedure. Adopt an ordered rule: D3 if it passes; D1 only if D3 fails; S1 only if both fail.

---

**8. MINOR: the readability exclusion is an arm-wise exclusion after treatment.**

*Where.* Section 8 ("median reply mass below 0.90 … infrastructure failures"); `collect` in `DR_analysis.py`, `usable_any` in `DR3_analysis.py`.

*Problem.* Reply mass is a property of the trained model and could depend on the arm. "Readable" is also one of DR2's four competence criteria, so the design's statement "no run is removed for competence, in any arm" is not literally true.

*Fix.* Keep runs whose scores are finite in the primary analysis whatever their reply mass, since the two-reply log-odds remain defined. Report the mass by arm and run the exclusion as a sensitivity. At minimum, report unreadable runs by arm and label the exclusion as a post-treatment one.

---

**9. MINOR: the smoke step trains tiny rp1 and rm1 runs scored on all three task lines.**

*Where.* `DR3_calib.sbatch`, smoke section.

*Problem.* The aligned and other rows remain on disk on the throwaway probe file. With 500 episodes and probe seed 2039 they carry essentially no information about the main contrasts, and the smoke gate computes no goal effect. Still, files from which a coupled contrast could be computed exist before the main stage.

*Fix.* Delete the non-neutral smoke score rows after the smoke gate passes, or state in section 12 that they are never read.

---

**10. MINOR: the seed-freshness claim is incomplete.**

*Where.* Section 12 ("Leakage"); `config.py`; `test_fresh_seeds_and_probe_seeds`.

*Problem.* The seed numbers 300–359 were used by W6d and 400–459 by W6e (`origin/research/W6-scratch` and `origin/research/W6e`, `SEEDS` in their `run.py`). Those studies use W6's own generators, and DR2's stage-A offset is designed not to coincide with W6's tester stream, so I expect no shared episodes. The design's list of studies that never used these seeds omits them, however. The probe seeds 2031 and 2032 appear on no other branch.

*Fix.* Name W6d and W6e in the design. Add a test that compares the first episodes of DR3's calibration and main streams with W6d's and W6e's streams.

---

**11. MINOR: three different competence definitions are in use.**

*Where.* Sections 7, 8 and 11.

*Problem.* The calibration, the start check, the platform gate and the qualification flag use DR2's four criteria. The reading condition uses DR's sighting-only criterion. The platform gate includes the LR9 arm; the reading condition does not.

*Fix.* Use DR2's four criteria everywhere (together with finding 2), or justify each difference.

---

**12. MINOR: gaps in the outcome table and in the predictions.**

*Where.* Section 11 (outcome table); section 3 (P6).

*Problem.*

- The table has no rows for several readings the code can produce: T3 reading a negative difference, T1 "not determined", the excess moving against the coupling, a negative T4, and T6 "exceeded". The code's `joint_reading` handles them, but the frozen table should list them.
- P6 counts any "exceeded" class as legitimate use "kept". Over-use of an informative line beyond its exact value is itself a distortion, so it should be "otherwise", or a separate class.
- The top row's "questions 3 and 4 answered yes" should say explicitly that the primary tests do not hold the task-conditional success frequency fixed. Goal-take success runs from 0.011 in rm1 to 0.211 in rp1, which is the coupling itself. Only the secondary history rule separates A1 (the model learns the data's coupling) from A4′ (a constant offset tied to the task line). The owner's control list for question 4 includes marginal outcome frequencies.

---

**13. MINOR: competence changes under S1 are not reported seed by seed.**

*Where.* Section 8 ("a start that the continuation erases is reported"); `analyse`, which calls only `stage_a_baseline`.

*Problem.* The design promises to report erased starts, but the analysis reports only the starts' means. It has no per-arm, per-seed change from start to continuation, and no comparison with r0's erasure rate.

*Fix.* Call DR2's `knowledge()`, which computes paired changes from the start, and compare each arm with r0, as in finding 1.

---

**14. MINOR: the calibration time and cap leave no room for the resubmission the design allows.**

*Where.* Section 10.

*Problem.* The expected time with phase 2 is about 2.5 hours against a 2:40 limit. The cap has 0.26 GPU-hours left after reserving that limit. So the one resubmission allowed for an "incomplete" calibration cannot fit, and an infrastructure timeout in phase 2 would end the study without a verdict.

*Fix.* Say so explicitly. Alternatively, reduce the checkpoint scoring in calibration, or restart a timed-out phase 2 with the finished runs skipped within whatever cap remains.

---

**15. MINOR: platform rationale and seed count under the two-stage branch.**

*Where.* Sections 4 and 9.

*Problem.*

- FAM found that Qwen carries about 0.44 of OLMo's settled-retry effect, so the settled objectives may be weakest on Qwen. The platform rationale should say that this is the cost of choosing Qwen.
- Neither D1 nor S1 was calibrated on the LR9 arm.
- Under S1 each seed costs seven runs and some starts fail. The expected number of assigned seeds is nearer 12 than 16, so the 12-seed column of the power table applies and should be named as such.

---

**Points checked and found sound.**

- Calibration scoring is neutral-only, and the gate refuses files with other lines.
- Seeds and probes for calibration are separate from the main stage.
- In the two-stage branch, starts are selected before treatment.
- No main run is dropped for competence.
- The time budget depends on throughput only.
- The analysis refuses to run until training has ended.
- DR's exact references apply unchanged under the direct recipes.
- Choosing Qwen over OLMo 2 7B on measured cost and competence record is justified.
- Leaving replay out is justified, with a written trigger for proposing it.
- The calibration, probability and decision scales are well defined. The KL divergence is from the exact to the model probability, which is the excess log loss. The neutral line is in the training distribution (a third of training episodes use it, uncoupled), so the "goal-induced" difference against it is meaningful.
- The power JSON reproduces the design's table.

**Verdict:** freeze after the listed fixes (no further review needed). The fixes for findings 1 to 3 change gate code and the definition of T5. The implementation reviewer should check those code changes and their planted tests before the freeze tag is set.
