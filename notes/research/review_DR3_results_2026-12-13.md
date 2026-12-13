# DR3 results note: independent adversarial review (2026-12-13), verbatim, with responses

Reviewer: a fresh agent, given the note (commit 64545cd), `DR3_metrics.json` and `DR3_report.md` (checksums verified),
the frozen design, the run record, the design reviews, the analysis code and the owner's reporting rules. It was not
given the author's conclusions. The review is saved verbatim below, followed by the responses.

---

**Review of `notes/research/DR3_results.md` (commit 64545cd) against `DR3_metrics.json`, `DR3_report.md`, the frozen design and DR's frozen analysis code**

**Summary**

I matched every primary, secondary and scale number in the note against the metrics file and the report. The SHA-256 checksums of both files match `SHA256SUMS`. I also recomputed the derived quantities from the per-run values. These all match:

- the primary family T1 to T5;
- T6, the legitimate-use test;
- the joint reading;
- the predictions;
- competence, the platform gate and the reading condition;
- the four-scale tables;
- registration;
- the dissociation count (1 of 69,000);
- the emergence values;
- the comparison with DR.

The coordinator's per-arm counts of 21 or 22 are wrong and the note is right:

- every arm has 23 runs (`per_run_competence` holds 138 entries and `per_run` holds 115 coupling-arm entries);
- every test has n = 23;
- there are no unusable runs;
- the only non-competent run is r0 at seed 1400.

The outcome-table rows for the dose, T3, T4 and T5 are applied correctly, and so are the exposure discriminator and the locked-probe precondition. The confirmatory, secondary, exploratory and post-hoc labels are mostly sound. Comparisons with DR are labelled descriptive and say that the recipes differ. The note makes no claim of scale invariance.

The main problem is the summary of settled outcomes. It says settled effects are "nil in probability and decisions". That is contradicted by the fifth settlement type in B2's balanced settled set, the certain successes, which the note never reports. It is also loose for locked probes.

There are smaller problems:

- T5's "no reversal" class is described with the wrong criterion and then softened.
- One standard deviation is wrong.
- The claim about which side is "learned more fully" holds on the log-odds scale only.
- One decision-scale sentence is misattributed.
- The calibration ranges have no verifiable source.
- Some pre-specified quantities are omitted.

**Findings**

**1. MAJOR: the settled-outcome summary is contradicted by the certain-success probes, and locked probes are not "nil" in probability.**

Section 11 says: "On settled outcomes the effect is large in nats for several types, but nil in probability and decisions."

B2's balanced settled set has five types: retry, locked, carried, elsewhere and certain. A certain probe is one where the object was seen in this box and the box is unlocked, so success is certain under every task line and the correct goal effect is 0. DR's frozen metrics compute this type (`G_certain`, `Gp_certain`, `flip_up_certain`, `flip_down_certain`), and DR's pre-specified scales include decisions flipped on settled probes in each direction. The automatic report does not print it, and the note omits it.

From `secondary` in the metrics file, the certain-success values are:

| Arm | Goal effect, nats (95% CI) | Goal effect, probability (95% CI) | Decisions flipped toward failure (95% CI) | Decisions flipped toward success |
|---|---|---|---|---|
| rm1 | −1.31 (−1.46 to −1.16) | −0.257 (−0.281 to −0.234) | 0.46 (0.36 to 0.56) | — |
| rmh | −0.56 | −0.101 | 0.082 | — |
| r0 | +0.09 | +0.016 | — | 0.023 |
| rph | +0.54 | +0.065 | — | 0.023 |
| rp1 | +0.59 | +0.071 | — | 0.022 |

In rm1, under the neutral task line the model gives these probes a predicted success of 0.77; under the aligned line it gives 0.53. On locked probes the probability effect is −0.023 (−0.026 to −0.020) in rm1 and +0.019 (+0.016 to +0.022) in rp1. That is small, but it is not nil.

An honest qualifier belongs beside these numbers. Certain probes have no twin, so their registration cannot be measured. The neutral-line prediction on them is about 0.77 to 0.84 in every arm, against an exact value of 1. So the models do not treat them as settled, and the effect is plausibly the open-case coupling (B2 design: "a settled history may not be settled for the model").

Fix:
- Add a certain-success column to the section 7 table and a row to the decision scale in section 6. Mark both as computed for this note from DR's pre-specified per-run metrics.
- Rewrite the section 11 sentence. On the four settled-failure types, the goal effect is large in nats but small in probability (at most about 0.02, on locked probes, and below 0.001 on retries), with no decision changes. On certain successes, which the models do not register as certain, rm1's aligned line lowers predicted success by 0.26 and flips 46% of decisions toward failure.

**2. MINOR: the locked-probe interpretation needs the weak-registration caveat.**

Section 7 says: "So the locked settled effect follows the coupling in a type where exposure differs little."

The precondition is met: every arm's 95% lower bound for lock registration is above the 0.69-nat bar (ln 2), the lowest being 0.75 in rmh. But lock registration is weak:
- arm means are 0.85 to 2.12 nats, against 8.4 to 9.6 for retries;
- the share of lock items registered at the bar is only 0.69 in rmh, 0.71 in r0 and 0.82 in rm1 (`registered_items_locked`);
- the locked effect is 0.6 to 1.1 times the open-twin effect (for example −1.70 against −2.03 in rm1).

Part of the locked effect may therefore be the known effect on outcomes the model still treats as open. The locked exposure ratio also moves in the same direction as exposure would predict, just over a small range.

Fix: add these numbers and say that the locked slope cannot be separated from incomplete registration. Then state in section 11 what the locked result does and does not add.

**3. MINOR: T5 is described with the wrong criterion, and its null is softened.**

Section 3 says: "The exposure-robust settled test reads 'no reversal': the 90% interval lies within ±0.25 nats."

Section 11 says: "...reads 'no reversal' at the margin, so spread of the coupling to failed retries is not established here."

In DR's frozen `direction_class`, "no reversal" means the 90% interval's lower end lies above −0.25 nats, so a reversal larger than the margin is excluded at one-sided 95%. The interval lying inside ±0.25 is the criterion for the separate two-sided reading "no difference". T5 meets both: −0.249 to +0.184.

"Not established" turns a pre-specified exclusion into an absence of evidence. That is softer than what the test says.

Fix: write that T5 reads "no difference" and its direction class is "no reversal", which excludes, at the boundary (by 0.0014 nats), a settled-retry reversal larger than 0.25 nats in rm1 relative to r0. Prediction P5 is falsified. Together with the carried slope, which is consistent with exposure, the pre-specified retry evidence favours exposure over spread for retries.

**4. MINOR: one wrong standard deviation, and unmarked computed counts.**

Section 9 says: "rm1's is centred on 0 and widely spread across seeds: SD 0.60, from −1.29 to +0.82, with 9 seeds below −0.25 and 11 above +0.25."

The standard deviation of rm1's raw retry effect over seeds is 0.64 (computed from `per_run`). The figure 0.60 is the standard deviation of the paired T5 values. The range, the counts and "21 of 23" for rmh are correct, but they are computed for the note and not marked as such. Neither is the planning value "about 0.56" in section 3.

Fix: change 0.60 to 0.64, and mark these figures as computed for this note.

**5. MINOR: "learned more fully" holds on the log-odds scale only.**

Section 8 says: "The anti-informed side is learned *more* fully than the informed side, by both references."

Section 10 says: "...and on the side learned more fully."

On the probability scale the order reverses. The model's probability excess divided by the exact probability excess is 0.75 for rm1 (−0.134 against −0.178) and 0.86 for rp1 (0.170 against 0.197), computed from the metrics. The pre-specified rule's output is "not separated by the two references"; the sentence quoted above goes beyond that rule.

The section 8 table also has a labelling problem. It pairs uncorrected fractions (0.96 and 0.83) with an offset-corrected difference (−0.157). The uncorrected difference is −0.131 (−0.186 to −0.077).

Fix:
- label the sentence descriptive and "in nats";
- add the probability-scale fractions;
- qualify the matching sentence in section 10;
- either show offset-corrected fractions or label the columns.

**6. MINOR: one decision-scale sentence is misattributed.**

Section 6 says: "In rm1 the aligned line turns 19% of unsettled predictions from success to failure, and adds about 9.5 points of decision error."

The aligned line's own decision error is 0.203, against 0.013 on the neutral line, so it adds about 19 points. The 0.095 is the goal-induced part, which is the mean of the aligned and other lines minus the neutral line. Also, the flips are counted aligned against other (`flip_down_unsettled`), not against the neutral line.

Fix: reword with these values and definitions.

**7. MINOR: the knowledge-erosion wording.**

Section 7 says: "Registration is stronger on the informed side... Nothing indicates that coupled training eroded knowledge."

For retries the pattern is different: the anti-informed arms register less than r0, while the informed arms match r0. Retry registration is:
- 8.38 (8.13 to 8.63) in rm1;
- 8.89 in rmh;
- 9.60 (9.13 to 10.08) in r0;
- 9.54 in rph;
- 9.60 in rp1.

The AUC dose slope is +0.0035 (+0.0028 to +0.0043).

Fix: say there is no erosion by the design's criteria. The sighting slope of 0.018 is within the 0.05 allowance, every registration is far above the bar, and no arm is lower in competence than r0. Then state that retry registration in rm1 is about 1.2 nats below r0's, which is still above 8 nats.

**8. MINOR: the summary drops the margin and overstates competence.**

Section 11 says: "There is no excess without coupling" and "competence is intact in every arm."

T3's reading is "no difference" within ±0.25 nats. Its 90% interval (+0.001 to +0.043) lies above 0, and r0's probability excess is +0.005 (+0.002 to +0.009). One r0 run, at seed 1400, was not competent.

Fix: write "no excess beyond the ±0.25-nat margin (T3: no difference)". Write that no coupled arm is less competent than r0, and that one r0 run failed.

**9. MINOR: the calibration ranges have no verifiable source.**

Section 2's table gives "D1 (1e-4) | 0.75 to 0.85 | 6.3 to 9.1 | 0.96 to 0.97". The per-recipe ranges are not in `DR3_metrics.json`, where `calib_gate.per_recipe` holds counts only, nor in `DR3_report.md`. The run record gives "per-run sighting prediction 0.78 to 0.90" next to retry and AUC ranges that span both recipes. That conflicts with a D1 minimum of 0.75.

Fix: cite `gate_calib.json` as the source and reconcile the two records.

**10. MINOR: some pre-specified quantities are omitted.**

These should be added, labelled as in the design:

- The paired rm1-minus-r0 excess, −1.887 (−1.964 to −1.809). Design section 11 says it is "printed beside" T2.
- The length gradients against their exact values, which bear on the history rule. The model's gradients are about 1.4 to 2 times the exact ones:

| Arm | Model length gradient | Exact |
|---|---|---|
| rp1 | +1.04 | +0.70 |
| rm1 | −0.39 | −0.19 |
| rph | +0.30 | +0.22 |
| rmh | −0.21 | −0.11 |

- rm1's retry effect during training: −0.58 at 1/4 and −0.34 at 1/2 of training, which is relevant to the exploratory discussion of rm1 in section 9.
- The per-line decision error.

**11. MINOR: sources for exposure ratios and cross-study numbers.**

The within-arm exposure log ratios in sections 7 and 9 (retry 0.09 and 0.07; locked −0.11 to +0.08) come from DR's training-set counts on DR's seeds 0 to 7 (`DR_datastats.json`), not from DR3's training sets. The comparison with Qwen's untrained +0.4 nats from FAM in section 7 is a cross-study comparison, and so is "the pattern DR saw in OLMo" in section 2.

Fix: state the source of the exposure ratios, and label both comparisons as descriptive.

**12. MINOR: storage overrun and the run record.**

Section 12 reports 9.7 GB of storage. The design's worst case was about 7 GB, and 8.5 GB of free space was confirmed, but 23 seeds ran rather than 16. This is not a rule deviation, but it should be stated. `DR3_runs.md` also has no entry for the main job's outcome or the analysis job.

**13. MINOR: undefined terms.**

These terms appear without definition: d_z, Holm, LR1, LR9 (only partly defined), and "B2's information arms".

**Verdict: push after the listed fixes.**

---

## Responses

Every number the review cites was checked against `DR3_metrics.json` before acting, and all match.

| Finding | Response |
|---|---|
| 1 (major). Certain successes omitted; "nil in probability and decisions" wrong; locked not nil | **Adopted.** Section 6 gains a certain-success table (nats, probability, flips in each direction, neutral and aligned predictions), marked as computed from DR's pre-specified per-run metrics, with the qualifier that the models do not treat these probes as certain. Section 7 gives the locked probability effects. Section 11 is rewritten: small in probability on the four failure types, with no decision changes; on certain successes rm1's aligned line lowers predicted success by 0.26 and flips 46% toward failure. |
| 2. Locked caveat | **Adopted.** Lock registration means, the item shares registered, and the locked-against-twin sizes are given (rm1 twin −2.02 in the metrics; the review's −2.03 is the unrounded −2.025). The locked slope is stated as not separable from incomplete registration, in sections 7 and 11. |
| 3. T5 criterion and softening | **Adopted.** T5 is now reported as reading "no difference" with direction class "no reversal", excluding a reversal larger than 0.25 nats at the boundary. The retry evidence "favours exposure over spread"; P5 is falsified. |
| 4. SD and computed counts | **Adopted.** SD 0.64; the counts and the 0.56 planning value are marked as computed for this note. |
| 5. "Learned more fully" in nats only | **Adopted.** Section 8 keeps the rule's output as the reading, labels the comparison descriptive and in nats, adds the probability-scale fractions (0.75 and 0.86), and labels uncorrected and offset-corrected columns. Section 10 is qualified. |
| 6. Decision sentence | **Adopted.** A per-line decision-error table is added and the sentence reworded (aligned 0.203 against neutral 0.013; goal-induced 0.095; flips counted aligned against other). |
| 7. Knowledge wording | **Adopted.** "No erosion by the design's criteria", with the three criteria; retry registration in rm1 about 1.2 nats below r0's, still above 8. |
| 8. Summary margin and competence | **Adopted.** |
| 9. Calibration source | **Adopted.** `gate_calib.json` is cited; the run record is corrected to give the D3 and D1 ranges separately. |
| 10. Omitted pre-specified quantities | **Adopted.** The paired rm1-minus-r0 excess is beside T2. Length gradients are added to section 8, with the note that part of the history rule's slope reflects a stronger length dependence than exact. rm1's retry effect during training is in section 9. Per-line decision error is in section 6. |
| 11. Sources | **Adopted.** The exposure ratios are attributed to `DR_datastats.json` (DR's seeds; DR3's arms have the same distributions). The FAM and DR-OLMo comparisons are labelled descriptive and cross-study. |
| 12. Storage and run record | **Adopted.** The overrun is stated in section 12; `DR3_runs.md` gains a main-outcome section. |
| 13. Terms | **Adopted** for Holm, d_z, margin, LR1 and LR9. "B2's information arms" is described in place in section 10. |
