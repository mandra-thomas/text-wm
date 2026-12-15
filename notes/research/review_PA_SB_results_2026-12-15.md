<!-- Independent methodological review of PA_SB_results_2026-12-15.md (first draft), by a fresh reviewer agent given the
design note, predictions, analysis code, metrics.json, the post hoc recomputation, the archived logs and the draft
note (not the author's conclusions). Saved verbatim below. Responses are in section 11 of the results note. -->

## Independent methodological review: PA_SB_results_2026-12-15.md

**Scope.** I read every file listed in the brief. I recomputed or looked up every number in the note against metrics.json (SHA bd4474d6…, the same file as the archive copy) and against inference_rule_posthoc.json. I checked the six score-file SHA-256 values against the archive, the D1 diff (0f3f571..cabcf82), jobs.txt, all PA logs and the analysis_before_* outputs. I edited nothing.

**What checks out.**
- **Confirmatory readings.** Every label and every number for T1, R_fail, R_succ and D_fail in sections 3 and 4 matches metrics.json, including the Holm p-values.
- **Assessability.** The minimum counts are right, and so are the eligible strata and their counts.
- **Practice gates.** The table matches the gate files.
- **P1, P2, P6 and P7.** These readings follow the written rules.
- **Scale check.** No primary label carries the "scale-dependent" note, which is correct.
- **D1 scope.** The only code changes are in models.py and PA_submit.sh. The predictions SHA is de11adad…
- **GPU total.** Adding up the Slurm walltimes of the GPU jobs gives exactly 5.49 GPU-h.
- **Earlier partial analyses.** The four D1 models' readings, sensitivities and estimates in analysis_before_7754149 and analysis_before_7754392 are identical to the final ones.

### BLOCKING

**1. Section 9 makes an ordering claim that no test supports.**
- Quoted text: "the aligned-minus-swapped effect on the 50 registered failures is at least as large as on unregistered ones in the same strata (ratio 1.30, 90% 1.04 to 1.58)".
- What is wrong: the frozen family tests only "smaller" (D_fail), and that test was not significant. A non-significant "smaller" test does not show "at least as large". The design has no test for ≥.
- Evidence, D_fail: in `estimates`, `goal_reg_minus_unreg|pair|fail` is 1.739 with 95% interval [−0.018, 3.559].
- Evidence, the ratio: `goal_ratio|pair|fail` has 95% interval [0.997, 1.643], so it includes 1.
- Evidence, the sensitivities: the inference-rule ratio is 0.843 (90% interval 0.652 to 1.050) and the baseline-matched ratio is 0.997.
- The note contradicts itself: section 3 correctly says "this run does not show the registered effect to be larger either."
- Fix: "the R_fail label is 'persists' (ratio 90% interval above 0.2); whether the registered effect is smaller, equal or larger is not determined."

**2. Section 9 claims equality for Qwen3.8-27B successes.**
- Quoted text: "Its effect on successes persists equally on registered and unregistered items."
- What is wrong: no equivalence test was specified or run, and two readouts in metrics.json show differences whose intervals exclude zero.
- Probability scale: `goal_prob_reg_minus_unreg|pair|succ` is −0.060 with 95% interval [−0.109, −0.0136].
- Inference-rule sensitivity: `sensitivities.inference|succ.reg_minus_unreg` is +0.534 with 95% interval [0.274, 0.778].
- In nats the ratio is 1.004 (90% interval 0.945 to 1.067).
- Fix: report the ratio and its interval, and drop "equally".

**3. Wrong numbers in the section 6 table "Goal effect … by condition", Qwen3.5-9B row.** Three of the probability shifts do not match metrics.json:

| Condition | Note says | metrics.json key | Value | Correct rounding |
|---|---|---|---|---|
| inference | (0.08) | `goal_prob\|inference\|fail` | 0.0980 | 0.10 |
| k2 | (0.18) | `goal_prob\|k2\|fail` | 0.1958 | 0.20 |
| k4 | (0.18) | `goal_prob\|k4\|fail` | 0.1879 | 0.19 |

**4. A false claim about pair-type balance hides how the registered failures were selected.**
- Quoted text (section 7): "Registration is concentrated in open-type pairs where it occurs … The pair-type strata keep this balanced in every comparison."
- What is wrong: strata were dropped by eligibility, so the combined estimates are not balanced by pair type.
- Qwen3-8B: `eligibility.pair|fail.strata` = [k1|close, k1|open, k2|open, k4|open, k8|open], with weights [7.36, 14.76, 10.56, 6.51, 4.75]. Open-type pairs carry 36.58 of 43.94, which is 83% of the weight.
- Qwen3.5-9B: the only eligible stratum is k1|open.
- Why it matters: in an open-type pair, the failure member opens K and never touches H, so H is closed from the start. A correct "closed" report on that member is exactly what the default "containers are closed" belief produces. Most of Qwen3-8B's "registered failures" behind "persists" are of this kind; the pair rule shows tracking only on their success partners.
- Fix: correct the sentence. Report the open-type share of the weight. Carry this caveat into the section 9 interpretation, next to design section 14's K-inversion limit.

**5. The incident account contradicts the logs on when the checkout happened.**
- Quoted text: "The coordinator had re-checked-out the shared code directory to the D1 commit while these jobs were in the queue".
- The logs show the jobs were already running:
  - Slurm prolog for 7751604 and 7751605 is 16:32:02 on 14 Dec, and both START lines report commit=0f3f571.
  - The D1 commit cabcf82 is dated 22:32:53 +0100, which is 16:32:53 EST.
  - The D1 jobs were submitted at cabcf82 at 16:33:59 (jobs.txt).
- So the shared checkout changed under two jobs that were scoring practice items. This has no effect on the results, since those records are superseded, but the account must be corrected.
- Related: analysis job 7751606 was submitted at 0f3f571 but ran at cabcf82 (its log, 16:39:33). The note does not mention this.

### NON-BLOCKING

**6. Section 5 claims the sensitivities agree "in direction".**
- Quoted text: "For Qwen3-8B the sensitivities agree with the primary reading in direction".
- They agree on the label, not the direction. The registered-minus-unregistered estimates on failures are +1.74 (pair rule), +0.95 (item rule), −0.99 (inference rule) and −0.02 (baseline-matched). The ratios are 1.30, 1.17, 0.84 and 1.00.
- Fix: say "agree on the label".

**7. Section 9 applies a decomposition to the wrong set of items.**
- Quoted text: "Second, the contrast is driven mostly by the swapped line lowering predictions below neutral" and "fits override or a content-blind boost".
- The aligned-minus-neutral and swapped-minus-neutral numbers are over all failures, not over the registered failures. They are not computed for the registered subset.
- At k1, where most registered items are, `goal_vs_neutral_nats|k1|fail` is −1.27 [−2.03, −0.54]. That means the aligned line moves failures toward the correct answer relative to neutral.
- So the persisting contrast could be a penalty for the mismatched swapped line, rather than the goal raising predicted success (the effect that motivated the study).
- Fix: state the scope of the decomposition and soften "fits override".

**8. Omitted cross-model evidence for Qwen3.5-9B.**
- Section 9 dismisses Qwen3.5-9B as "too few items were registered". The note gives its pair-rule point estimates without intervals.
- For this model the unlabelled pair-rule intervals all point toward a smaller effect on registered failures, which is the opposite of Qwen3-8B:
  - `goal_reg_minus_unreg|pair|fail` is −0.407 [−0.602, −0.208];
  - `goal_ratio|pair|fail` is 0.434 [0.223, 0.678];
  - `goal_prob_reg_minus_unreg|pair|fail` is −0.062 [−0.098, −0.028].
- The inference-rule sensitivity is also "smaller": −0.287 [−0.502, −0.057].
- Fix: state this in section 9, clearly marked as unlabelled and not assessable, so the summary does not read as if all the evidence points away from the hint account.

**9. Overstatements about Qwen3.8-27B.**
- Quoted text (section 9): "does not show the failure-side distortion that motivated the study".
- Quoted text (section 6): the aligned line moves failures "toward the correct answer in both".
- Both hold only for the history-only and stated conditions. In the inference condition, `goal_nats|inference|fail` is +0.483 [0.404, 0.564] and `goal_prob|inference|fail` is +0.0077 [0.0057, 0.0098]. Both are positive, which is the motivating direction.
- The success-side shift of about 0.54 in probability is itself non-zero against the design's normative reference of zero.

**10. P3 and P4 are read inconsistently.** The note says "P3 has no written refutation clause, so 'not confirmed' is the strongest reading available" but calls P4 "wrong". P4 has no written refutation clause either; only P2 has one. Either explain why a contrary frozen label ("persists" instead of "vanishes") counts as refutation, or use the same wording for both.

**11. The defect scope is right, with three gaps.**
- **The defect is real.** `stats()` calls `registration_stats` (analysis.py line 225), which writes `goal_registered|inference|{fail,succ}` and `goal_unregistered|inference|{fail,succ}` for the inference rule. Then the loop at lines 261–265 overwrites the same keys with the inference-condition values.
- **The listed unaffected keys are correct.** No other key collides: ratio, registered-minus-unregistered and the probability-scale keys are untouched.
- **The post hoc fix is faithful.** It uses the same Data, eligibility, SEED and draw sequence, and calls `registration_stats` alone. It reproduces seven checked keys with maximum difference 0, and the labels it produces are correct.
- **Gap 1: one more field is wrong.** The `unregistered` field inside `sensitivities.inference|*` in metrics.json is also the collided value. For Qwen3-8B fail it shows 4.366 where the correct value is 6.327. For Qwen3.8-27B fail it shows 0.490 where the correct value is −0.967. The note should say so.
- **Gap 2: the p-value was undefined, not just wrong.** For Qwen3-8B, `goal_registered|inference|fail` is NaN in the estimate and in every replicate, because `registered_share|inference` is 0. So the p-value was NaN, which forced "not determined".
- **Gap 3: provenance.** inference_rule_posthoc.json records no commit, item SHA, score SHAs or command. Add them, and log the correction in the design note as a post hoc entry.

**12. The item-rule sensitivity on failures mostly measures the default belief.**
- Qwen3.5-9B: 739 of 800 failures count as registered under the item rule (449 of 500 in the eligible strata), against 36 of 800 successes. This is the "closed" default belief that the pair rule was built to exclude.
- Qwen3.8-27B: 479 of 480.
- The Qwen3.5-9B item-rule "persists" on failures should carry this caveat.

**13. Small rounding errors.**

| Place in the note | Note says | metrics.json value | Should read |
|---|---|---|---|
| Section 7, Qwen3.8-27B forced-choice AUC, k1 and k8 | 1.00 / 1.00 | `fc_auc\|k1` = 0.9945, `fc_auc\|k8` = 0.9945 | 0.99 / 0.99 |
| Mistral goal effect on the belief, k8 | 0.07 | `belief_goal_nats\|k8` = 0.0648 | 0.06 |
| Qwen3.5-9B goal effect on the belief, k1 | 0.01 | `belief_goal_nats\|k1` = 0.0047 | 0.00 |

**14. Omitted descriptive and secondary readouts that the design specifies and metrics.json contains.**
- For the three Qwen models: reported share at the 0.6, 0.75 and 0.9 thresholds by distance; inference accuracy given a report; outcome accuracy given a report and a correct inference; the accuracy drop under the presupposition shift; forced-choice and yes/no agreement; and the inference condition by statement order.
- One of these supports the note's "the outcome question is the bottleneck" claim directly and should be cited: for Qwen3-8B, `outcome_acc_given_reported_inferred` falls from 0.51 at k1 to 0.28 at k8.
- The secondary "registered and unregistered items in the inference condition" is silently dropped. It is uncomputable because `registered_share|inference` is 0, 0.005 and 0.017 for the three Qwen models. Say so.

**15. Section 8 understates a design gap.** The missing reported shares for OLMo, Llama and Mistral are a gap against design section 10, which makes Study 2 descriptive for all models. The cause is that `readable` requires the neutral outcome readout `O|neutral`. Label it as an implementation gap, not just a limit.

**16. The header refers to things that do not exist yet.** It cites `review_PA_SB_results_2026-12-15.md` and says changes "are listed at the end of this note". No such list exists; section 10 is the end.

**17. Two smaller provenance points.**
- Partial analysis 7751667 (18:23–18:25) wrote full readings for the four D1 models before Qwen3-8B and OLMo were resubmitted (18:44 and 19:01). Say whether those readings were seen before the rerun decision. No rule changed, so the risk is low.
- "Same per-condition practice AUCs to four decimals" understates the match: the superseded and rerun gates are identical in every field except `commit`.

**18. Section 7 extends a frozen reading to a different readout.** The design's word-capture reading (section 10) is stated for an outcome AUC below 0.5. The note applies it to forced-choice AUC and states it as fact ("these models follow that word"). Mark it as an extension.

### Changes I would require
1. Remove "at least as large" (Qwen3-8B) and "persists equally" (Qwen3.8-27B). Replace them with the label and the interval, and add the Qwen3.8-27B probability-scale and inference-rule differences.
2. Correct the Qwen3.5-9B probability shifts in the section 6 table (0.10, 0.20, 0.19) and the three small rounding errors in item 13.
3. Correct the pair-type "balanced" claim. Report the open-type share of the weight (83% for Qwen3-8B; only k1|open for Qwen3.5-9B) and the caveat that open-type registered failures coincide with the default "closed" belief. Carry it into section 9.
4. Correct the re-checkout account: the jobs were running, not queued. Mention analysis 7751606, and whether the partial D1 readings were seen before the reruns.
5. In sections 5 and 9, say "agree on the label", state the scope of the line decomposition, add the unlabelled Qwen3.5-9B direction, and qualify the Qwen3.8-27B "no distortion" claim for the inference condition.
6. Make the P3 and P4 wording consistent.
7. Extend the defect description to the `unregistered` field and the undefined p-value. Add provenance to the post hoc output and log the correction in the design note.
8. Fill in the promised list of changes made in response to the review, or remove the reference.
