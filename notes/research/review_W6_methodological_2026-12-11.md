# W6 methodological review

Reviewed at commit f41bbde, clean tree; the design note on disk is identical to HEAD. I read the design, B's three notes, the theory note (sections 2, 3 and 8), and the code. I ran two light CPU checks:
- composition and reference statistics of the frozen probe file;
- counts of logged takes from `wf.research.w6.data.trajectories` (LR1, seed 900, n = 20,000).

I trained nothing and looked at no P or PR model output.

## (a) Findings

### BLOCKING

**1. Family 2, and the settled verdicts generally, are read in nats only. On that scale the cited theory does not predict the stated pattern.**
- Design lines 40–43 and 180–182 say spillover should *fall* as the learner reads the history better. They treat D or K "no difference" as "a lasting tendency" and "positive" as "against that account". The estimand is `G_set_p0`, in log-odds (`W6_analysis.py:260-264, 279-292`).
- The theory note says the opposite about this scale. At lines 306–308, for a learner with misread rate η, "The probability shift then scales with η. The **log-odds contrast is roughly independent of η**." At line 660, an additive reader that reads the verdict well shows large log-odds effects "with near-zero probability shifts".
- So the finite-reading account predicts D and K near 0 in nats. W6 would report that as evidence *against* the account.
- On probability-0 items the log-odds have no finite population value. As training pushes both probabilities toward 0, the nats difference is unconstrained and can grow while the probability shift vanishes.
- The same problem affects tests 3 and 4. Row 1 of section 7 can declare "acquires settled spillover" when success probability moves from 0.001 to 0.003 with zero decision changes. The probability twin is printed but enters no reading.

*Fix:*
- Make the probability twin (`Gp_set_p0`) the family-2 estimand, with its own pre-set margin (for example ±0.02). Or require both scales to agree and otherwise read "scale-dependent".
- For tests 3 and 4, keep nats as the test. Add a row "difference in nats, probability-scale 90% interval within the margin: log-odds tilt only, no practical spillover".
- Rewrite lines 40–43 and 180–182 to state what the account predicts on each scale.

**2. The settled estimand pools types that B found to have opposite signs, so "no difference" can be read while large opposite effects cancel.**
- B's P model at LR1: retry +1.36, locked +2.35, carried −4.43 (LR9: +2.22, +3.19, −4.95). B_results.md 294–295 warns about this, and line 513 lists "a single settled-probe number that means one thing" among the things B does *not* show. W6 uses that number as primary, against the standing rule on pooled means.
- Probability-0 settled probes: LR1 has 235 retry, 28 locked, 26 carried, 9 other (298). LR9 has 237, 15, 32, 13 (297). So the test is about 79% retry, and 9% carried can cancel it. With B's LR1 locked and carried values and retry at +0.35, the pooled value is about +0.11, inside the ±0.25 margin. The table would then say "Q2 no".
- Section 7 row 3 ("opposite sign; read by settled type") triggers only when the pooled mean is negative, which misses the cancelling case.

*Fix:* keep four tests, but define $G^{\text{set}}$ in tests 3 and 4 as the retry type (235 and 237 probes, the only well-populated one), with the pooled value and other types descriptive. If pooling is kept: pre-specify that "no difference" is reported as "pooled only; types differ" unless the 90% intervals for retry, locked and carried separately lie within the margin. Any type excluding 0 with the opposite sign must be stated in the same sentence as the verdict. Apply the choice to D and K too. Also say that 9 and 13 "other" probes exist; the note lists only three types.

**3. Section 7 contains readings the rules forbid.**
- **Line 177**, "not a difference | any | the learner does not absorb the selection". "Not a difference" includes "not determined" and "not read (fewer than 36 pairs)". That is absence read from non-significance, and it discards tests 3 and 4 whatever they show.
- **Line 174**, "Settled spillover in pretrained learners would then owe something to pretraining or to their capacity or rendering". This attributes a between-study difference, omits LoRA and optimization, and contradicts lines 186–189. It also presupposes settled spillover in the pretrained learner, where B's P − PR tests are not determined.
- **Line 173**, "B's settled pattern does not need pretraining". At most W6 shows the training distribution is *sufficient* for such a pattern in some learner. It does not show OLMo's pattern has that origin.
- **Q2 (line 22)** asks "or does it need what a pretrained language model brings?" W6 answers only the sufficiency half.

*Fix (text only):* split row 5 into "no difference", "not determined or not read" and "negative difference", and read tests 3 and 4 on their own in each. Replace rows 1–2 with sufficiency wording ("in this learner, the distribution alone is / is not enough"). Delete the pretrained-learner sentence. Reword Q2.

**4. "Shrinks" and "grows" in family 2 are signed, but spillover can be negative.** If the contrast is 0 at 5,000 and −0.8 at 80,000 (B saw negative types), D is −0.8 and line 180 reports "spillover shrinks". A negative D from +0.5 to −0.5 is also misread.

*Fix:* read "shrinks" only if the smaller-data (or smaller-capacity) contrast is positive with its 95% interval above 0 and the larger one lies between 0 and it. Otherwise report "changed; see both endpoints". Print both endpoints in the family-2 table (`W6_analysis.py:411-418` prints only the difference).

### SHOULD-FIX

**5. P − PR does not differ in "information" alone. It also changes how often each settled situation is logged, and the probes are mostly the type P hardly ever logs.** Logged takes in 20,000 LR1 trajectories:

| Arm | Success rate, all takes | Aligned retry | Other-task retry | Aligned carried | Other-task carried | Aligned locked |
|---|---|---|---|---|---|---|
| P | 0.339 | 64 | 71 | 1,254 | 37 | 12 |
| PR | 0.066 | 277 | 74 | 131 | 40 | 25 |
| rand | 0.061 | 1,830 | 1,774 | 764 | 784 | 346 |

- The repeated action that is a *failed retry* in PR is usually a *carried* retake in P. P sees aligned retries 4.3 times less often than PR, and aligned carried retakes 9.6 times more often. Aligned takes not yet settled succeed 67% of the time in P and 7% in PR.
- P's aligned retries come to about 5 per atomic action ID, and aligned locked takes to about 1. At 5,000 trajectories expect about 16 and 3. Line 39's "a perfect learner has zero settled spillover" is true but nearly irrelevant here: this is close to the theory's case (a), positivity failure, not case (b), coarsening. B's negative carried effect fits the same asymmetry (1,254 aligned against 37 other).
- So a positive test 3 cannot separate "spread from unsettled cases" from "too few settled examples under the aligned line". D moves exactly that count by a factor of 16.

*Fix:* put this table (per arm, and for n = 5,000 and 80,000) in section 3 or 7. Replace "same action sequences, different information" with "…and therefore different outcome histories, success base rates and settled-case support". List low support as a rival explanation of tests 3–4 and D. Have the report print these counts per arm.

**6. D confounds data volume with repeated passes, and applies no competence check.**
- At 4,000 × 128 sequences, passes over the data are 102 (5,000), 25.6 (20,000) and 6.4 (80,000), with no dropout or weight decay and a learning rate tuned only at 20,000. The small-data model will probably memorize, which by itself inflates logit magnitudes. Line 148 mentions the passes; the readings do not.
- K requires both endpoints to pass competence. D requires nothing.

*Fix, no extra compute:* word D as "data volume at a fixed update budget (fewer passes)". Report equal-pass comparisons from the checkpoints already saved: 5,000 at step 250, 20,000 at step 1,000 and 80,000 at step 4,000 are all 6.4 passes; 5,000 at step 1,000 and 20,000 at step 4,000 are both 25.6. Note that the early ones are mid-schedule. Print validation loss and competence for each D cell (`val_loss` is computed but not printed).

**7. K selects on the mechanism it tests.** Endpoints must pass the gate, which demands that the learner already reads settled histories (settled AUC ≥ 0.90). The theory predicts spillover where that fails, so dropping failing configurations truncates the range and biases K toward "no difference". Depth, width, heads and a per-configuration learning rate also move together.

*Fix:* fix K's endpoints now (xs and l, or s and l) and run them whatever their gate result, reporting competence beside K. Otherwise restrict the reading to "among configurations that already read settled histories" and delete "rather than a finite-capacity one". Dropping incompetent models is right for a claim about competent learners, but wrong for this one.

**8. The competence gate is weaker than its role.**
- It scores one run: S, LR9, seed 900, the same run that won the rate choice. Section 10 says S runs were already used to size the step budget with these same criteria. If that was seed 900, the gate cannot fail.
- It says nothing about P at LR1, or about retries under P.

*Fix:* state the seed and generator of the sizing runs. If they were seed 900, evaluate competence on a fresh seed (901) at the chosen rate. Beside tests 3–4, report each arm's success probability on settled probes by type, and the rand arm's $G^{\text{set}}$, as the in-distribution check that this learner can read settled histories at all.

**9. A significant but negligible effect is read as plain "difference".** With 40 seeds and a fixed probe set, small effects can be significant. `B_postprocess.reading` returns `also_within_margin` for this (lines 118–119), but the W6 design does not mention it and the report does not print it (`W6_analysis.py:380-386`).

*Fix:* print it. Add "difference within the margin: detectable but negligible" to section 7, and require the estimate to fall outside the margin before rows 1 or 3 apply.

**10. A positive P − PR is not checked to come from P.** The theory (lines 302–304) allows the replayed arm's effect to be negative for a coarse learner.

*Fix:* read "P acquires spillover" only if P's own seed mean has a 95% interval above 0. Otherwise say the contrast is driven by PR.

**11. The planted-learner tests miss the case that matters.**
- The history-blind count learner would fail the competence gate, so it shows only that the estimator can be non-zero for a learner W6 would never run.
- The oracle's "zero spillover" is forced by clipping at 1e-6 in `_logit`.
- `test_planted_full_history_learner_on_settled` can pass vacuously (`if G0:`), because it needs at least 50 exact repeats.

*Fix:* add a *competent* leaky learner. With probability η it uses the history-blind prediction, otherwise the exact one; run η = 0.2, 0.05 and 0.01. Show that the nats value barely moves while the probability twin shrinks. This also demonstrates finding 1. Add one with opposite-signed types, for finding 2.

**12. The power statement omits the scale that matters, and the p-values condition on the probes.** The spread anchors are SDs of three values from a different learner (the note half-admits this). Nothing is given for the probability scale or the retry-only estimand. The seed-paired t treats about 298 fixed probes as the population.

*Fix:* say "inference is over training seeds, conditional on this probe file". Add a descriptive probe bootstrap (or crossed seed × probe interval). Repeat the power lines for whichever estimand is adopted.

**13. Chain rules do not match the code.** Line 213 says every job is `afterok` on the previous one. `W6.sbatch` uses `afterany` for s1→a1 and s2→final. The sbatch version is better, because one failed run makes `batch.py:115` return 1. But if s1 hits its time limit, a1 writes a *failing* expansion gate purely for infrastructure reasons, and line 214 says a failed scientific gate "is never retried".

*Fix:* match the text to the sbatch. State that a gate failing only on `all_primary_complete` is infrastructure, not science: s1 may be resubmitted once and a1 recomputed.

### MINOR

14. **Tests 1–2 are manipulation checks, not a test of "absorbing" selection.** The exact excess for P on these probes is +1.97 (LR1) and +1.81 (LR9), but 24% and 27% of unsettled probes have a *negative* theoretical excess. A learner that ignores the history passes easily, perhaps overshooting. Say so, and print E beside `theory_E` and `frac_theory_learned` in the primary block.
15. **Line 61 is wrong for PR:** "all arms share … hidden layouts". PR shares tasks and P's actions; its layouts are fresh by design.
16. **Error rate.** Two Holm families at 0.05 each, plus unadjusted equivalence tests. Say there is no study-wide 0.05 guarantee.
17. **The expansion needs E positive at both generators but runs only at LR1.** Either require LR1 only or say why LR9 is needed.
18. **Excluding flagged runs is likely empty again.** All of B's base-model P runs were flagged, leaving no pairs. Say that is the expected outcome.
19. **Word against symbolic** also changes loss weighting (multi-token replies at the same step budget) and whether box identity is shared between look, check and take. Atomic IDs make locked cases especially hard. Add to section 4; fine as exploratory.
20. **The smoke trains P and PR at grid seed 0** for 200 steps. Harmless, but a non-grid seed would make "no grid score exists" literally true.
21. **Robustness:** add a sign-flip permutation p beside the t-test, since B had an outlier PR seed.

## (b) Checked and found sound

- **PR as a control for selection.** The new layout is independent of the actions given the task, so its logged conditional equals the interventional one. `OWN_REF["PR"] = "int"` is right.
- **Pairing.** Initialization and data order depend on the seed only. P and PR share tasks and action sequences at the same index, data are nested, and train, validation, gate and probe random streams do not collide. A seed-paired t on 39 degrees of freedom is appropriate for inference over seeds; the Holm order and missing-test handling are correct.
- **Leakage.** None found. Encoders take only the task and steps, only observations are supervised, positions for 0–5-step probes were trained, and unsuitable probe sets are excluded.
- **Estimands** match B's: E on unsettled, `G_set_p0` on exact-0 settled, probability twins, and flips counted in both directions. The sign-change rule is met.
- **Expansion rule.** It does not read tests 3–4 values, uses fixed thresholds, and launches fresh cells. Conditioning on tests 1–2 biases family 2 negligibly, since passing is close to certain. "Cannot select" is slightly strong; "does not select" is accurate.
- **Learning-rate choice** is probe-blind and reads no P or PR contrast.
- **Confirmatory and exploratory labels** are otherwise correct. Family 2 is properly conditional, and the report says nulls are printed.
- **Section 7's "What W6 cannot show"** is accurate. The trouble is that the table above it contradicts it (finding 3).

## (c) Verdict

**Proceed after fixes.** Findings 1–4 must be resolved before the freeze. All are changes to text, readings or analysis code; none needs a new arm or more compute.
