# Independent review of the W7 notes (theory validation results; theory hypotheses program)

**Verdict.** The pre-specified core holds: T1 contradicted, T2 to T5 not determined, correctly labelled, and it reproduces exactly. Three parts do not stand:
- the support finding and H5's evidence (results 4.1, 4.2);
- the discriminating power of the experiments the program ranks first (E1, W6-5);
- the "frozen pretrained bias" account of A's randomized arm (3.3).

There is one mathematical error (3.2, the wide-network case) and several undisclosed omissions that all favour the narrative.

## What I verified and what I only read

**Recomputed or rerun:**
- All five SHA-256 sums match. I reran the part A script and its output is byte-identical. The 12 tests pass.
- T1 to T5, the arm table, A2, rivals, dynamics, sum-rule ratios, the support correlations and the section 3 tables match the JSON (exceptions below).
- I recomputed training counts and the prediction under other smoothing constants. I reran the dynamics simulation and extended it to finite margins, distinct examples and Adam.

**Not rerun:** the part B script (I read its JSON and code) and the regeneration of B's training data.

**Only read:** A's and B's notes, W6's design, A's training code. I checked four arXiv entries besides yours, including that 2607.26336 exists.

I wrote scripts only to the scratch folder. One slip: a glob over the harness task directory printed part of another agent's transcript (the W8 reviewer's prompt and tool list). I used none of it.

## Fatal

**F1. The support finding is a contrast between kinds, not a dose response (results 4.1, 4.2; summary bullet 4; program section 1 fact 4; H5).**

*In B.* The three types occupy separate count bands (locks 23 to 169, retries 109 to 809, carried 534 to 5,093), so the −0.89 is mostly a difference between three kinds. Type labels alone explain 0.88 of the variance in shift; log count alone explains 0.81.
- The within-carried correlation is +0.60. The note reports −0.80 and −0.70 for the other two and does not mention this one.
- Without the more-exploration arm, the retry correlation falls from −0.70 to −0.49.
- Lock counts outside that arm span only 23 to 32. Within that range, count is confounded with the privileged share, that is, with the size of the excess.
- The lock cells rest on 28 and 15 probes per run. This is not stated.

*On the nat scale the claim is false as written.* Carried objects, the most-seen kind, have the largest effects in absolute size (−4.4 and −5.0 nats). Locks in the more-exploration arm have five to six times the examples and nearly unchanged nats (2.13 and 2.52, against 2.35 and 3.19). That arm's retry effects are −0.04 ± 1.18 and −0.32 ± 2.18 nats, which is not determined rather than "absent".

Section 4.3 argues that a falling probability shift only means growing certainty, not bias removal. Section 4.1 reads the same fall as bias removal. Both cannot be used.

*"Appears only where the data carry an excess" is also scale-dependent.* At the informative generator, four of the five no-excess arms have a lock effect in nats whose interval excludes zero (random tester 0.67, same-information 0.68, replayed 0.50, soft targets 0.31). The random tester's comes with 656 examples. B's own clean contrast for the settled effect (privileged minus replayed) is **not determined** at both generators. The W7 notes never say so.

*In A, the within-arm pattern vanishes inside either class of reason.* Five of the ten cells are "agent is elsewhere" (hundreds to thousands of examples, small effects) and five are not. Within the five others the correlations are −0.2, +0.3, +0.6 and 0.0 (privileged, same-information, more exploration, randomized). Within the five "elsewhere" cells they are +0.3, +0.6, +0.4 and +0.3. So −0.64 to −0.75 is one two-group contrast.

Holding the kind fixed across arms, more examples go with **larger** effects. Examples of each kind (same-information, privileged, more exploration):
- take, hands full: 16, 49, 105 examples; 2.23, 5.02, 5.65 nats
- clean, not holding: 42, 71, 174 examples; 5.90, 8.93, 10.92 nats
- cool, not holding: 49, 90, 218 examples; 3.71, 4.88, 8.02 nats
- move, not holding: 67, 70, 167 examples; 3.54, 4.46, 5.84 nats

Four of the five non-"elsewhere" kinds in the ten cells go the wrong way for H5. "Count cannot explain the difference between arms" understates this. The randomized arm, with almost no excess, shows the same within-arm correlation (−0.72), which contradicts H5's "needs both". The restriction to cells of at least 15 items is undisclosed.

**F2. E1 and W6-5, the experiments that should decide, do not discriminate.**

*W6-5 (called one of the two most informative).* "Shift" is defined as the probability shift. The program's own table says the probability shift falls with more training under all five hypotheses. H1 with a shrinking misreading rate predicts exactly W6-5: the learned excess rises and the shift falls. Section 3.6 notices that only nats separate them, but W6-5 is not stated in nats.

*E1.* H5's prediction is in probability, while the rivals' "no change" is in nats. On the probability scale every hypothesis predicts that more lock examples push lock success probability toward zero, so the lock shift falls and the retry shift does not. H5's outcome is what any learner shows.

*The count rule's prediction in E1 is wrong.* Adding equal numbers to both task lines does change a log count ratio. In the privileged arm, locks have about 17 against 6 at the informative generator (17 against 12 at the other). Adding a balanced 5-fold or 25-fold dose drives that ratio to about 1, for locks only. H3 therefore predicts a lock-specific fall, the same as H5. The table row "no change" for H3 is wrong for the same reason.

**F3. The frozen-bias account of A's randomized arm is contradicted by numbers the project already holds.**

The flow equation says a pretrained bias can only shrink. The untrained backbone's effect on these failures is 0.115 nats (A_results section 4; also in W7's own table). The randomized arm is at 1.17 nats by the first checkpoint: a tenfold **rise** during training on a randomized task line. Neither note mentions 0.115. The backbone's success-failure gap is small (1.6 nats), so a latent tendency that scales up with the logits is arguable, but that is a different model. Results 4.2 also reports that the backbone does not predict the per-cell pattern, with the randomized arm at −0.14. That is evidence against H4 and is not used as such. "H4 is needed for A's randomized arm" must go. A's own lexical-match reading (A_results 11.3) is an alternative that is not mentioned.

*Section 3.3 is also incompatible with section 3.2 in the same setting.* A frozen bias needs a small relative task speed. Taking half the gap as the margin, the randomized arm's interval implies at most about 0.2. The sum rule's limit is then nowhere near reached at A's margins of about 8. In the authors' own simulation started from zero, the sum at margin 8 is 23% of the prediction at relative speed 0.09 and 3% at 0.01. The 80 to 95% "agreement" needs fast task learning; the frozen arm needs slow task learning.

*The equation is for gradient flow; A used AdamW* (about 174 steps, no weight decay). Adam largely cancels the feature-scale ratio that defines the key parameter. In the same toy at feature scale 0.1, gradient descent ends at 1.05 nats from 1.1; Adam ends at 0.23.

## Major

**M1. Section 3.2, "or a wide network in its linear regime": false as stated.** The result needs every case of a kind to share one feature vector. With any example-specific component, as in a wide network with distinct histories, the max-margin problem itself depends on group sizes and the kind-level effect grows with the margin instead of converging. My simulation, with prediction 3.91 and additive limit 1.96: with example-specific features of unit weight the effect passes 3.5 at margin 60; at weight 3 it reaches 14. This is the *geometric* skew of Nagarajan et al., the other half of the paper cited only for statistical skew.

Also: any non-zero interaction has the tabular limit, so the additive split is a knife edge and not one end of a range; the match-symmetry assumption is doing all the work; and "smaller, count-set value" in 3.4 fails when one half is negative, which is the note's own carried case.

**M2. Section 3.2, A's numbers.** The pre-registration fixed *named* failures as the comparator for this pair of quantities. The headline uses all failures (four of five within 20%), and the named version is given second (two of five). Reverse the order.

**M3. Exploration called "a contradiction" (summary bullet 2, sections 1 and 2.3).** The pre-specified test T4 returned "no prediction". On the scale where the predictions differ (nats), the observed difference, more exploration minus privileged, is 0.80 with 95% interval −0.34 to 1.94 (p = 0.13): not determined. So the order is not "exactly reversed" beyond point estimates for that pair. The stated reason (matched success rates) explains same-information against privileged only; matched log-odds in the other pair differ by 0.03. "Contradiction" also collides with the pre-registered word.

**M4. A2 is under-reported.** In OLMo 2 7B the same rule, unadjusted on three seeds, gives the privileged arm *met* (p = 0.038) and the same-information arm not contradicted (p = 0.24). The summary says the prediction "fails on A" with no word that it is not rejected in the second backbone.

**M5. "Nothing to fit" and the smoothing.** Clean, cool and heat have **zero** matchless successes in every seed of the three goal-informative arms; take and move have 2 to 14. For three of five verbs the prediction is infinite without the half count. "Often fewer than ten" hides this. "Far less than the gap" is true for T1 but not for the 0.8-nat steps of section 2.3. In fairness, the predicted arm order survives a uniform constant from 0.05 to 5 (I checked), and T1 is safe. Say both.

**M6. Part B departures and omissions:**
- The support-asymmetry account, pre-registered in 3.2, is computed and not reported: 20 of 23 scored signs agree, against 22 of 23 for "always positive".
- "The neutral-task fit roughly agrees" is not accurate. In at least four of six privileged runs the neutral estimate lies outside the main fit's bootstrap interval (0.39 against 0.20 to 0.26; −0.10 against −0.01 to 0.03), and three are negative, which is impossible for a rate. The pre-registration required this to be stated.
- The carried sign was "reported but never scored", yet it is used as a ground for rejection in the summary and in 3.1.
- The table omits lock nats, the mixture's best quantity (2.35 and 3.19 observed against 2.67 and 2.70; one cell within tolerance for the other fallback).
- "B rejects every one-parameter learner" is too strong for the mixtures. In the privileged arm, the only scored quantity on which they are outside is the lock probability shift (15 and 28 probes). Give the tally (within / not determined / outside): 41/42/11 and 47/38/13.

**M7. "All of the excess (about 100%)" on short histories; "under half" later (program 3.6, results 3.1).** True only of the regression slope. B's mean ratios are about 79 to 80% at one or two steps and 58 to 62% at three or more. "Inside" for one or two steps holds at one generator only; the other is not determined.

**M8. W6 predictions cannot be scored as written.** The preamble says the primary condition, both generators. W6-4 and W6-5 need the *conditional* expansion, which runs at one generator only. No prediction says whether point estimates or intervals decide. W6's budget is fixed at 4,000 steps, so data volume changes distinct examples but not exposures; H5 must say which it means. W6-6 is a conditional, not a prediction, and its "H4" attribution does not follow: W6 also differs in size, encoding and training method. W6's own design says a difference from B cannot be attributed to pretraining alone. W6-1 ignores that lower baseline success for better-read kinds gives the same order under H2 and H3.

**M9. Section 4 errors:**
- *E2.* In a randomized arm H1 predicts no effect at all, so "the probability shift grows" under H1 is wrong there, and flipped replies separate nothing. Noise can also raise the probability shift under H4, because it moves predictions off zero.
- *E4 (4.5).* "The house world has no settled successful takes" is false. The probe file holds 26 settled probes with success probability 1, and B's note says so. An object seen in a box checked unlocked is already a settled success. No new world is needed, only more probes.
- *E5.* "Every other account predicts little change" contradicts the table: H1 falls by up to 1.4, additive H3 by 0.7, H5 falls. And loss weights fading in separable training is known work (Byrd and Lipton 2019).

**M10. H5, H4 and the scoreboard.** H5 is called the leading hypothesis without listing its failures: it predicts no effect in A's randomized arm, and nats falling with training (in A they change by +0.9, +0.5 and −0.3, intervals including zero). H4 predicts "stays", and B's randomized arm contradicts that; "not needed for B" softens it. H3's definition (reads perfectly) conflicts with A's probability shifts of 0.06 to 0.23.

**M11. Section 3.5 numbers have no code or output and I cannot reproduce them.** Using weighted training counts I get 0.15 (privileged), 0.16 (more exploration), 0.055 (same-information), against the note's 0.17, 0.13 and 0.05. Unweighted, more exploration is the *highest* (0.21). The argument also mixes scales: under H1 reading less does not change nats.

**M12. Literature.**
- "Better reading protects a pretrained bias" is gradient starvation (Pezeshki et al. 2021, arXiv:2011.09468) with a non-zero start. Bias surviving fine-tuning on debiased data is bias transfer (Salman et al. 2022, arXiv:2207.02842). Neither is cited; do not list the reversal as possibly new.
- Nagarajan et al. is misdescribed. From memory (I did not re-read the theorem), what fades like one over log time is the spurious component *relative* to the core one. That corresponds to a constant additive effect, not to a power-law decay.
- Log-count margin offsets are standard in class-imbalance work. H5's "dose-response law" is close to a learning curve; its novelty is not arguable until it predicts something in nats.

## Minor

- Results 4.3: "does not remove it" needs the interval (up to 43% removal allowed). "Twelvefold (0.098 to 0.011)" is arithmetically 9-fold; twelve is the geometric mean over seeds. "First seventh" of steps is 24% of cumulative learning rate. The title "stops learning its bias away" is unclear.
- Results 2.4: "no effect fails in every arm" was tested in three arms. The mixture in the privileged arm is not determined (p = 0.32).
- Results 2.5: "small" for the wrong-place reason is untrue for move in the more-exploration arm (3.78). The pre-specified by-verb table and missed-fact correlations (−0.25 to 0.02) are not reported.
- Results 2.6: "roughly right" for a ratio of 2.0 at the edge of the band is generous.
- Section 3.2: "within 20%" includes 0.798.
- Section 3.3: the exponential-decay advantage begins only after training time of order one over the misreading rate; before that the two cases are indistinguishable. The toy also assumes balanced outcomes and no intercept.
- Section 3.3's equation, 3.1, and the non-commuting limits (as a toy statement) are otherwise correct.

## Required changes

1. Rewrite results 4.1 and 4.2 and summary bullet 4: say it is a between-kind contrast; report the +0.60, the nat-scale picture, the within-class and across-arm results, the 15 and 28 probes, and that B's privileged-minus-replayed settled test is not determined. Remove "a few dozen times ... more than five hundred times" as a law.
2. Demote H5 from "leading" to one post hoc description, and list the evidence against it. Same for H4; state the backbone's 0.115 nats. Remove "H4 is needed for A's randomized arm" and the claim that 3.3 explains it; state that 3.3 and 3.2 need incompatible settings and that A used AdamW.
3. Fix 3.2: delete the wide-network parenthesis or prove it; state the one-feature-vector-per-kind and finite-margin limits; lead with the named-failure ratios.
4. Give every row of the hypothesis table one named scale, correct the H3 entry for E1, and make E5 and E2 agree with the table. Redesign E1 so accounts differ on a common scale (for example lock nats with count ratios held fixed, or an imbalance-only arm).
5. Amend the W6 predictions as a dated addendum, before any W6 score is read, without rewriting the tagged text: scale, decision rule, generator, distinct examples against exposures; withdraw W6-5 and W6-6 as discriminating.
6. Replace "contradiction" for exploration with "descriptive, not determined in nats".
7. Report A2's met and not-contradicted results, the zero-count verbs, the support-asymmetry result, the neutral-fit disagreement, lock nats and the mixture tally; mark the carried sign as unscored wherever it is used.
8. Correct "about 100%" and "under half" to say they are slopes, and give the mean ratios.
9. Commit code for section 3.5 or remove its numbers. Correct 4.5.
10. Add the missing literature and withdraw the novelty suggestion for 3.3.
