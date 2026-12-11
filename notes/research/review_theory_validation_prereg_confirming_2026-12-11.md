# Confirming review of version 2 (ac1df19)

**Not clear to compute part A yet.** Nothing fatal remains. Four small edits are needed, because T5 is the only unread test and cannot be repaired after it is read. Once they are committed, part A is clear without another review.

I checked item labels, file layout, published numbers and synthetic counts. I read no trajectory rates and no success-item effects.

## 1. Are the points resolved?

**F1 and F2: yes.** Section 2.4 should also give my earlier take-verb estimate of about 9 nats for both P and S, which makes a T1 contradiction close to foregone.

**F3: yes, but section 1 overstates the identity.** On synthetic counts, the note's `NoisyReader` gives exactly the log odds ratio at every error rate, for failures and successes alike. That requires the reading error, given the outcome, not to depend on match:

$$P(v \mid \text{outcome}, m) = P(v \mid \text{outcome}).$$

"Failure" pools several reasons, and their mix probably differs by match. In a synthetic example with reason-specific error rates and a log odds ratio of 5.14, the effect became 2.5 after a "success" reading and 5.3 after a "failure" reading. So T1 to T3 and T5 test a reader with *uniform* errors. The unit test only re-derives the algebra; it never calls `NoisyReader`.

**M1 is only partly resolved.** T4 compares probability shifts across arms, so it needs equal error rates again.

**M3 and M4 are not resolved.** The added cells mostly do not work (section 2).

**T5 is not yet fair.**

- **Naming confound.** All 83 success items have the object named in the history, against 167 of 1,500 failures. A's section 11.3 already shows smaller effects on most named failures. I proposed the success items and missed this.
- **Not specific.** An additive reader also predicts equality. With the public take rates, the rival mixture predicts a success-to-failure ratio of about 0.6 to 0.9, inside the band.
- **Pooling.** Combining P and S could hide opposite results.

## 2. Does the code match the note?

These are correct: the sample hash, redrawn lines, weights, unweighted counts, one-sided p-values, Holm, T5's verb reweighting and the dynamics file layout. All 7 tests pass.

Problems that affect a verdict:

- **T3 three-seed rule.** The code lowers only a "contradicted" verdict. A "met" verdict is never checked.
- **T3 small-prediction rule.** `mean < 0.2` also catches large negative predictions. Use the absolute value.
- **T4.** The observed shift is large enough (one-sided p about 0.01 before Holm) that the predicted sign mostly decides the verdict, yet that sign has no uncertainty check. The weights nearly cancel P′'s extra failures. A rough estimate from published failure counts, weights and episode counts, assuming successes scale with episodes, puts the difference between about −0.13 and +0.03 by verb. The 0.1 floor could therefore be crossed by noise.

Problems in exploratory cells only:

- **Support rule.** It counts transitions, not outcomes, so a cell with almost no successes or failures passes and the +0.5 sets its prediction. In "verb by named", taking or using an unnamed object almost never succeeds, and 1,333 of 1,500 items sit there. In "missed fact", A's section 9 lists 0 to 3 matching failures in P and S for take/contents and move/not-holding (569 items). "Verb by object" is likely exposed too. My suggestion of these cells did not anticipate this.

## 3. Required before computing

1. **T5.** Make the primary comparison successes against *named* failures, reweighted by verb (83 take, 59 move, 10 clean, 9 cool, 6 heat). Report all failures beside it. Make the verdict "not determined" if P and S fall on opposite sides of a band end. State that "met" supports additivity, not this account specifically.
2. **T4.** State the equal-error-rate assumption. Give no prediction unless every P′ seed's prediction lies on the same side of every P seed's, as well as clearing 0.1.
3. **T3.** Apply the three-seed rule to both verdicts, and use the absolute value in the 0.2 rule.
4. **Support and wording.** Require at least 5 unweighted successes and 5 failures in each match class, and label a cell unusable if most items fall back. Add the uniform-error assumption to section 1. Narrow the readings: a T1 or T2 contradiction rejects the verb-cell reader with uniform errors, and a T3 contradiction shows the residual does not come through this cell, not that it "cannot come from its data".

Recommended: have the unit test call `NoisyReader`, and count the account as supported only if the mixture is not also met.

**Part B** has no code to review, so this clearance does not cover it.

**Disclosure.** In the first round you asked me to write nothing but my answer. I saved one script in the session scratchpad (`regions.py`), outside any repository. I wrote no files this time.
