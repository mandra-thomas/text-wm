# Confirming methodological review of W2 (a2ceb38)

**Verdict: do not freeze as it stands.** There is one fatal finding, in the new format-only control (F). Demoting F fixes it with a constant change and wording. X, Y, the threshold, the guards and the statistics are sound enough to freeze after the should-fixes. The fixes to my other first-round fatal findings are real in the code. I read and recomputed only; no W2 scores exist.

## FATAL

### F1. The outcome-blind loss teaches "always You", not the format, so F cannot yield an "above" statement.

**Evidence, from A's and A2's stored untrained-backbone scores on the 1,500 failures:**

| Untrained backbone | Median p("You") | Median p("Nothing") | Items favouring success |
|---|---|---|---|
| Llama-3.1-8B | 0.55 | 0.0026 | 100% |
| OLMo-2-7B | 0.63 | 0.0003 | 100% |

(The 1B values are unknown. Stage 0 would show them.)

The group loss rewards each opening in proportion to its current probability. From this starting point "You" alone satisfies it. Following the loss gradient on free logits from the 7B values, p("You") rises to about 0.99, p("Nothing") *falls* about fivefold, and the success log-odds rise from 7.6 to 9.7–10.2. Shared LoRA weights may alter this, but nothing in the loss pushes "Nothing" up. Four consequences:

1. **Section 4.1 is wrong.** F does not learn that a reply opens with "You" or "Nothing". That clause is explanation 1's own definition, so F does not test explanation 1. The format rule (total mass at least 0.5) passes on "You" alone, and both backbones pass it untrained.
2. **The outcome is one-sided.** With log-odds near +8 on both task lines, the probability shift is about zero, so its reading is "below". `analyse()` then blocks any "above" in nats as "no statement" (`scale_dependent`). Only "below" or nothing can be printed. This is the first draft's defect in another form.
3. **The nats effect is poorly constrained.** It depends on the log-probability of a token near 0.0001, which no loss term targets. The spreads in section 6.4 do not cover this.
4. **The loss can push the effect.** It amplifies any line-dependent change in p("You"), including against unrelated tokens. The note concedes this, but the size is unknown.

The 7B anchor inherits all four.

**Fix, recommended:** demote F and the anchor to exploratory. Set `PRIMARY = ("X", "Y")` with 97.5% intervals, drop F's statement, and describe F as "fine-tuned without first-token outcome supervision". Report its p("Nothing"), and drop or swap the anchor. This needs no further review.

**Fix, to keep F primary:** add a batch-level term matching the *average* p("Nothing") over reply openings to the training rate. It teaches the frequency without saying when, and does not penalise dependence on the line. Require the average p("Nothing") to be near the training rate before F is read. This is new code and needs another check.

## SHOULD-FIX

**S1. F is not free of goal-outcome information.** Every later token keeps A's loss, including the contents lists after `go to` and `open`. In the privileged data those teach "the named object is seen where the player goes"; A's and A2's privileged arms reach about 4 nats of legitimate use. A high F could come from that. *Fix:* print F's legitimate use beside it, and replace "no supervision of which outcome occurs" with "no supervision of the reply's first token".

**S2. The mention contrast does not separate 2a from 2b.** The X statement says it "bears on which", as does section 3. It compares a goal line with a mention. A pretrained link may itself be mention-driven; the project's mechanism battery found that for Qwen. A zero difference would then fit both. The contrast is also clean only for X, C and the backbone, because N, Y and R trained on "put X in Y" slots. *Fix:* delete that clause from section 3 and `STATEMENTS["X"]`. Say it bears on goal against mention, beside the backbone's own mention effect, with no "zero" reading.

**S3. X's "below" statement overclaims.** "Most of it depends on the task lines seen in training" also covers an unfamiliar line being ignored, which section 4.2 admits. *Fix:* "most of it requires training with task lines of some kind; the constant arm bears on whether their content matters".

**S4. The probability-shift guard is one-sided for X too.** Saturation makes that share smaller than the nats share in earlier runs: A's randomized arm 0.11 against 0.32, N′ about 0.37 against 0.54. The guard mainly blocks "above". *Fix:* disclose this in section 6.2.

**S5. Within-cue competence uses the wrong object for successes.** `named_in_history` tests `goal_object`, but successes often act on other objects: 28 of the 111 "named" successes do not act on the goal object. *Fix:* for successes, require the action to name the goal object (83 remain), or parse the action's object. Otherwise the measure works: it gives 0.65–0.75 untrained and 0.91–0.99 in the six trained runs' worth I sampled (A and A2, real-line and randomized seed 1).

## MINOR

- M1. "Above" for Y prints its statement even if the codes-learned check fails; only "below" is gated. Gate both, or print the flag.
- M2. Section 6.4 shows six seeds, but four are allowed. At four seeds and spread 0.14, a true zero is decided 30% of the time (70% at six). Add that row.
- M3. Section 8 says nothing else runs if the natural arm fails, but the anchor does not depend on it.
- M4. Section 2 (B bullet) still says W2 "separates format from association from learned correlation". Section 7 disclaims that.
- M5. The natural lines' mean "effect under codes" for N now sits in Y's numerator only. Print it per seed.

## Checked and sound

- **Readings.** `reading`, `side` and `kept_share` match section 6.2's table and cover every interval. The guards fail closed. "No effect to decompose" works.
- **Power.** I reproduce the section 6.4 rows I reran. The 0.1–0.4 gap is honestly stated.
- **Loss implementation.** `obs_loss` targets the first token of each observation correctly and leaves the others at A's loss.
- **Anchor matching.** A2's P seed 1 has the same sequences, step plan, rate and initialization. A2's curve points were scored in eval mode (`train_wm.py`), so they are comparable.
- **Facts.** The corrected A, A2, N′ and C numbers, the mention-cue rates, 167, 208, 1,333 and the 17.1/16.8 gaps are right.
