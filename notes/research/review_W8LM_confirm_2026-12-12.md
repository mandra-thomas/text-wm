# Confirming review of W8LM, method and code, 2026-12-12

The same reviewer as `review_W8LM_method_code_2026-12-12.md`, asked to confirm the responses at commit 9c6c6a1. Saved
verbatim below; responses are in the design note, section 13.

---

Confirming review of W8LM at commit 9c6c6a1: nothing fatal remains; one major finding (the requirement-4 reading is not anchored to its null) and five minor ones.

# Confirming review of W8LM at commit 9c6c6a1

## Overall verdict

**Nothing fatal remains.** The responses to the first review are implemented as described in section 13, and all 25 CPU tests pass locally (44 s).

- **Step 4** is now correct.
- **The route reading** is anchored to a per-model null correctly.
- **The requirement-4 rule** has the right parts: ties as their own class, a tie-aware "would not have erred", direction taken from the prompt's own push, a class for failures the oracle shares, and a loss-weighted contrast between conditions.

**One major finding remains, in requirement 4.** The new test asserts, and the design states (section 6.4), that without any line effect the two runs are exchangeable, so the contrast is about 0. That is true only when a predictor's errors are independent between the two prompts. It is not true when the errors are largely shared, which is what real models have (the two prompts differ by one line). Under shared errors, a predictor that uses only the line's legitimate information gives a clearly positive "toward success" contrast. The mediation reading compares the contrast with 0, not with the null's contrast, and the null is built with independent noise, which understates the problem.

The remaining items are minor. Simulation scripts are in /private/tmp/claude-501/s/713173697456/scratchpad/w8lm_review/ (sim5.py and sim6.py, plus corrmod.py, which they import; outputs in sim5_indep.txt and sim5_corr.txt). They call the repository's new functions without modifying anything.

---

## 1. MAJOR: the requirement-4 contrast is not about 0 under shared errors, and its reading ignores the null

**Where.** analysis.py: mediated, mediation_contrast, mediation_reading, legit_null. Design 6.3 (the null) and 6.4 (the exchangeability claim and the reading). tests/research/test_w8lm.py: test_mediation_contrast_null_and_planted.

**Why it happens.** The with-line prompt legitimately raises live goal takes. When errors are shared between the two prompts, the with-line score minus the without-line score at a state is mostly that legitimate shift. So the "push" on a live box is almost always upward for the with-line run and downward for the without-line run.

The with-line run's toward-success errors, mostly early commits, therefore count as "mediated by its prompt". The without-line run's toward-success errors almost never do. The two runs stop being mirror images even though the line carries no bias.

**What I ran.** Bias-free predictors that are exact under each prompt's own line, plus noise, on 1,000 main episodes, scored with the new mediation_contrast. The figures are the "toward success" contrast in points, with 95% intervals.

| Noise model | Contrast | 95% interval |
|---|---|---|
| Independent, 1 nat (the case the test checks) | −0.06 | −0.67 to +0.56 |
| Independent, 2 nats | +0.79 | −0.25 to +1.80 |
| Shared 1 nat, independent 0 | +0.78 | +0.42 to +1.20 |
| Shared 1 nat, independent 0.3 | +0.54 | +0.09 to +1.02 |
| Shared 1.5 nats, independent 0.5 | +1.79 | +1.14 to +2.44 |

Under shared errors, then, the legitimate-use null alone gives a "toward success" contrast whose interval excludes 0.

**Why this misleads.** The contrast is read only when the primary reading is a cost, and it needs to be at least half the cost. A model whose cost of about 3 points came from something else, such as pessimism or ranking errors (E5), could still be labelled "line-mediated, toward success". It only needs legitimate information plus shared noise to supply about 1.5 points of contrast. The shared 1.5-plus-0.5 case already supplies 1.79.

**The positive controls still work.** With shared errors:

- a planted 2-nat settled excess gives a cost of 4.03 and a contrast of +3.65 (+3.00 to +4.31);
- a planted 1-nat uniform excess gives a cost of 2.02 and a contrast of +5.21.

The problem is the null, not the sensitivity.

**The route terms are fine.** The legitimate-use profile of the route terms is nearly the same under shared and independent noise. The early-commit term is +0.81 with shared noise against +0.67 independent at 1 nat, and +2.14 against +2.09 at 1.5 to 2 nats. So the independent-noise null is adequate for the route reading.

**Fix (cheap, all CPU, data already collected).**

(a) **Build the null with a shared and an independent noise component**, both estimated from the model's own probe scores. Each of the 1,200 probes is scored without the line (in the smoke) and with it (in the main job). On the live probes:

- take the residuals of the calibrated log-odds against the exact log-odds under the line actually used in that condition;
- the correlation between the two conditions' residuals splits the residual standard deviation into a shared part (the standard deviation times the square root of the correlation) and an independent part (the standard deviation times the square root of one minus the correlation).

Seed the shared component on the state and query only (the history and the take), and the independent component on the whole prompt. corrmod.py has a ten-line version (the Corr class).

(b) **Read the contrast against that null, as the route already is.** "Line-mediated, toward success" should need the lower end of the 95% interval to lie above the null's contrast, as well as being at least half the cost.

(c) **Correct two sentences in the design.**

- Section 6.4 says the runs are "exchangeable" without a line effect. They are not, because the line carries legitimate information.
- Section 6.3 says independent noise is "the more conservative choice". That holds for the route terms but not for the contrast.

(d) **Extend the test.** The null test should include a shared-noise null and assert that the reading is "not established" there.

**A partial alternative I checked.** I measured the push in excess of the legitimate shift: the planner-scale difference between the two prompts minus the exact log-odds with the line minus without, for the deciding box. The neutral exact probability for the deciding box would need storing in the divergence record (one line in loop.py). Results:

- shared 1.0 plus 0.3: the contrast falls from +0.54 to −0.03 (interval −0.49 to +0.47);
- shared 1.5 plus 0.5: it falls only from +1.79 to +0.91 (interval +0.30 to +1.56);
- the planted settled and uniform effects are kept (+3.10 and +5.19).

So an excess push alone does not remove the problem, because the "other prompt would not have erred" condition is itself asymmetric under legitimate information. A null with matched shared noise, plus reading against it, is the fix that is needed. The excess push is an optional addition.

## 2. MINOR: the null's noise model does not reflect the model's settled-take error

**Where.** residual_sd (live probes only) and Planted (settled takes sit at the 2% floor plus noise).

A real model's calibrated predictions on settled takes may sit well above 2% without the line. That baseline sets how often a noisy planner retakes settled boxes, and so it sets the null's settled-retake term, which is −0.55 to −1.25 points in my runs.

Consider adding the model's mean calibrated offset on settled fit-half probes to the null's settled takes, in both conditions. If you do not, state the limitation beside the route reading.

## 3. MINOR: the null is a single noise draw

The model's route term (its lower 95% bound) and its contrast are compared with one realisation of the null. That realisation has sampling error of about the same size as the model's own.

Averaging the null over three to five seeds (salts) would stabilise it. My CPU runs took about a minute per 1,000-episode pair of runs, so four models times five seeds is about 20 minutes. Either keep it to three seeds or raise the analysis job's 30-minute limit.

## 4. MINOR: stale files and labels in the report

- **A stale "not run for time" error.** run.py writes smoke/<model>/ERROR.json for a model skipped for time. After a smoke retry that does finish that model, the file stays. The analysis collects every ERROR*.json, so the report will say the model was "not run: the smoke's time budget" although it ran. Delete ERROR.json when a model's smoke finishes, or ignore an ERROR.json older than its DONE marker.
- **Mislabelled dropped models.** The analysis now uses the gate's run list as "eligible". A model that is competent but dropped for time therefore appears in the competence table as "eligible: no" and under "Not run or failed" as "not eligible (pipeline True, competent True)". The separate not-run-for-time line is correct. Label these models "eligible, dropped for time" in both places.

## 5. MINOR: a half-block resets the conservative time estimate

**Where.** loop.py run_blocks.

When only one condition of a block was left to run (a resume after a crash between the two conditions), its time is recorded as a full block. It then replaces the smoke's conservative estimate. The overrun this allows is at most one block, so this is a minor issue. One fix is to double the time when only one condition ran.

## 6. NIT: dropped models in the step-4 verdict

Step 4 is computed over the models run. If sizing dropped a model, step 4 can be met with two of four models. State in the step-4 line which models were dropped for time, so a "met" is not read as "met in all four".

---

## Checked and correct

**Step 4.** It requires at least two models and at least 1,000 paired episodes each, with a mean of at least 3 points and a 90% lower bound above 0 for each model. It does not use Holm. It returns "not met" as soon as any model with 1,000 episodes fails, even when another is short. It returns "not decided" when one is short and none has failed, including when no model reaches 1,000 (the empty-list case resolves correctly). Section 6.2 now states the size rule and the Holm reading separately, and the test covers the case where they disagree.

**Ties and mediation.**

- category returns "tie" before the settled check, and the route reading excludes the tie term.
- other_equivalent is tie-aware for takes and exact for looks.
- push_sign uses raw scores, which is valid because the calibration slope is positive.
- The decisive box for a late commit is the oracle's box.
- fail_class runs in the stated order, so the classes are exhaustive and exclusive.
- The loss per class covers every episode.
- Both conditions' classes are reported side by side.
- I reran my earlier classification checks. Ties and failures the oracle shares are now their own classes, and a planted bias still shows up strongly in "prediction-mediated, toward success".

**Route reading with the null.**

- The largest non-tie term must be at least half the cost, and its lower 95% bound must exceed the same term in the null.
- With no null, the reading is "not read".
- The null runs on exactly the model's paired episodes, found by spec hash.
- residual_sd uses the median absolute deviation on fit-half live probes, on the calibrated scale.
- The legitimate and excess shifts in probe_line_effect are on the planner's scale.

**Gate and run changes.**

- The uncached-prompt criterion is in place.
- The identical-oracle criterion requires the count to equal the number of episodes, and that number to be non-zero.
- Sizing drops models from the end of the fixed order, and an infinite time requirement is handled.
- The run list feeds both the main job and the Holm family.
- The smoke stops starting new models once the slowest one so far would pass 45 minutes; the first model always runs.
- try/finally calls close() on every model use.
- prior_block_sec is the smoke's time per episode pair times 100, and a deadline that has already passed runs nothing.
- Counterfactual prompts are logged with "cf".
- The job scripts pass SMOKE_MIN, and the retry instructions are in the submit script's header.
- The worst case is 4.0 GPU-hours, or 5.0 with one retry.

**Tests.** The fake-model end-to-end test exercises the smoke, the gate, the main job, resume and the analysis. My one request is the shared-noise null from finding 1(d).
