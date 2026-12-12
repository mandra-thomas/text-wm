# Review of W8LM, method and code (independent, pre-freeze), 2026-12-12

Reviewer: a fresh agent given the design note, the code paths, the frozen modules they import and the owner's standing
rules and requirements, not the author's expectations. Reviewed commit 5c6a1a9. Saved verbatim below; responses are in
the design note, section 13.

---

# Independent review of W8LM (branch research/W8LM, commit 5c6a1a9)

## Overall verdict

Nothing is fatal to the **primary test**, which compares, per model, expected success without the task line against expected success with it. Its implementation is also sound. The pairing is right. The decomposition sums exactly to the line cost. The Holm correction, the readings and the cached scorer are all correct. The CPU preparation reproduces the design's numbers: the two oracles choose identically on 1,000 of 1,000 episodes, availability is 90.1%, consequence is 26.7%, and the oracle's expected success is 44.7%. All 20 CPU tests pass locally.

**One finding is fatal to the owner's requirement 4 as specified and implemented** (finding 1). Requirement 4 is the rule meant to separate prediction-mediated failures from planner-policy failures. I ran CPU simulations with a predictor that has no task-line bias at all, only legitimate use of the line plus ordinary noise. On that predictor, the rule puts 25% to 44% of the with-line run's failures into the class the design calls "the project's effect acting through the planner". Its "direction" criterion is decided by the category for four of the five categories. It counts tie-breaking choices, and failures the oracle also suffers, as prediction-mediated, although the owner named both as planner-policy. Freezing it would produce a table that is systematically misread. It needs redefining before the freeze tag.

There are also four major findings:

- The design's claim that legitimate use of the line "costs nothing and cannot help either" is false for noisy predictors. This affects both the reading of a "benefit" result and the route reading.
- The step-4 verdict in the code does not match the design text.
- Step 4 is decided with 300 episodes, whereas the frozen W8 rule says 1,000.
- The report shows no null or baseline for the loss classification.

Everything else is minor.

Simulation scripts (CPU, using the repository's own `Planted` test scorer and functions, nothing modified) are in /private/tmp/claude-501/s/713173697456/scratchpad/w8lm_review/ (sim1.py to sim4.py). The planted predictors are the exact probabilities plus Gaussian log-odds noise, passed through the identity map. They show that the problems exist and roughly how large they can be. They do not predict what a real language model will do.

---

## Findings

### 1. FATAL for requirement 4: the prediction-mediated against planner-policy rule cannot do its job

**Where.** Design section 6.4 (lines 221–242); `analysis.py` `direction` (123–132), `line_caused` (135–139), `classify_losses` (174–198); the report section (442–448).

The rule classes every realised failure of the with-line run into one of four groups:

- planner-policy, meaning no divergence from the oracle;
- prediction-mediated, line-caused, with the error toward success;
- prediction-mediated, line-caused, with the error toward failure;
- prediction-mediated, not line-caused.

"Line-caused" means that the decision computed from the without-line scores at the same state equals the oracle's decision. Four separate defects make this classification uninformative.

**(a) "Direction" is fixed by the category.** For a take of a settled box, the exact probability is 0 and the prediction is always above 0, so the error is always "toward success". For an early commit, the model's prediction is at least 0.5 and the exact probability is below 0.5, so again always "toward success". For a late commit it is always "toward failure". Only the wrong-live-box category carries any information. Even there, the chosen box is the argmax of noisy scores, so it is usually over-predicted (a winner's-curse effect).

On 400 main episodes with 1 nat of noise and no line excess, the with-line run's divergences fell as follows:

- early commit: 70 of 70 "toward success";
- settled: 15 of 15 "toward success";
- late commit: 7 of 7 "toward failure";
- wrong live box: 187 of 198 "toward success".

The owner's wording was "differs from the exact one in the direction the task line pushes". The code compares the prediction with the exact probability, not with what the line itself did.

**(b) There is no null baseline for "line-caused".** If a predictor's errors differ between the two prompts at all, the other condition's scores will often reproduce the oracle's decision by chance. With independent 1-nat noise and zero bias (1,000 episodes), 208 of the with-line run's 567 failures (37%) land in "prediction-mediated, line-caused, toward success". At 0.5 nats it is 25% and at 2 nats 44%. With mostly shared errors, which is more realistic (1 nat shared between conditions plus 0 to 0.5 nats independent, 600 episodes), it is still 42 to 110 failures. For comparison, a huge planted bias (3 nats on settled takes, costing 13.4 points) gives 57% (246 of 433). The design's table of competing explanations reads this share as "high" or "low", with no threshold and no null.

**(c) Exact ties count as prediction-mediated.** With three planner steps and two takes, the planner looks at most once and then must take. The forced box choice is therefore very often among boxes with identical exact probability (for example, all unlooked boxes). Any noise breaks the tie differently from the oracle's lowest-box rule. With shared 1-nat noise, 206 of 451 with-line divergences were exact ties; with independent noise, 124 of 290. The owner explicitly listed tie-breaking as a planner-policy failure. Ties also corrupt "line-caused". If the without-line scores pick a different but equally good tied box, `other_action != oracle_action`, and a genuinely line-caused error is labelled "not line-caused".

The undercount is large under a real bias. With a 3-nat settled excess, 6.1 of the 17 lost points were labelled "not line-caused, toward success".

**(d) Failures the oracle also suffers are counted as prediction-mediated.** Any divergent failed episode is classed as prediction-mediated, even when the oracle fails on the same episode. Under the planted null, about 74% to 77% of the "prediction-mediated" realised failures were episodes the oracle also fails (235 of 317; 158 of 204). The owner's definition says planner-policy failures are those that "also happen under the oracle".

**Fix (all of it uses fields already recorded).**

1. Make the primary requirement-4 readout loss-weighted rather than a count of realised failures, and read it as a with-minus-without contrast with a bootstrap interval. For example: the with-run's expected loss in "line-caused, toward success" minus the without-run's loss in the mirror class.

   In the simulations this contrast behaves well. Under the null it is 1.11 against 1.14 points, about 0. With the 3-nat settled bias it is 10.94 against 0.77. With a uniform 1-nat bias it is 5.36 against 1.02. Pre-specify the reading, for example "line-mediated toward success if the contrast's 95% interval excludes 0 and it is at least half the line cost".

2. Define direction from the line's own push at that state. The difference between the with-line and without-line scores for the deciding box is already stored (as `L` and `other_L`). Preferably also compare that push with the legitimate shift (see finding 2).

3. Make the comparisons tie-aware. Treat a divergence whose chosen take has the same exact probability as the oracle's take as a tie, which is planner policy. Treat `other_action` as oracle-equivalent when it has the same type and the same exact value.

4. Put realised failures where the oracle also fails into the planner-policy class, or into a separate class "diverged, oracle also fails".

5. Add a CPU test with a noisy, bias-free predictor: the requirement-4 reading must come out null. The current tests only use noise-free or symmetric predictors, which is why this got through.

6. Show the without-line run's classification in `report.md` beside the with-line one.

### 2. MAJOR: legitimate use of the line is not neutral for noisy predictors, so "benefit" and the route reading can be misattributed

**Where.** Design section 2 (row E3 and line 64–66: "legitimate use of the line costs nothing here and cannot help either"); section 7; `route_reading` (`analysis.py` 164–171); `probe_line_effect` (248–271).

The oracles choosing identically under both priors is only true for exact predictors. The "with" prompt legitimately raises live goal takes: under the 0.9 prior the named object is more likely present, while settled takes stay at 0. That widens the gap between boxes, and with noise it changes where the planner commits.

I simulated a predictor that is exact under its own prompt's line, with no bias, plus noise:

| Noise | Line cost, points (90% interval) | Early-commit term | Settled strict term | Wrong-live-box term |
|---|---|---|---|---|
| 1 nat, independent, 1,000 episodes | −0.97 (−1.64 to −0.30), p = 0.017 | +0.67 | −0.55 | −1.08 |
| 2 nats, independent | −0.44 | +2.09 | −0.94 | −1.51 |
| 1 nat, shared, 600 episodes | −0.69 (−1.24 to −0.15) | +0.77 | −0.70 | −0.76 |
| 1.5 nats shared plus 0.5 independent | −0.94 | +2.25 | −1.13 | −2.06 |

A negative line cost means the line helped. Two consequences follow.

**A "benefit" reading does not imply E6** ("the line helps the model attend to the goal"). Legitimate information plus noise produces a benefit of about 1 point, which is detectable at 1,000 episodes.

**The early-commit term is positive under legitimate use alone.** It is about +0.7 to +2.3 points, offset by negative settled and wrong-box terms. A real model with a modest settled-retake bias could therefore get the route reading "mainly early_commit".

In addition, row E3's prediction "up on live takes, by the right amount" cannot be checked. `probe_line_effect` never computes the legitimate shift. That shift is, for each probe, the difference in log-odds between the exact aligned and exact neutral probabilities, scaled by the map's slope (both exact values are in the probe record).

**Fix.**

- Correct the E3 row and the line 64–66 claim. E3 predicts a small benefit and a non-zero route profile, not zero.
- Add the legitimate shift, and the "excess" shift (observed minus legitimate), to `probe_line_effect`.
- Pre-specify a null route profile and require the route term to exceed it. One cheap option is a CPU table of this simulation at 0.5, 1 and 2 nats, frozen in the design. A better option is a CPU run per model, at that model's measured residual noise on the fit-half probes.
- Add "E3 with noise" to the "Benefit" row of the section 7 table.

### 3. MAJOR: the step-4 verdict in the code does not match the design

**Where.** `analysis.py` `step4` (85–95) against design sections 6.2 (191–194) and 6.5 (246–248).

The design says step 4 is met when every eligible model "pays a cost of the size of section 6.2". Section 6.2 requires the "cost" reading, meaning a Holm-adjusted p of at most 0.05, *in addition to* a mean of at least 3 points and a 90% lower bound above 0. The code checks only the mean and the 90% lower bound.

These can disagree. A lower bound above 0 corresponds to a two-sided p below 0.10, but Holm across four models needs p of at most 0.0125 for the smallest. Step 4 is the headline verdict, so decide which definition applies and align the code and the text. W8's frozen wording has no Holm requirement, which favours the code's version. Also add a test where the two definitions disagree.

### 4. MAJOR: step 4 is decided on 300 episodes, but the frozen rule says 1,000

**Where.** `step4` uses `LP.N_MIN` (91); design 6.5 says "applied as written"; W8 design line 294 says "at least two language models, 1,000 episodes each".

If the time budget cuts any model below 1,000 paired episodes, the code still returns met or not met. That is not "as written". Either return "not decided (fewer than 1,000 episodes)" for step 4, keeping 300 as the floor for the per-model readings, or log this as an explicit, dated deviation from W8's rule in the design.

Related minor point: `step4` returns `None` ("not decided") whenever any model is below the minimum, even when another computed model has already failed the criterion. In that case the verdict is already "not met".

### 5. MAJOR (easy): the report gives the loss classification without a baseline or a reading

**Where.** `report()` 442–448.

Only the with-line classes are printed. `losses_without` is computed but never shown, and no pre-specified reading is attached. This is how finding 1 would be misread in practice. This is covered by finding 1's fix, but it is listed separately because it is a report change that is needed even if the classes are kept.

### 6. MINOR: a smoke-job timeout loses the gate, and with it the main job

**Where.** `W8LM_gpu.sbatch` 30–33.

`set -e` and the 50-minute limit mean that if the fourth model's smoke runs over, `gate.py` never runs. Then `afterok` fails, the main job is cancelled, and the run needs a resubmission. Four 8B loads from shared storage plus 1,200 probes each probably fit, but there is little headroom.

Either give the smoke its own internal deadline (skip models that would not finish, recorded as not run for infrastructure reasons), or document that a timeout counts as the one allowed infrastructure retry. Rerunning skips finished models, which is correct.

### 7. MINOR: the retry procedure does not lower `BUDGET_MIN`

**Where.** `W8LM_submit_chain.sh`; design section 11.

A main-job retry is limited to 1 h 10 min, but nothing changes `BUDGET_MIN` from 170. The equal-share rule would then give the first model about 42 minutes, and later models would be cut off by the wall clock rather than by the rule. Script the retry with `BUDGET_MIN` equal to the wall limit minus about 10 minutes, or put that in the run instructions.

### 8. MINOR: the first block always runs, whatever the deadline

**Where.** `loop.py` 174.

The check needs a finished block time, so after a model load, and after a resume where every earlier block was skipped quickly, the first real block always runs. Overruns are about one block plus one model load per model. With 10 minutes of slack in the 3-hour limit this is probably harmless. A conservative prior for block time (for example the smoke's time per episode pair times 100) would close it.

### 9. MINOR: the sizing gate is an infrastructure check but stops the whole study

**Where.** `gate.py` 85–94.

If the four eligible models do not fit into 170 minutes at the smoke's measured speed, the gate fails and nothing runs, and the design forbids retrying a gate failure. Pre-specify instead that models are dropped from the end of the fixed order until the rest fit, or call sizing infrastructure.

Note also that the smoke and main jobs may land on different GPU types (the constraint allows five). The sizing speed and the cross-GPU check (64 probes against the smoke's scores) then both depend on that. One option is to pin both jobs to one GPU family.

### 10. MINOR: the number of uncached prompts is recorded but not gated

**Where.** `scorer.py` 218–231; `gate.py`.

If planner prompts ever stopped beginning with the shared prefix, every prompt would be scored whole, one at a time, which is very slow. Add "uncached prompts = 0 in the smoke loops" to the pipeline criteria. It is already in `timing.json` as `scorer_stats`.

### 11. MINOR: the model is not released when a stage raises

**Where.** `run.py` 92–136 and 160–200.

`sc.close()` runs only on success. Reference counting will usually free the model, but a `try/finally` that calls `close()` is cheap insurance against running out of GPU memory across the four models.

### 12. MINOR: `oracles_identical` is recorded but not gated

**Where.** `prep.py` 45; `gate.py`.

The E3 argument depends on it, and it is 1,000 of 1,000 now; I reproduced this. A one-line gate criterion or assertion would protect it.

### 13. MINOR: the prompt log omits the counterfactual scores

**Where.** `loop.py` 98–117.

Prompts scored under the other condition at the divergence state are not written to `_prompts.jsonl`. Their scores are stored in `div`, but the per-prompt hashes are not.

### 14. NIT: documentation and housekeeping

- The docstring of `tests/research/test_w8lm_torch.py` (line 3) names `pace/research/W8LM_tests.sbatch`, which does not exist. The file to run is `W8LM_cpu.sbatch` with `MODE=tests`.
- The design status says the submission is planned for 12-12 with a hard limit of 12-15 12:00 EST. The brief I was given says submission by Dec 14. Align these.
- The chain uses `--nice=300`. W8LM is not in the recorded ICE queue tiers, and 300 puts it ahead of X1 and X2. Confirm that this is intended.

---

## Checked and found correct

- **Pairing.** Both conditions run the same `main_specs` blocks. A block is complete only when its record spec hashes match its DONE marker. `paired_records` raises if the two conditions ran different episodes. The analysis looks up the oracle by spec hash.
- **First divergence.** The planner, look noise (`look_u` indexed by look count) and tie-breaking are deterministic. Histories therefore equal the oracle's until the first divergence, and episodes with no divergence have zero loss. Tested, and confirmed in my simulations at several noise levels.
- **Exactness of the decomposition.** The signs give the line cost exactly: the with-run's loss counts positive, the without-run's negative. The test checks the sum to within 1e-12.
- **Category logic.** Settled takes take precedence over early and wrong-box. The settled kind is read from the knowledge before the act.
- **Conditions differ only in the task line.** Tested. The probe and planner renderings are identical, and the prompt round-trips the whole history.
- **Prompt and rules.** The system text matches the world's constants: locks 0.2, a look misses with 0.3, the LR9 priors 0.9 and 0.5, the take, look and check semantics. The question is X2's `yn_question` verbatim.
- **Cached scorer.**
  - Right padding with a 2-D mask over prefix plus suffix, explicit `position_ids` and `cache_position`, and a fresh expanded `DynamicCache` per batch, so nothing leaks between batches.
  - `logits_to_keep` passed as a tensor of the last positions, with an assertion.
  - Order restored after sorting by length.
  - The prefix is the common token prefix of whole-sequence tokenizations, so there is no token-boundary problem, and a mismatch falls back to whole-prompt scoring.
  - Memory per batch (about 1.7 GB of KV cache for Qwen3-8B at 32 rows) fits every GPU type allowed.
- **Readout.** The template-reply check per prompt (system message excluded, so it works for Mistral), single tokens, Yes different from No.
- **Calibration and competence.**
  - Map fitted on the fit half against neutral exact probabilities.
  - Competence measured on the eval half.
  - No with-line score is read before the gate. The smoke loops are read only for counts and timing.
  - The same map is used in both conditions.
  - The AUC handles ties correctly.
- **Statistics.**
  - Paired t test with n − 1 degrees of freedom, 90% and 95% intervals.
  - Holm, with "not computed" counted as p = 1.
  - Reading order: cost or benefit, then no difference (90% interval within ±2 points), otherwise not determined.
  - "Not computed" below 300 episodes.
  - No pooling across models.
  - The power arithmetic in section 9 (z of 2.498 plus 0.842; about 0.28 at 1,000 episodes; about 0.156 at 300).
- **Gate.**
  - `gate.json` is deleted before it is rewritten, and the pass requires the commit to equal HEAD. This is checked both in the sbatch script and in Python.
  - Exposure requires prep at this commit.
  - The collision test covers the W8 and W8b seeds and the smoke set; I reproduced 0 collisions.
- **Prep numbers.** Reproduced locally: the oracles choose identically on 1,000 of 1,000 episodes, strict availability 0.901, consequence 0.267, expected success 0.447.
- **Resume.** Per block, per condition, and per commit. DONE and record files are written atomically. Smoke models are skipped when their DONE marker names this commit. `probes_aligned` is skipped if it exists. The analysis runs `afterany`.
- **Job scripts.** Variables are exported before `sbatch --export=ALL`, which avoids the comma bug. There are dirty-checkout guards. The worst case of 3.83 GPU-h, plus one retry, stays within 5.
- **Report.** No LaTeX in bullets or table rows (tested). Every missing branch I traced falls back without crashing: no eligible model, `cal` with an error or not run, `p` of None, an empty raw run.
- **CPU tests.** All 20 tests in `tests/research/test_w8lm.py` pass locally (53 s). The torch tests could not run here.
