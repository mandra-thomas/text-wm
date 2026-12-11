# Implementation review of W8 (planner in the house world), 2026-12-11

Reviewed at commit 7f83866, before any learned-predictor result exists. No stored per-probe model score was opened and no cluster job was run. Local tests: 16 passed, 1 skipped (`test_score_triples_matches_direct_computation`, because the local environment has no torch). The scorer and the adapter code were therefore checked by reading; that test first runs in the cluster smoke job.

**Verdict: do not freeze yet.** One finding is BLOCKING (1). The core of the study, which is the planner, the shared random numbers, the exact predictors, the prompts, the scorer and the signs of the primary tests, is correct. Findings 2 to 7 should be fixed before the tag, because fixing them later would be a deviation.

| No. | Severity | Finding |
|---|---|---|
| 1 | BLOCKING | The recalibration fit diverges silently, even on noise-free data |
| 2 | SHOULD-FIX | The prefix redraw makes the "exact" probabilities wrong for W8's own episodes |
| 3 | SHOULD-FIX | The GPU scoring-check limits are tight enough to exclude correct models |
| 4 | SHOULD-FIX | Leftover outputs can pass the gate and mis-pair the reference episodes |
| 5 | SHOULD-FIX | The GPU job may not fit 50 minutes on an A40 or L40S, and the loss can reach the primary family |
| 6 | SHOULD-FIX | Two report tables are broken by unescaped pipe characters |
| 7 | SHOULD-FIX | Missing runs are not reported, and Holm's correction shrinks when a test is missing |
| 8 | SHOULD-FIX | One bad file stops the whole GPU job or the whole analysis |
| 9 | SHOULD-FIX | The forecast and the placement pool include probes of an object already carried |
| 10 | SHOULD-FIX | The "curve regret" columns do not mean what the report says |
| 11 | SHOULD-FIX | The gate does not check that all 15 adapters and their score files are present |
| 12 | SHOULD-FIX | The chain can hang on a dependency that can no longer be met |
| 13 to 20 | MINOR | See the last findings section |

## BLOCKING

### 1. `fit_platt` diverges silently (`wf/research/w8/lm_loop.py:128-141`)

*What is wrong.* The fit takes full Newton steps from slope 1 and intercept 0, with no step control and no convergence check. Once one step overshoots, the predicted probabilities saturate, the Hessian is only the ridge of one in a million, and the next step is of the order of hundreds of thousands. The function then returns whatever it holds after 200 iterations.

*How I know.* I ran it on synthetic, noise-free data where a perfect answer exists (1,200 log-odds evenly spaced from −8 to 8, and targets from the true slope and intercept).

| True slope, intercept | Returned slope, intercept |
|---|---|
| 0.5, −1.0 (log-odds from −6 to 6) | 395,028, −289,955 |
| 0.5, −2.0 | −117,355, −1,143,796 |
| 1.0, −2.5 | 247,223, −561,264 |
| 0.25, 0.0 | 2,851,286, 0.0 |
| 1.0, −2.0 | 1.0, −2.0 (correct) |

On 216 synthetic probe sets shaped like the LR9 `int` strata, it diverged in all 36 sets in which the model was 3 nats too optimistic, in 2 of the 36 at 2 nats, and in none at 1.5 nats or less. On 80 more varied shapes (including scores spread twice or four times too wide) it diverged in most. The existing test passes only because it uses one easy case. The returned slope is sometimes negative, which reverses the model's ranking of the boxes.

*Consequence.* A model that needs recalibration is exactly the one for which this fails. The "cal" closed-loop runs (three of 21), the "cal" forecasts and the "cal" rows of the placement would be garbage with no warning. The "cal" runs also feed the forecast-adequacy rule (mean and largest error), so garbage there decides that rule.

*Fix.* Halve the Newton step until the loss falls, starting from slope 0 and intercept 0, and raise an error if the gradient is not near zero at the end. I tested this version on those 80 shapes against an independent optimiser, and it matched on all of them. `scipy.optimize.minimize` with the analytic gradient is also fine. Record the final gradient norm and the slope in `calibration.json`, refuse a slope that is not positive, and test on the five rows above.

## SHOULD-FIX

### 2. The prefix redraw biases the hidden layout (`planner.py:63-84`)

*What is wrong.* When the prefix happens to take the goal object, the code redraws the prefix but keeps the layout. A layout where the goal can be taken survives a three-step prefix less often than one where it cannot, yet the redraw keeps both at their original frequency. The true chance that the goal can still be taken is therefore higher than the interventional posterior says. Each step takes the goal from its box with probability one in eighteen, so the odds are off by the factor

$$\frac{1}{(17/18)^3} \approx 1.19 .$$

*How I know.* On 6,000 episodes from the code, the exact predictor says the goal can be taken from some box in 68.3% of episodes, and it can be in 71.2% (standard error 0.6 points). In the 528 episodes where the best box's exact probability is about 0.80, taking it would succeed 84% of the time. With the whole episode redrawn (task, layout and prefix together) the two agree: 68.5% and 68.5%, and 0.80 against 0.80.

*Consequence.* Section 4's "the true success probability" and section 1's "every probability is known exactly" are false as implemented. The order of the boxes is unchanged, so the planner's choices barely move. Success rates move by about 1 to 2 points (the exact planner's success was 46.8% against 45.4%, 3,000 episodes each), which changes the numbers in section 6. The primary contrasts are paired by episode and stay valid as contrasts.

*Fix.* Redraw the task, layout and prefix together inside the loop. The rejection then depends only on the history, so the posterior is exact. Rerun the simulation, update section 6, and add a test that compares the mean exact probability with the empirical rate. Reword section 3 to say that the whole episode is redrawn. The alternative is to keep the code and state the approximation.

### 3. The GPU scoring check can exclude correct models (`lm_loop.py:44`)

*What is wrong.* The limits are a median of 0.15 nats and a 95th percentile of 0.60. The project's own measurement (`notes/numerical_sensitivity.md`) finds that changing the GPU type or the batch shape moves an individual score by 0.07 to 0.12 nats on average for three models, but by 0.25 to 0.39 for Qwen3-8B. OLMo-2-1B has not been measured. A model with Qwen-like noise fails the median limit. B scored its three LR9 seeds on three different GPU types (L40S, H100 and H200, `B_runs.md`), and W8 runs on one, so at least two seeds are cross-GPU comparisons whatever happens.

*Consequence.* A failed check removes a seed. Two failed seeds for any one arm make its tests "not computed". The check adds little identity evidence, because the adapter's SHA-256 is verified exactly. The CPU limits that the smoke gate uses (0.25 and 1.00) are looser than the GPU limits, so passing the smoke does not show that the GPU check will pass.

*Fix.* Use 0.25 and 1.00 for both, keep the correlation at 0.99, and add a bound on the mean signed difference (for example 0.15 nats). These still catch a wrong prompt or role. Do this before the tag. Correct the comment and the design's "about 0.1 nats", which is an assumption for this model.

### 4. Leftover outputs can pass the gate and mis-pair episodes (`sim.py:171-172`, `lm_loop.py:226`, `gate.py`, `W8_cpu.sbatch:30-40`)

*What is wrong.* Nothing written by the simulation, smoke or gate records or checks the code commit (only the closed loop's `run_meta.json` does, and the gate does not read it). In a run folder that has been used before:

- Simulation units are skipped by file name. The name holds the predictor, configuration, seed and episode count, but not the code version. "Repeated at the frozen commit" would then quietly reuse the pre-freeze results. After the fix to finding 2, old and new episodes would mix.
- The smoke's closed loop is skipped if its `DONE` exists. If the test suite then fails at the new commit, the smoke job fails, but the gate still finds the old `DONE`, the old `check.json` and passes.
- If the gate script crashes (for example on a truncated `check.json`), the old `gate.json` stays and the GPU job accepts it.
- `paired` (`sim.py:59-61`) compares only episode numbers. I replaced the seed-0 reference file with episodes from a different seed, and the analysis accepted it and reported a regret of 0.10 for a predictor that is in fact the exact planner.

*Fix.* Always use a new run folder for the frozen run. In addition:

- write the commit into `sim.json`, `gate.json` and each smoke output, and have the gate and the GPU job require it to equal the current commit;
- delete `gate.json` at the start of the gate stage and the smoke folder at the start of the smoke stage;
- store a short hash of each episode's specification (task, layout, prefix, look noise) in its record, and have `paired` and the primary-family code require equal hashes.

### 5. The 50-minute limit (`W8_gpu.sbatch:9`, design section 10)

*What is wrong.* The job scores about 790,000 sequences. B's grid measured 3.4 minutes per run on an H100 and 7.9 on an L40S. On the H100 about 2.1 of those minutes were training, so loading, tokenising, and scoring 25,200 sequences took about 75 seconds. That gives at most 39 minutes for W8 on an H100, and probably about 20, since part of the 75 seconds is loading. An L40S is about 2.3 times slower, so roughly 45 minutes with a wide range, and an A40 is slower again. The GPU also idles while W8 tokenises 790,000 strings one call at a time and computes about 66,000 exact posteriors.

*Consequence.* The primary family is about 70% of the sequences and comes first, which helps. But on a slow GPU the last seed can be cut. Two seeds leave one degree of freedom, at which no primary test can realistically be a difference.

*Fix.* Remove `gpu-a40` (and preferably `gpu-l40s`) from the constraint, or raise the limit within the 1 GPU-hour cap. Tokenise each batch with a single call. Log sequences per second after the first run. In the smoke, time the scorer so the estimate has a basis.

### 6. Pipe characters break two report tables (`analysis.py:366-376`)

*What is wrong.* Keys such as `P|aligned` and `P|0|aligned` are printed inside table cells. Each pipe starts a new column, so in the per-arm table the deployment lands under "Seeds", and the last column falls off; in the per-run table the seed lands under "Scoring check", and the success, regret and settled-take values shift by two columns, with two lost. I confirmed the printed rows. The other tables already replace the pipe.

*Fix.* Print the key with `", "` in place of the pipe, as section 1 of the report does. Assert in a test that every row of a table has the header's number of cells.

### 7. Missing runs and Holm's correction (`analysis.py:92-104, 195-203`)

*What is wrong, part one.* The module docstring and design section 10 promise that missing parts are reported as "not run". `load_lm` keeps only runs with `DONE`, and the analysis never reads the run list, so a run that was cut, or that wrote `ERROR.json`, simply does not appear. In a test with Q missing, the report contained no line saying so beyond "not computed" for T3. The run's scoring check, written beforehand, is also lost.

*Fix.* Read the run list, print one status for each line (done, error with its reason, or not run), and print the check statistics.

*What is wrong, part two.* Holm is applied to the tests that have a p-value. With T3 not computed, the correction is over two tests, so a missing test makes the others easier to pass. In the same test run the smallest p-value (0.00091) was doubled instead of tripled.

*Fix.* Always use three, treating a missing p-value as 1, and say so in section 5.3.

### 8. One bad file stops everything (`lm_loop.py:222-285`, `analysis.py:88-104, 112, 117`, `sim.py:190`)

*What is wrong.* In the GPU job, only a missing adapter and a wrong hash are handled for one run. A missing `scores_final.jsonl`, a missing probe, or an out-of-memory error raises, and all later runs are lost. Separately, `check.json`, `run_meta.json`, `sim.json`, `placement.json`, `forecast.json` and `gate.json` are written directly rather than to a temporary file. A kill during a write leaves a truncated file. A truncated `check.json` is then treated as "check done" on a rerun and never rewritten, and the analysis, which must run "whatever happened", stops with a JSON error. I confirmed the latter.

*Fix.* Wrap each run in a try block that writes `ERROR.json` and continues. Write all JSON through a temporary file and a rename. Have the analysis treat unreadable files as missing and say so. Delete a stale `ERROR.json` when a run succeeds, and put the closed loop's check in the same try block.

### 9. Carried-object probes in the forecast (`offline.py:41-101`)

*What is wrong.* The "settled" pool is every probe whose exact probability is 0, which includes probes asking about an object the history shows was already taken. The planner never asks such a question, because an episode ends when the goal is taken. B's results note reports that the P model behaves oppositely on these probes: its settled goal effect is about +2.2 nats for retries, +3.2 for locked boxes and −4.9 for carried objects. The carried probes therefore pull P's settled excess down, and they are also drawn as errors in the forecast, making P look safer than it is in the planner's situations.

*Fix.* Drop probes with `settle_type == "carried"` (the field is in every probe record). Better, also split the settled pool into retry, locked and elsewhere, as `settled_kind` does, since the project knows these differ. Report how many probes each pool holds.

### 10. Meaning of the "curve regret" columns (`analysis.py:76-82, 122-131`, `offline.py:73, 88-94`)

Three separate problems, all in exploratory output:

- The unsettled excess is read on the **uniform** planted curve, which also adds the excess to settled takes. The simulation computes an `unsettled` curve with the same noise; that is the matching one.
- The value is read against the exact planner on a curve with one nat of added noise, so a model with zero excess gets the cost of the noise, not zero. The report calls it "the regret the planted curves give at those values". Use the `vs_base` cost, or print the value at zero beside it.
- "Settled excess" is measured from the 2% floor, not from the exact probability (which is 0). A well-calibrated model that gives 0.1% has an "excess" of about −3 nats, the edge of the curve's grid, where the interpolation is held flat. The report must say that zero means "gives settled takes about 2%".

### 11. The gate checks one adapter of fifteen (`gate.py`)

The smoke touches only P, seed 0. If any other adapter was not restored, was restored wrongly, or lacks its `scores_final.jsonl`, the gate passes, the job takes a GPU, writes `ERROR.json` files or crashes, and exits. *Fix.* Add a CPU criterion to the gate: for every run-list line the adapter exists and has the listed hash, and the score file exists. I could not check `W8_adapter_sha256.txt` against the archive under the review's rules, so this criterion also covers a wrong list.

### 12. Dependencies that can never be met (design section 10)

The scripts do not submit the chain, so this concerns the submission. The smoke runs the tests under `set -e`, so a test failure fails the job. A gate submitted `afterok` then never runs, and the GPU job and the final analysis behind it wait forever. *Fix.* Submit the gate `afterany` (it fails closed, once finding 4 is fixed), or pass `--kill-on-invalid-dep=yes` on every job, and the analysis `afterany`.

## MINOR

### 13. Forecast and actual regret use different episodes for 12 of the 21 runs
`offline.py:17` says both use the same episodes. The forecast uses 2,000, while the S, R, blind and recalibrated runs use the first 600. At 600 episodes the actual regret has a standard error of about 1.8 points, which counts against the forecast. Store per-episode forecast records, or also the summary over the first 600, and match them in `analysis.py:224-227`.

### 14. Quantities the note promises but the outputs lack
The label of each avoidable settled-failing take (section 5.1) is saved per episode but never summarised for model runs. The split by strict exposure (section 5.2) is in `metrics.json` but not in the report. The per-episode spread of aware minus blind, needed by section 8 condition 3, is not computed; `power_from_closed_loop` gives a different spread (model against exact planner), which the report also omits.

### 15. Gate criterion 3 is weaker than described
`run_episode_single` uses the same `EpisodeState` as the lockstep loop and the exact predictor, so it cannot find an error in the planner's rule, nor one in the language-model batch function. It is not "a separate implementation". I wrote a separate one and it agreed on 150 of 150 episodes. Either reword, or put such a test in the suite.

### 16. Missing simulation file
If `sim.json` is absent but the placement ran, the report's section 2 prints an empty table with status "ok" (`analysis.py:119-121`). Say "not placed: simulation missing".

### 17. One-seed arms print "n/a"
`ci` returns "n/a" when there is one seed, hiding an estimate that exists (`analysis.py:263-266`). The "Seeds" column also lists seeds whose paired value was dropped.

### 18. Job metadata is lost on a kill
`job_meta_*.json` is written only at the end (`lm_loop.py:286-287`). Write it at the start too. Record the SHA-256 of `probes.jsonl`, which B's record gives.

### 19. `DONE` does not record the episode count it stands for
Changing the count in the run list silently keeps the old run. The primary-family code then drops a seed whose two arms differ in length, with no message.

### 20. Small points
`n_required` can be infinite, which is written as `Infinity` and is not valid JSON. `decide` rounds to twelve decimals; for a language model this would tie boxes only below about −27 nats, so it is harmless. `stored_scores` and `load_run` fail on a torn last line. `offline.py`'s docstring cites design section 6.2 and `sim.py` sections that no longer match the note.

## Verified as correct, and how

- **Exact predictors.** `exact_take_probs` and `exact_take_probs_mix` match `world.take_success_prob` and `take_success_prob_mix` to 3e-16 on 60 random histories of length 0 to 5, for P, P5 and two mixtures, with the policy factor of the queried action included once. The suite covers interventional and S. The R predictor calls the world function directly. An object already carried gives zeros.
- **Common random numbers.** Every draw comes from a stream keyed by set seed and episode number, made before the planner acts. The n-th planner look into a box uses a fixed number indexed by object, box and n, whatever the order of looks. No draw depends on the predictor, except the planted noise and forecast draws, which are keyed by episode and step. The first 600 episodes of a set equal those of the 2,000.
- **Planner's rule.** Threshold, forced take, lowest-box ties, least-looked box and early stop match section 3. My separate implementation, scoring with the world's own function, gave the same actions and success on all 150 episodes tried.
- **Exposure and settled kinds.** The definitions match section 5. On 400 episodes of a planner that rarely commits, every settled box was labelled retry, locked or elsewhere, and never "other". The exact planner makes no avoidable settled take (suite).
- **Prompts.** `query_prompt` builds the text with the same `render` and action-line code as `probe_prompt`, and the replies are the same strings. The suite compares both roles.
- **Scorer.** The reply's first token is found with the same expression as B. Index shift, mask, right padding, attention mask (positions follow the token index, as in B), float32 log-softmax and autocast all give B's quantity: full log-probability of success minus failure. B's straddle flag is dropped, but B recorded no straddling token.
- **Adapter swapping.** Load, set active, then delete the old one is a valid order in PEFT, the names contain no characters that PEFT rejects, and the LoRA weights are held in float32 in both B and W8. On CPU, weights are float32 and autocast is off. `P`'s adapters are reloaded for the later variants, with the hash checked again.
- **Scoring check.** It compares the same probe identifiers, the aligned role and untagged rows, for the LR9 `int` set and 75 probes per stratum.
- **Per-seed sets and pairing.** Episode set 2027 plus the training seed is used by the simulation, forecast, closed loop and gate alike. T1 to T3 have the signs and fields the note states.
- **Statistics.** The seed-level t, the intervals, Holm's step-down (for three p-values), the reading's order and the exclusion rule match section 5.3. I reproduced the stated power: 79%, 55%, 28%, 10% and 99%, 90%, 62%, 28% (the note says 27%; simulation noise). Smallest-detectable logic matches its description.
- **Resume of closed-loop runs.** `DONE` is written last and a killed run is redone in full, with no appended or mixed records. A time limit on the GPU job does not stop the analysis, provided it is submitted `afterany`.
- **Job scripts.** The missing-variable and gate tests behave correctly under `set -euo pipefail`. Caches and `.out` files are ignored by git, so running tests or submitting from the checkout does not make it dirty. Variables passed with plain `--export=ALL` avoid the comma problem. The constraint syntax is the one B used successfully. `pytest` 9.2.0 is in the pinned environment list.
- **Disk.** About 1.2 KB per closed-loop episode, so about 31 MB, plus about 20 MB of prompt scores; the simulation files are tens of megabytes. Far below 1 GB.
