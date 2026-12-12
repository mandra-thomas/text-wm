# Review of W8c code: implementation (2026-12-12)

**Scope.** I reviewed worktree `text-wm-research-W8c` at branch `research/W8c`, commit e8c00ca, against `notes/research/W8c_design.md`. The files reviewed were:

- the W8c modules in `wf/research/w8c/`: `core.py`, `lm.py`, `sym.py`, `sim.py`, `gate.py` and `analysis.py`;
- the tests in `tests/research/test_w8c.py`;
- the cluster files in `pace/research/`: `W8c_cpu.sbatch`, `W8c_gpu.sbatch`, `W8c_submit_chain.sh` and `W8c_runlist.txt`.

I also read the frozen modules these files import, from W8, B, DR and W6. I edited nothing in the repository. Scratch scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/w8c_implrev/`.

**How claims were checked.** Every claim below rests on reading the code, a small local run, or both. Local runs used numpy and scipy without torch. The W8c test file passes locally: 18 passed and 2 skipped (the torch tests), in 50 s.

**Severity scale.**
- BLOCKER: produces wrong results or loses the run.
- SHOULD-FIX: a real defect or design mismatch that should be fixed before the freeze.
- MINOR: cosmetic, or a defect with little consequence.

**Overall verdict.**
- The scientific core is correct as far as I could test: the planner, the exact distributions, the predictors, the pairing of episodes and the primary estimands and readings.
- One BLOCKER is in the GPU job's stop-time path. When the stop time is reached, the GPU job crashes and never runs its analysis, so the automatic report can show the OLMo tests as "not computed".
- Several SHOULD-FIX items concern job robustness, one design-specified sensitivity analysis that is missing, and one bias in the "prediction error" layer that works against one of the design's own predictions.

---

## 1. BLOCKER: when the stop time is reached, the GPU job crashes and its analysis never runs

**Where.**
- `wf/research/w8c/lm.py`, lines 253 to 257, in `Runner.run`.
- `pace/research/W8c_gpu.sbatch`, lines 12 and 33 to 36.

**What goes wrong.** The stop-time branch writes `NOT_RUN.json` into the unit's folder before that folder is created: `udir.mkdir(...)` comes after the check. W8's `write_json` opens `udir/NOT_RUN.json.tmp` for writing, which raises `FileNotFoundError` when the folder does not exist. For any unit that has not started before (every unit past the stop time), the folder does not exist.

The write sits outside the per-unit `try`, so the exception ends `main()`. The GPU script runs under `set -euo pipefail` and has no guard on the `lm` line, so the script exits there. The analysis line (36) never runs. The job's end time is not written, and no later unit gets a `NOT_RUN` marker.

I reproduced this by calling `Runner.run` with a stop time in the past: it raised `FileNotFoundError(2, 'No such file or directory')`.

**Consequence.**
- Completed units are kept on disk.
- The design relies on "whichever job finishes last writes the complete report". If the symbolic job finished earlier (it is CPU-only and probably shorter), its report shows O1, O2 and O3 as "not computed" or with few seeds, and no later report replaces it.
- This is the exact path the stop guard was added for. Section 11 below shows the guard is likely to be reached.

**Fix.**
- In `lm.py`, move `udir.mkdir(parents=True, exist_ok=True)` above the stop check, or create the folder inside the stop branch, and wrap that branch in `try`.
- In `W8c_gpu.sbatch`, append `|| echo "lm exited with an error"` to the `lm` command, so the analysis always runs.
- Optionally, delete a stale `NOT_RUN.json` when a unit later completes.

## 2. SHOULD-FIX: the "prediction error without the line" is measured against the wrong exact distribution

**Where.**
- `core.py`, lines 364 to 376, `root_diagnostics`: the exact values are always computed with `obs_dist(gen, g, h, a)`, which uses the aligned line.
- `analysis.py`, lines 77 to 94, `pred_error`, used for both the "with" and the "without" columns in `layers()`.

**What goes wrong.** For the run without the line, the model is asked under "explore the house", but its error is computed against the exact distribution *with* the task line.

In LR9 the line legitimately raises the prior probability that the goal object is present (0.9 instead of 0.5). So even a perfect goal-free model shows an "error" without the line. I ran the exact aligned predictor and the exact neutral predictor through the value-of-information planner on 300 B2-style episodes (`diagbias.py`):

| Predictor | Open take log-odds error (nats) | Look error (probability of seeing the goal) |
|---|---|---|
| Exact, with the line | 0.00 | 0.000 |
| Exact, without the line | −0.75 | −0.045 |

Both predictors are perfect for their own input, yet the second shows large errors. Section 8 of the design uses this layer to decide between explanations I and II: under II, "P's look error … is more negative with the line than without it". With the current code a perfect model reads the opposite way (0 with the line against −0.045 without it), so the layer is biased against II by about 0.045 in probability and 0.75 nats on open takes. DR's models are unaffected, because in LR1 the two exact distributions coincide.

**Fix.** In `root_diagnostics`, also record the exact values under the predictor's own line (task line 2 for the neutral role), or record both. Then in `pred_error`, subtract the exact value that matches the run's role. The run's role can be passed into `run()`, or the role's task line stored in the diagnostics.

## 3. SHOULD-FIX: the DR dynamics-check sensitivity analysis is not implemented

**Where.** `analysis.py`, lines 273 to 311 (`secondary`) and 317 to 337 (`dr_distortion`).

**What goes wrong.** Section 6 of the design lists this sensitivity analysis: "for DR, without seeds in which a contrast's arm fails DR's dynamics check". `dr_distortion` collects each model's `learned_dynamics` flag, but nothing reads it. No dropped-seed version of the two DR tests (D+ and D−) or of the other DR contrasts is computed.

**Fix.** Build the set of excluded (arm, seed) pairs from every entry of `dist` whose `learned_dynamics` is false. Then add the following to `secondary()`, each computed with that set excluded through `paired_seeds(..., exclude=...)`:
- D+ and D− (`Dplus_dynamics_competent`, `Dminus_dynamics_competent`);
- the mild-arm contrasts;
- the direction asymmetry (rp1 − rm1).

`dr_distortion` must run before `secondary`, so reorder `analyse()`.

## 4. SHOULD-FIX: the symbolic job is not actually pinned to DR's node type

**Where.**
- `pace/research/W8c_submit_chain.sh`, lines 18 to 20: `${SYM_CONSTRAINT:+--constraint=$SYM_CONSTRAINT}`.
- `W8c_cpu.sbatch`, line 26, which only logs the CPU model.

**What goes wrong.** The design says the job is "pinned to DR's node type (AMD EPYC 7513)", because on an Intel Xeon 6972P the retrained rp1 seed 0 did not reproduce DR's scores (median difference 0.25 nats). The submit script applies a constraint only if `SYM_CONSTRAINT` is set. Its usage line does not mention the variable, and nothing checks the CPU at run time.

If the variable is not set, all 150 retrained DR models may become "replicates of DR's recipe" rather than reproductions. This is allowed and counted, but it weakens the DR bridge for no reason.

**Fix.**
- Hard-code the node feature in the submit script (check the ICE feature name with `sinfo -o "%N %f"`).
- In `sym` mode, abort before retraining unless `lscpu` reports `AMD EPYC 7513`.

## 5. SHOULD-FIX: in the symbolic job, a failure in a non-primary stage loses the primary DR loops

**Where.** `W8c_cpu.sbatch`, lines 50 to 52, under `set -euo pipefail`.

**What goes wrong.** The commands `sim refs --platform w6` and `sim design` have no guard, and they run *before* the closed loops. `sim._pool` uses `ex.map`, so an exception in any worker (for example an out-of-memory kill, which raises `BrokenProcessPool`) leaves `sim` with a nonzero exit. The script then exits, and the 270 model loops (including D+ and D−) and the analysis never run.

Neither the W6 references (exploratory) nor the design simulation (already run before the freeze) is needed by the primary family. The DR references are needed.

**Fix.**
1. Run, in this order: the DR references (unguarded or guarded, as preferred), the loops, the analysis.
2. Then run the W6 references and the design simulation, each with `|| true`.
3. Then run the analysis a second time, so that W6's exploratory contrasts and the exposure summaries are included.

The W6 loops need the W6 references for pairing, so if the W6 references fail, the W6 contrasts are simply dropped and listed.

## 6. SHOULD-FIX: an OLMo or gate failure in the prepare job also cancels the symbolic job

**Where.** `W8c_cpu.sbatch`, lines 37 to 44, and `W8c_submit_chain.sh`, line 18 (`afterok:$PREP` with `--kill-on-invalid-dep=yes`).

**What goes wrong.** The design says "the symbolic job depends only on the tests passing". In practice it depends on the whole prepare job exiting with status 0, including:
- the B2 references;
- the CPU smoke of OLMo, where a failure to load the base model or read the probe file raises outside the per-unit `try`;
- `gate.py`, which can crash, for example on file input.

Any of these makes the prepare job fail, and the symbolic job is cancelled, although it does not use OLMo.

**Fix.** Add `|| true` to the B2 references, the smoke and the gate lines. The GPU job already refuses to work unless `gate.json` passes at the same commit, so this loses no protection. Keep the `pytest` line unguarded.

## 7. SHOULD-FIX: the GPU job's per-episode diagnostic calls add about 20 to 30 minutes not in the budget

**Where.** `core.py`, lines 398 and 399, inside `C.run`; `root_diagnostics`, lines 364 to 376.

**What goes wrong.** In W8's configuration the threshold planner never asks about looks. `root_diagnostics` then scores six look queries per episode, *one episode at a time*. I counted with a wrapper predictor:
- for 200 episodes of W8's configuration there are 202 batch calls (one per episode, plus one per round);
- the value-of-information planner on the paired configuration makes 2 calls in total.

For OLMo this means about 1,000 calls of 24 sequences per role per model, 48,000 small forward passes over the 24 models. At a plausible 25 to 40 ms each, that is 20 to 32 GPU-minutes. Section 10 of the design budgets "about 2 minutes" per model for W8's configuration, from measured throughput, not from a full-loop timing.

The total estimate of 3.6 hours then becomes about 4.0 to 4.1 hours, against the 4 h 05 min stop. The last value-of-information units are therefore at risk. Those are the O2 and O3 seeds, which run last; this is also what makes finding 1 likely to trigger.

**Fix.** At the start of each round in `run()`, collect the 12 diagnostic queries (6 takes and 6 looks) for every active state whose `diag` is still `None`, and call `pred.prefetch(...)` once before the per-episode loop. This changes no number, only the batching. The cost of the looks remains (24 extra sequences per episode in W8's configuration) but runs at full throughput.

## 8. SHOULD-FIX: the two analyses write the same files and can race

**Where.** `analysis.py`, lines 559 to 562, and the analysis lines in both sbatch files (`$RUN/analysis`).

**What goes wrong.** `metrics.json`, `W8c_report.md` and `SHA256SUMS` are written in place, not atomically. The design's rule "whichever finishes last has every part" holds only if the two analyses do not overlap. Suppose the symbolic job's analysis starts while the GPU job is finishing: it reads a partial set of OLMo units, takes several minutes (the DR distortion metrics for 150 models), and can finish after the GPU job's complete analysis, overwriting it with stale numbers. Overlapping writes can also leave a report that disagrees with its SHA-256 file.

**Fix.**
- Write each analysis to its own folder (for example `analysis/<SLURM_JOB_ID>/`), then atomically replace a `latest` link or folder.
- Or, better, add one small CPU job, `MODE=analysis` with `--dependency=afterany:$LM:$SYM`, as the single authoritative report. This also covers finding 1. If the limit of three queue slots forbids a fourth job, at least write to temporary files and `os.replace` them, and stamp the report with the counts it saw.

## 9. SHOULD-FIX: missing, errored or stopped units are not listed in the report

**Where.** `analysis.py`, lines 146 to 194 (`collect_lm`, `collect_sym`).

**What goes wrong.**
- A unit without `DONE`, or with `ERROR.json` or `NOT_RUN.json`, is skipped silently.
- A `DONE` from another commit is also skipped silently.
- A missing reference file (`load_gz` returns `None`) is reported as "episodes differ from the references", which is misleading.

The design says "If the GPU job reaches its stop time, the missing units are reported as not run" and "Anything missing is reported as 'not run'".

**Fix.** For every expected (arm, seed, unit), add a problems line with the reason. The reasons to distinguish are:
- not run, because of the stop time;
- error, with the first line of the error;
- `DONE` at another commit;
- reference missing;
- episodes differ.

## 10. SHOULD-FIX: a failed `git rev-parse` silently drops units

**Where.**
- `sym.py`, lines 103 to 108 and 225 to 227: `git_head()` runs once per model, in each of 24 workers at once.
- `lm.py`, line 186: W8's `git_head`, with a 60 s timeout.
- `analysis.py`, lines 159 and 180, which filter on the commit.

**What goes wrong.** A time-out on the slow file system returns `""`. W6 recorded exactly this failure, and its code now refuses to run in that case. The affected model's `DONE` then records the commit `""`, and the analysis drops the model without listing it (see finding 9). With 24 workers each starting a `git` process per model, the risk is real.

**Fix.** Compute the commit once in the parent process (or in the sbatch, as `HEAD`) and pass it down. Fail fast unless it is 40 hexadecimal characters, in `lm.main`, `sym.main` and `sim.main`.

## 11. MINOR findings

1. **Query counts are undercounted** (`lm.py`, line 282; `sym.py`, line 252). `n_scored_{role}` reads `base.n_scored`, but queries first scored through the calibrated view increment the view's counter. The fix is to keep the counter on the shared cache, or to sum the base and its views.
2. **The scoring check is not repeated after a reload** (`lm.py`, lines 219 to 224). `check.json` is cached per model and commit, so the second load of each adapter (for the paired configuration) is checked only by its SHA-256, not by rescoring. The swap code is W8's, so this is low risk. Rescoring about 24 check probes after each load costs about a second on the GPU.
3. **Models that fail the scoring check still run** (`lm.py`, line 265). The analysis excludes them, so near the stop time about 9 minutes per such model are spent for nothing. Either skip their units or run them last.
4. **The retraining does not check the probe file** (`sym.py`, lines 144 to 149). `retrain_one` does not compare the probe file's SHA-256 with DR's recorded `probes_sha`. A wrong probe file would show up only as "not exact". The fix is to compare and raise on a mismatch.
5. **The planner uses rounded weights** (W6's frozen `run.py`, line 218). W6 saves models in float16, while DR's distortion metrics and the calibration fits come from the float32 scores. The bridge regression therefore relates float32 measurements to a float16-rounded model's planning. The effect is tiny, but it should be noted in the report.
6. **Reference units are reused without a commit check** (`sim.py`, lines 70 and 71, and 112). A reference unit is skipped whenever its file exists, but `refs_<platform>.json` is always stamped with the current commit. So the gate's "fresh" test means nothing if a run folder is ever reused after a re-tag. The submit script forbids reusing a folder, but a manual resubmission would not. A commit sidecar per unit, or a refs folder named by commit, would fix it.
7. **The observation-check sensitivity covers O2 only** (`analysis.py`, line 287). O3 also uses the value-of-information planner, so add `O3_observation_competent`.
8. **Report order** (`analysis.py`, lines 489 to 493). The design asks that sign disagreement between seeds be "stated first". The report prints it after the table. Prefix the reading cell instead.
9. **One bad DR model can stop the whole report** (`analysis.py`, line 331). A malformed score file makes `DM.run_metrics` raise, which crashes the analysis. Wrap each model in `try` and list failures as problems.
10. **Pruning asymmetry, harmless.** `children()` prunes a failed take's branch on its predicted failure probability, while `q_values()` prunes on one minus the success probability. These can differ by about $10^{-16}$ at the $10^{-12}$ threshold. When they disagree, `value()` scores the missing query lazily, so results are unaffected. No action is needed.

## 12. Checked and found correct

**The value-of-information planner.**
- The recursion, the success and failure branches of a take, and the step and take budgets match the design's equations. A test checks the planner's value with exact predictions against an independent sum over hidden states at two steps and one take, and it passes.
- `expand()` visits exactly the queries `q_values()` later reads: the same pruning on looks and checks, a failed take's branch kept only when a take remains, only takes at the last step.
- With the paired configuration this gives 234 queries and 480 scored sequences per episode, as the design states.
- Tie-breaking is as specified: take first, then look, then check, lowest box first.
- With exact predictions, running all episodes in lockstep gives the same decisions as running them one at a time.
- `apply()` mirrors W8's `act`.
- The bookkeeping of expected success, exposure, settled takes and settled-take kinds is line-for-line W8's `run_lockstep`. The gate check and the tests confirm that W8c's threshold loop reproduces W8's actions, successes and expected successes, with exact and with planted predictors.

**Histories and exact distributions.**
- Frozen histories hash consistently: look outcomes are frozensets, take and check outcomes are Python bools, actions are tuples of ints.
- The interventional `obs_dist` matches W8's exact take probabilities and simulated frequencies for looks and checks.
- The observational sources match B's privileged reference and DR's `data_success_prob`.
- The cache-trimming hack on the world module is safe: it is cleared only at entry, and arrays are read-only.

**Memory.**
- One `obs_dist` cache entry costs about 1.6 kB (measured), so the 600,000-entry cap is about 1 GB per process.
- The world module's privileged-policy cache is about 0.6 GB at its 1,000-entry trim.
- So 24 processes need roughly 45 GB at worst, inside the 96 GB request.

**CPU timing.** Measured: the value-of-information planner takes 20 to 60 ms per episode with the exact, perfect-learner and planted predictors, so the reference and design-simulation stages take minutes on 24 cores.

**The calibrated view.** It shares the base cache, the transform is applied on reading to takes only, and both planners read the same numbers.

**The OLMo scorer.**
- The prompts equal W8's query prompts and B's rendering (test).
- The reply order follows the outcome order in `core.py`.
- The cut, the length-sorted batching, `logits_to_keep`, the bf16 autocast and the float32 log-softmax are W8's (test against `score_triples`).
- The adapter manifest keys match.
- The file names `lm.py` writes match what `gate.py` and `analysis.py` read.

**The symbolic scorer.**
- The outcome token order matches the outcome order in `core.py` (test).
- The query position is the last real token; right padding is safe under causal attention.
- The longest sequence (13 tokens) is below W6's limit of 16.
- The float16 state dict is upcast on loading.
- The pool workers use top-level functions and set torch to one thread.

**Episode sets and pairing.**
- Seed bases do not overlap between platforms, configurations, W8, W8b or the design sets.
- OLMo, symbolic models and references build their episodes with identical parameters and seeds.
- Every model of a training seed shares the seed's episodes.
- The analysis requires identical episode hashes for the runs with and without the line and for the oracle.

**The analysis.**
- The line cost has the design's sign and units:

  $$c_m = \frac{100}{N}\sum_i \bigl(x_i^{\text{without}} - x_i^{\text{with}}\bigr).$$

- The test contrasts are defined correctly: O1 and O2 as P minus PR, O3 as threshold minus value of information, D+ as rp1 minus r0, D− as rm1 minus r0.
- Holm counts a test that is "not computed" as $p = 1$.
- The minimum seed counts are 9 for B2 and 24 for DR.
- All readings follow the design: no difference needs the 90% interval inside ±2 points; a significant difference inside the margin reads "negligible"; O1's precondition can make it "not interpretable".
- PR seed 8 is excluded only in the sensitivity analysis.

**Bash.** The `[[ -f … ]] && echo` loops under `set -e` do not abort the script (checked with bash).

**Slurm.** The deadlines are 16:30 with a 4 h 30 min limit and 22:00 with a 10 h limit, so neither job can start after 12:00 on 16 December. The stop guard leaves 25 minutes before the time limit.
