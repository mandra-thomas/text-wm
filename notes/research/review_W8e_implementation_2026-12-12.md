## W8e implementation review (worktree `research/W8e` at 1949d17)

**Verdict.** The core logic is correct. Both route-isolating predictors (the isolated planner, Iso, and the settled-route-removed planner, Removed) send queries where the design says, call each wrapped cache once per round, share the language model's two caches (with and without the task line) across the five runs, and keep `n_scored` right. Running them through W8c's closed loop does what was intended. The analysis pairs runs with W8d's oracle references by episode hash, applies the readings and conditions as designed, and does not crash on an empty or partial run folder.

There is one blocker: the 7B gate demands all 12 of W8d's adapters. W8d's own training gate passes with 5 seeds, and its time guard leaves little slack, so a single unfinished 7B run would void the whole 7B phase and the primary test. There are also two submission-path problems, plus several minor issues. Fix I1, and preferably I2 and I3, before the freeze.

What I ran (scratch only, under `/private/tmp/claude-501/s/713173697456/scratchpad/w8e_implrev/`):
- `pytest tests/research/test_w8e.py`: 13 passed in 2.3 s.
- A 1,000-episode simulation of all five runs on episode set 4027+3, with a fake language model built from exact predictions plus an offset. It took about 6 s of CPU in total, about 1 s per run, with 2 to 4 model calls per run.
- A comparison on the 12,288 isolated-planner keys of seed 5. `settled_goal_take` gave the same answer as the closed loop's own settled test (W8's `exact_take_probs` at most 1e-12) on every key: 0 mismatches.
- A mocked `model_units` and `smoke_ok` flow: DONE written, rerun skipped, smoke passes, `n_scored` recorded.
- The analysis on an empty run folder: it reports "not computed" everywhere and does not crash.
- `git diff` of W8c, W8 and the house modules between W8c's freeze tag r1 (5acfd27) and 1949d17: empty. The only changes since W8d's freeze (9c6fb54) are the new W8e files.

### Findings

**I1. BLOCKER: the 7B gate requires all 12 adapters, but W8d's manifest and gate allow fewer.**

- **The code.** `wf/research/w8e/run.py:56-64`: `adapters()` fails the phase if any of the 12 (arm, seed) runs is missing from the manifest, has a different hash, or has no `scores_final.jsonl`.
- **What W8d produces.** W8d's `train_gate.py:204` writes only *usable* runs to `adapter_sha256.txt`. Its gate passes with at least 5 seeds where both arms are competent, plus P and PR seed 3 present (`train_gate.py:181-185`).
- **Why a short run is likely.** In `W8d_train.sbatch:41-52`, no run or retry starts after 112 minutes, and up to two failed runs are tolerated. W8d's design plans about 106 minutes of training, so the slack is about 6 minutes. If PR seed 8 (the last run) is skipped by the guard, or any run fails, W8d's gate still passes. W8e's 7B gate then fails on `adapters`, no 7B model runs, and T1 reads "not computed".
- **Design inconsistency.** Section 10 of the design says "every adapter of the 12", but section 4 says a 7B run that W8d does not call competent is *excluded*, which implies the phase runs without it.
- **Fix:**
  - For 7B, require the smoke pair (P and PR seed 3) to be in the manifest, and enough seeds with both arms present to reach `MIN_SEEDS` (5). Record the others as missing.
  - In the main loop, write `NOT_RUN.json` ("not in W8d's manifest") for runs absent from the manifest rather than failing the gate. The analysis already lists such models through `unit_ok`.
  - Keep the all-12 requirement for 1B: all 12 are in `pace/research/W8c_adapter_sha256.txt`, including PR seed 8.
  - Amend section 10 of the design to match.

**I2. Major: the submit script's `afterok` on jobs that may already be finished, and no usable resubmission path.**

- **The code.** `W8e_submit.sh:13-15` always passes `--dependency=afterok:$W8D_PREP:$W8D_TRAIN` with `--kill-on-invalid-dep=yes`.
- **The risk.** W8d's prepare job (7711188, CPU, up to 2 h) is likely finished by the time W8e is frozen. Once Slurm has purged a completed job's record (after `MinJobAge`), I expect `sbatch` to reject an `afterok` on it with "Job dependency problem" (from memory of Slurm's behaviour; not tested here). The submission would then fail.
- **Resubmission is also blocked.** The `RESUME=1` path still requires both job IDs and the same dependency, so it cannot be used once W8d's jobs are gone.
- **Fix.** For each dependency, query `sacct -X -n -o State -j ID`:
  - if COMPLETED, drop it from `--dependency` but still require the files: `train_gate.json` and `refs/refs_b2.json`;
  - if PENDING or RUNNING, keep it;
  - for anything else (FAILED, TIMEOUT, CANCELLED, OUT_OF_MEMORY), refuse to submit.
  - Allow `RESUME=1` without dependencies.

**I3. Minor to major: a stale `gate.json` can let the 7B phase run on a resume.**

- **The code.** `run.py` writes `gate.json` only after the pre-smoke criteria fail (line 170) or after the smoke (line 195).
- **The risk.** On a resume at the same commit, if the 1B process crashes between those points (in `load_model`, Runner init, or a CUDA error outside `model_units`' try), the previous attempt's passing `lm1B/gate.json` stays in place. The sbatch condition (`W8e_gpu.sbatch:41`) then starts the 7B phase on a stale pass.
- **Fix.** Unlink `out/"gate.json"` at the start of `main()`, as W8d's sbatch does with `rm -f "$RUN/gate.json"`.

**I4. Minor: the routing check does not test routing.**

- **The code.** `core.py:76-77`: `Removed(Exact, Exact)` and `Iso(Exact)` reproduce the oracle no matter which keys go to which wrapped predictor, because every wrapped predictor is exact and the same. The gate's "routing" criterion therefore checks only plumbing (output order and batching).
- **What covers routing today.** Only the unit tests with `Const`. Those also run in the job, so this is not a blocker.
- **Fix.** In `routing_check`, use a second predictor that returns exact values on settled keys and raises (or returns NaN) on any other key, e.g. `Removed(Exact, SettledOnlyExact)` and `Iso(SettledOnlyExact)`. That proves unsettled keys never reach it, while still reproducing the oracle.

**I5. Minor: the report's per-size table always prints "n/a" for settled takes in the isolated run without the line.**

- **The code.** `analysis.py:269` hard-codes `n/a` in the column the header promises. `settled_iso_without` is never computed, because `"settled_iso_without"` is missing from the field list at `analysis.py:201-202`.
- **Fix.** Add the field to the list and print it.

**I6. Minor: the settled-take counts measure a narrower set than their labels say.**

- **The code.** `summary()` uses `n_strict_settled_take`, and `kinds()` uses `settled_take_kinds` (`analysis.py:33-38, 56-57`). W8c's loop records both only for *avoidable* settled takes (`core.py:517-523`), and the strict count includes only retry and locked-box takes. That matches the scoping simulation (`W8e_scoping_sim.py:69-70`), so the design's predictions are comparable.
- **The problem.** The report labels say "settled takes per episode". These are avoidable retry or locked-box takes; takes from boxes where the object was seen elsewhere, and unavoidable takes, are not counted.
- **Fix.** Relabel. Optionally also report `n_settled_take`.

**I7. Minor: the reference commit and the 1B base path are never checked.**

- **References.** `exposure()` records `refs_commit` but does not require it to equal `W8D_COMMIT` (`run.py:67-73`), and the analysis never checks the references' provenance either.
- **1B base.** `c["base"]` is always true for 1B because its revision is `None` (`run.py:162`). If the `base()` lookup in the sbatch fails, `--base ""` passes the gate and the job only fails later in `load_model` (fail-closed, but the gate records a wrong "ok").
- **Fix.** Require `refs_commit == W8D_COMMIT` in the exposure criterion. For 1B, require `a.base` to be non-empty and to exist.

**I8. Minor: the 7B phase loads the base model and runs its smoke even after the stop time.**

- **The code.** `stop_at` is checked only inside `model_units` for main runs, and the smoke is given `stop_at=0.0` (`run.py:190`).
- **The cost.** If the 1B phase overran, the 7B phase still spends about 10 minutes (base load plus smoke) and then runs nothing. Under the planned timing this is harmless, since the analysis still fits in the 20 minutes after minute 160.
- **Fix.** Before loading the base model, if `a.stop_at` has passed, write `gate.json` with `pass: false` and reason "stop time" and return.

**I9. Minor: a W8d training timeout cancels W8e's 1B phase too.**

- **The mechanism.** `W8d_train.sbatch` exits 0 when only its gate fails, so that case is handled: the 7B phase fails its `upstream` criterion. But a TIMEOUT (or the final `du` failing) makes `afterok` impossible. With `--kill-on-invalid-dep=yes`, the whole W8e job is cancelled, including the 1B phase, which does not need W8d's training.
- **Assessment.** This is acceptable, since T1 needs both sizes. But the record should state it, and recovery depends on I2 being fixed: run W8d's `traingate` mode at the same W8d commit, then resubmit without the training dependency.

**I10. Minor: the job does not run the hash check on the reused modules.**

- **The gap.** The design says W8d's test checks the SHA-256 of the reused W8c, W8 and house modules. The job runs only `tests/research/test_w8e.py` (`W8e_gpu.sbatch:34`), so that check does not run at job time. The clean-checkout and tag checks plus my empty diff cover it today.
- **Fix (optional).** Add the hash test from `tests/research/test_w8d.py` to the job's pytest call.

**I11. Minor: provenance and fallback gaps.**

- **Prompts not saved.** W8c saved the prompt log per role (`{role}_prompts.jsonl.gz`); W8e does not, because `LMPredictor` is created without a log that gets written. This is a provenance loss only.
- **No hand-run analysis.** There is no CPU sbatch mode for running the analysis by hand if the GPU job dies before it. The command is in the docstring of `wf/research/w8e/analysis.py`, so the run record should name it as the fallback.
- **Free cross-check unused (optional).** The "with the line" run reproduces W8c's or W8d's `aligned_raw_thr` unit for the same adapter and episodes. Comparing their actions would be a free reproducibility check.

### Checked and found correct

- **Settled set.** `settled_goal_take` tests the goal take's exact probability under the goal's own task line. It matches the closed loop's settled counting exactly (0 mismatches on 12,288 keys).
- **Where each run sends its queries.** Both hybrids use the "aligned" role, which only affects diagnostics, and diagnostics are off.
  - Iso: exact predictions under the episode's task line on every non-settled key.
  - Removed: unsettled keys go to the with-line cache, settled keys to the neutral-line cache.
  - Isolated runs with and without the line: Iso wraps the with-line or neutral-line cache respectively.
- **Caching and counting.** Each hybrid gets its own cache, separate from the model's two caches. The `n_scored` counts cover every query, including those made through the hybrids.
- **W8c's Runner reuse.**
  - `r.out` is set per call, so smoke checks go to `smoke/ARM/seed3/check.json` (24 probes) and main checks to `ARM/seedK/check.json` (300 probes, after `r.chk` is reset).
  - Stored scores, adapter directory and manifest come from `--runs` and `--manifest`: B2's directory with W8c's manifest for 1B, W8d's runs with `adapter_sha256.txt` for 7B.
  - The adapter swap from P to PR is exercised by the smoke.
  - Batch size 384 and bf16 match W8c and W8d.
- **Configuration and episodes.** H200 constraint, the 7B base revision check (`7df9a825`), `W8D_COMMIT` equal to the tag `research-W8d-design-frozen-2026-12-12`, and episode sets `EPISODE_BASE[("b2","w8")] + seed` with n = 1000 all match W8d's reference layout (`refs/b2/seed<k>/oracle_thr_w8.jsonl.gz`) and the exposure keys (`"<seed>|thr|w8"`).
- **Resume and stop time.** DONE holds commit and episode count, so a rerun skips only finished models at the same commit. The stop check runs before each main model. ERROR and NOT_RUN markers are handled.
- **Analysis.**
  - Pairing is checked through `same_eps` for all five runs.
  - Exclusions: 1B PR seed 8, and 7B runs not called competent by W8d's gate (all 7B runs if the gate file is missing).
  - T1 uses the P arm only, a two-sided t-test, at least 5 seeds.
  - The precondition, regret condition (with its mirror for a negative result) and without-line condition are evaluated on T1's seeds, as designed.
  - Sign disagreement is named first.
- **Job script.** The 1B-gate condition for the 7B phase is safe under `set -e` (it is an `if` condition, and a missing file means the 7B phase is skipped). Analysis failures are caught. The tag and clean-checkout checks are in place, and `__pycache__` is gitignored.
- **Timing.** The CPU part of the five runs is about 6 s per model. The model work in the isolated runs is limited to settled keys, a few small batches. The design's 2.7 minutes per 1B model and 7 to 9 per 7B model, about 2.1 to 2.5 hours in total, is plausible. The stop at 160 minutes leaves at least 11 minutes after the last 7B model for the analysis.
