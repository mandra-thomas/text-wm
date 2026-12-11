# W6 implementation review

Reviewed at commit f41bbde (clean worktree; nothing in the repository was edited, no cluster contact). I had no torch, so `nll`, `score`, `model.py` and the training loop were checked by reading. The data, probes, analysis, report and test code were executed, using a stub `torch` module.

## (a) Findings

### BLOCKING

**1. One run with non-finite scores crashes both the screen analysis and the final analysis.** `scripts/research/W6_analysis.py:159-161` (`collect`), crashing at `B_analysis.py:127`.
- Problem: `min(int(p*10), 9)` raises `ValueError: cannot convert float NaN to integer`. `per_run` has no exception handling, so `ex.map` re-raises. Neither `run.py` nor `batch.py` checks finiteness, so a diverged run gets a `DONE` file and enters the glob.
- Failing case, reproduced: 4 good runs plus 1 run whose scores are NaN. `--stage 1` and `--stage final` both exit with the traceback and write nothing. On the cluster, a1 fails, s2a and s2b are cancelled by `--kill-on-invalid-dep`, and the final job crashes too. Any other unreadable per-run file does the same. Probability is low, but the stated requirement is "must never crash".
- Smallest fix:
  - (i) In `run.py`, raise before writing `DONE` if the validation loss or any score is non-finite.
  - (ii) Wrap the body of `per_run` in try/except, return `{"dir": d, "error": repr(e)}`, drop those from `runs`, and print the list and count in the report. Treat a non-finite E or G_set_p0 as an error.
  - (iii) Wrap the `json.load` calls of `gate.json` and `gate2.json` in `main` (lines 490 and 506) the same way.

**2. "The tests pass on the cluster" cannot be true for this commit: `test_analysis_command_line` cannot pass.** `tests/research/test_w6.py:429-467`. It fails for two independent reasons.
- (a) `_load` (lines 45-49) never registers the module in `sys.modules`, so the process pool cannot pickle `per_run`. With fork: `PicklingError: No module named 'W6_analysis'`. Adding `scripts/research` to `PYTHONPATH` gives "it's not the same object as W6_analysis.per_run".
- (b) Line 462 asserts `n_runs == n_seeds * 19`, but the test writes 8+10+1+2 = 21 runs per seed. With (a) patched in a scratch copy, it failed with `assert 42 == (2 * 19)` (after 4.5 minutes).
- Most likely it was SKIPPED: `@needs_probes` skips silently, and the default probe path (line 40) is a laptop path that does not exist on the cluster unless `W6_PROBES` is set. If so, every probe-dependent test was skipped: exact references, planted learners, readings, expansion gate, resume, light_metrics. (Or it was not run at this commit.)
- The test file is also a poor guide to production: run as a script, the analysis pickles correctly. I ran both stages that way on empty, partial and hole-filled roots without a crash.
- Smallest fix: add `sys.modules[name] = mod` before `exec_module`; change 19 to 21; run with `W6_PROBES=/storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl pytest -rs`; require **zero skips**, and log that output before the tag.

### SHOULD-FIX

**3. The gate ignores run failures and reads stale or incomplete learning-rate grids.** `W6_gate.py:99-126`.
- `errs` is only printed. `vals` takes every directory with a `DONE`, so a run that `R.run` *refused* (config mismatch) is still used. `config.json` contains `git_commit`, so a gate resubmitted at a different commit, or any pre-freeze sizing run left under `out/gate/hp/...`, is refused ("FAILED ... refusing to mix runs") and then silently used anyway.
- If one of three rates fails for infrastructure reasons, the rate is chosen among two. B's frozen gate required all three (`B_gate.py:78`).
- A NaN validation loss at the first rate (3e-4) wins the `min` (verified): comparisons with NaN are false, so it is never displaced.
- Smallest fix: use a run only if its `errs` entry is None, its validation loss is finite, and all three rates are present (otherwise that key gets `pass: False` with a reason). Store `errs` in `gate.json`. Start from an empty `out/`.

**4. A single hard-killed worker loses all remaining runs of the job.** `batch.py:106-113`.
- `_one` catches Python exceptions, but an OOM-kill or segfault breaks the pool. `f.result()` then raises `BrokenProcessPool` in `main`, and every unfinished run is lost. In s1 that means fewer than 36 pairs, so gate2 is false and the expansion never runs.
- Smallest fix: catch `BrokenProcessPool` around the loop, then rebuild the pool once or twice over lines without `DONE`.

**5. No automatic second attempt if s1 times out or a node fails, and the consequence is permanent.** `W6.sbatch:14-20`.
- a1 runs `afterany`, sees too few pairs and writes `gate2.json` with `pass: false`. s2a and s2b exit 0 with no work, and the final job finishes. A later manual resubmission of s1 does not redo a1, s2 or final.
- Smallest fix: chain s1 twice (`s1b` afterany:s1; a no-op if everything is done) and make a1 depend on s1b. Do the same for s2a and s2b. Also confirm the wall limit for s2b: by my rough FLOP count (not measured), the `l` configuration and the word rendering each cost several times a reference run.

**6. Finished runs are accepted without checking what they are.** `batch.py:100-102` skips on `DONE` without comparing config, and `W6_analysis.index` (146-152) keys on stage/rendering/config/n/gen/arm/seed only. It never checks `lr`, `steps`, `probes_sha` or `git_commit`.
- Failing case: timing runs with another rate or step count in `out/runs/s1/...`, or a gate rerun that picks a different rate after part of s1 is done. These enter the confirmatory family silently.
- Smallest fix: in `collect`, require `steps == 4000`, `lr == gate["configs"][key]["lr"]` and the probe SHA. Exclude and list violations. Print the set of commits.

**7. The expansion gate does depend on the settled-probe tests, contrary to the design.** `W6_analysis.py:227-239`; design 6.2 ("does not look at the settled-probe tests"), repeated in the gate's own `rule` text.
- The gate reads tests 1 and 2 *after Holm over all four*, so the settled tests' p-values set the multiplier. Example: p1 = 0.02, p2 = 1e-6. With p3, p4 tiny, adjusted p1 = 0.02 and the gate opens. With p3, p4 large, adjusted p1 = 0.06 and the gate closes. It also requires tests 3 and 4 to have 36 pairs (harmless).
- Smallest fix: gate on tests 1 and 2 with unadjusted p ≤ 0.0125 and positive mean (or Holm over those two alone), or correct the claim. Probably never bites at the expected effect sizes, but the statement is false as written.

**8. The report's descriptive tables are broken Markdown.** `W6_analysis.py:429-433, 440-443`.
- Cell names contain `|` (`s1|sym|ref|20000|LR1`), so each row gets 4 or 5 extra columns and values appear under the wrong headings (confirmed in generated output).
- Smallest fix: `k.replace("|", " / ")` when printing.

**9. `du` can turn a successful step into a failed job.** `W6.sbatch:59` with `set -euo pipefail`. s2a and s2b run concurrently and rename `.tmp` directories; `du` exits non-zero when a path vanishes. For s2 it is cosmetic (final is `afterany`). For gate or a1, a `du` error would cancel everything downstream via `afterok`.
- Smallest fix: `du -sh "$BASE" 2>/dev/null | tail -1 || true`.

### MINOR

10. **Dirty check passes if git itself fails.** `W6.sbatch:32`: an error such as "dubious ownership" gives empty stdout, so `test -z` succeeds and `git_commit` is recorded as "". Untracked files are ignored and the tag is printed, not enforced. Fix: capture `git rev-parse HEAD` first and fail if it is empty or not the frozen tag.
11. **Glob matches `.tmp` directories.** `W6_analysis.py:141` `seed*/DONE` matches `seed3.tmp/DONE`, because `run.py:253-256` writes `DONE` before the rename. The run is complete and keyed by seed, so only a kill in that instant matters. Fix: skip names ending `.tmp`.
12. **Overlapping copies of one job delete each other's live `.tmp`** (`run.py:240-242`). Only if a list is resubmitted while still running. s1, s2a and s2b are disjoint.
13. **Vacuous test.** `test_planted_full_history_learner_on_settled`: the `if G0:` branch can never run. No settled LR1 probe has 48 or more training occurrences under both lines (maximum is 1), so "reads the history, hence settles the settled probes" is untested.
14. **Tautological test.** `test_same_seed_same_init_across_arms` builds the same model twice and never uses `arm` or `train_and_score`. (The property does hold by reading.)
15. **Untested code.** Nothing exercises `W6_gate.py`, or `batch.main`'s positive path (rate lookup, skipping a failed configuration).
16. **Report omissions against design 6.3.** P−S, PR−S, rand−S, P5−P, fraction learned and on-policy fidelity are in `metrics.json` but not `report.md`. `count_cells` leaves out the on-policy cells, so the printed count is too low.
17. **"Flagged" table may be all n/a.** A P-run at its own reference's 0.05-nat limit is easy to flag; if all are flagged the line reads "n/a (n 0)". Harmless, formats correctly.
18. **Text mismatches.** Design 9 says every job is `afterok`, but a1 and final are (rightly) `afterany`. Design header names `W6_*.sbatch` (it is `W6.sbatch`). The `batch.py` docstring documents a nonexistent `--require-key`, and section numbers in the batch and gate docstrings are off. `run.py` docstring says a differing existing DIR is refused; that holds only with `DONE` (otherwise it is deleted).
19. **`--output` directory** `.../W6/logs` must exist before the first `sbatch`.

## (b) Verified correct

- **Training data.** For all 5 arms and both generators, 2,000 trajectories each: text and supervised spans identical to B's `build_sequences`, including the replay arm's random stream. Nesting holds. P and PR share task and action sequences exactly. The replay breaks the information: LR1 aligned-take success is 0.578 in P and 0.064 in PR.
- **Tokenization and loss mask** (both renderings): exactly the observation tokens (word rendering includes the final newline, as B). Longest word sequence seen is 96 tokens for training and for probes, under the 160 limit. Symbolic maximum is 14 of 16 positions.
- **Scoring alignment** (by reading): positions `n0-1 … n0-1+len` predict the reply tokens. `nll` pairs position j with token j+1. Right-padding under causal attention cannot affect earlier positions, and pad tokens carry zero weight.
- **Training loop** (by reading): warm-up times cosine, clip before step, 4,000 updates, checkpoints at 250/500/1,000/2,000, AdamW with no decay. Initialization and data order depend only on seed (and configuration / n). Validation seeds are disjoint. No dropout, so `train()`/`eval()` is immaterial. One thread per worker, seeded per run, so worker reuse is safe.
- **Probes.** SHA-256 matches; 1,200/600/600 per generator. Settled probability-0 probes: 298 (LR1), 297 (LR9); the few probability-1 settled probes are correctly excluded. Printed "0.48 nats" legitimate use checks out (0.479).
- **Gate choice** is by validation loss only, apart from finding 3. `gate.json` keys and rate are what `batch.py` reads; the probe SHA is recomputed, so the check blocks only a genuinely different file.
- **Statistics.** 36-of-40 rule, Holm, B's readings, paired t on n−1 df, pairing on seed, probability twin, decision change on probability-0 settled `int` probes with direction. K's endpoints and cells (reference from s1, others from s2); D from s2. P5 contrasts fall back to s1 correctly. `light_metrics` matches the frozen functions (that test ran and passed).
- **`index()`** and run directories agree with the glob; run lists have 320/360/160 unique lines, pairs adjacent by seed.
- **Report formatting** on empty, partial, one-seed, missing-cell, missing-gate, open-gate and failed-configuration inputs: no crash.
- **Dependencies.** `afterany` after a cancelled job still fires, so the final job runs on every path.
- **Scratch.** My estimate is about 0.4 GB (133 MB weights, roughly 230 MB scores), under the cap. Analysis time is a couple of minutes on 24 cores.
- **Power numbers** quoted in 6.4 match `W6_power.json`.

## (c) Verdict

**Do not freeze yet:** the core data, scoring and statistics are right and I found nothing that would make a completed run's numbers wrong, but fix findings 1 and 2 (both small) and preferably 3-9 first, then rerun the tests with the probe file set and zero skips.
