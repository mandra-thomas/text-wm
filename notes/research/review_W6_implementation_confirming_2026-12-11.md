# W6 confirming implementation review

Reviewed at commit 142ead2; the worktree is still clean, and nothing was edited or submitted. I have no torch here, so I checked `model.py`, the training loop and `batch.main` by reading. I ran these parts:
- the data, tester and factored encoder code;
- the pipeline script with a stub `python`;
- both analysis stages on partial synthetic roots, with a stub `torch`.

## Findings

### BLOCKING

**1. `pace/research/W6_pipeline.sh:54-56` (with :24 and :28-31): `PIPELINE_COMPLETE` is written whatever happened, so the continuation job never continues anything except a time limit or node failure.**

The final analysis returns 0 after a failed gate, a crashed gate script, or any number of failed training runs. The script then touches `PIPELINE_COMPLETE`, and job 2 exits with "already complete" at line 24. The gate-retry block at lines 28-31 can never run. This contradicts design section 9 ("redone once") and the `batch.py` comment "the resumed job may retry it once".

I reproduced three cases by running the script with stubs:
- **The gate fails with `run_errors`** (for example one worker is OOM-killed; `W6_gate.pool` does not rebuild its pool, so one kill takes down every remaining gate run). Job 1 writes `PIPELINE_COMPLETE` and job 2 does nothing. The whole study is lost unattended.
- **The gate script itself crashes** (no `gate.json`). Same result.
- **More than 6 seed pairs are lost in the screen** (pretraining failures, or the pool broken three times). The tests are "not read", the expansion gate closes, and job 2 does nothing.

Smallest fix, which I ran in a scratch copy:
- Set `left=0` before the `mkdir -p` line.
- Append `|| left=1` to the two `batch` steps and to the screen-analysis step.
- In the failed-gate `else` branch, add `[[ -f "$OUT/gate.json" ]] || left=1` and `infra "$OUT/gate.json" && [[ ! -f "$OUT/gate.retried" ]] && left=1`.
- Change the ending to `&& [[ $left == 0 ]] && touch "$OUT/PIPELINE_COMPLETE"`.

With this, all the following behaved as the design says: retryable gate failure, two retryable failures in a row (stops after the second), crashed gate script, partial screen, scientific failure (kept, not retried), and clean run. Simply deleting the `PIPELINE_COMPLETE` check and touch should also work by reading (job 2 skips finished runs and rewrites the report), but I did not run that variant.

### SHOULD-FIX

**2. `scripts/research/W6_analysis.py:239-240` (`settled_verdict`): the negative branch returns before the margin and arm checks, so it misreports.** Two cases, both run:
- P − PR = −0.008, 90% interval −0.010 to −0.006. The output is "difference, negative: privileged training lowers the chance…". Design 6.1 says a difference smaller than the margin "is called so".
- P's own shift is above 0 (+0.01 to +0.03) and PR's is higher, so P − PR = −0.10. The output is the same sentence, although P raises the chance relative to no task effect.

With 60 seeds a tiny negative difference is a realistic outcome. Fix: test `also_within_margin` first, whatever the sign. Word the negative branch as "difference, negative: the privileged arm's shift is below the replayed arm's", and have the report's arm means carry the rest.

**3. `W6_pipeline.sh:33` and `batch.py:113`: an existing `gate.json` or `PIPELINE_COMPLETE` in `$BASE/out` is honoured whatever commit made it.**
- `PIPELINE_COMPLETE` left by a dry run: both jobs exit immediately, looking successful.
- A passing `gate.json` from another commit (pre-freeze, or after a logged bug fix and re-tag): all ~780 runs train, then `provenance_problem` excludes every one, because its commit differs from the gate's. Safe, but the whole run is wasted.

Fix: in `W6.sbatch`, refuse to start if `out/gate.json` exists with `git_commit` different from `$HEAD`. At minimum, the submission checklist must confirm that `$BASE/out` does not exist, and that a re-tag means a fresh `out`.

### MINOR

4. **`W6.sbatch:26`**: `git describe --exact-match` prints only one tag. If any other tag sits on the frozen commit, a legitimate run can be blocked. Use `git tag --points-at HEAD | grep -q '^research-W6-design-frozen-'`. The tag must also be fetched into the cluster clone, and `$BASE/logs` must exist. No other sbatch in this repository uses `ice-cpu` (the others use `coc-cpu`), so run `sbatch --test-only` first.
5. **`run.py:45-49, 227`**: if `git rev-parse` exceeds 60 s on slow shared storage, `git_commit` becomes "ERR …". The run is marked DONE, excluded from the analysis, and never redone. In the gate it makes the rate choice fail, and the retry skips it as "made by another commit". Fix: raise if the value is not 40 hex characters.
6. **`W6_gate.py` final write and `gate2.json`** are not atomic. A kill during the write leaves a truncated `gate.json`, which reads as a final scientific failure. Write to a temporary name, then rename.
7. **Tests weaker than their names** (none hides a bug I could find):
   - `test_run_resume_refusal_and_start` says "really starts from the pretrained weights", but only loads the file into a fresh model. It would pass if `run.py` ignored `--init-from` after hashing it.
   - `test_diverged_run_is_not_done` accepts any `RuntimeError`, including any torch error. Add `match="non-finite"`.
   - The factored rendering has no test (I decoded it, see below).
   - `batch.main`'s positive path and the pool rebuild have no test.
   - `test_goal_free_tester_is_task_blind` would not notice a tester that used the task but left success rates equal (by reading, the tester does not use it).
8. **Report omissions against design 6.3**: on-policy fidelity (`onpol_P_kl_own`) and the fraction of the theoretical excess learned are only in `metrics.json`. `onpol_S` reaches neither output.
9. **Exit status**: the pipeline always exits 0, so `sacct` shows COMPLETED even after a failed study. If job 2 also hits its time limit, no report is written at all (very unlikely at 3 + 3 hours).

## What I verified

- **Previous review.** Findings 1-4 and 6-9 are really fixed. Finding 5 (second attempt) is fixed for time limits but not for failures; that is finding 1 above.
- **Tester.** It does what section 3 says: half uniform, otherwise a uniform choice among the available kinds, from history only. Under LR1 the layout prior does not depend on the task.
- **Random streams.** There are no collisions with B's data or probes. I checked numpy's trap that trailing zeros in a seed are ignored (`[s,1]` equals `[s,1,0]`). The 1,000,000 offset still separates the tester's training and validation seeds from B's, and `[seed,5]` (data order) matches no B stream.
- **Section 3 counts** reproduce approximately at seed 0, 20,000 trajectories: retries 49 (P) against 272 (PR), unsettled success 0.68 against 0.07, carried retakes 10 times more. The 1,809 figure for the random tester came out as 1,715 at my seed.
- **Pretraining before training.** `pre_line` gives exactly the path the `pre` lists write (same seed, rendering, configuration). A missing pretraining run fails that seed's `ft` runs, P and PR together, so pairs stay balanced.
- **Stage logic.** Steps (4000/2000/2000), per-stage rates, `--save-model` and `--curve` are right. `--curve` consumes no random numbers, and its checkpoints 125/250/500/1000 are read back correctly.
- **Gate.** Rates are chosen by validation loss only, all three required, all from this commit. Competence is on seed 901. I found no way for it to pass wrongly. Seed 990 is outside the grid. `run_errors` from an expansion configuration does not block a pass.
- **Pipeline** (stubbed): clean run, scientific gate failure, closed expansion gate and continuation after a complete job behave correctly. Continuation after a time limit is correct by reading, in every step.
- **Analysis.** The primary cells, margins, 54-of-60 rule, Holm, expansion gate (tests 1-2 only, unadjusted p ≤ 0.0125, positive mean), provenance, `init_did`, `factor_did` and W7 rules (checked against the tagged addendum text) come from the right cells. Globs match run directories. The report formats without crashing at 1 and 3 seeds with many missing cells.
- **Factored rendering.** 0 decoding errors on 3,600 sequences; longest 27 of 31 positions.
- **Run lists.** Regenerating them gives byte-identical files: 60 + 720 + 120 + 540 runs, 60 seeds, no duplicates, matching the design's arms.
- **Resources.** Two job slots. Scratch about 0.5 GB, estimated from measured score-file sizes plus weights (under the 1 GB cap). Analysis takes about 2-3 CPU-seconds per run.

## Verdict

**Not yet: fix finding 1 (a few lines, tested above), preferably 2 and 3, then freeze. I found nothing that would make a completed run's numbers wrong.**
