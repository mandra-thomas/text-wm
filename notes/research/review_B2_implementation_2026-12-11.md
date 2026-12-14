# B2 implementation review (code before freeze)

**Scope.** Commit 835d393 (B2 runner, probes, analysis, gates, Slurm scripts, tests) and, as a second task, the post-run analysis of Workstream B's 7B runs. Read-only: no job submitted, no GPU code run.

**Verdict.** I found no FATAL error: no wrong row, role, reference, sign, pairing or formula in the confirmatory computation. Six MAJOR points should be fixed or decided before the freeze:

- M1: one failed run can end the whole study.
- M2: the report prints readings after a failed gate.
- M3: the competence rule cannot reject a run of two of the four arms.
- M4: an interrupted submission can start duplicate jobs on the same folders.
- M5: the 16 December cutoff is enforced by nothing.
- M6 (7B): one of the two 7B jobs has failed.

## MAJOR

### M1. One failed run ends its stage job, and can end the study
`pace/research/B2_runs.sbatch:17, 68`

**Why.**
- Under `set -e`, any non-zero exit of one run (CUDA or file-system error, a refused `config.json`, the points under m1) kills the job and every later seed.
- If the first run of `3 4 5` fails, only seeds 6 to 8 remain. That is below `MIN_SEEDS = 4`, so the gate fails, stage 2 does no work, and all seven tests are "not computed".
- Stage 2 runs only seeds 9 and up, so it never repairs this.
- B's 7B jobs use the same pattern. Each died at its first run and lost all six.

**Fix.** Retry once in place (the resume logic supports it), continue past a second failure, and exit non-zero at the end:
```bash
run() { "$PY" -m wf.research.b2.run "$@"; }
run ARGS || { echo "RETRY $OUT"; run ARGS; } || { echo "FAILED $OUT"; fails=$((fails+1)); }
(( fails < 3 )) || exit 5        # systematic failure: stop spending
...
exit $(( fails > 0 ))
```
With `fails=0` before the loop. Stage-1 jobs are followed by `afterany`, so the exit code breaks nothing. Optionally, let stage 2 finish unfinished stage-1 seeds after its own (finished runs are skipped).

### M2. The report prints confirmatory readings when the gate failed
`scripts/research/B2_analysis.py:502, 528-533, 632`

**Why.** Design section 11 says that if stage-1 competence fails, "B2 stops; nothing is read". Section 10 says the report is still written. `analyse()` never looks at `gate["pass"]`. With two invalid runs in one arm and generator, four to six valid seeds remain and the report prints "difference" or "no difference" as usual. A missing gate file prints only `pass = None`.

**Fix.** Pick one rule in the design. For section 11: if a gate file was requested and is missing or not passing, set every primary and secondary reading to `"not read (gate failed)"`, keep estimates, and print a banner. Say explicitly whether "too few seeds" counts as a competence failure. Add a test.

### M3. The competence rule cannot reject a model that has learned nothing for Q, and for PR in one generator
`scripts/research/B2_analysis.py:37-39, 189-199`; design section 8

**Why.** The bar is a mean KL of 0.05 nats on the arm's own episodes. I computed, on the B2 probe file, the KL of a *constant predictor*: one that ignores history and task line and always gives the set's average success probability.

| Arm | Own set / reference | Constant predictor, LR1 | Constant predictor, LR9 |
|---|---|---|---|
| P | `onpol_P` / `obs_P` | 0.385 | 0.472 |
| S | `onpol_S` / `obs_S` | 0.304 | 0.323 |
| PR | `onpol_PR` / `int` | 0.063 | **0.039** |
| Q | `onpol_P` / `int` | **0.016** | **0.038** |

- The bold entries pass the 0.05 bar. The rule works for P and S, but not for Q, nor for PR at LR9. PR is the comparator in tests 1, 2, 3 and 7.
- The median-mass check does not help: a model that learned the reply format passes it.
- Design section 8's "the models fit what they were trained on" is therefore not supported for PR and Q. On B's archived outputs (`onpol_P`, interventional reference), Q at LR1 scored 0.005, 0.025 and 0.024 against 0.032 for the constant predictor, and PR at LR1 scored 0.024, 0.008 and 0.006.

**Fix.**
1. Correct the sentence, and say that for PR and Q the rule detects only gross failure.
2. Print the constant-predictor KL, or the ratio to it, in the competence table.
3. If a real broken-run check is wanted for all arms, use validation loss. It covers every observation, is already in `val.json`, and can be bounded from B's per-arm values before any B2 run exists.

Do not simply lower the bar or require half the constant predictor's KL: B's Q runs at LR1 would fail that and stop the study.

### M4. An interrupted submission can start duplicate jobs that write the same folders
`pace/research/B2_submit_chain.sh:11, 15-23`

**Why.** `JOBS` is written only after all six `sbatch` calls. If one is rejected, `set -e` exits with the earlier jobs queued and no `JOBS` file. Running the script again passes the guard and submits a second smoke and stage 1 for the same seeds. Two processes would then append to one `scores_final.jsonl` and overwrite one adapter. This is the only way I found for two stage-1 jobs to collide; seeds `3 4 5` and `6 7 8` are disjoint.

**Fix.** Create `JOBS` before the first `sbatch` and append each id as it is obtained. As a second guard, take a lock per run folder (`mkdir "$OUT.lock"`, or `flock`).

### M5. Nothing enforces the 16 December cutoff, and a pending stage 2 blocks the report
`pace/research/B2_submit_chain.sh:20-22`; design section 10

**Why.** The analysis waits on `afterany:$S2`. If stage 2 stays pending, no report is written until someone cancels it. The chain is meant to run unattended.

**Fix.** Add `--deadline` to the GPU jobs. Slurm removes a job that can no longer finish by its deadline, so start time plus limit gives the rule: for stage 2 (6:30), `--deadline=2026-12-16T18:30:00`. I have not tested this option on the cluster. Otherwise, name who or what runs the `scancel`, and note that only GPU jobs are cancelled, never the gate or analysis job.

### M6. (7B analysis) Job 7684029 has failed; no seed-1 run exists or is queued
**Why.** It ran out of GPU memory on an H100 at 05:43 on 11 December, after 5 minutes. B's job notes say it was constrained to H200, but it started on an H100 node, so that change was not in effect. Job 7687623 (seed 0, H200) is still pending. As it stands, `B_post7b.sh` will report seed 1 as missing for all six arms, and a one-seed table is the most that can appear.

**Fix.** Decide whether seed 1 is resubmitted with an H200-only constraint. Otherwise correct `B_post7b.sh:2`, B's job record and B2 design section 2, which still name 7684029 as queued.

## MINOR

### Runner
**m1. Three crash windows need a manual fix, and before M1 each also kills the stage.** All are brief.
- `run.py:93-101`: if the job dies inside `rmtree(src)` after the weights are gone but before `adapter_config.json`, every resume calls `keep_bf16` again and fails on the missing file. Fix: write to a temporary folder, rename it, and return early if the destination is complete.
- `run.py:174, 199` and `130-132`: a half-written `run_meta.json` or `config.json` raises `JSONDecodeError` forever. Fix: write to a temporary file and rename.
- `run.py:128-131`: `config.json` includes the git commit, so a retry after *any* commit is pulled into the checkout refuses every unfinished run. Fix: say in the run notes that the checkout must not move from the freeze tag.

**m2. A slow file system can look like a dirty tree.** `HR.sh` returns `"ERR ..."` after 60 s. The smoke gate would read that as dirty and end the chain, and as a commit id it would block resume. Fail-safe, but worth recognising.

### Gates and Slurm
**m3. A failed or non-expanding gate still queues a GPU job** (`B2_submit_chain.sh:19-22`). The gate exits 0 whenever it can write its file, so stage 2 waits for a GPU, does nothing, and delays the report. The same happens if smoke fails. Fix: exit non-zero when there is nothing to run. `--kill-on-invalid-dep` then cancels stage 2, and the analysis starts at once through `afterany`.

**m4. "One resubmission of the same command" does not work as written** (design section 10). The submit script refuses while `JOBS` exists. After a smoke failure every later job is already cancelled or finished, so the whole chain must be resubmitted. Write the exact procedure in `B2_runs.md`.

**m5. The trainer comparison is loose** (`B2_smoke_gate.py:44`). After eight steps on the same GPU, identical code should agree far better than 2%. This is also the only test that midpoint scoring leaves training unchanged. Fix: 0.5%, and compare the step-8 training loss in `train_log.jsonl`.

**m6. `n_needed("legit", 0, ...)`** does not crash (it returns 3). No action.

### Analysis
**m7. Provenance is not checked across runs** (`B2_analysis.py:202-226, 616-643`). The analysis records the probe file's hash but never compares it with each run's `inputs.probes`, nor the commit, nor P's and Q's `informed_share`. Probe ids do not depend on content, so a rebuilt probe file would be matched silently. Fix: stop if probe hashes differ; list distinct commits and learning rates.

**m8. NaN scores are caught by luck.** A run with all-NaN scores is rejected only because `sig(nan)` returns 0, which inflates its KL. If one NaN p-value reached `holm`, it could set every adjusted p to 1 (confirmed: `holm([nan, 0.001, 0.5])` gives `[1, 1, 1]`). It is also included in the "every completed run" estimates. Fix: require finite `L_full` in `competence`, and make `holm` raise on NaN.

**m9. Readings where the design says none** (`:634-635`). `primary_midpoint` and `primary_all_completed_runs` carry reading fields in the JSON. Strip them. Test 7 at the midpoint is always "not computed", because `int` is not scored there.

**m10. Report wording and coverage.**
- "Seeds analysed" lists seeds with a folder but no finished run.
- "Invalid runs" mixes unfinished with incompetent runs.
- Section 12's per-length values, Q minus P, and *contrasts* in probability shift and decision changes are only in the JSON, though section 11 calls them the reason for reporting. Add a P minus PR and P minus S table for probability shift.

**m11. Some balanced probes repeat.** At LR9, length-1 retry has 12 distinct probes among 30 and length-1 locked has 11. Disclosed in section 7 and harmless to inference over seeds, but "30 probes" overstates those cells.

### 7B analysis
**m12. Two-seed readings reach the saved JSON.** `B_postprocess.py --base OLMo-2-1124-7B` has no minimum sample size, so it can write "difference" into `B_7b_postprocess.json`, against "descriptive only". The tables do not show them. Fix: delete the `primary` block, or add a notice beside the file.

**m13. A pooled settled quantity is printed** (`B_report_7b.py:24`). The docstring says no pooled settled mean because types have opposite signs, yet "Settled probability shift, all types" is one. Remove it.

**m14. "missing" has two meanings.** For "Fraction of theoretical excess learned", S, PR, Q and T are missing because the quantity is undefined. Print "undefined" for those.

**m15. The frozen-code check is partial** (`B_post7b.sh:11`). It covers `B_analysis.py` and `wf/research/house`, but not `B_postprocess.py` or `B_gate.py`. Where the tag is absent, git's error is reported as "frozen code differs". The relative `PY=` in the comment also breaks after the `cd`; use an absolute path.

**m16. Name collision on the cluster.** `research/B2.bundle` already exists there and belongs to Workstream B. Use another name when deploying B2.

## GPU time limits

The sum is 0:30 + 2 × 3:15 + 6:30 = **13.5 h**, under the cap. **The one allowed retry is not in that sum**: resubmitting a stage-1 job makes the worst case 16.75 h. State whether the cap applies to limits or to hours used.

| Step | Expected on an L40S (slowest GPU measured) | Limit | Margin |
|---|---|---|---|
| Smoke | about 10 min (rough estimate) | 30 min | large |
| Stage 1, each job | about 2 h 58 min | 3 h 15 min | 9% |
| Stage 2, six seeds | about 5 h 56 min | 6 h 30 min | 9% |

B's L40S runs of the four arms, timed start to start (so imports are included), took 414 (P), 408 (PR), 423 (S) and 526 s (Q). B2 scores 13,320 rows instead of 12,600, about 4 s more. H100 took about 180 s per run; A100 was never measured. The L40S figures come from one job, so 9% is thin. If both stage-1 jobs lose their last run (Q, LR9, seeds 5 and 8), test 7 has exactly four seeds and the gate still passes; one further failure would fail it. Using 3:25, 3:25 and 6:35 gives 13.92 h.

## Tests

All 12 pass (63 s) and the checkout stays clean. They cover sign and size recovery, every reading branch, invalid-run exclusion, gate pass/expand/fail, the gate's blindness to means, the power function and Holm. Gaps:

- **`run.py` has no test** (no torch locally). Resume, midpoint scoring and `keep_bf16` are exercised only in smoke, and smoke covers one resume path of several: the easiest. Cheap addition to smoke: delete `run_meta.json` and the last half line of `scores_final.jsonl` in the folder of an arm whose adapter was kept aside, and rerun.
- `test_probe_stream_differs_from_B_and_is_deterministic` checks determinism and the seed constant, but compares nothing with B's probes.
- Untested: report after a failed gate (M2), midpoint scores, torn lines, NaN.

## Checked and found correct

**Scoring and estimands**
- The goal effect is aligned minus other, with the right sign. Only balanced probes feed tests 1 to 6, and only unsettled `int` probes feed test 7.
- Seed pairing, the generator average, legitimate use and the Q minus PR contrast match section 5. A test needs all four runs of a seed.
- The Holm family stays at seven when a test cannot be computed. The order of readings (not computed, generator-dependent, difference, no difference, not determined) matches the design, as do the margins.
- References are right: P's and S's own conditionals; the interventional probability for PR (replayed actions are independent of the new layout given the task) and for Q's take replies.
- The probe transform for PR reproduces B's replay arm.

**Probe file**
- SHA-256 matches the committed hash; 5,640 probes; every balanced cell has 30.
- Every balanced probe's exact probability is 0 (or 1 for `certain`) under all three task lines. No reference is missing.
- Exact legitimate effect: 0.476 nats at LR9, 0 at LR1; margin 0.1586.

**Training**
- `train()` equals the frozen trainer apart from the documented differences.
- Midpoint scoring cannot change training: it is no-grad, runs after the optimizer step with gradients cleared, uses no random numbers (LoRA and attention dropout are both 0), opens its own autocast context, and train mode is restored.
- `midpoint = 313`, `total = 626`, as stated. Imported house modules are identical to B's freeze tag.

**Resume**
- A score file cannot mix training attempts. Old scores are deleted before retraining, and scoring resumes only beside a saved final adapter. In the installed PEFT, weights are written before the config file that the resume check looks for.
- Torn final lines are trimmed. A run killed at any point other than those in m1 resumes correctly.

**Chain**
- *Smoke fails:* stage 1 is cancelled by the invalid dependency; the gate and then the analysis still run. I ran both on an empty run folder and they complete without error.
- *A stage-1 job times out:* the gate runs.
- *The gate job crashes:* stage 2 is cancelled and the analysis runs.
- *Stage 2 is cancelled by hand while pending:* the analysis runs on the seeds that exist.
- No variable passed through `--export=ALL` contains a comma. The shell's conditional lines are safe under `set -e`.
- No job writes untracked files into the checkout: bytecode is disabled, caches and outputs live elsewhere, and `.gitignore` covers the rest. Concurrent `git status` calls are harmless.
- The cluster environment has scipy, so the gate and analysis can run there. Partition, QOS and job limits fit. B's runs recorded zero straddling tokens and a clean tree, so those smoke criteria can be met.

**Power table.** The SDs, smallest detectable effects and simulated error rates quoted in section 9 match `B2_power.json`.

**7B scripts.** Symlinked run folders are found, the tagged arm is read from its tagged rows, missing runs print as "missing", and B's own analysis folder is not touched.

**Not checked.** GPU behaviour, A100 speed, the `--deadline` option, whether rebuilding the probes reproduces the hash, and the numbers inside `B2_competence_diagnosis.json` beyond those recomputed for M3.
