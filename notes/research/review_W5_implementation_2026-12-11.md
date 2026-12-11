# W5 implementation review (adversarial, code only)

**Scope.** Branch `research/W5-crosspolicy` at 7cadbf8: `wf/research/w5/*`, `scripts/research/W5_*`, `pace/research/W5_*`, `tests/research/test_w5.py`, checked against sections 3 to 7 of `W5_crosspolicy_design.md` and the frozen B code they call. No file was modified and nothing was run on a GPU. The GPU runner (`run.py`) was therefore reviewed by reading only. B's score files were not read beyond one row for format. B's `run_meta.json` and `val.json` were read for timings and GPU types.

**Checks run.**

- The test suite passes (19 tests).
- Rebuilding the probe file from scratch on this machine's CPU reproduces the frozen hash `741451f2...` exactly.
- Perfect-learner predictions on the frozen probes give T1 = −1.9714, T2 = 2e-7, T3 = T4 = 0, and deployment selection on dep_P of +0.434, all matching the design.
- All 27 rescoring keys are present in the SHA-256 manifest, with the path form the code expects.
- All run lists end in a newline, so `while read` drops no line.
- B's 72 base-model runs, LR9 and LR1 probe counts, and the string prefilter in `W5_make_check.py` are as assumed: 1,200 LR9 `int` probes, hence 40 check probes.

**scipy.** The analysis does need it (`wf/research/w5/analysis.py:27`). The notes say `envs/train` is `serve2` plus peft, and `serve2` has scipy 1.17.1, so it should be present. This was not verified on ICE.

## CRITICAL

**1. The scoring-reproduction tolerance is below the numerical resolution of the scores, so it will very likely fail correct runs. The likely results are that the smoke gate blocks the whole chain, or that two of every three seeds are excluded and all four primary tests read "not determined (incomplete)".**

Where: `wf/research/w5/checks.py:8-9, 26-37`; used at `run.py:202`, `W5_gate.py:59` and `W5_analysis.py:71`.

*The problem.* The check demands a median absolute difference in `L_full` of at most 0.02 nats and a 95th percentile of at most 0.10, between B's stored score and the rescore. The models run in bf16, so `L_full` is essentially a difference of two bf16 logits: the first token decides, and the rest of each reply is near-deterministic. Those logits sit on a grid of 1/16 nat (logits 8 to 16) or 1/8 nat (16 to 32). The one B row inspected has `L_first = -4.3125002`, which is on that grid. The smallest non-zero change is then about 0.06 nats, three times the median limit. "Median at most 0.02" therefore means "at least half of the rows are bit-identical", and "p95 at most 0.10" means "almost no row moves by more than one grid step".

*Why the rows will not be bit-identical.* Two things change between B and W5.

- **GPU type.** According to the `run_meta.json` files, B's LR9 seed 0 was scored on an L40S, seed 1 on an H100 and seed 2 on an H200. The single W5 rescoring job runs on one GPU type, so for any GPU it lands on, at least two of the three seeds are cross-GPU comparisons. The project has measured what that does (`notes/numerical_sensitivity.md` section 4.2): mean absolute per-score differences of 0.10 to 0.13 nats for Llama-3.1-8B and 0.27 to 0.36 for Qwen3-8B, with only 0% to 38% of scores identical. A Gaussian spread with mean absolute value 0.10 has a median of about 0.08 and a 95th percentile of about 0.25, so it fails both limits. OLMo's own noise is unmeasured, but the grid argument does not depend on it.
- **Batch shape.** B scored every probe in file order, 32 rows per batch, right-padded to that batch's longest sequence. W5 scores every 30th probe, so every row has different batch neighbours and padding. Section 4.7 of the same note reports changes of 0.07 to 0.4 nats from batch shape alone, so even an L40S-to-L40S comparison may fail.

The smoke checks S and P at seed 0, whose reference is L40S, and the constraint allows four GPU types. Rule 2 of that note says "Do not use bit-level agreement criteria in bf16". The families wave B study lost a job to this same mistake (its deviation D-B1).

*Fix.* Model identity is already proved exactly by the adapter SHA-256. The score check only has to catch a broken pipeline, so it can be loose. Replace the rule with all of:

- exactly 120 rows;
- median |ΔL| at most 0.25 nats;
- 95th percentile at most 1.0 nats;
- absolute difference of the mean interventional KL over the 120 rows (model probability from rescored against stored scores) at most 0.005 nats.

The last is the quantity W5 actually uses. It needs the 40 check probes' references, which are already in `check_probes.jsonl`. Optionally, use the **first 32** `int` probes in B's file order instead of every 30th. They are LR9-2026-0 onward, B scored them first, and their 96 rows fill three whole batches of 32. That reproduces B's batches and padding and leaves GPU type as the only difference. Update sections 6.4 and 7.3 and the gate docstring. Do this before the tag, because loosening it after seeing a failure would be a deviation.

## MAJOR

**2. The rescoring job probably does not fit in 30 minutes on an L40S.**

Where: `W5_submit_chain.sh` (`-t 0:30:00`), with the constraint at `W5_job.sbatch:9`.

*Evidence.* B's non-training time per run (load, data, validation, 12,600 score rows) was 101 to 105 s on the L40S, against 53 s on the H100 and 48 s on the H200. Nearly all of it is scoring: B's tagged arm, which scores twice as many rows, took 50 s more on the H100. W5 scores 9,120 rows per model (3,000 probes plus 40 check probes, three task lines each), which is about 65 s on an L40S, so 27 models take about 29 minutes. Add about 110 s of cold start (B's first run in each job was 107 to 120 s slower than the rest) and 27 adapter reads, hashes and unloads. The estimate is 29 to 33 minutes against a 30-minute kill. W5's shorter histories help a little. On an H100 or H200 the job takes 16 to 20 minutes. The design's "1 to 1.7 min of loading and scoring" is right per B run, but multiplied by 27 it does not fit.

*Consequence.* The run list is ordered so that M75, M50 and possibly M25 are lost first. That damages the descriptive matrix and not the primary tests. Section 7.4's "at most one automatic resubmission, only for an infrastructure failure" would not cover it, and a second 30-minute limit would exceed the cap (point 8).

*Fix, either one.* Pass `--constraint="gpu-a100|gpu-h100|gpu-h200"` on the rescoring `sbatch` line only. Or raise its limit to 38 minutes: 12 + 38 + 38 + 30 = 118 min = 1.97 GPU-h, still under the cap. The training jobs are tighter than they look but fit: by the same numbers, trainA needs about 33 of 38 minutes on an L40S and trainB about 24 of 30.

**3. One failing unit takes the rest of its job with it.**

Where: `run.py:175-212` (no exception handling around a model) and `W5_job.sbatch`, the `while read ... done` loop under `set -e`.

In rescoring, any exception for one adapter ends the job: a missing or truncated `adapter_config.json`, a read error on scratch, an out-of-memory error on a shared card. In trainA, a failure of the first line (the S pipeline check) prevents all three H3 runs, so a problem in a control removes T4. The gate does not protect against the likeliest cause, because it checks only `adapter_model.safetensors` and never `adapter_config.json` (`W5_gate.py:45-50`).

*Fix.*

- Wrap the body of the rescoring loop in `try/except`, write the error to `run_meta.json` and continue. Reload the base model after an exception, because it may still carry LoRA layers.
- In the bash loop use `"$PY" ... || { echo "FAILED $ARM $SEED"; RC=1; }` and `exit ${RC:-0}` at the end.
- Have the gate also require `adapter_config.json` with its archived hash. The manifest already lists those files.

**4. The pipeline-equivalence tolerance can fail by chance and would discard T4.**

Where: `analysis.py:44, 394-404`.

T4 is suppressed unless the retrained S seed 0 is within 0.01 nats of B's S seed 0 on both sets. B's run was trained on an L40S and the retrain will probably land on another GPU type, where 626 optimizer steps diverge numerically. The design gives an across-seed SD of 0.001 to 0.007 nats for the rand and S arms. If retraining on other hardware behaves like a fraction of a new seed, the SD of the difference is at most about 0.007 × √2 ≈ 0.010 nats. At that upper end a correct pipeline fails the first condition about 30% of the time, and at an SD of 0.005 about 16%. The second condition is on policy-shifted histories, where the spread is larger. Identical training data is already checked by hash.

*Fix.* Set the tolerance to the margin (0.02), or make the data hash and the code diff the binding check and report the KL difference. Decide before the tag.

**5. Probe identity is not enforced after the smoke, and the probe IDs cannot reveal a change.**

Where: `probes.py:66` (IDs such as `W5-LR9-dep_K-17` carry no content), `run.py:169-212`, `W5_analysis.py:55-78`.

`score_probes` resumes by probe ID and task line. The rescoring mode has no `config.json` check, unlike training. If the probe file is ever rebuilt or recopied with different content, old rows are silently kept as "done", and the analysis pairs them with the new file's references and prints plausible wrong numbers. `w5_probes_sha` is written to `run_meta.json` but nothing reads it, and the report prints the hash without comparing it to the frozen one. It also applies to `smoke/`: a `DONE` from an earlier smoke satisfies the gate for whatever is there now. The probability is low in a clean freeze, but the failure is silent.

*Fix.*

- `cmd_rescore` and `cmd_train` exit if the probe hash differs from `W5_probes.expected.json`.
- `W5_analysis.py` asserts the same, and excludes any run whose recorded probe hash differs.

## MINOR

**6. A stale gate can be trusted.** `W5_job.sbatch` never removes an old `gate.json`. A smoke that crashes before the gate script leaves the previous verdict in place. The GPU jobs are protected by `afterok`, but the analysis job and any hand-submitted job are not. Fix: `rm -f "$GATE"` at the start of the smoke, and record the commit and job ID in `gate.json`. Rerunning the smoke from a new commit also needs `rm -rf $R/smoke`, because `config.json` contains the commit and the training step will refuse and exit non-zero.

**7. A failed smoke leaves the chain stuck.** With `--dependency=afterok:$SM` and no `--kill-on-invalid-dep=yes`, the three GPU jobs can sit as DependencyNeverSatisfied, and the analysis (`afterany` on them) never starts. Add the flag to the three lines. Also, nothing is checked before submission: if a probe file, check file, manifest or adapter is missing, it is discovered on a GPU. Verify on the login node first. That includes the 27 adapter hashes (2.5 GB), which currently cost GPU time inside the gate.

**8. Resubmission and cap disagree.** Limits sum to 1.83 GPU-h, so any resubmission at its original limit exceeds 2.0. No automatic resubmission is implemented. Either say so in section 7.4 or require a resubmission limit of at most 10 minutes (2 with the 38-minute option in point 2).

**9. The report is written only after the exploratory coverage step** (`W5_analysis.py:152-153, 364-366`). Coverage regenerates 24 training sets. If it crashes or the job times out, no primary result exists on disk. Write metrics and report first, then add coverage.

**10. The duplicate S arm enters the ranking.** `ranking_agreement` (`analysis.py:297`) includes the single-seed retrain `S_w5` beside S. That counts one arm twice in Kendall's tau and can name `S_w5` as best. Pass `arms=` without it. Its one-seed row in the matrix should also be labelled.

**11. Expansion rule.** `startswith("not determined")` (`W5_analysis.py:151`) also matches "not determined (incomplete: 2 of 3 seeds)", so a missing run can trigger the costed expansion. Require three complete seeds.

**12. `compare_check` accepts a short reference** (`checks.py:35`). It requires only that rescored rows match however many expected rows exist. If `check_expected.jsonl` held 5 rows for a run, 5 matches would pass. Require 120, assert 27 × 120 in `W5_make_check.py`, and have the gate check it.

**13. Realised outcomes and the stored reference do not match, contrary to section 5.** One take per episode is drawn uniformly, so a take is chosen with probability one over the episode's number of takes. That number depends on what happened after the take, and so on its outcome. The stored reference is exact for "a take by this policy after this history", but not for "this sampled take". In the frozen file, dep_P5 has realised success 0.318 against a mean reference of 0.280 (z = 2.8). In a fresh simulation of 4,000 dep_P queries the gap is +0.012 (z = 3.2). No W5 statistic uses `realized`, so no result is affected. But the sentence saying log loss on realised outcomes equals entropy plus $K^{\mu}_{\mu}$ holds only over all takes. Say so, and do not use `realized` as a check.

**14. Environment record is empty.** B's results note reports that `pip freeze` returned nothing in this environment. `run.py:102` makes the same call, and `env_meta()` is called once per rescored model. Use `importlib.metadata` once per job.

**15. Small gaps between design and analysis.**

- Section 4 promises the goal effect descriptively from the other two task lines. Nothing computes it.
- Section 6.2 promises per-arm values beside each contrast. The primary table has none, and T4's per-arm held-out means appear nowhere.
- `test_probe_ids_disjoint_from_b` compares two literal strings and cannot fail.
- The rescoring loop, the riskiest new code, has no test.

## Checked and found correct

- **References and probes.** Policy mixture references, the checker policy and its likelihood, true-task role lookup, and probe construction.
- **Training data.** The common random streams (no seed collisions with B), H3 composition, the S retrain's data equality with B, and the copied training loop.
- **Scoring.** Prompt and reply construction through B's scorer, the learning rate, and adapter load and unload between models (B uses the same pattern).
- **Statistics.** Primary test arithmetic against section 6, Holm with a fixed family of four, reading precedence, and incomplete-seed handling.
- **Cluster.** Environment-variable passing (no commas), run-list parsing, gate reading in the job scripts, and the GPU-hour sum.

## Verdict: freeze after fixes

Point 1 must be fixed before the tag: as written, the gate or the per-run exclusion will most likely discard correct runs and leave no primary result. Points 2 to 5 should also be fixed before the tag; each is a few lines, and 2 and 4 change pre-specified numbers. Points 6, 7, 9 and 12 are one-line safety changes worth making at the same time. The rest can be fixed or logged without affecting validity. No error was found in the exact references, the training data or the primary statistics.
