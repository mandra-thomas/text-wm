# DR3x: independent implementation review (2026-12-13), verbatim

Reviewer: a fresh agent, given the code paths, the design note (commit b087ce7), the frozen code it reuses and DR3's
archive for spot checks. It was not given the author's conclusions. The responses are in `DR3x_design.md`, section 7.
The reviewed code belongs to the GPU option that was later withdrawn after the methodological review.

---

# DR3x implementation review (research/DR3x at b087ce7)

## What I did

I read design sections 1 to 5 and all of the DR3x code: config, runner, driver, analysis, repro, build_probes, posthoc, power, exposure, the four shell scripts and the tests. I also read the frozen code it reuses: DR3's score.py and run.py, DR2's CKPT_SET_FILTERS, competence() and build_probes, DR's family and metrics, house load_model and evaluate_loss, B2's keep_bf16 and exposure, and DR3_main.sbatch/DR3_submit.sh as the reference patterns. Nothing was edited and nothing touched the cluster.

**Tests.** 22 passed in 35 s.

**Spot checks against the raw DR3 archive.** I wrote my own script, separate from DR3x_posthoc.py. It reproduces the design's central numbers exactly:
- rm1 g at step 156 is −0.582 (SD 0.579), with open twin −0.531. At the end it is −0.051 (SD 0.643), with open twin −2.001.
- rm1 minus rmh is −0.411 at step 156 (SD 0.534, p 0.0013) and +0.494 at the end (SD 0.632, p 0.0011).
- rm1 minus r0 is −0.607 at step 156 (p 7.8e-5) and −0.032 at the end (p 0.80).
- rm1 split-half correlation is 0.993. Certain-success shift is −1.22 against sighting −1.34.

From the committed JSONs:
- The certain-minus-sighting difference is +0.12 (SD 0.09). The mixture c is 0.044 and the mixture prediction −0.262.
- Registration at step 156 runs 5.7 to 6.5 nats.
- rm1's seed-level correlation at step 156 is 0.65 (0.70 with the open excess). At the end it is 0.15 and 0.14.
- Exposure log ratios by step for seed 1400 match the design.
- Power JSON reproduces the table.

**Probe file.** The fresh probe file's hash matches the committed one (564af8f7…). Its 150 retry/twin pairs are well formed: the aligned task line names the queried object, and twin and retry share the query.

**Stop-step logic is correct.**
- The schedule is still built over 626 steps.
- Data order (rng [seed,5,1]), the LoRA init (torch.manual_seed) and the zero dropout are unchanged, so the model at step 156 is a full run's step-156 state up to GPU nondeterminism.
- The added step-78 checkpoint is no_grad and uses no random numbers.
- Step 78 = round(0.125 × 626) and step 156 = round(0.25 × 626) = DR3's first checkpoint.
- The resume paths (crash during training: restart from scratch; crash after the adapter is saved: rescore) behave correctly, and `--no-keep-adapter` deletes the adapter.
- Driver arguments match DR3's run seed 1400 config: n_train 20000, 2 epochs, bs 64, lr 0.0003, rank 32, max_len 512, stage D, roles all.

**Other checks that came out clean.** Every role name matches. The LR1 filter is applied in the runner, the analysis and posthoc. Retry pairs come out identically from CKPT_SET_FILTERS["retry_pairs"] and from posthoc's probe_sets. Seeds 1500–1539 and probe seed 2033 appear in none of the 263 other refs.

No FATAL findings.

## Findings

**1. MAJOR — a failed smoke gate is bypassed on resubmission.** `pace/research/DR3x_gpu.sbatch:63-70`.
- The smoke block runs only if `gates/smoke.json` is absent. After a failed smoke, smoke.json exists with `"pass": false`.
- A resubmission (for example after an unrelated infrastructure failure) skips the block and goes straight to the retrain and the seed loop. Nothing re-reads `pass`.
- The reproduction gate has that check (line 60); the smoke gate does not. That contradicts "Smoke (hard)" and "a failed gate is never retried".
- Fix: after the block add `"$PY" -c "import json,sys; sys.exit(0 if json.load(open('$R/gates/smoke.json'))['pass'] else 1)" || { echo "smoke gate failed earlier: no work"; exit 4; }`. Ideally also write a DRIVER_END-style record naming the gate (DR3's `end_record` pattern).

**2. MAJOR — the job-end time has a dead fallback and can silently zero the study.** `pace/research/DR3x_gpu.sbatch:83`.
- `END_EPOCH=$(date -d "$(squeue -h -j … -o %e)" +%s 2>/dev/null || echo …)`.
- If squeue prints nothing (a transient slurmctld error), GNU `date -d ""` succeeds and returns today's midnight. The `|| echo +3600` fallback never fires.
- The driver then sees negative time left and writes DRIVER_END "time budget" with no seeds assigned. The analysis accepts "time budget" and reports E5 "not computed". GPU time is spent on fetch and gates, and the queue slot is lost.
- DR3 already solved this: `job_end_epoch()` in DR3_main.sbatch:71-76 does a regex check, then falls back to `scontrol show job`, then to +3600.
- Fix: copy DR3's function verbatim. Optionally have the driver refuse (exit with a distinct code, no DRIVER_END) if `--end-epoch` is not in the future.

**3. MAJOR — the hard reproduction gate's tolerance was never measured, and the re-score uses different batches.** `scripts/research/DR3x_repro.py:32,37` and `scripts/research/DR3x_analysis.py:140-150`.
- **Different batches.** The re-score covers only the 300 retry-pair probes. DR3's stored `scores_final.jsonl` came from scoring all 2,520 LR1 probes. Batches of 32 jobs therefore hold different rows and pad to different lengths.
- **Why that matters.** Logits are bf16 under autocast. At logit magnitudes of 16 to 32, one bf16 step is 0.06 to 0.125, so a different GEMM shape can move individual low-probability reply log-probs by about 0.06 to 0.25 nats. That is the same order as the gate (median ≤ 0.02, maximum ≤ 0.25).
- **Nothing in the DR3 archive bounds this.** No model state was scored twice.
- **Cost of a false failure.** The gate stops the job and is never retried, so a numerical false alarm ends the study.
- **Adapter precision is not the problem.** Re-scoring the bf16 copy and the stored scores from the fp32 in-memory adapter are equivalent under autocast: both round to bf16 before the matmul.
- **Smaller gaps.**
  - The gate accepts any 100 or more matched rows instead of exactly the expected count.
  - The adapter is not checked against `ADAPTER_SHA256.txt`.
  - DR3's run_meta has an empty pip freeze (the pip_freeze_sha is the SHA-256 of the empty string), so the torch, transformers and peft versions are the only environment record. Nothing compares them.
- **Fix.**
  - In DR3x_repro.py, score every LR1 probe of DR3's file on all three lines, in file order with bs 32 (7,560 rows, about 24 s). That makes the job list and batches identical to DR3's final scoring. Compare all rows, or the 900 retry rows.
  - Require `n_rows == 7560` (or 900).
  - Check the adapter's SHA-256 against the archive manifest copied into the repo.
  - Record torch, transformers and peft versions and compare them with DR3's run_meta (2.14.1+cu126, 5.23.0, 0.22.0).

**4. MAJOR — a "negligible positive difference" is reported as E1n (spread).** `scripts/research/DR3x_analysis.py:270-271`.
- `outcome()` returns E1n for any reading that starts with "negligible", including "negligible positive difference".
- E1n's text reads "A spread difference … real but inside the margin", which is the wrong sign. The design defines E1n only for a negligible negative difference.
- X1 is still scored correctly ("falsified").
- The power simulation inherits the bug: the exposure-account null's "E1n 0.01" partly counts positive cases.
- Fix: `if r == "negligible negative difference": return "E1n"`. Send "negligible positive difference" to its own row (for example "E3n, a negligible positive difference with no account"), or to E2/E2u with a note; either way the design note must say which. Add the case to `test_planted_outcomes` and rerun DR3x_power.py.

**5. MINOR — the reading-condition denominator differs from the design.** `DR3x_analysis.py:172-181, 300-309`.
- The design reads "fewer than half of all usable runs, both arms pooled, are readable and register".
- `usable()` already drops runs whose median reply mass is below 0.90, which is exactly DR2's "readable" criterion. Unreadable runs therefore never enter the denominator, and the "readable" part of the condition can never fail.
- In the fuller version, r0 runs are also pooled, although the design says both arms.
- The practical risk is low: DR3's minimum median mass at step 156 was 0.998.
- Fix:
  - Define usable as finished and finite.
  - Compute the share over rm1 and rmh runs of assigned seeds only.
  - Keep unreadable runs out of Q1 (seed-wise, as now) but count them in the denominator.

**6. MINOR — a stale DRIVER_END can be analysed after a resubmission.** `DR3x_driver.py:93-95` and `DR3x_gpu.sbatch`.
- DRIVER_END from an earlier job survives. If a resubmitted job dies before the driver runs (fetch, gate crash), the chained analysis reads the old "complete"/"time budget" and reports.
- It then writes SHA256SUMS, which blocks a later re-analysis.
- Fix: `rm -f "$R/DRIVER_END"` right after the provenance checks, and record `SLURM_JOB_ID` in DRIVER_END. Optionally, the analysis prints the job id it read.

**7. MINOR — wall-time overrun leaves no record, and the analysis then refuses everything.** `DR3x_driver.py:60-73`.
- The in-place retry starts without checking time left. A crash plus retry, or one slow run, can exceed `-t`.
- Slurm then kills the job before DRIVER_END is written, and the analysis refuses all seeds that did finish.
- Fix: check `end_epoch - now() >= est*1.15 + 60` before a retry, and record "time budget" otherwise. Add `#SBATCH --signal=B:TERM@120` with a trap that writes DRIVER_END {"reason": "killed"}, so the state is at least recorded.

**8. MINOR — the automatic report omits items the design requires.** `DR3x_analysis.py:413-440`.
- Design 4.6 says the median, the count of negative seeds and the Wilcoxon p are printed beside the reading. They are only in the JSON (`Q1_robustness`).
- Also missing from the report:
  - whether the reading condition was met;
  - the retrain reproduction verdict, which the design says qualifies every comparison with DR3;
  - the fuller version's r0 contrasts.
- Fix: add these lines to the report.

**9. MINOR — no per-run provenance check in the analysis.** `DR3x_analysis.py:286-293` and `DR3x_analysis.sbatch`.
- The analysis records `steps_trained` but never checks that each run has `config.json` stop_step 156, `probes_sha` equal to the DR3x hash, and `steps_trained` 156.
- The analysis job does not check the probe-file hash either.
- Fix: mark mismatching runs unusable with a reason, and add the hash check to DR3x_analysis.sbatch (the same line as the GPU job).

**10. MINOR — the exposure job measures the wrong exposure for an early stop, and is always submitted.** `scripts/research/DR3x_exposure.py:26-41`, `pace/research/DR3x_submit.sh:20-21`.
- At step 156 a model has seen only the first 9,984 episodes of the [seed,5,1] permutation, about half of epoch 1. `count()` uses the full 20,000, so `secondary.exposure` is not the exposure the stopped model had.
- The docstring says "DR3x's 28 units" and the sbatch says "143 units". UNITS=all is actually 115 + 64 = 179 units, still within 0:40.
- submit.sh always submits the exposure job, although design 4.11 calls it optional.
- Fix:
  - Add a "seen by step 156" count by replaying `np.random.default_rng([seed,5,1]).permutation(20000)[:156*64]`.
  - Correct the unit counts.
  - Gate the exposure submission on a variable (EXPOSURE=1).

**11. MINOR — the smoke does not test the claim the stop flag exists for, and the stop value is unvalidated.**
- Location: `DR3x_analysis.py:107-137`, `wf/research/dr3x/run.py:86,136`.
- The smoke checks steps_trained == 5 but not that the schedule ran over the full 10 steps. A check that train_log's lr at step 5 equals the 10-step warm-up/cosine value would test it directly.
- `--stop-step` is not validated. A value of 0 or below silently means "full run". A value above `total` trains past the schedule at learning rate 0.
- The runner docstring says run_meta.json records the steps trained. It records only sec_per_step; the step count is in val.json and config.json.
- Fix: add the lr check to smoke_gate, and `if args.stop_step is not None and not 0 < args.stop_step <= total: sys.exit(...)`. That would be a sixth changed line, so update the diff test and the design's "five lines". Correct the docstring.

**12. MINOR — gate and fetch failures are not told apart from crashes.** `DR3x_gpu.sbatch:47,58`.
- A fetch provenance mismatch (exit 2) is not marked separately; DR3 wrote STOP_PROVENANCE and the coordinator rule depends on the difference.
- A crash of the repro-gate script prints "reproduction gate failed: stop" and exits 0, the same as a real failure. Resubmission still works, because no repro.json is written, but the log is misleading.
- Fix: branch on exit 10 versus other codes, as DR2's review item I4 did.

**13. MINOR — the tests do not exercise several claimed behaviours.** `tests/research/test_DR3x.py`. Missing tests:
- the negligible-positive outcome (finding 4);
- unreadable runs in the reading condition (finding 5);
- retrain_compare;
- the exposure join inside `analyse` (the "retry|aligned" keys);
- the resubmission path where an assigned but unfinished seed runs first without a time check;
- any execution of the runner's `train()` loop with `--stop-step`. A CPU test with a stub model and HR.batches could assert that the first N learning rates and batch indices equal a full run's.

`test_runner_is_DR3s…` silently skips the frozen-tag comparison if the tag is missing. It should fail instead.

**14. MINOR — documentation and numbers.**
- **Pearson labelled as rank correlation.** Design 2.5 says "rank correlation −0.01 … 0.59". In DR3x_posthoc.json those are Pearson r. The Spearman values are 0.09 (from 1/4) and 0.44 (from 1/2).
- **Length-5 ratio.** The rm1 certain-to-sighting ratio at length 5 computes to 0.97, against 0.98 in the note.
- **Run-time figures.** config.py says about 89 s per run (max about 110). The design says 92 s (113).
- **Open-twin wording.** Design section 1 calls the open twin "the same history with a different box queried". In the probe file the twin keeps the queried box and moves the history's failed attempt to another box. The construction is correct; the wording is inverted.
- **Stale section numbers.** Docstrings cite design sections that don't exist or don't match: runner "section 5", gpu.sbatch "7", analysis.sbatch "8", submit "9", tests "10", power "6".
- **Pair counts.** Design 4.8 says "its own 300 failed-retry pairs". It is 150 pairs (300 probes, 900 rows).

## Verdict

Ready after the listed fixes. The four MAJORs are small code changes: findings 1 and 2 are two lines each, and finding 3 changes which probes the repro scores. A short confirming review of those changes, plus a rerun of the tests and of DR3x_power.py after finding 4, is advisable before the freeze tag.
