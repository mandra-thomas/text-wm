# B1: finishing the outcome-format confirmatory scores


## Deviation B1 (dated YYYY-MM-DD): finishing the outcome-format confirmatory scores after the time-limit stop

**Status before this record.** The outcome-format confirmatory scoring for `qwen3.5-9b` (readout fixed in `12_format_audit.md` §5.2, scorer and job placement at tags `research-DSPA-deviation-2026-12-17-FMT` and `-FMT2`) stopped at the jobs' wall-time limit on 17 Dec 2026. 942 of 1,031 confirmatory states (18,840 of 20,620 candidate-condition queries) are saved, all on NVIDIA A40 cards. 89 states have no row. The primary endpoint has not been computed, on the partial set or otherwise. No confirmatory outcome-format score has been inspected for any task-line contrast.

**What changes.** Only the run procedure: when the jobs run, how the saved file is extended, and how the extension is checked. The design, the readout, the gates, the thresholds, the estimand, the margin and the analysis code do not change. The code that runs is the unchanged checkout at `research-DSPA-deviation-2026-12-17-FMT2` (commit `43efc25`). Its scorer already skips states whose done marker lists all four conditions.

1. **Hardware and stack.** One Slurm job on one NVIDIA A40 (the card type of all original outcome-format jobs), with the pinned stack (torch `2.14.1+cu126`, transformers `5.23.0`) checked by the job script. The checkpoint is `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, unquantized, uncached forward passes, thinking off. G0 runs again in every scoring process as in the original jobs. A G0 failure stops the job, and the endpoint is then not assessable.
2. **Append rule.** The original output folder `runs/outcome_conf/qwen3.5-9b` is never written. Before the job, its eight score and done files are copied unchanged to `runs/outcome_b1/qwen3.5-9b`. The job's resume tasks write only there, by the scorer's own append. After the job, each original file must be a byte-for-byte prefix of its copy.
3. **Bridge.** Before the resume tasks, the same job rescores the first 5 states of each of the 4 confirmatory shards (20 states, 400 queries), all already scored on 17 Dec, into the empty folder `runs/outcome_b1_bridge/qwen3.5-9b`. The bridge passes when, over the overlapping keys, the largest absolute difference in `L` from the stored value is at most 1.0 nat and the median is at most 0.3 nat (the existing head tolerance, `HEAD_TOL_MAX` and `HEAD_TOL_MEDIAN` in `wf/research/ds/models.py`; the rule of `wf/research/local_sem/outcome_gap.py` `bridge_ok`). The share of exactly equal values and the mean difference are reported beside it and decide nothing. If the bridge fails, the resumed rows are not used and the primary endpoint is reported as not computed (bridge failed). On identical card, code and stack a failure would indicate a defect that a rescore would not fix, so no rescore follows under this record.
4. **Completeness rule.** The endpoint is computed only when the resumed folder holds each of the 20,620 confirmatory keys exactly once, finite, on the 1/64-nat grid, with the prompt hash of the frozen prompt builder, and the qualification folders hold all 8,020 qualification keys. Otherwise it is reported as not computed.
5. **Analysis.** Unchanged: `wf/research/ds_pa/analyze_dspa.py` at `43efc25`. Thresholds are per condition, at 10% and 20% false-positive rate, fit on the qualification partition (`outcome_qual` and `outcome_dev`). The confirmatory folder is `outcome_b1`. There is one model and no pooling. The primary value is `qwen3.5-9b.decisions.pv10.aware_minus_blind.delta_fail_per_ep`, with margin +0.15, bootstrap B = 2000, sign-flip B = 10000 and seed 20261217, read as in §5.4. The swapped-minus-blind and neutral-minus-blind contrasts are reported beside it. The Yes/No value 0.50667 [0.33333, 0.68] is the comparison number and is not re-estimated.
6. **Budget stop.** GPU use is counted from the scheduler record (sacct elapsed time × 1 GPU) over all jobs of this deviation. A job is submitted only if the time already used plus the new job's time limit is at most the reserve of 2.0 GPU-h (the run of 21 Dec described below is outside this record and is not counted). A job that stops at its limit is resubmitted unchanged (the scorer resumes). If the reserve cannot cover a further job, scoring stops and the endpoint is reported as not computed (budget exhausted). It is never computed on an incomplete file.
7. **Reporting.** Job ids, card, node, stack, bridge result and GPU time are added to this note after the run, together with any departure from it.


### Departure that this record answers: the resume run of 21 Dec 2026

Before this record existed, the confirmatory scoring was resumed once with the unchanged checkout at `research-DSPA-deviation-2026-12-17-FMT2` and the submit line of 17 Dec (jobs 7872263, 7872264, 7872265, 7872266 and 7872305, 21 Dec 2026, about 20 min of GPU time in total). That run did not follow items 1 to 3 above:

- it appended to the original folder `runs/outcome_conf/qwen3.5-9b` instead of a copy;
- it ran no bridge;
- shards 1 and 3, and the first attempt at shard 2, ran on NVIDIA L40S cards (all 17 Dec scores are from A40 cards); the first shard-2 attempt (7872265) stopped at model load with an uncorrectable ECC error on its L40S node, and shard 2 was then completed on an A40 (7872305). Shard 0 ran on an A40.

The 17 Dec rows were not altered: for each of the eight score and done files, the first 942-state prefix (238, 240, 227 and 237 states in shards 0 to 3; 20 score rows per state) has exactly the SHA-256 recorded on 17 Dec (`runs/outcome_fmt_SHA256SUMS.2026-12-17_partial` in the run archive). No task-line contrast and no endpoint was computed from the 21 Dec rows.

Under this record the 21 Dec rows are not used. The copy of item 2 is made from the 17 Dec prefixes (verified against the 17 Dec SHA-256 before the job), not from the extended files, so the run below repeats the 89-state resume on an A40 with the bridge, exactly as items 1 to 7 specify. The 21 Dec files stay where they are, unchanged, and are not deleted. They may be reported only as a descriptive cross-card comparison, never as part of the endpoint.

### Code identity at the tag of this record

The scoring code is the checkout at `43efc25`. Between `43efc25` and this record, `wf/research/ds/score.py` differs only in two comment lines (a public-text redaction on 19 Dec, commit `ed1259c`); `pace/research/DSPA_outcome.sbatch`, `pace/research/DSPA_env.sh` and `data/` are identical. The job runs from the `43efc25` checkout, so this difference does not reach the run.

## Run record (filled in after the run)

- Job 7872408 (`B1-resume`), 22 Dec 2026, one NVIDIA A40 (node atl1-1-01-005-11-0, partition coc-gpu), torch 2.14.1+cu126 / transformers 5.23.0, checkout `43efc25`; elapsed 7 min 15 s (0.12 GPU-h); exit 0; `COMPLETE` written. G0 ok in all 8 scoring processes.
- Bridge: 400 of 400 queries (first 5 states of each shard) reproduce the stored 17 Dec values exactly (max and median absolute difference 0.0 nat; exact share 1.0). Pass.
- Resume: shards 0-3 scored 16, 23, 28 and 22 states (already done 238, 240, 227, 237). Coverage: 20,620 of 20,620 confirmatory and 8,020 of 8,020 qualification keys, no duplicates or bad rows. Each 17 Dec file is a byte prefix of its copy (copy made from the verified prefixes).
- Analysis: frozen `analyze_dspa` at `43efc25`, outputs in `outcome_fmt_b1/` (metrics.json, report.md, SHA256SUMS; run-file checksums in RUNS_SHA256SUMS).
- Primary (`qwen3.5-9b.decisions.pv10.aware_minus_blind.delta_fail_per_ep`, reference goal-blind): +0.433 failing acceptances per episode, 95% CI [0.273, 0.593], sign-flip p = 0.0001; the interval lies above the +0.15 margin. Yes/No comparison value: +0.507 [0.333, 0.680].
- Reported beside it (pv10, against goal-blind): swapped +0.873 [0.680, 1.073]; neutral +0.247 [0.107, 0.387]. At pv20: aware +0.033 [-0.113, 0.180], swapped +0.367 [0.227, 0.507], neutral +0.013 [-0.073, 0.107].
- Departures from this record: none.
