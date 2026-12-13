# W8e: deviations from the frozen design

Append-only, dated. Each entry is written before any affected result is read.

## W8e-D1 (2026-12-13, about 01:20 EST): the 7B phase is not run; the 1B phase runs alone

*Written before any W8e unit ran (the GPU job 7711755 never started; no W8e data exists).*

**Why.** W8d's planner job 7711190 runs the same planner code and query workload on the same 7B adapters. It measured
1,119 to 1,224 s per 7B model on W8's configuration, against 98 s per 1B model in W8c's job 7705320: a factor of about
12. W8e's costing (section 10) assumed 3.1 to 4, taken from bulk probe scoring. At about 12, W8e's 7B phase (12 models
at about 31 minutes each) needs about 6.5 GPU-hours. Within W8e's frozen 3-hour limit it would have finished the 1B
phase, about four 7B P models and no 7B PR model, so T1 would not have been computed and about 2 GPU-hours would have
been spent for nothing. The coordinator held job 7711755 (00:15 EST) and presented four options to the owner, who was
present; the owner chose (about 00:25 EST) to fund W8d's completion and W8e's 1B phase only.

**Change.** `pace/research/W8e_gpu.sbatch` takes `PHASES` (default `1B 7B`, unchanged behaviour); with `PHASES=1B` the
7B block is skipped and the job says so. No other code changes. Job 7711755 is cancelled; a new job runs at the re-tag
with `PHASES=1B`, one H200, limit 1 h 10 min, `STOP_MIN=55`, `--deadline` Dec 16 17:00, reservation 1.17 GPU-hours.
W8d's prepare and training jobs are complete and their outputs (`refs/refs_b2.json`, `train_gate.json`) exist.

**Consequences.** T1 (1B minus 7B), every 7B reading and every cross-size contrast are *not computed*; the analysis
reports them so, and lists the 7B models as excluded. The 1B per-size readings (the deployed settled-route bound at
1B, the isolated harm at 1B, the settled-prediction readouts) are computed and reported as section 6 labels them. The
analysis on an empty run folder was checked on ICE before submission (it reports "not computed" without error).
Re-tag: `research-W8e-design-frozen-2026-12-13-r1`.
