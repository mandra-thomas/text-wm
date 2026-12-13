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

## W8e-D2 (2026-12-13, about 06:00 EST): the 7B phase is run after all (reverses W8e-D1)

*Written after the 1B results were read (W8e_results.md, commit fc4ae6f) and before any 7B unit ran. No 7B data exists.*

**Why.** W8e-D1 dropped the 7B phase on a cost estimate of about 31 minutes per 7B model (about 6.5 GPU-hours), taken
from W8e's design costing of 2.7 minutes per 1B model times the factor of about 12 measured on W8d's 7B planner. W8e's
own 1B phase (job 7717986) then measured 60 to 68 s per 1B model, not 2.7 minutes, with about 33,000 queries per model
against about 47,000 in a W8 unit. At W8d's measured 7B rate (1,119 to 1,224 s per W8 unit) the W8e 7B model takes
about 12 to 14 minutes: the 7B phase costs about 3 GPU-hours. The coordinator presented this to the owner, who was
present; the owner chose (about 05:55 EST) to launch it. The decision rests on the corrected cost. The 1B results were
known when it was made; the 7B half of T1 was not. The plan restored is the frozen design's, unchanged.

**Change.** None to code. The job runs at the same tag (`research-W8e-design-frozen-2026-12-13-r1`, commit d1e3045)
without `PHASES`, so both phases run as frozen: the 1B gate and smoke are rerun and the finished 1B models are skipped
(same commit); then the 7B gate and the 12 7B models (P for all seeds before PR); then the analysis. One H200, limit
3 h 45 min, `STOP_MIN=200`, `--deadline` Dec 16 17:00; reservation 3.75 GPU-hours. The rerun analysis must reproduce
the 1B numbers in W8e_results.md exactly; any difference is reported before the 7B results are read.

### Correction to W8e-D2 (2026-12-13, written after the 7B results were read; changes no reading)

- *Clock times.* D2 says the owner chose "about 05:55" and the entry was written "about 06:00". The D2 commit is
  05:47:13 and job 7721154 was submitted at 05:47:27 (sacct), so the owner's choice preceded 05:47; the coordinator's
  times were estimates and a few minutes late. The order (1B results committed 05:02:22, then D2, then the 7B run) is
  unaffected.
- *1B smoke.* D2 says "the 1B gate and smoke are rerun". The 1B gate was re-evaluated, but the 1B smoke units were
  skipped as already finished at the same commit; the gate re-checked their stored outputs. The 1B models were skipped
  as stated, and the rerun analysis reproduces every 1B entry exactly.
