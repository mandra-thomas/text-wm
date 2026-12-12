# W6e run record

Design: [W6e_design.md](W6e_design.md). **Post hoc:** designed after the results of W6, W6b and W6c. Review, with the
confirming pass, verbatim: [review_W6e_2026-12-12.md](review_W6e_2026-12-12.md). CPU only, 0 GPU-hours (no ledger
reservation).

## Before the freeze

- **Baseline** (W6c's archived scores, read only): `scripts/research/W6e_baseline.py`, run on the ICE login node on
  2026-12-12 (about 19 seconds); output `notes/research/W6e_baseline.json`; design section 8.
- **Pilot and tests, job 7704583** (commit 42d83cd, 2026-12-12 10:29 to 10:40 EST, one 24-core ice-cpu node). Tests: 26
  passed, 2 failed (planted-learner test code, fixed in bad8c41). Pilot: 4 starting models and 32 r46 runs (seeds 910 to
  913) all finished; dose 5 chosen by the rule (design section 9a). Output in `/storage/ice1/2/1/gmat3/research/W6/e/pilot/`
  (`pilot_dose.json`).
- **Tests, job 7704902** (commit bad8c41): 30 passed. **Job 7704941** (commit 7d9113f, the freeze candidate's code): 30
  passed.
- **Review:** one fresh reviewer, method and code (verdict on 42d83cd: not ready to freeze; fixed in bad8c41), and a
  confirming pass on bad8c41 (ready to freeze after the ICE tests and one wording fix, done in 7d9113f).

## Freeze and submission

- **Freeze:** annotated tag `research-W6e-design-frozen-2026-12-12` at a5adf4d (tag object 084145c), pushed to origin.
- **ICE checkout:** `/storage/ice1/2/1/gmat3/research/W6/e/code`, a detached git worktree of W6's ICE repository
  (`research/W6/code`) at the tag, clean. The temporary test worktree `e/code2` was removed.
- **Submitted 2026-12-12 11:08 EST**, from that checkout:

      J=$(sbatch --parsable pace/research/W6e.sbatch)
      sbatch --parsable --dependency=afterany:$J pace/research/W6e.sbatch

  - Job **7704985** runs the whole study: probes, 60 starting models (seeds 400 to 459), the starting-model gate, 960
    second-stage runs, the coverage pass and the analysis.
  - Job **7704986** continues it (`afterany:7704985`) and exits at once if the study is complete or was stopped by the
    starting-model gate.
  - Each: one 24-core ice-cpu node, 100 GB, 6-hour limit, nice 600, `--deadline=2026-12-16T06:00:00` (in the job
    header). 2 queue slots. CPU only: **0 GPU-hours**, no ledger reservation.
- **Gate:** fewer than 54 of 60 competent starting models writes `out/STOPPED` and the study stops before the second
  stage (never retried). Retry policy: the continuation job only, for infrastructure failures.
- **Expected:** about 2 hours (W6c: 780 runs in 75 minutes). Outputs in `/storage/ice1/2/1/gmat3/research/W6/e/out/`:
  `analysis/` with `metrics.json`, `report.md` (the automatic report, including nulls) and `SHA256SUMS`; `PIPELINE_COMPLETE`
  when finished.
- **Scratch:** W6e is at 60 MB before the run (checkout 45 MB, pilot 15 MB); about 0.2 GB expected after it. W6 total about
  1.1 GB (cap raised to allow about 0.3 GB for W6e).

## Status

- Job 7704985 started 2026-12-12 11:12:43 EST on atl1-1-03-007-28-2. Its log prints commit a5adf4d (the tag), B's probe
  file hash b8f77caca5898b9a, and 7,033 probe records (probe file hash ae73204b7de43311; the same count as the pilot's:
  2,905 of B's and W6b's, 4,128 of W6e's). The starting models were training at the time of writing. A RuntimeWarning
  from `world.determined` comes from candidate twin histories with probability zero, which the twin rule rejects (also in
  the pilot and tests).
- **Completed.** Job 7704985 finished 2026-12-12 14:00:38 EST (2 h 47 min 55 s elapsed on one 24-core node; Slurm
  reports 2 days 19 h 10 min of CPU time). 60 of 60 starting models competent (11:31); 960 of 960 second-stage runs
  (13:55); analysis written 14:00:23; `PIPELINE_COMPLETE` present; no error in the log. Continuation 7704986 started
  14:00:44, printed "already complete" and exited after one second. 1,020 runs used, none excluded. Report SHA-256
  3df03dbe8697bd76772c2097ffb86150889f41a63989a8fe21b7b793d056ed73, metrics SHA-256
  757aa53ec6c43ce134f6c8222357ef4986914878071529f7adc5e8551b69c50a (from `analysis/SHA256SUMS`). The report is copied
  unedited to [W6e_report.md](W6e_report.md); results in [W6e_results.md](W6e_results.md). W6e uses 242 MB on ICE.
