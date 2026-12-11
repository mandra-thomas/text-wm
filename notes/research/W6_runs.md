# W6 run record

Design: [W6_design.md](W6_design.md). Everything runs on PACE ICE's CPU partition; W6 uses no GPU (cap 2 GPU-hours,
0 reserved).

**Freeze.** Annotated tag `research-W6-design-frozen-2026-12-11`. ICE checkout: `/storage/ice1/2/1/gmat3/research/W6/code`
at that tag. Outputs: `/storage/ice1/2/1/gmat3/research/W6/out` (`gate.json`, `runs/`, `screen/` with the expansion
gate `gate2.json`, `analysis/` with the final `metrics.json`, `report.md`, `SHA256SUMS`, and `PIPELINE_COMPLETE` when
the study is finished). Logs: `/storage/ice1/2/1/gmat3/research/W6/logs/W6-<job>.out`.

**Submission.** Two jobs, the second dependent on the first, so a time limit or node failure in the first is picked up
by the second with no human step (2 job slots):

    J=$(sbatch --parsable pace/research/W6.sbatch) && sbatch --dependency=afterany:$J pace/research/W6.sbatch

| Job | What | Limits |
|---|---|---|
| 1 | the whole pipeline: smoke and competence gate, screen, screen analysis, expansion if its gate opens, final analysis | 24 CPU cores, 100 GB, 12 h, nice 600 |
| 2 | the same; exits at once if job 1 finished the study, otherwise continues it | same, `afterany` on job 1 |

**Gates.** `gate.json` (competence; B's criteria on the goal-free starting model): if it fails, nothing else runs and
the final report says so. `screen/gate2.json` (expansion): tests 1 and 2 at both generators; otherwise no expansion.
A failed scientific gate is never retried.

**Expected use.** About 6 hours of one 24-core node; scratch under 1 GB.

**Pre-freeze runs, for the record** (competence only, or pipeline checks; none reported a privileged-against-replayed
contrast that anyone read): sizing 7688087, 7688780, 7689046 and 7689512 (the last two cancelled once the goal-free
result was in); the power simulation and test runs as short CPU jobs (7688086, 7688093, 7689773, 7689976 and others); a pipeline dry run with 20
training steps and forced-open gates, 7689785, whose report was not opened and whose outputs were deleted.

## Status
- 2026-12-11 07:12 EST: submitted from the checkout at `research-W6-design-frozen-2026-12-11` (cb230cd): job
  **7690021** (pipeline) and job **7690022** (continuation, `afterany:7690021`); both pending, scheduler's estimated
  start at the latest 2026-12-12 03:25. CPU only; no ledger reservation. Nothing else to submit.
- Results will appear in `/storage/ice1/2/1/gmat3/research/W6/out/` (`PIPELINE_COMPLETE` when finished); the report is
  `out/analysis/report.md`, not to be edited.
- **Finished 2026-12-11 12:23 EST.** Job 7690021 ran 08:00 to 12:23 (4 h 23 min, one 24-core node) and completed every
  stage; 7690022 found the study complete and exited after 3 seconds. The competence gate passed at 08:24; the expansion gate
  opened at 10:21. 1,440 of 1,440 training runs done, none excluded, no run errors, no retries; every run and the gate record commit cb230cd.
  0 GPU-hours. 612 MB on ICE.
- Report: [W6_report.md](W6_report.md) (unedited copy; SHA-256 checked against `out/analysis/SHA256SUMS`). Results:
  [W6_results.md](W6_results.md).
- **Post hoc** (after the primary results were read): job 7692810, 2 minutes on 24 CPU cores, scoring only, no training.
  Script `scripts/research/W6_posthoc.py` at 73a6288; output [W6_posthoc.json](W6_posthoc.json), on ICE in
  `/storage/ice1/2/1/gmat3/research/W6/posthoc/` with `SHA256SUMS`.
