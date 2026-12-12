# SIcal run record

Design: `SIcal_design.md` (version 2 with the confirming review's fixes). Reviews: `review_SIcal_method_2026-12-12.md`,
`review_SIcal_implementation_2026-12-12.md`, `review_SIcal_confirming_2026-12-12.md`. Owner away from 13 December:
"run to plan, rules only"; anything outside the frozen rules is logged here and the study stops.

## Dry run (CPU, before the tag)

`notes/research/sical_dryrun/dryrun.sbatch`, CPU only, nothing submitted.

- **CPU job 7704283 at 14125a6.** Tests 29 passed on ICE. Probe files built on ICE: exact SHA-256 matches with the frozen
  expectations (F1 3f6ae83a…, F2 bc7a9819…, S 0752b5c4…). The runner on the real OLMo-2 1B model in CPU smoke mode
  (16 episodes, 4 steps) finished in 1 min 54 s; only neutral-U rows were written (90); the one-pass scorer agreed with
  SI2's own scorer to 1.0e-5 in log-odds and 1.7e-6 in readout mass; resume skipped the finished run; with DONE removed
  it re-scored from the reloaded bfloat16 adapter and recorded it (agreement 2.8e-6); the smoke gate passed; the report
  on an empty layout read "not determined". The job-script step then failed by the dry-run script's own fault: step 3
  had left a finished smoke run in the folder the worker uses, so the worker skipped it, passed its gate, refused every
  run for lack of time and exited 0 where the script expected 1. The study code behaved correctly.
- **CPU job 7704387 at 487e045** (the dry-run script fixed to test both paths; code unchanged): all of the above again,
  then the worker with a finished smoke run exited 0 with every run refused, the worker without one exited 1 at a failed
  smoke gate ("SMOKE GATE FAILED (worker B): no runs"), the report job wrote metrics, report and checksums, and the
  submission script in DRYRUN mode printed the three intended commands (GPU workers 1:48 and 1:10 on
  L40S/H100/H200 with deadlines 16 December 13:48 and 13:10, nice 300; CPU report after both with afterany).
  **DRY RUN OK.**

