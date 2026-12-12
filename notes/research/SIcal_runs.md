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


## Setup on ICE (2026-12-12)

- Checkout: `/storage/ice1/2/1/gmat3/research/SIcal/code`, cloned from `frozen.bundle`, detached at
  `research-SIcal-design-frozen-2026-12-12` (af07d31); `sical_guard smoke` accepts it.
- Probe files: built at the tag into `research/SIcal/probes/` (F1, F2, and S from SI2's frozen file); exact SHA-256 match
  with `pace/research/probes_sical.expected.json`.
- Scratch: 170 MB before any run (code, bundles, probes; the dry-run working folder was deleted). Expected total about
  0.9 GB.
- Ledger: `reserve SIcal 2.97` (2026-12-12 10:12, before submission; jobs recorded as pending in the ledger, IDs below).

## Jobs (submitted 2026-12-12 about 10:13 EST with `bash pace/research/SIcal_submit.sh` from the checkout)

| Job | Name | Content | Resources | Limit | Deadline | Dependency |
|---|---|---|---|---|---|---|
| 7704430 | SIcal-A | smoke and gate, then RT seeds 41 to 46 | 1 GPU (L40S, H100 or H200) | 1:48:00 | 2026-12-16T13:48 | none |
| 7704431 | SIcal-B | smoke and gate, then R0 41, RL 41, R0 42, RL 42, R0 43, RL 43, R0 44 | 1 GPU (same) | 1:10:00 | 2026-12-16T13:10 | none |
| 7704432 | SIcal-report | probe check, metrics, report, checksums into `research/SIcal/analysis/` | CPU | 0:30:00 | none | afterany:7704430:7704431 |

Verified after submission (`scontrol show job`, `sacct --env-vars`): Nice=300; partitions and features as listed; WorkDir
the tagged checkout; WORKER=A and WORKER=B in the stored environments (set as `VAR=... sbatch --export=ALL`). Worst case
2.97 GPU-hours (cap 3.0). Nothing has been read from any run.

## Outcome (2026-12-12)

All three jobs completed: SIcal-A 7704430 (1:22:47, L40S), SIcal-B 7704431 (0:51:40, L40S), SIcal-report 7704432 (9 s,
CPU). Both smoke gates passed; all 13 runs usable; no crash, retry, time refusal or reloaded-adapter scoring. 2.24
GPU-hours actual (ledger). Verdict: "not certified" (RT seeds 41 and 45 fail SI2's rule). Results: `SIcal_results.md`;
the report, metrics and checksums are copied into `sical_analysis/`.
