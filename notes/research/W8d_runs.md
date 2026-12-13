# W8d: run record

Design: [W8d_design.md](W8d_design.md), frozen at `research-W8d-design-frozen-2026-12-12`. Reviews saved verbatim:
`review_W8d_method_2026-12-12.md`, `review_W8d_implementation_2026-12-12.md` (both of 980e6c0) and
`review_W8d_confirm_2026-12-12.md` (of b433846). Summary for the owner: [W8d_proposal_summary.md](W8d_proposal_summary.md).

## Before the freeze (no GPU job; no planner outcome read)

- 2026-12-12: costs taken from `sacct` (7702507, 7705320, 7703994) and run metadata (B7Bt's `run_meta.json`, W8c's
  per-unit `sec` fields only). W8c's 1B units for P and PR, seeds 3 to 8, both configurations, were checked to exist at
  5acfd27 from their `DONE` markers only (commit and episode count).
- 2026-12-12: the probe-level table of design section 5 computed from B7Bt's and B2's stored probe scores on the ICE
  login node (`scripts/research/W8d_probe_prelim.py`, a few seconds of reading).
- Tests: 20 passed locally (numpy/scipy, no torch). The prepare job reruns them on ICE with W8c's and W8's suites.
- Freeze: 2026-12-12, about 17:10 EST. W8c's analysis outputs exist on ICE but were not read by the author or reviewers.

## Approval and submission

**Approval:** approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation; no owner reply within the
window. The value-of-information units are kept.

**Ledger:** 4.92 GPU-hours reserved for W8d (cap 5.0) on 2026-12-12 at 18:38 (W8d-train 2 h 10 min and W8d-lm 2 h 45
min, one H200 each).

**ICE:** `/storage/ice1/2/1/gmat3/research/W8d`, with `code` a clean clone (from a git bundle, `W8d.bundle`) at
`research-W8d-design-frozen-2026-12-12` (9c6fb54) and `code_b7` a clean clone at `research-B7Bt-main-frozen-2026-12-12`
(b270e21). Submitted on 2026-12-12 at about 18:40 EST with
`RUN_DIR=/storage/ice1/2/1/gmat3/research/W8d/run1 bash code/pace/research/W8d_submit_chain.sh` (account coc, QOS
coc-ice, nice 300). All outputs go to `run1/`.

| Job | What | Depends on | Limit, deadline |
|---|---|---|---|
| 7711188 (W8d-prep) | tests; W8c's references for B2's episode sets at the W8d commit (CPU, 24 cores) | none | 2 h |
| 7711189 (W8d-train) | 12 OLMo 2 7B runs (LR9, P and PR, seeds 3 to 8) with B7Bt's recipe, adapters kept; training gate (one H200) | none | 2 h 10 min; ends by Dec 16 14:00 |
| 7711190 (W8d-lm) | training gate check, smoke, W8c's gate, planner units, analysis (one H200) | afterok 7711188 and 7711189 | 2 h 45 min (no new unit after 145 min); ends by Dec 16 17:00 |

When `run1/train_gate.json` passes, the coordinator copies off the twelve adapters with `adapter_sha256.txt`,
`provenance_sha256.txt` and `train_gate.json` the same day. W8d deletes nothing.

**Training pace observed (2026-12-12, from the job log and run metadata only).** The first two runs (P and PR seed 3)
took 14.0 and 14.3 minutes from start to end, against B7Bt's 8.5: training (437 and 422 s) and probe scoring (80 s) match
B7Bt, but loading the 7B base took about 4.5 minutes per run (B7Bt: well under a minute on the same node type); the third
run's load took about 1.5 minutes. At 11.5 minutes per run the time guard (no run after 112 minutes) admits 10 runs
(seeds 3 to 7, enough for the training gate's 5 seeds); at 14 minutes it admits 9 (seeds 3 to 6 and P seed 7: 4 complete
seeds, below the gate's 5). Reported to the coordinator; no change made to the frozen job.


## Job records (from `sacct`, job logs and unit metadata)

| Job | What | Node | Submitted | Started | Ended | Elapsed (limit) | State |
|---|---|---|---|---|---|---|---|
| 7711188 (W8d-prep, CPU) | tests; W8c's references for B2's episode sets | atl1-1-03-007-20-2 | 12-12 18:39:04 | 12-12 18:39:10 | 12-12 18:42:49 | 0:03:39 (2:00:00) | COMPLETED |
| 7711189 (W8d-train, H200) | 12 OLMo 2 7B runs; training gate | atl1-1-03-017-9-0 | 12-12 18:39:04 | 12-12 18:39:10 | 12-12 20:39:18 | 2:00:08 (2:10:00) | COMPLETED |
| 7711190 (W8d-lm, H200) | smoke, gates, 7 of 12 threshold units; stopped at the 145-minute guard | atl1-1-03-017-30-0 | 12-12 18:39:04 | 12-12 22:30:17 | 12-13 00:57:59 | 2:27:42 (2:45:00) | COMPLETED |
| 7717985 (W8d-lm resume, H200, W8d-D1) | smoke and gates rerun; 5 threshold units and 6 P value-of-information units; analysis | atl1-1-03-017-16-0 | 12-13 02:40:54 | 12-13 09:03:47 | 12-13 10:37:24 | 1:33:37 (5:15:00) | COMPLETED |

All times EST. **GPU use: 6.02 GPU-hours** (2.00 training, 2.46 first planner job, 1.56 resume), against W8d's cap of
9.75 after the owner's decision behind W8d-D1 (coordinator's log). The resume's 5.25 GPU-hour reservation was used for
1.56; the release of the unused remainder is the coordinator's ledger action. (`sacct` shows the first chain submitted at
18:39:04; the approval recorded above as 18:40 was given at about that time.)

**Training (7711189).** All 12 runs finished inside the time guard (the pace concern recorded above did not bite). Training
gate passed: 6 of 6 seeds with both arms finished, on the recipe, stable (largest loss from step 60 on 0.063 to 0.089),
valid and competent (sighting 0.67 to 0.83); every run reproduces B7Bt's stored probe scores exactly (largest absolute
difference 0.0 over 9,360 scores). The coordinator copied the run folders and adapters off ICE on 12-12 at 20:51
(1,017 of 1,017 files identical; adapters match `adapter_sha256.txt` 12 of 12).

**First planner job (7711190).** Smoke and both gates passed after 9 minutes. Threshold units took 1,119 to 1,224 s each
(design: 304 to 392 s). At the 145-minute stop, seeds 3 to 5 (P and PR) and P seed 6 had finished; PR seed 6, P and PR
seeds 7 and 8, and all six P value-of-information units were marked not run (stop time). Its partial analysis was kept
as `run1/analysis_7711190/` (W8d-D1 had expected it to be overwritten; the resume wrote its own analysis beside it). The
coordinator reports it has not been opened, and it was not opened for the results note.

**Deviation W8d-D1 and the resume (7717985).** Owner's decision at about 00:25 EST on 12-13, taken while 7711190 was
still running, on its projected outcome (it reached its stop about 30 minutes later); deviation committed
(4fa18fa) before the resume was submitted. Same run folder and commit (9c6fb54), `RESUME=1`, limit 5 h 15 min,
`STOP_MIN=272`, `--deadline` Dec 16 17:00. The resume reran the smoke and both gates (passed after 7 minutes), skipped
the 7 finished units, and ran the rest: threshold units 356 to 393 s each, value-of-information units 538 to 544 s each.
Every unit passed its scoring check. 18 of 18 planned units have `DONE` at 9c6fb54; no unit is missing.

**Timing finding.** The same commit, software versions, batch size and GPU type ran the threshold units about three
times faster on the resume's node than in 7711190, with about the same number of scored queries per unit. The "factor of
about 12" over the 1B rate behind W8d-D1 (and W8e-D1's cost decision) was therefore at least partly specific to that job
or node, not inherent to the 7B planner. The cost decisions stand as made on the information then available.

**Analysis.** Written by 7717985 at 10:37:24 to `run1/analysis/` (identical to `run1/analysis_7717985/`); copied unchanged
to [W8d_analysis/](W8d_analysis/) and verified against its `SHA256SUMS`. Results: [W8d_results.md](W8d_results.md).

**Archive.** The training outputs and adapters were copied off on 12-12 (above). The planner units, the three analysis
folders, `gate.json`, the smoke and both planner logs followed on 12-13: `VERIFY_W8d_2026-12-13_1040.txt` records 1,225
of 1,225 files identical to ICE by SHA-256 at 10:49 EST (manifest `MANIFEST_W8d_2026-12-13_1040.sha256`). The archived
`analysis/metrics.json` and `W8d_report.md` match the copies in `W8d_analysis/`.

**Analysis issue found after the results were read (reported, code not changed).** For the two first-action take-share
secondaries (overall, and in the stratum of prefixes with a look that found nothing), `wf/research/w8d/analysis.py`
applies `MARGIN = 2.0`, which is in points of expected success, to a share stored as a fraction between 0 and 1. These
two automatic readings can therefore only be "difference" or "no difference". The design's "same margin" for a share is 2
percentage points; read that way, both are *not determined*. The results note gives both readings and labels the
automatic one a units artefact. No other reading is affected, and the primary tests are not.
