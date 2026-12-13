# W8e: run record

Design: [W8e_design.md](W8e_design.md), frozen at `research-W8e-design-frozen-2026-12-12` (99c6d34). Scoping:
[W8e_scoping.md](W8e_scoping.md). Reviews saved verbatim: `review_W8e_method_2026-12-12.md` and
`review_W8e_implementation_2026-12-12.md` (of 1949d17), `review_W8e_confirm_2026-12-12.md` (of 8dfe80a). No W8c, W8d or W8e
planner outcome was read before the freeze.

**Approval:** approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation; no owner reply within the
window. Cap 3.0 GPU-hours from the uncommitted budget.

**Ledger:** 3.0 GPU-hours reserved for W8e on 2026-12-12 (one H200 × 3 h).

**ICE:** `/storage/ice1/2/1/gmat3/research/W8e`, with `code` a clean clone (from `W8e.bundle`) at the freeze tag.
Submitted on 2026-12-12 at about 19:15 EST with
`RUN_DIR=/storage/ice1/2/1/gmat3/research/W8e/run1 W8D_PREP=7711188 W8D_TRAIN=7711189 bash code/pace/research/W8e_submit.sh`
(account coc, QOS coc-ice, nice 300). W8d's prepare job 7711188 had completed (its `refs/refs_b2.json` exists), so the
only dependency is W8d's training job.

| Job | What | Depends on | Limit, deadline |
|---|---|---|---|
| 7711755 (W8e-gpu) | tests; 1B phase (gate, smoke, 12 models); 7B phase if the 1B gate passed (gate incl. W8d's training gate, smoke, models); analysis (one H200) | afterok 7711189 (W8d-train) | 3 h (no new model after 160 min); ends by Dec 16 17:00 |

**Fallback:** if the job ends before its analysis, `RUN_DIR=... sbatch --export=ALL -A coc -q coc-ice -p ice-cpu -t 0:30:00
code/pace/research/W8e_cpu.sbatch` (with `COMMIT=99c6d34970ade579b4f191894dfe424cc31f2dc0` if the checkout has moved).

## Deviation W8e-D1 and the 1B run (2026-12-13)

**Hold and cancellation.** The coordinator held job 7711755 at about 00:15 EST on 2026-12-13 after W8d's planner job
measured about 12 times the 1B time per 7B model; the owner chose (about 00:25 EST) to fund W8e's 1B phase only
(`W8e_deviations.md`, W8e-D1; re-tag `research-W8e-design-frozen-2026-12-13-r1`, d1e3045). Job 7711755 was cancelled
at 02:40:53 EST without having started (`sacct`: CANCELLED, elapsed 00:00:00, reason ReqNodeNotAvail while pending).

**Ledger.** The 3.0 GPU-hours reserved on 2026-12-12 were replaced by a reservation of 1.17 GPU-hours (one H200 ×
1 h 10 min) under W8e-D1. Used: 0.29 GPU-hours. Unused: 0.88 of the 1.17.

| Job | What | Submitted, started, ended (EST) | Limit | Outcome |
|---|---|---|---|---|
| 7711755 (W8e-gpu) | the frozen two-phase job (above) | submitted 2026-12-12 19:13; never started | 3 h | cancelled 2026-12-13 02:40:53 |
| 7717986 (W8e-gpu) | `PHASES=1B`, `STOP_MIN=55`, `--deadline` Dec 16 17:00, at d1e3045; tests, 1B gate, smoke, 12 1B models, analysis (one H200, node atl1-1-03-017-2-0) | 02:40:55; 04:21:51; 04:39:04 | 1 h 10 min | COMPLETED, 17 min 13 s wall time = 0.29 GPU-hours |

**What job 7717986 did.** Tests: 20 passed. 1B gate passed on every criterion (base, time, upstream, adapters 12 of 12
matching W8c's manifest, exposure from W8d's references at 9c6fb54, routing, smoke on P and PR seed 3). All 12 models
(P and PR, seeds 3 to 8) ran on 1,000 episodes each in 60 to 68 s, every scoring check (300 probes) and observation
competence check passing; no model dropped for episode identity. "7B phase not run: PHASES=1B (deviation W8e-D1)". The
analysis wrote `analysis/metrics.json` (SHA-256 86c5bfd6…) and `analysis/W8e_report.md` (73f62cca…). 1B PR seed 8 ran
and is excluded from the analysis by B2's dynamics check, as fixed in the design.

**Outputs.** ICE: `/storage/ice1/2/1/gmat3/research/W8e/run1/` and `logs/W8e-gpu_7717986.out`. Local verified archive:
`text-wm-runs-archive/research_2026-12/W8e/` (with `W8e.bundle`). Results: [W8e_results.md](W8e_results.md); review:
[review_W8e_results_2026-12-13.md](review_W8e_results_2026-12-13.md).

## Deviation W8e-D2 and the 7B run (2026-12-13)

**Decision.** After the 1B results had been read (W8e_results.md, fc4ae6f, committed 05:02:22 EST), W8e's measured 1B
pace (60 to 68 s per model) put the frozen 7B phase at about 3 GPU-hours at W8d's first-job 7B rate. The owner chose to
run it (`W8e_deviations.md`, W8e-D2, committed c170123 at 05:47:13 EST; the entry's approximate clock times, about 05:55
and 06:00, are later than the commit and the submission below). No code change; the job runs at the same tag
(`research-W8e-design-frozen-2026-12-13-r1`, d1e3045) with both phases. The 7B half of T1 was unknown when the decision
was taken.

**Ledger.** Reservation 3.75 GPU-hours (one H200 × 3 h 45 min) under W8e-D2. Used: 0.92. Unused: 2.83 of the 3.75
(release is the coordinator's ledger action). W8e total used: 1.21 GPU-hours (0.29 + 0.92). The design's approval cap
was 3.0 GPU-hours; W8e-D1 (1.17) and W8e-D2 (3.75) reserved 4.92 between them, by the owner's decisions.

| Job | What | Submitted, started, ended (EST) | Limit | Outcome |
|---|---|---|---|---|
| 7721154 (W8e-gpu) | both phases as frozen (`STOP_MIN=200`, `--deadline` Dec 16 17:00, at d1e3045): tests; 1B gate re-evaluated, 1B smoke and models skipped (done at the same commit); 7B gate, smoke, 12 7B models; analysis (one H200, node atl1-1-03-017-9-0) | 05:47:27; 10:31:05; 11:26:14 | 3 h 45 min | COMPLETED, 55 min 9 s wall time = 0.92 GPU-hours |

**What job 7721154 did.** Tests: 20 passed. The 1B gate (rewritten at 10:35:03) passed on every criterion; the smoke
criterion re-checked the smoke units finished by job 7717986 (W8e-D2 said the 1B smoke would be rerun; the frozen resume
rule skips units done at the same commit, so it was not). The 12 1B models were skipped. The 7B gate (10:39:59)
passed on every criterion: base at B7Bt's revision 7df9a825; W8d's training gate passing at 9c6fb54; all 12 7B adapters in
W8d's manifest and matching; exposure; routing; smoke on P and PR seed 3 (246 and 182 settled-query rows, scoring checks
passing). All 12 7B models (P seeds 3 to 8, then PR seeds 3 to 8) ran on 1,000 episodes each in 222 to 230 s (about
32,000 queries per model), every scoring check (300 probes) and observation-competence check passing; none dropped for
episode identity. The analysis wrote `analysis/metrics.json` (SHA-256 809e4ac2…) and `analysis/W8e_report.md`
(a1f40d8d…), overwriting job 7717986's 1B-only analysis on ICE; that analysis is kept in the local archive as
`run1/analysis_job7717986_1Bonly/` (86c5bfd6…, 73f62cca…, verified).

**Reproduction check.** Before any 7B number was read, the coordinator compared the rerun analysis with the 1B-only
analysis: all 12 1B per-model entries are identical (0 differing). Repeated for the results note, with the 1B per-size
aggregates, P-minus-PR contrasts, deployed bound and attribution also identical.

**Timing.** W8e's 7B models took about 3.5 times its 1B models (225 s against 60 to 68 s). W8d's 7B threshold units took
356 to 393 s in its resume job 7717985 (node atl1-1-03-017-16-0) and 1,119 to 1,224 s in its first job 7711190 (node
atl1-1-03-017-30-0), same commit and GPU type: the factor of about 12 behind W8e-D1 was at least partly job- or
node-specific. The cost decisions stand as made on the information then available.

**Outputs.** ICE: `/storage/ice1/2/1/gmat3/research/W8e/run1/` and `logs/W8e-gpu_7721154.out`. Local verified archive:
`text-wm-runs-archive/research_2026-12/W8e/`. Results: [W8e_results.md](W8e_results.md); review:
[review_W8e_results_7B_2026-12-13.md](review_W8e_results_7B_2026-12-13.md).
