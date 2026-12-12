# DR2: run record

Design: [DR2_design.md](DR2_design.md), frozen at the annotated tag `research-DR2-design-frozen-2026-12-12` (commit
138f6b6). Reviews: `review_DR2_method_2026-12-12.md`, `review_DR2_implementation_2026-12-12.md` and their
confirming reviews (appended verbatim to each).

ICE layout: `/storage/ice1/2/1/gmat3/research/DR2/`
- `code/`: a clean clone at the freeze tag;
- `probes/`: `probes.jsonl` (main, probe seed 2029), `probes_calib.jsonl` (seed 2030), `DR2_refs.json`;
- `smoke/`, `calib/`, `gate_calib.json`;
- `runs/A/seed<s>/` (the shared starts), `runs/B/<arm>/seed<s>/` (the arms), `runs/F/<arm>/seed<s>/` (the from-base
  anchor);
- `gate_competence.json`, `analysis/` (report, metrics, SHA256SUMS);
- `logs/`, `JOBS`, `COMMIT`.

## Before the freeze (no DR2 model of any coupled arm was trained)

| Job | What |
|---|---|
| 7703895 | main probe file and exact references (CPU) |
| 7703898 | calibration probe file (CPU) |
| 7703922 | test suites, and a CPU dry run of the two-stage runner on 45 probes (stage A, then rp1 and r0_LR9 from it) |
| 7704109 | test suites at the revised code (48 passed), and a CPU dry run of stage A, stage B's start check (224 of 224 LoRA tensors float32 and equal to the file) and the from-base stage |
| 7704222 | test suites at the freeze commit 138f6b6: 49 passed |

## Submission

`bash pace/research/DR2_submit.sh`, run once from the ICE checkout at the freeze tag, after reserving 11.83 GPU-hours
in the ledger.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7704251 | DR2-calib: smoke and smoke gate; calibration starts and r0 runs; calibration gate (1 GPU) | none | 3:20, deadline 16 Dec 05:00 |
| 7704252 | DR2-main: 8 seeds × (start + 6 arms), competence gate after 2 seeds, then the from-base anchor (1 GPU) | afterok calibration, and the gate file | 8:30, deadline 16 Dec 19:30 |
| 7704253 | DR2-analysis (CPU) | afterany main | 1:00 |

## If something fails

**First rule: no goal effect or contrast is computed while training could still continue, and no training follows once
one has been.** Do not open score files. Do not move the ICE checkout from the tag.

- **Smoke gate fails.** The calibration job ends as failed and the main job is cancelled. Never retried.
- **Calibration verdict "calibration failed" or "calibration failed (stage A)".** Never retried. The main job exits
  without work; the analysis reports the stop. Release the unused reservation.
- **Calibration "incomplete", a time-out, a crash, or a node failure** (no `gate_calib.json`; perhaps
  `calib/gate_C1.json.incomplete` or `gate_calib.json.incomplete`). One resubmission of the calibration job, which
  skips finished runs, and the main job must be resubmitted after it with `--dependency=afterok:<new calibration id>`.
  The cap leaves almost nothing beyond the two limits (3:20 + 8:30 = 11.83 of 12), so the two resubmitted limits
  together must fit 12 GPU-hours minus the GPU time already used. Cut the main limit first, to 7:40 at the most
  (dropping the anchor, which runs last); that leaves about one hour for the unfinished calibration runs. If even that
  does not fit, ask the coordinator.
- **Main competence gate "competence failed".** Never retried; the analysis runs and prints estimates without readings.
- **Main job infrastructure failure** (node failure; a crash the in-place retry did not fix; "incomplete" gate). One
  resubmission, with limit = 12 GPU-hours minus the GPU time used from `sacct`, rounded down to 10 minutes; none if
  under 1:00. A time-limit kill is not an infrastructure failure.
- **Before any resubmission:** `scancel` any queued `DR2-final` job, remove `JOB_FINAL`, reserve the extra hours in the
  ledger. Afterwards, submit a fresh analysis job with `--dependency=afterany:<new id>`:
  `sbatch -A coc -q coc-ice --nice=300 -J DR2-analysis -o /storage/ice1/2/1/gmat3/research/DR2/logs/analysis_%j.out --dependency=afterany:<id> pace/research/DR2_analysis.sbatch`.
- **The analysis refuses (exit 3).** It has queued itself for 16 December 19:45. Once no training can follow, run it at
  once: `FINAL=1 sbatch --export=ALL -A coc -q coc-ice -o .../logs/final_%j.out pace/research/DR2_analysis.sbatch`.
- **The analysis exits 4.** The provenance check removed every finished run: the checkout or `COMMIT` is wrong, not the
  runs. Nothing was written. Fix the checkout, then run with `FINAL=1`.
- **After a logged re-tag**, append the new commit to `/storage/ice1/2/1/gmat3/research/DR2/COMMIT`.

**Adapters.** The 8 stage-A and 48 stage-B adapters (bfloat16, about 48 MB each) are kept for the coordinator's copy and
for W8c. Smoke, calibration and anchor adapters are deleted by the jobs.

## Status

- 2026-12-12 ~10:20 EST: submitted from `/storage/ice1/2/1/gmat3/research/DR2/code`, a clean clone at
  `research-DR2-design-frozen-2026-12-12` (138f6b6), by `bash pace/research/DR2_submit.sh`; `COMMIT` holds 138f6b6.
  The submit script's checks passed (clean tree at the tag; hashes of the main probes, the references and the
  calibration probes). Nice 300.
- Ledger: 11.83 GPU-hours reserved for DR2 against jobs 7704251 and 7704252 (cap 12).
- Jobs: DR2-calib 7704251 (pending), DR2-main 7704252 (pending, afterok on calibration), DR2-analysis 7704253 (pending,
  afterany on main).

## Outcome

- 2026-12-12 11:43 EST: DR2-calib 7704251 COMPLETED (1:49:09 on one L40S). Smoke gate passed. Calibration verdict
  "calibration failed (stage A)" (`gate_calib.json`, identical to `calib/gate_C1.json`): 4 of 6 stage-A starts
  competent, 3 of 6 seeds jointly competent under C1; at least 5 of 6 were needed. C2 not run, by the rule. Calibration
  adapters deleted by the job.
- 11:43:59: DR2-main 7704252 exited after 1 s without work ("calibration gate absent or not passing: no work done").
- 11:44:30: DR2-analysis 7704253 wrote the report with no readings (0 of 48 stage-B runs).
- Not retried (a failed calibration is never retried). GPU use 1.82 GPU-hours; the rest of the reservation released.
- Results: [DR2_results.md](DR2_results.md).
