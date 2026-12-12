# DR: run record

Design: [DR_design.md](DR_design.md), frozen at the annotated tag `research-DR-design-frozen-2026-12-12` (commit
9287e18). Review: [review_DR_method_code_2026-12-12.md](review_DR_method_code_2026-12-12.md) and the confirming
review [review_DR_confirming_2026-12-12.md](review_DR_confirming_2026-12-12.md).

ICE layout: `/storage/ice1/2/1/gmat3/research/DR/`
- `code/`: a clean clone at the freeze tag;
- `probes/probes.jsonl`: B2's probe file, copied from `research/B2/probes/` (SHA-256 39bb76e7…, checked by the submit
  script);
- `refs/DR_refs.json`: the exact references, unpacked from the committed `DR_refs.json.gz` and checked against
  `DR_refs.sha256`;
- `runs/<arm>/seed<s>/`: OLMo runs; `smoke/`, `gate_competence.json`;
- `w6/runs/n20000_s2000_lr0.001_w6pre/<arm>/seed<s>/`: scratch-platform runs; `w6/gate.json`;
- `analysis/` (OLMo report and metrics, SHA256SUMS) and `w6/analysis/` (scratch platform);
- `logs/`, `JOBS` (job ids as they were obtained).

## Before the freeze (no model of any DR arm's coupling was read)

| Job | What | Result |
|---|---|---|
| 7702436 | W6-platform sizing from random weights (cancelled: run-directory collision, a code bug fixed in bfaf9fc) | none read |
| 7702478 | W6-platform sizing from random weights, uncoupled arm r0 only, competence only | not competent at any budget (section 7 of the design) |
| 7702541 | training-set statistics of every arm and seed 0 to 7 (no model) | `DR_datastats.json` |
| 7702575 | W6-platform sizing from W6's goal-free stage-1 models, r0 only, seeds 58 and 59, competence only | competent; configuration fixed in `DR_w6_config.txt` |
| 7702611 | the test suite in the training environment, and a CPU dry run of the OLMo runner on 35 probes | 30 passed; dry run completed (105 rows) |
| 7702783, 7702868 | the test suite at ee553ae+ and 785c407 | 36 and 38 passed |
| 7702880 | the test suite at the freeze commit 9287e18 | 38 passed |

## Submission

`bash pace/research/DR_submit.sh`, run once from the ICE checkout at the freeze tag. Ledger reservation first:
5.67 GPU-hours (the GPU job's time limit) of a 6.0 cap.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7702897 | DR-gpu: smoke → smoke gate → seeds 0 and 1 → competence gate → seeds 2 to 7 (1 GPU; L40S, A100, H100 or H200) | none | 5:40, deadline 16 Dec 17:40 |
| 7702898 | DR-w6: scratch platform, seeds 0 and 1 → competence gate → seeds 2 to 29 (24 CPU cores) | none | 8:00 |
| 7702899 | DR-analysis: scratch-platform analysis, then the OLMo analysis and report (CPU) | afterany on both | 1:00 |

## If something fails

**First rule: no goal effect or contrast of either platform is computed while OLMo training could still continue, and no
training follows once one has been.** Do not open score files. Do not move the ICE checkout from the tag.

- **The smoke gate fails** (`smoke/gate_smoke.json` with `"pass": false`): never retried. The job exits without work;
  the analysis then reports that nothing ran. Release the unused reservation.
- **The competence gate fails** ("competence failed" in `gate_competence.json`): never retried. The study stops; the
  analysis runs at once and prints estimates without readings. Release the unused reservation.
- **The GPU job fails for infrastructure** (node failure; a crash the in-place retry did not fix; "three failed runs"
  with an infrastructure cause; an "incomplete" competence gate, which writes `gate_competence.json.incomplete` and no
  verdict): one resubmission, with time limit = 6 GPU-hours minus the first job's elapsed GPU time from `sacct`, rounded
  down to 10 minutes, and none if that is under 1:10. Finished runs are skipped:
  `sbatch -A coc -q coc-ice --nice=300 -p ice-gpu -t <limit> --deadline=2026-12-16T12:00:00+<limit> -J DR-gpu -o /storage/ice1/2/1/gmat3/research/DR/logs/gpu_%j.out pace/research/DR_gpu.sbatch`
  (from the checkout; the deadline is 16 December 12:00 plus the limit). Reserve the extra hours in the ledger first.
  Then submit a fresh analysis job after it, so the report follows without waiting for 16 December:
  `sbatch -A coc -q coc-ice --nice=300 -J DR-analysis -o /storage/ice1/2/1/gmat3/research/DR/logs/analysis_%j.out --dependency=afterany:<new id> pace/research/DR_analysis.sbatch`
  (the earlier analysis job will have refused and queued a final run for 16 December 19:30; whichever comes first writes
  the report, and the other exits on finding it).
- **The GPU job hits its time limit**: not an infrastructure failure. The seeds that finished are analysed.
- **The analysis refuses (exit 3)**: it has queued itself for 16 December 19:30. If the GPU job has ended and no
  resubmission is permitted, run it at once:
  `FINAL=1 sbatch --export=ALL -A coc -q coc-ice -o /storage/ice1/2/1/gmat3/research/DR/logs/final_%j.out pace/research/DR_analysis.sbatch`.
- **The W6 job fails for infrastructure** (node failure, time limit, or an "incomplete" gate): resubmit it once, no GPU
  cost; finished runs are skipped:
  `sbatch -A coc -q coc-ice --nice=300 -p ice-cpu -t 8:00:00 -J DR-w6 -o /storage/ice1/2/1/gmat3/research/DR/logs/w6_%j.out pace/research/DR_w6.sbatch`.
  A scratch-platform competence failure ("competence failed" in `w6/gate.json`) is never retried.
- **The analysis exits 4**: the provenance check removed every finished run, which means the checkout or `COMMIT` is
  wrong, not the runs. Nothing was written. Fix the checkout (back to the freeze tag) and rerun with `FINAL=1`.
- **Provenance after a logged re-tag**: append the new commit to `/storage/ice1/2/1/gmat3/research/DR/COMMIT`.

## Status

- 2026-12-12 ~06:20 EST: submitted from `/storage/ice1/2/1/gmat3/research/DR/code`, a clean clone at
  `research-DR-design-frozen-2026-12-12` (9287e18), by `bash pace/research/DR_submit.sh`; `COMMIT` holds 9287e18. The
  submit script's checks passed (clean tree at the tag, B2's probe hash, the reference hash, the 30 W6 starting-model
  hashes). Nice 300 (confirmed by the coordinator).
- Ledger: 5.67 GPU-hours reserved for DR against job 7702897 (cap 6.0, headroom 0.33).
- Jobs: DR-gpu 7702897 (pending), DR-w6 7702898 (pending), DR-analysis 7702899 (pending, afterany on both).

## Outcome (2026-12-12)

- 7702897 DR-gpu: COMPLETED 05:42 to 06:54 on one L40S (1 h 12 min, about 1.2 GPU-hours). Smoke gate passed. Competence
  gate after seeds 0 and 1: **competence failed** (learned the dynamics: rm1 1/2, rmh 0/2, r0 0/2, rph 2/2, rp1 1/2), so
  training stopped as designed; 10 of 40 runs exist. Not resubmitted (a scientific gate).
- 7702898 DR-w6: COMPLETED 05:42 to 06:10; the log shows the tag, commit 9287e18 and "20000 episodes, 2000 steps,
  learning rate 0.001, start w6pre". Competence gate passed; 150 of 150 runs.
- 7702899 DR-analysis: COMPLETED 06:54 (13 s). It ran because the gate had stopped the OLMo study. It wrote the scratch
  platform's report (`w6/analysis/`) first, then the OLMo report (`analysis/`, which prints the cross-platform section).
  No deviation from the design; nothing outside the plan.
- 7703352 (post hoc, CPU, no training): `DR_posthoc_competence.py`, output `DR_posthoc_competence.json`.
- Ledger: the coordinator recorded actual use (1.19 GPU-hours) and reduced the cap to 1.2. A duplicate release of 4.47
  that DR made at 07:05 was offset by a correcting entry at 07:06; DR's ledger line is back to reserved 1.19, actual 1.19.
- Scratch: 375 MB on ICE.

Results: [DR_results.md](DR_results.md).
