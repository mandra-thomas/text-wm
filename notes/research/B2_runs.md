# B2: run record

Design: [B2_design.md](B2_design.md), frozen at the annotated tag `research-B2-design-frozen-2026-12-11`. ICE checkout: `/storage/ice1/2/1/gmat3/research/B2/code`, cloned from a git bundle at that tag. Probe file: `/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl` (6,240 probes, SHA-256 in `B2_probes.sha256`; built on the laptop and rebuilt on ICE with the same hash, CPU job 7688850).

## CPU checks before the freeze (no GPU, no model)

| Job | What | Result |
|---|---|---|
| 7688850 | tests, probe rebuild, exposure counts for seeds 3 to 8 | 20 tests passed; hash identical; `B2_exposure.json` |
| 7689112 | exposure counts for B's seeds 0 to 2 (for the addendum) | `B_exposure_seeds012.json` |

## Submission

`bash pace/research/B2_submit_chain.sh`, run once from the ICE checkout. Job ids are written to `/storage/ice1/2/1/gmat3/research/B2/JOBS` as they are obtained.

Submitted 2026-12-11 at the freeze tag (commit 611b4ea), nice 0. Ledger reservation 15.42 GPU-hours of a 17.5 cap. GPU jobs may land on an L40S, A100, H100 or H200.

| Job | What | Depends on | Limit |
|---|---|---|---|
| 7689232 | smoke and its gate (GPU) | none | 0:30 |
| 7689233 | stage 1, seeds 3 to 5, then their PRm runs (GPU) | afterok 7689232, and the smoke gate file | 4:10 |
| 7689234 | stage 1, seeds 6 to 8, then their PRm runs (GPU) | afterok 7689232, and the smoke gate file | 4:10 |
| 7689235 | screening gate, competence only (CPU) | afterany 7689233 and 7689234 | 0:30 |
| 7689236 | stage 2, seeds 9 to 14 (GPU) | afterok 7689235, and the gate file | 6:35 |
| 7689237 | analysis and report (CPU) | afterany 7689236 | 1:00 |

## If something fails

**First rule: no contrast may be computed while training could still continue, and no training may follow once one has been.** Do not open score files. Do not move the ICE checkout from the tag: an unfinished run refuses a different commit.

- **The smoke fails.** Slurm cancels stage 1 and 2; the gate reports "incomplete"; nothing is analysed. If the cause is infrastructure, resubmit the whole chain once: check that no B2 job is queued, move `JOBS`, `JOB_FINAL`, `gate_expand.json` and `smoke/` aside, and run the submit script again. If the smoke *gate* failed on a criterion, do not resubmit; read `smoke/gate_smoke.json`.
- **A stage-1 job dies, or the gate says "incomplete".** Once, and only for infrastructure: resubmit what is missing. Finished runs are skipped.
  `STAGE=1 SEEDS="3 4 5" sbatch --export=ALL -A coc -q coc-ice -p ice-gpu -t 4:10:00 --deadline=2026-12-16T16:10:00 -J B2-s1a -o <logs>/s1a_%j.out pace/research/B2_runs.sbatch`
  (the other job has seeds 6 7 8). Then resubmit the gate, stage 2 and the analysis with the commands in the submit script, and their dependencies.
- **The gate says "competence failed".** Never resubmit. The report is written from the runs that exist, without readings.
- **Stage 2 dies.** Once, and only for infrastructure: `STAGE=2 sbatch` as in the submit script, then the analysis again. It must fit the cap, counting hours used.
- **The analysis refuses (exit 3).** Training could still continue. It has queued itself for 16 December 19:30. To have the report sooner, once it is decided that no more training will follow: `FINAL=1 sbatch --export=ALL -A coc -q coc-ice -o <logs>/final_%j.out pace/research/B2_analysis.sbatch`.
- **Unused reservation.** If stage 2 never runs, release its 6.6 GPU-hours in the ledger.

## Workstream B's 7B runs: how to analyse them

Jobs 7687623 (seed 0) and 7688327 (seed 1); B's frozen scripts, unchanged; CPU, a few minutes. From a checkout of this branch:

    PY=/storage/ice1/2/1/gmat3/envs/train/bin/python bash pace/research/B_post7b.sh /storage/ice1/2/1/gmat3/research/B

or, after the runs are copied to the archive, on the laptop with `PY` set to the absolute path of `text-wm-pilot/.venv/bin/python` and the archived `B` folder as the argument. Output: `analysis_7b/` in that folder (metrics, post-processing, `B_7b_tables.md`, checksums). It needs B's 1B score files beside the 7B ones, and prints "missing" for any run that did not finish. **Descriptive only**: two seeds at most, LR9 only, so no test and no "difference" or "no difference". Read the settled rows with `B_addendum_2026-12-11.md`.

## Outcome (2026-12-11)

Smoke 7689232 (7 min, H100 or H200), stage 1 7689233 and 7689234 (1 h 33 min and 1 h 30 min), gate 7689235 (pass), stage 2 7689236 (2 h 25 min), and analysis 7689237 (14:21, all 96 main runs finished, so it did not refuse) all COMPLETED. 108 runs, no retry, no unusable run. About 5.6 GPU-hours. Results: [B2_results.md](B2_results.md); the automatic report and checksums are in [B2_analysis/](B2_analysis/), and the metrics are on ICE in `research/B2/analysis/`. B's 7B analysis: CPU job 7702280, written up in `B_runs.md` on `research/B-house`.
