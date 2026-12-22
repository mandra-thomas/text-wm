# PB-OB2 smoke 3: run record

Design: `notes/research/PB_OB2_smoke3_design.md`. Frozen at the annotated tag
`research-PB-OB2-smoke3-frozen-2026-12-22` (commit 8b93579410761a7faba48870e7d4fa5558d55964). This record is on the
branch only, not in the tag.

| Date (EST) | Job | What | Commit | Notes |
|---|---|---|---|---|
| 2026-12-22 | 7873604 | `pace/research/PB_OB2_smoke3.sbatch`, job name PB-OB2-smoke3, `-p ice-gpu`, `--constraint="(gpu-h100\|gpu-h200)"`, `--time=04:05:00`, no `--deadline` | 8b93579 | PENDING at submission. GPU ledger: 4.1 GPU-h reserved for PB_OB2 before submission (note "smoke3 at research-PB-OB2-smoke3-frozen-2026-12-22"). |

**Execution checkout.** `/storage/ice1/2/1/gmat3/research/PB_OB2/exec/research-PB-OB2-smoke3-frozen-2026-12-22/`, a
fresh `git clone` checked out at the tag, clean, made read-only (`chmod -R a-w`). The development practice SHA file the
job requires, `$R/dev/data/practice.sha`, exists (written 2026-12-15).

**Log.** Because the checkout is read-only, the job's output is written with
`--output=/storage/ice1/2/1/gmat3/research/PB_OB2/logs/smoke3_%j.out` (an addition on the sbatch command line; the
script sets no output path). Run folder: `$R/smoke3/8b9357941076/`.
