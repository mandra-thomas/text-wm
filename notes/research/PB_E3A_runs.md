# PB-E3A run record

Design: `notes/research/PB_E3A_design.md`. Confirming review: `notes/research/review_PB_E3A_2026-12-22.md`.

## Freeze

- Tag: `research-PB-E3A-frozen-2026-12-22` (annotated, pushed), on commit `d22f36713c0ce0efd8077bbac7672dfaf7345da1`
  (tree clean, HEAD equal to origin/research/PB-E3A at tagging).
- Execution checkout (ICE): `/storage/ice1/2/1/gmat3/research/PB_E3A/exec/research-PB-E3A-frozen-2026-12-22/`, cloned at
  the tag, clean, HEAD d22f367. The work tree (not `.git`) is made read-only (`chmod a-w`): the sbatch and the launcher
  write only under `research/PB_E3A/` outside the checkout (runs, logs, locks, preflight, `.cache`;
  `PYTHONDONTWRITEBYTECODE=1`). `git status` stays clean after the chmod.
- B2 code checkout: `/storage/ice1/2/1/gmat3/research/PB_E3A/b2code/`, clean, at `research-B2-design-frozen-2026-12-11`
  (611b4ea). B2 probe file hash matches `B2_probes.sha256` (39bb76e7...).
- CPU preflight: not a separate step; each job runs `pb_e3a_preflight.py` before any GPU run (design sections 7 and 9).

## Prediction order

The coarse-learner (CS) predictions for E3A's arms were on origin/research/PB-E3 before submission: commit 0fb9f62
(2026-12-22 04:20 +01:00, `notes/research/PB_E3CS_record.md`, "coarse predictions for E3A's arms before any E3A job").
The jobs were therefore submitted and released, not left held.

## Jobs (submitted 2026-12-22 via `PB_E3A_submit.sh <tag> --submit`, held, then `--release` after the reservation)

| job | Slurm ID | name | constraint | time limit | partition |
|---|---|---|---|---|---|
| 1 (anchor + seeds 3-6) | 7873831 | PB-E3A-runs-1 | gpu-h100 | 2:15:00 | ice-gpu |
| 2 (seeds 7-10) | 7873832 | PB-E3A-runs-2 | (gpu-h100\|gpu-h200) | 2:00:00 | ice-gpu |
| 3 (seeds 11-14) | 7873833 | PB-E3A-runs-3 | (gpu-h100\|gpu-h200) | 2:00:00 | ice-gpu |

Account `coc`, QOS `coc-ice`, 1 GPU, 6 CPUs, 64G each, `--no-requeue`. Logs:
`/storage/ice1/2/1/gmat3/research/PB_E3A/logs/PB-E3A-runs-<J>-<id>.out`.
State after release: all three PENDING, no hold. Release command used:
`bash <exec>/pace/research/PB_E3A_submit.sh research-PB-E3A-frozen-2026-12-22 --release 7873831 7873832 7873833`.

## Ledger

Row: `2026-12-22T04:22:40 reserve PB_E3A 5.200 "E3A main at research-PB-E3A-frozen-2026-12-22"` (made before
submission, so without `--jobs`; the job IDs are recorded here). Cap 6.0 GPU-h, headroom 0.8. The design's hard upper
bound if all three jobs ran to their limits is 6.25 GPU-h, 0.25 above the cap.
