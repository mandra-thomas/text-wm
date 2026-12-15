# PB-ST run record

Times are cluster time (EST), 2026-12-15 unless stated.

| Job | What | Commit | State |
|---|---|---|---|
| 7760048 | calibration 1 (factored rendering, uncoupled player, neutral line only) | e7c84d6 | cancelled by me at 00:5x after 9 of 38 runs: the rendering did not reach competence |
| 7760291 | calibration 2 (atomic symbols; factored only as a long-training cell), same blinding | 91ae7fb | submitted |

## Calibration 1, what it read (competence only)

Stage-1 models at 4,000 steps in the factored rendering registered settled failures by about 0 to 1.4 nats (retries), and gave
open takes after a sighting 0.27 to 0.33 against an exact 0.80, at every size and rate that had finished. Validation-free
criterion, neutral line only. The rendering was changed to W6's atomic symbols; no gate existed yet, and none was loosened.

## Files cleared on the cluster

- **Cleared against the rule (my error).** When deploying calibration 2 I deleted `PB_ST/calib/` (the 9 finished runs of
  calibration 1: neutral-line scores and stage-1 weights), `exec/calib1/` and `dev/w/` (code checkouts) **without** first running
  the verified copy-off that the storage rule requires. Nothing outside `PB_ST/` was touched. The job log is kept
  (`logs/calib_7760048.out`), the readout above was printed before the deletion, and the runs can be regenerated from commit
  e7c84d6 (seeds 9001 and 9002). They are not used by any later stage.
