# PB-ST run record

Times are cluster time (EST), 2026-12-15 unless stated.

| Job | What | Commit | State |
|---|---|---|---|
| 7760048 | calibration 1 (factored rendering, uncoupled player, neutral line only) | e7c84d6 | cancelled by me at 00:5x after 9 of 38 runs: the rendering did not reach competence |
| 7760291 | calibration 2 (atomic symbols; factored only as a long-training cell), same blinding | 91ae7fb | finished 34/34; readout archived as `research_2026-12/PB_ST/calib_readout.json` |
| 7873905 | calibration 3 (stage-2 recipe ladder R1-R3, design 9.1; stage-1, uncoupled and replay runs, neutral line only, competence only), seeds 9001-9008, 56 runs; exec checkout `exec/research-PB-ST-calib3-2026-12-22` | c1b1230 (tag `research-PB-ST-calib3-2026-12-22`) | finished 2026-12-21 23:50 EST, 56/56 done, 0 failed, 13 min 51 s; rung R1 (80,000 episodes, 2,000 steps), stop false; 8 of 8 seeds pass on every rung; copied off and verified 2026-12-22; repo copy `notes/research/PB_ST_calib3/` |
| 7874027 | planted rerun (design 8.0: 15 learners x noise 1/1.5/2 x 32/48/64 seeds x 20 replicates; b and seed count; planted competence), NumPy only, no study data; output `dev/planted2/` | cc32840 (tag `research-PB-ST-dev-2026-12-22`) | finished 2026-12-22, 12 min 31 s, complete (32/48/64); b = 0.15 (HL stays primary), seed count 32 (power reached at noise 1); summaries in `notes/research/PB_ST_planted/` (design 8.2 to 8.6) |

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

## Calibration 3, what it read (competence only)

Job 7873905, 2026-12-21 23:36 to 23:50 EST, seeds 9001 to 9008, neutral line only (no goal line was saved). Rule of
design 9.1: the first rung with at least 7 of 8 seeds whose stage-1 model and uncoupled run both meet the competence
rule (KL at most half the constant's 0.168, retries lowered by at least 2 nats). Result: 8 of 8 on R1, R2 and R3, so
**R1** (80,000 episodes, 2,000 steps). Per seed (stage-1 KL / retries; R1 uncoupled KL / retries; R1 replay KL /
retries, nats): 9001 0.010/6.66, 0.019/7.01, 0.029/7.66; 9002 0.010/6.68, 0.020/6.59, 0.038/7.31; 9003 0.010/6.58,
0.016/6.55, 0.030/7.22; 9004 0.009/6.32, 0.011/6.60, 0.026/7.45; 9005 0.006/6.62, 0.015/6.82, 0.032/7.52; 9006
0.008/6.55, 0.019/6.55, 0.024/7.44; 9007 0.007/6.45, 0.018/6.45, 0.030/7.22; 9008 0.009/6.58, 0.018/6.58, 0.029/7.51.
Locked and carried registration are in the design's table (9.1) and in `notes/research/PB_ST_calib3/readout.json`.
Times (wall, 24 workers): stage-1 262 to 263 s, R1 142 to 173 s, R2 142 to 157 s, R3 75 to 90 s; data at 80,000
episodes 102 to 106 s (coupled, replay) and 57 to 66 s (uncoupled, informative world), tester trajectories 6 to 8 s.
