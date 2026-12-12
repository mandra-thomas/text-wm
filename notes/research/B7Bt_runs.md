# B7Bt: run record

Design: [B7Bt_design.md](B7Bt_design.md). Probes: B2's file on ICE (`research/B2/probes/probes.jsonl`, SHA-256 in `B2_probes.sha256`).

| Job | What | Checkout and tag | Depends on | Limit | Ledger |
|---|---|---|---|---|---|
| 7702376 | stage A: learning-rate calibration and gate (H200) | `research/B7Bt/code` at `research-B7Bt-calib-frozen-2026-12-12` | none | 1:15 | 1.25 h |
| 7702507 | stage B: main runs (H200) | `research/B7Bt/code_b` at `research-B7Bt-main-frozen-2026-12-12` | afterok 7702376, and `calib/gate.json` passing; deadline 16 Dec 22:40 | 10:40 | 10.67 h |
| 7702508 | stage B: analysis (CPU) | `code_b` | afterany 7702507 | 1:00 | none |

All jobs were submitted on 2026-12-12 with nice 0. Stage B was frozen and submitted while calibration was running; only the calibration job's state was looked at.

## If something fails

- **Calibration gate fails (exit 1).** The main job becomes ineligible. Cancel 7702507 and 7702508, release 10.67 h in the ledger, and report "no stable learning rate found in the grid".
- **Calibration incomplete (exit 2).** Resubmit once, for infrastructure only: `sbatch -A coc -q coc-ice -p ice-gpu --nice=0 pace/research/B7Bt_calib.sbatch` from `code`. Then run `scontrol update jobid=7702507 dependency=afterok:<new id>`. If a rate is still missing afterwards, run the gate by hand with `--final` before the main job starts.
- **Main job dies.** Resubmit once, for infrastructure only and before any contrast is computed, from `code_b` with the same options; finished runs are skipped. It must fit the cap, counting hours used.
- **Analysis refuses (exit 3).** Training could still continue. It has queued itself for 16 Dec 19:30 (`JOB_FINAL`). For the report sooner, once no more training will follow: `FINAL=1 sbatch --export=ALL -A coc -q coc-ice pace/research/B7Bt_analysis.sbatch` from `code_b`.
