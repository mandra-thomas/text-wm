# PB-IL3 run notes

Tag `research-PB-IL3-frozen-2026-12-16`, commit `1991c51` (tag unchanged). Six shards, seeds 0–23, 860/860 runs
complete, 0 failures. Raw score files are archived off-cluster (verified 3,770/3,770 by SHA-256 against ICE);
checksums for all six shards are in `PB_IL3_main_SHA256SUMS` (2,740 files). Frozen analysis outputs live in
`notes/research/PB_IL3_analysis/main/` (`metrics.json`, `population.json`, `report.md`, `SHA256SUMS`).

| Job | Shard | Result |
|---|---|---|
| 7783231 | 0 | completed; `DONE_shard0of6` (146 runs) |
| 7783233 | 2 | completed; `DONE_shard2of6` (142 runs) |
| 7783234 | 3 | completed; `DONE_shard3of6` (142 runs) |
| 7783235 | 4 | completed; `DONE_shard4of6` (142 runs) |
| 7783236 | 5 | completed; `DONE_shard5of6` (142 runs) |
| 7783232 | 1 | out of memory at 02:01 EST, 2 h 47 min; 138/146 `DONE` files; no shard marker |
| 7789589 | 1 resume | wall timeout at 06:53 EST (1 h 05 min, `--mem=128G`, peak RSS 21.5 GB, no OOM); 138/146 kept |
| 7798424 | 1 resume (post-outage) | completed at 22:21 EST, 1 h 16 min, exit `0:0`; 146/146 `DONE`, 0 failed; `DONE_shard1of6` |

## Deviations logged
- Initial six shards used `-t 7:00:00` instead of the design's 8 hours to fit under the 2026-12-16 07:00 EST outage deadline.
- Shard-1 resumes (`7789589`, `7798424`) requested `--mem=128G` instead of `96G` after `7783232` OOM'd.
- Post-outage resume `7798424` ran from the same clean frozen checkout (`1991c51`, verified clean and exact tag) via an external wrapper that set `STOP_AT` to 10 minutes before the job's own 3-hour end (instead of the past 2026-12-16 06:50 EST outage cap in `PB_IL3_env.sh`).

## Frozen analysis verdict
Run from tag `research-PB-IL3-frozen-2026-12-16` (`scripts/research/IL3_analysis.py --runs main/runs --population notes/research/PB_IL3_analysis/population_hub.json --dest main/analysis`):
- Competence gates (same-information collector): `accumulated` (0.94 / 0.98) and `bigger_model` (0.97 / 0.90) **pass**; `hub` (0.88 / 0.90), `no_rehearsal` (0.62 / 0.01), and all other arms **fail**.
- Primary contrasts P1–P4 (Holm over four): **all four are not interpretable** (`gate = FAIL` because the `hub` and `no_rehearsal` competence gates failed). Exploratory tables (including the competence-passing `accumulated` and `bigger_model` arms) are recorded in `notes/research/PB_IL3_analysis/main/report.md` and `metrics.json`.
