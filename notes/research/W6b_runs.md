# W6b run record

Design: [W6b_design.md](W6b_design.md), frozen at `research-W6b-design-frozen-2026-12-12` (9210f9a). Review:
[review_W6b_2026-12-12.md](review_W6b_2026-12-12.md) (review and confirming pass, verbatim).

**Before the freeze.**
- Sizing pilot 7692911, 2026-12-11. It trained only the same-information player, on seeds 900 to 903, and was read only
  with no object named. Its outputs are in `/storage/ice1/2/1/gmat3/research/W6/b/pilot/`.
- Tests on ICE CPU: 7692918, 7692940, 7702352 and 7702361. The final run, at 9210f9a, passed every W6b test and the
  affected W6 tests.

**Submission.** 2026-12-12, about 05:50 EST, from the ICE checkout at the tag (`/storage/ice1/2/1/gmat3/research/W6/b/code`).
- Job **7702441** runs the whole study.
- Job **7702442** continues it (`afterany:7702441`).

Each job uses one 24-core ice-cpu node, 100 GB and a 6-hour limit at nice 600: 2 queue slots in all. At submission the
scheduler's estimated start was at the latest 13:35. CPU only: 0 GPU-hours, so no ledger reservation was needed.

**Outputs.** In `/storage/ice1/2/1/gmat3/research/W6/b/out/`:
- `probes.jsonl`, `runs/` and `COMMIT`;
- `analysis/` with `metrics.json`, `report.md` and `SHA256SUMS`;
- `PIPELINE_COMPLETE`, written when the study is finished.

Logs: `/storage/ice1/2/1/gmat3/research/W6/logs/W6b-<job>.out`. Expected about 2.5 hours and about 0.2 GB (W6's directory
then about 0.9 GB, under the 1 GB cap).

## Status

- **Completed 2026-12-12 07:31 EST.** Job 7702441 ran 04:50 to 07:31 (2 h 42 min). Every step exited cleanly and
  `PIPELINE_COMPLETE` was written. Job 7702442 found the study complete and exited.
- 1,020 runs, none excluded; 60 of 60 starting models competent; commit 9210f9a throughout.
- Report SHA-256 checked against `out/analysis/SHA256SUMS`; unedited copy in [W6b_report.md](W6b_report.md).
- Results: [W6b_results.md](W6b_results.md).
- **Post hoc:** job 7703520 and an identical rerun after a counting fix, about 1 minute each, scoring only. Script at
  3404345; output [W6b_posthoc.json](W6b_posthoc.json), on ICE in `/storage/ice1/2/1/gmat3/research/W6/b/posthoc/`
  with `SHA256SUMS`.
- 816 MB on ICE in all for W6 and W6b.
