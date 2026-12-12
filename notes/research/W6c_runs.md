# W6c run record

Design: [W6c_design.md](W6c_design.md), frozen at `research-W6c-design-frozen-2026-12-12` (7cbbe73). **Post hoc:**
designed after W6b's results. Review: [review_W6c_2026-12-12.md](review_W6c_2026-12-12.md), with the review and the
confirming pass verbatim.

**Before the freeze.**
- Checks-only pilots 7703639, 7703670 and 7703703. They used P and PR with retry copies, seeds 900 to 903, from W6b's pilot
  starting models, and read only the no-object skill and the association. The first job also ran the calibration on
  W6b's archived runs. Design section 8 gives the results and what they changed.
- Tests 7703564, 7703733 and a final run at 7cbbe73: 15 W6c tests passed, and W6b's still pass.

**Submission.** 2026-12-12, about 12:50 EST, from a git worktree of the ICE repository at the tag
(`/storage/ice1/2/1/gmat3/research/W6/c/code`).
- Job **7703771** runs the whole study.
- Job **7703772** continues it (`afterany:7703771`).

Each job uses one 24-core ice-cpu node, 100 GB and a 6-hour limit at nice 600: 2 queue slots in all. At submission the
scheduler's estimated start was at the latest 16:33. CPU only: 0 GPU-hours.

**Outputs.** In `/storage/ice1/2/1/gmat3/research/W6/c/out/`:
- `analysis/` with `metrics.json`, `report.md` and `SHA256SUMS`;
- `PIPELINE_COMPLETE`, written when the study is finished.

**Scratch.** To keep W6 under its 1 GB cap, these were deleted before submission, all within W6's own directory and none
of them outputs: the W6b code checkout (W6b is complete and its code is in git at its tag), the W6c test clone and the W6c
pilot runs. W6 is at 0.80 GB, with about 0.9 GB expected after W6c.

## Status

(Filled in when the jobs finish.)
