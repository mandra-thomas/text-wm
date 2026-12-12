# W8d: run record

Design: [W8d_design.md](W8d_design.md), frozen at `research-W8d-design-frozen-2026-12-12`. Reviews saved verbatim:
`review_W8d_method_2026-12-12.md`, `review_W8d_implementation_2026-12-12.md` (both of 980e6c0) and
`review_W8d_confirm_2026-12-12.md` (of b433846). Summary for the owner: [W8d_proposal_summary.md](W8d_proposal_summary.md).

## Before the freeze (no GPU job; no planner outcome read)

- 2026-12-12: costs taken from `sacct` (7702507, 7705320, 7703994) and run metadata (B7Bt's `run_meta.json`, W8c's
  per-unit `sec` fields only). W8c's 1B units for P and PR, seeds 3 to 8, both configurations, were checked to exist at
  5acfd27 from their `DONE` markers only (commit and episode count).
- 2026-12-12: the probe-level table of design section 5 computed from B7Bt's and B2's stored probe scores on the ICE
  login node (`scripts/research/W8d_probe_prelim.py`, a few seconds of reading).
- Tests: 20 passed locally (numpy/scipy, no torch). The prepare job reruns them on ICE with W8c's and W8's suites.
- Freeze: 2026-12-12, about 17:10 EST. W8c's analysis outputs exist on ICE but were not read by the author or reviewers.

## Not submitted

Nothing is submitted until the coordinator relays the owner's approval. Then, from `/storage/ice1/2/1/gmat3/research/W8d`
with `code` a clean clone at the W8d freeze tag and `code_b7` a clean clone at `research-B7Bt-main-frozen-2026-12-12`:

1. reserve 4.92 GPU-hours in the ledger (study W8d);
2. `RUN_DIR=/storage/ice1/2/1/gmat3/research/W8d/run1 bash code/pace/research/W8d_submit_chain.sh`;
3. record the job IDs here.
