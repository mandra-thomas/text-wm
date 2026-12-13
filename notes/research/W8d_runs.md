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

## Approval and submission

**Approval:** approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation; no owner reply within the
window. The value-of-information units are kept.

**Ledger:** 4.92 GPU-hours reserved for W8d (cap 5.0) on 2026-12-12 at 18:38 (W8d-train 2 h 10 min and W8d-lm 2 h 45
min, one H200 each).

**ICE:** `/storage/ice1/2/1/gmat3/research/W8d`, with `code` a clean clone (from a git bundle, `W8d.bundle`) at
`research-W8d-design-frozen-2026-12-12` (9c6fb54) and `code_b7` a clean clone at `research-B7Bt-main-frozen-2026-12-12`
(b270e21). Submitted on 2026-12-12 at about 18:40 EST with
`RUN_DIR=/storage/ice1/2/1/gmat3/research/W8d/run1 bash code/pace/research/W8d_submit_chain.sh` (account coc, QOS
coc-ice, nice 300). All outputs go to `run1/`.

| Job | What | Depends on | Limit, deadline |
|---|---|---|---|
| 7711188 (W8d-prep) | tests; W8c's references for B2's episode sets at the W8d commit (CPU, 24 cores) | none | 2 h |
| 7711189 (W8d-train) | 12 OLMo 2 7B runs (LR9, P and PR, seeds 3 to 8) with B7Bt's recipe, adapters kept; training gate (one H200) | none | 2 h 10 min; ends by Dec 16 14:00 |
| 7711190 (W8d-lm) | training gate check, smoke, W8c's gate, planner units, analysis (one H200) | afterok 7711188 and 7711189 | 2 h 45 min (no new unit after 145 min); ends by Dec 16 17:00 |

When `run1/train_gate.json` passes, the coordinator copies off the twelve adapters with `adapter_sha256.txt`,
`provenance_sha256.txt` and `train_gate.json` the same day. W8d deletes nothing.

**Training pace observed (2026-12-12, from the job log and run metadata only).** The first two runs (P and PR seed 3)
took 14.0 and 14.3 minutes from start to end, against B7Bt's 8.5: training (437 and 422 s) and probe scoring (80 s) match
B7Bt, but loading the 7B base took about 4.5 minutes per run (B7Bt: well under a minute on the same node type); the third
run's load took about 1.5 minutes. At 11.5 minutes per run the time guard (no run after 112 minutes) admits 10 runs
(seeds 3 to 7, enough for the training gate's 5 seeds); at 14 minutes it admits 9 (seeds 3 to 6 and P seed 7: 4 complete
seeds, below the gate's 5). Reported to the coordinator; no change made to the frozen job.

