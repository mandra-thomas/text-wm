# W8e: run record

Design: [W8e_design.md](W8e_design.md), frozen at `research-W8e-design-frozen-2026-12-12` (99c6d34). Scoping:
[W8e_scoping.md](W8e_scoping.md). Reviews saved verbatim: `review_W8e_method_2026-12-12.md` and
`review_W8e_implementation_2026-12-12.md` (of 1949d17), `review_W8e_confirm_2026-12-12.md` (of 8dfe80a). No W8c, W8d or W8e
planner outcome was read before the freeze.

**Approval:** approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation; no owner reply within the
window. Cap 3.0 GPU-hours from the uncommitted budget.

**Ledger:** 3.0 GPU-hours reserved for W8e on 2026-12-12 (one H200 × 3 h).

**ICE:** `/storage/ice1/2/1/gmat3/research/W8e`, with `code` a clean clone (from `W8e.bundle`) at the freeze tag.
Submitted on 2026-12-12 at about 19:15 EST with
`RUN_DIR=/storage/ice1/2/1/gmat3/research/W8e/run1 W8D_PREP=7711188 W8D_TRAIN=7711189 bash code/pace/research/W8e_submit.sh`
(account coc, QOS coc-ice, nice 300). W8d's prepare job 7711188 had completed (its `refs/refs_b2.json` exists), so the
only dependency is W8d's training job.

| Job | What | Depends on | Limit, deadline |
|---|---|---|---|
| 7711755 (W8e-gpu) | tests; 1B phase (gate, smoke, 12 models); 7B phase if the 1B gate passed (gate incl. W8d's training gate, smoke, models); analysis (one H200) | afterok 7711189 (W8d-train) | 3 h (no new model after 160 min); ends by Dec 16 17:00 |

**Fallback:** if the job ends before its analysis, `RUN_DIR=... sbatch --export=ALL -A coc -q coc-ice -p ice-cpu -t 0:30:00
code/pace/research/W8e_cpu.sbatch` (with `COMMIT=99c6d34970ade579b4f191894dfe424cc31f2dc0` if the checkout has moved).
