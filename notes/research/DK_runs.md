# DK run record

Plan: [DK_plan.md](DK_plan.md). Reviews: [review_DK_method-code_2026-12-12.md](review_DK_method-code_2026-12-12.md),
[review_DK_confirming_2026-12-12.md](review_DK_confirming_2026-12-12.md). Everything runs on PACE ICE's CPU partition
(`ice-cpu`, nice 300). **GPU use: 0** (cap 2 GPU-h; no ledger reservation needed). Scratch: under 1 GB in
`/storage/ice1/2/1/gmat3/research/DK/`.

## Pre-freeze mechanical smokes (no value read)

Each smoke ran the tests, the backbone scorer on 40 probes, the W6 extraction on 2 seeds, the W2 extraction and the
full analysis, and printed only exit codes, row counts and the keys of the metrics file. Outputs were deleted unread.

| Job | Commit | Outcome |
|---|---|---|
| 7702456 | e5d33e3 | W6 curve stage failed (spec-loaded function could not be passed to worker processes); everything else ran. Fixed. |
| 7702639 | 29dc89e | Every stage ran; no source missing. W6's re-scored LR1 start agrees with W6's stored scores to 0.011 nats (W6 stores 4 decimals). |
| 7702749 | 8678d42 | Every stage ran (22 min on 8 cores, including the bfloat16 subset); no source missing; the W6 start agreement again 0.011 nats. |

## Freeze and submission

Filled in at submission.
