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

- **Tag:** `research-DK-design-frozen-2026-12-12` (annotated) at f0271ba, pushed. ICE checkout
  `/storage/ice1/2/1/gmat3/research/DK/code` made by `pace/research/DK_prepare_ice.sh` (bundle clone at the tag, clean);
  W6 code exported read-only to `DK/ext/w6src_73a6288` (EXPORT_COMMIT 73a6288e01ffcd948cad937e39fd29d6207acd7f).
- **Submitted 2026-12-12** with `pace/research/DK_submit.sh` (3 queue slots, all `ice-cpu`, nice 300):

| Job | Name | What | Limits | Dependency |
|---|---|---|---|---|
| 7702963 | DK-base | untrained OLMo 2 1B on B2's balanced and twin probes, CPU float32, plus the bfloat16 subset | 32 cores, 64 GB, 10 h | none |
| 7702964 | DK-w6 | W6 twins re-scored under three task lines; start models on both generators; W6 step curves | 24 cores, 32 GB, 2 h | none |
| 7702965 | DK-an | W2 checkpoint metrics (W2's frozen code), then the DK analysis and report | 8 cores, 48 GB, 3 h | afterany on both |

- **Gates:** no scientific gate (a re-analysis). Refusals: DK checkout not at a DK frozen tag or dirty; W6 export commit,
  W6 probe hash or W6 run-configuration probe hash mismatch; B2 probe-file or T0 hash mismatch; W2 checkout not at its
  frozen tag (W2 curves then skipped and listed as missing).
- **Retry:** at most one resubmission, for an infrastructure failure only; every retry logged here.
- **Outputs:** `DK/out/{base,w6,w2_curves.json,analysis}`; the analysis folder (DK_metrics.json, DK_report.md,
  SHA256SUMS) is copied to `notes/research/DK_analysis/`.

## Retries

- **2026-12-12 05:50, DK-w6 7702964: out of memory** after 16 s (24 worker processes, each building W6's probe and
  twin tables, in 32 GB; nothing was scored, `out/w6/items` empty). Infrastructure failure. The one allowed resubmission:
  **7702969**, the same frozen script with command-line overrides `--cpus-per-task=8 --mem=64G --time=3:00:00` (8 workers,
  the setting the smokes ran with; the scores do not depend on the number of workers). DK-an 7702965's dependency updated
  to `afterany:7702963:7702969`. No code changed.

## Outcome

- 2026-12-12: DK-base 7702963 COMPLETED (1 h 29 min); DK-w6 retry 7702969 COMPLETED (1 min 44 s; W6 start agreement
  0.026 nats, within the 0.05 tolerance); DK-an 7702965 COMPLETED (1 min 27 s; W2 checkout verified at its frozen tag;
  nothing missing). Report and metrics copied to `notes/research/DK_analysis/` (SHA-256 verified).
- DK-D1 (post hoc, descriptive; `DK_deviations.md`): job 7703450 at tag `research-DK-deviation-2026-12-12-D1`
  (d820311), 12 s; output `DK_analysis/DK_posthoc_itemcounts.json`.
- CPU only; 0 GPU-hours; ICE use about 110 MB under `research/DK`.
