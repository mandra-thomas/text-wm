# EXP1b smoke record

Contrast-blind readout of the EXP1b smoke jobs (design section 14, qualification runs). Only pass flags, tokenization,
device, timing and projection fields are read; no score of any readout or contrast was inspected.

Run code: tag `research-EXP1b-state-posterior-runcond-2026-12-22` (commit 0c3123c1, clean tree). Run-condition record
sha256 aca26cc3...c157d; parameters sha256 4acdcb22...2c54. Stack: torch 2.14.1+cu126, transformers 5.23.0, bfloat16,
sdpa attention, batch size 1, no padding, prefix cache not used (full forward passes for every yes/no score).

## Qwen3-8B (job 7889420)

| Field | Value |
|---|---|
| Job state | COMPLETED, exit 0:0, elapsed 00:02:06 (scoring 57 s) |
| Device | NVIDIA L40S (46,068 MiB), node atl1-1-03-004-25-0 |
| Model revision | b968826d9c46dd6066d109eabc6255188de91218 |
| Smoke pass | true |
| Tokenization gate | ok; 5,584 prompts checked, 0 problems; prompt tokens mean 446.7, max 510 |
| Smoke prompts timed | 1,072 (2 smoke items) |
| Seconds per prompt | 0.0533 (design pace source: 0.0539) |
| Prompts per model | 55,968 (evaluation 96 items x 536, practice 12 items x 376) |
| Projected scoring GPU-hours | 0.829 |
| Host memory used | 1.3 GB of 64 GB requested |

File hashes (sha256): smoke.json 5becf1cf...8ea8; tokenization.json 14e05c57...dbb8; run_meta.json ea302857...a5d7;
smoke scores.jsonl 717abbda...dd6d.

## Qwen3.5-9B (job 7889421)

Pending at the time of this record.
