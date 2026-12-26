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

| Field | Value |
|---|---|
| Job state | COMPLETED, exit 0:0, elapsed 00:05:23 (weights download 39 s, scoring 96 s) |
| Device | NVIDIA L40S (46,068 MiB), node atl1-1-03-004-27-0 |
| Model revision | c202236235762e1c871ad0ccb60c8ee5ba337b9a |
| Smoke pass | true |
| Tokenization gate | ok; 5,584 prompts checked, 0 problems; prompt tokens mean 459.8, max 524 |
| Smoke prompts timed | 1,072 (2 smoke items) |
| Seconds per prompt | 0.0893 |
| Prompts per model | 55,968 (evaluation 96 items x 536, practice 12 items x 376) |
| Projected scoring GPU-hours | 1.389 |
| Host memory used | 22.3 GB of 96 GB requested |

The transformers library reported that the linear-attention layers of this model use its reference PyTorch kernels
(the optional `causal_conv1d` and `flash-linear-attention` packages are not installed in the pinned environment). This
is correct but slower, and it is reflected in the measured pace above; the environment was not changed.

File hashes (sha256): smoke.json 8daa83c4...eee3b; tokenization.json 89e87b78...b3b9; run_meta.json f5d320d9...2b55392;
smoke scores.jsonl ff9376a6...6086753.

## Gemma-4-31B-it addendum (26 December 2026)

The separate Gemma run uses the EXP1 addendum and the [Gemma run condition](EXP1b_run_condition_gemma4-31b-it.md)
frozen under D-G1 at `2a4cfc6a51bfc72ce3e83b4480bc81973bff74bc`. The schedule guard verified the committed
record against the matching EXP1 metrics. The smoke passed its tokenization check on an NVIDIA H100 80 GB HBM3.
The 1,072 timed prompts took 0.09087 seconds apiece. The frozen projection gives 1.413 GPU-hours of scoring.
This qualifies Gemma to enter practice. The scorer records the practice gates before evaluation.
Those gates determine which readouts and comparisons the analysis can interpret.
No contrasts were inspected for this decision.

The SHA-256 digest of the Gemma smoke record is
`119cbc5c5364374387bb363ea18363f8c3acd4d585b39ac409ab638a34afd904`.
