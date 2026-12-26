# Why scoring and generation disagreed on an ALFWorld reply

Exploratory precision diagnostic, PACE jobs 7887612, 7889405, 7892216 and 7892217. This follows the [observation prediction study](EXP3_results_2026-12-22.md). **Qwen3-8B remains not assessable.** Its original scoring and generation passes chose different first tokens on one prompt despite a clear scoring preference. Replaying the same weights at higher precision supports a numerical explanation for that disagreement.

The two passes should score the first token from the same history. Scoring also processes a candidate continuation, so its tensor can cross a multiple of 64 tokens while generation stays on the other side. At a prompt length of 640 tokens, the original scoring pass favored one token by 0.742 nat and generation favored the other by 0.574 nat. The resulting difference of 1.316 nats disappeared at the recorded precision when both inputs were padded to the same length. It also shrank when the computations used more precise arithmetic without changing the original lengths.

| Model | Replay rows | Largest discrepancy as run, nats | Both padded | Full float32 | Rows checked at the boundary in float64 |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 258 | 1.31620 | 0 | 0.00016 | 66 |
| Qwen3.5-9B | 258 | 0.16413 | 0 | 0.00003 | 66 |
| Mistral-7B-v0.3 | 247 | 0.25051 | 0 | 0.00004 | 57 |

The first three discrepancy columns use the same replay rows within each model. The float64 follow-up focused on the boundary cases. The largest absolute differences there were $4.97 \times 10^{-13}$ nat for Qwen3-8B, $1.60 \times 10^{-13}$ for Qwen3.5-9B and $1.94 \times 10^{-13}$ for Mistral. All three met the diagnostic's rounding criterion. This supports shape-dependent rounding on the tested rows. It cannot guarantee agreement elsewhere or establish that individual low-precision scores are accurate.

The earlier float32 screen required the largest discrepancy across models to fall below $10^{-4}$ nat before proposing a tolerance from that check. Qwen3-8B exceeded it. The float64 result leaves that decision intact. Qwen3.5-9B retains its original analysis. Mistral remains not assessable because it failed a separate reply check. Gemma was outside this diagnostic and has its own [results addendum](EXP3_results_addendum_gemma_2026-12-23.md).

See the [analysis record](EXP3_precision_analysis/report.md), [metrics](EXP3_precision_analysis/metrics.json), [checksums](EXP3_precision_analysis/SHA256SUMS) and [original scored records](EXP3_raw/README.md).
