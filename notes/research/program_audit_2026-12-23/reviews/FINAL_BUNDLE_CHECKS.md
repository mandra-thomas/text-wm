# Final numerical and publication checks

I found no blocking defect in the four sealed output directories. All 65 planted tests passed together in 6.80 seconds. No new scores, reserved games, forecasting holdouts or raw training histories were opened.

For each directory I checked that the seal had no duplicate paths, its entries matched the entire directory apart from the seal itself, and every file had the specified SHA-256 digest.

| Directory | Verified entries | SHA-256 of SHA256SUMS |
|---|---:|---|
| MIT_analysis | 28 | abf9a09f54e195009e009ca6bd1b038ec96984fd4281ef2c0277d33789adcce4 |
| MIT_analysis_v2 | 28 | 3e59938307810b578b8ae6af09e094f199394c1bde4f0097d3f758cbc5a0ed8f |
| MIT_presentation | 12 | 049b9ffa5cfce66550946b8be6466369ecf334365fef36648a2885d752c35ea9 |
| PB_analysis | 30 | 038a2f80213e4b3203434e5050634115e4efe6600d2942830d7b66c29a2befdb |

The independent correction checker reconstructed the exact change to 3,463 signed consistency fields. All other numeric answers, the tables, readme and original images agree. Use MIT_analysis_v2 for current values. The code, input hashes and all 11 image hashes match the separate presentation provenance.

The independent training checker ran from PB_analysis. It verified the public aggregate pins, 96-path scope, gate, all 56 historical values, 12 simulator comparisons, seed summaries, cancellation and forecast errors, sensitivity checks, and all nine Holm decisions. The largest historical discrepancy was below $2.3 \times 10^{-16}$ nats and the largest simulator discrepancy was below $9 \times 10^{-12}$ nats. The episode forecast won against action-by-action sampling and zero in both worlds and their equal average. All three history-length comparisons remained unresolved. The checker uses numeric blocks and pinned aggregate sources. It does not measure model scoring precision.

I visually inspected the Llama 3.1 8B house and Qwen3.5 9B TextWorld presentation figures and the four-panel training figure. The labels, margins, legends and captions were legible, with no overlap obscuring interpretation. The training scatterplot axes differ across worlds and many points overlap, so use the reported counts.

I scanned 155 tracked and eligible untracked files at the time of the check, including 48 decompressed JSON payloads, gzip header names and metadata for 34 PNG files. The scan found no personal paths, usernames, email addresses, private instruction, status, handoff or memory file paths, or common credential signatures. I checked the compressed field names and long text values for indications of raw transcripts or generated prose. No such payload was apparent. The largest file was 2,480,476 bytes. This is a targeted scan. Final prose, registry updates and additional files arriving after this check need the usual staged-file check.
