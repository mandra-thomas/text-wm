# Selective mitigation: independently verified replay and falsification

Counterfactual symmetry projection reproduces approximately 78–79% reductions in open-state probability error for Gemma-4-31B and Qwen3.8-27B. Training-fold mean updates improve all seven model point estimates over individual projected updates, and the public-rule update beats projection on the original open-state metric. Settled-state preservation and general selective mitigation remain unestablished. All results are exploratory; original qualification failures remain controlling.

Read the [scientific assessment](selective_mitigation_2026-12-24/SCIENTIFIC_ASSESSMENT.md), [reproduction and artifact index](selective_mitigation_2026-12-24/README.md), and [transfer/coverage audit](selective_mitigation_2026-12-24/AUDIT_TRANSFER.md). The package includes seven-model results, cell-level predictions, source hashes, code, tests and independent reviews.
