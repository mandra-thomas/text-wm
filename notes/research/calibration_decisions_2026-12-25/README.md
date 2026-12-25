# Calibration and decisions in text world models

The [results overview](../calibration_decisions_results_2026-12-25.md) connects the four analyses and explains their limits. This offline package analyzes archived scores and model-free simulations. It contains no newly collected model scores or human labels. The experimental units are 96 controlled-house families per checkpoint and 180 paired crafting games per checkpoint. The separate 552-menu comparison is contextual evidence only.

| Analysis | Read first | Figure |
|---|---|---|
| Score-to-decision ceilings and proof | [House](house/REPORT.md) | [Utility by checkpoint](house/results/ceiling.pdf) |
| Operating rates on common openings | [Matched rates](curves/REPORT.md) | [Qwen3.5 curves](curves/figures/qwen3.5-9b.pdf) and three companion PDFs |
| Exact-history execution and bounds | [Crossed cutoffs](execution/README.md) and [fallback](execution/FALLBACK.md) | [Savings by decision stage](execution/fallback.pdf) |
| Public proposal order and recovery | [Ordering](orders/README.md) | [Order comparison](orders/orders.pdf) |
| Which claims passed their checks | [Endpoint qualifications](qualification/README.md) | Individual decisions in CSV and JSON |

## Reproduction

Use Python 3.14 with NumPy 2.4.6, SciPy 1.18.1 and Matplotlib 3.11.2 for the reference configuration. No network or accelerator is required. Verify the manifest before regenerating files, then use the commands inside each component README in a disposable working copy. Keep assertions enabled. The scripts write new numerical tables and figures locally. PDF metadata can differ across environments. The evidence starts at archived, coupled score and trajectory extracts. Original protected data, training files, deployment code, annotation keys and participant responses are excluded.

The game bootstrap preserves all prompt and policy pairings. The estimates at individual rates are exploratory. The supplementary band for the restricted rate grid was added after inspecting the full grid. Under ties or sparse observations the bootstrap can approximate sampling uncertainty poorly. The full-grid band includes zero at several large observed differences. Physical ranges over missing suffixes and resampling intervals for their endpoints answer different questions. A threshold chosen using the evaluation sample is not a deployed policy.

Run the following from this directory to verify file integrity.

```sh
shasum -a 256 -c SHA256SUMS
```
