# Mistral-7B-Instruct-v0.3 development analysis

This report summarizes the [unchanged analysis output](metrics.json) for the [24 December 2026 results note](../../ADR_Mistral_results_2026-12-24.md). The frozen CPU command completed with exit code 0 under Python 3.14.3 and NumPy 2.4.6. Its status was `not admitted (not assessable)`.

The loader checked the family files against [the development completion record](../source/mistral-7b-v0.3/dev/DONE.json), checked the audit selection, and recomputed the gates from 32 families and 2,112 goal-free prompts. They matched [the original gates](../source/mistral-7b-v0.3/gates.json). The `inputs` field records the scoring revision, run and file hashes. The analysis read no smoke scores.

In `gates.G-MASS.median_mass`, the medians for forecasts with the compartment contents hidden and stated both fall below 0.5. In `gates.G-DET.minus`, no family favors the required direction under the reversed rule. The tokenization and letter-mapping checks passed. The `audit` field carries a separate format caution. See `assessability` for all six decisions. The scorer did not run confirmation, so the `confirmatory` field is null and no task effect was estimated.
