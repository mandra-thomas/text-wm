# Reproduce the decision checks

Read the [analysis and limitations](report.md) or the [short results note](../decision_verification_results_2026-12-25.md). This is a retrospective numerical verification using archived model scores and game records. It runs offline on a CPU.

From this directory in a checkout of this branch, run

    python -B verify.py

Use Python 3.10 or newer with NumPy installed. The reference run used Python 3.14.3 and NumPy 2.4.6. Leave assertions enabled. The runner verifies [checksums](SHA256SUMS), generates both decision tables in a temporary directory, compares their bytes, repeats the paired analyses and compares all numerical outputs with [metrics.json](metrics.json). To write new metrics for comparison, use `python -B verify.py --output /tmp/decision-check.json` with an unused filename. This mode skips the reference manifest and metrics comparison. Neither mode runs a model.

Keep the sibling [calibration analysis](../calibration_decisions_2026-12-25/orders/README.md) in place. Its original score lookup, simulator and reference trajectories are shared at commit `4328251a16c10eef3afc86cd3fcfc098053f5335`. The replay loader validates their original digests. No additional download is needed in a full checkout.

## What each check uses

- [Decision limits](bound/README.md) derive the exact finite-panel optimum. [The sweep](bound/verify.py) and [direction check](direction.py) use `house/inputs.json.gz`. It retains only the two extreme assignment rules, uninspected and noisy-empty histories, both objects and both question wordings. Each array contains 96 pairs of Yes and No log probabilities. `controls_and_readouts/readouts_inputs.json` supplies matching template labels, three independent copies of the corresponding question scores and three reply panels. The [30 decision rows](bound/bounds.csv) use decimal strings. The [420 sensitivity rows](bound/omissions.csv) exclude one template group at a time.
- [Chain enumeration](check_paths.py) matches the 180 ordered rows of `prior/executed/episodes.csv` against each model's block of `crafting/games.csv`. It enumerates legal paths using only depth and opening menu size. [Paired resampling](crafting/reproduce.py) uses the four blocks of 180 games to estimate means, percentile intervals and endpoints. The [column guide](crafting/README.md) explains the difference between an executed outcome and a bounded alternative.
- [Trajectory accounting](paths.py) uses `forecasts/paths.csv` in the same game order within each checkpoint and comparison. Here AB means shown minus omitted and AN means shown minus neutral. The columns record differences in failures on the opening action, at first divergence, later and in total. In the crafting table, two-letter names instead identify the score source and cutoff source. The script verifies every total against the executed episode costs.
- [Alternative-policy replay](orders/recover.py) uses the shared simulator and original score lookup. It checks the two crossed cutoffs and two highest-score fallback policies for Qwen3.5-9B. A missing exact input ends the scored prefix. Physical enumeration bounds the suffix. Only the aggregate and pairing checks extend to all four models.

The [machine-readable results](metrics.json) include the decision rows, naming-gap counts, chain extrema, mean costs, first-change counts, failure totals and bootstrap estimates. For each bootstrap triple the order is the point estimate, lower percentile and upper percentile. The paired difference between the Qwen checkpoints uses the same games in each draw. Scores and qualifications are inputs to this release. It does not repeat the original inference, fit new cutoffs or establish that these results generalize beyond the observed panels.
