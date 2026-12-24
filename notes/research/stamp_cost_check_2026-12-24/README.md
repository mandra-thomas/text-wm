# STAMP local cost check

The [prospective design](DESIGN.md) specifies a small programmed test of decision costs. The [results report](planted/report.md) shows how the same score edit can cost one wasted step, destroy recoverable work or prevent completion altogether. The [metrics](planted/metrics.json) contain all menu orders, selections and environment-specific costs, including failure and delay accounting. No model was scored.

Use these commands from the repository root with a fresh output directory.

```sh
python -m pytest -q tests/test_stamp_cost_check.py
python -m wf.research.stamp_cost_check.run --out /tmp/stamp-check-new
```

The public results use the standard library. The CLI checks the design digest before evaluating the grid. It refuses an existing output directory and validates every world against the independent forward search before publishing. Eight tests check the full grid, resource conservation, truncation, tie conventions, fallback behavior and signed effects. The output includes code and design digests. The [checksum manifest](planted/SHA256SUMS) is relative to its own directory.

In the metrics, `quarter_unit_scores` contains the reference vector, perturbed vector and perturbed cutoff as integer quarter units in `candidate_order`. The reference cutoff is zero. `policies` stores the matched selections and acceptance sets for every menu permutation. `first_rank` uses rank-one fallback. `first_max` uses maximum-score fallback. `argmax` always chooses the largest score and performs no threshold checks.

A world key orders the fields by depth, premature action, resource rule, alternative availability and off-path cost. Within each world, join the candidate's price to the chosen action and apply delay only for recorded rejections under a threshold policy. The `physical` entry reports the change in physical regret. The `with_delay` entry includes the imposed wait and horizon censoring. The nominal wait can exceed its realized effect if a dead end already consumes the remaining budget. The conditional mean per switch is absent when no action changes.

The analysis deliberately uses a few targeted vectors on fixed constructed states. It does not fit a forecast, estimate the frequency of exposure, or test a model's behavior over repeated decisions. A model-based trajectory claim would need new evidence for each of those steps.
