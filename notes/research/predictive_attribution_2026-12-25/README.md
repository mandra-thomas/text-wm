# Predicting and attributing downstream decision costs

Read the [results and mathematical framework](predictive_attribution_results.md) and the [trajectory and ordering analysis](order_trajectory.md). These retrospective analyses cover 552 previously examined menus in 81 crafting games and 9,360 executed trajectories across four models. The two samples answer different questions. The first holds the available actions fixed. The second accounts for failures along each policy's own path and bounds unobserved continuations.

The [cutoff figure](factorial_figure.pdf) displays the two individual policy changes, their interaction and the combined effect. The [forecast figure](prediction_figure.pdf) reports paired differences in mean squared error per menu. Both show pointwise 95% intervals with fitted parameters held fixed. The horizontal scales differ between model panels.

## Evidence and methods

- [Fixed-menu protocol](FACTORIAL_PROTOCOL.md), [decomposition](factorial_metrics.json) and [independent reconstruction](factorial_review.md). The original protocol and source hashes are in [factorial_design.sha256](factorial_design.sha256). The [execution correction](FACTORIAL_DEVIATION.md) handles menus with zero crossings.
- [Development screen](DEVELOPMENT_PROTOCOL.md) and [four-fold results](development_metrics.json). Each fold keeps whole games together. The learner uses 42 games separate from the 18 cutoff games.
- [Predictor diagnostics](predictor_metrics.json) include selection probabilities scored by Brier and clipped log loss, harm and rescue diagnostics, common-cutoff sensitivity and 200 learner and target game resamples for selected contrasts. The full score tables are retrospective. A rank distribution with exact binary local costs fixes the direction whenever costs differ. See [learner_replay.py](learner_replay.py) for inputs and fitting.
- [Aggregate protocol](AGGREGATE_PROTOCOL.md), [signed forecast losses](aggregate_metrics.json) and [independent comparison](aggregate_review.md). The comparison includes the existing [collective fallback](../collective_fallback_2026-12-24/README.md) forecasts. The review documents the additional comparison column and matched covariance diagnostic relative to the initial source digests.
- [Trajectory results](order_reach.json) include fixed-menu order interactions, episode accounting and missing-outcome bounds. The earlier [proposal-order study](../proposal_order_2026-12-24/README.md) estimates the change in fallback savings across proposal orders.

In the files, `aware` means the actual task, `swapped` a different task, `neutral` an exploration instruction and `blind` the task omitted. All contrasts subtract the named reference. Positive cost changes indicate harm. Lower predictive losses are better.

## Checks and figures from the public files

Run from the repository root with Python, NumPy, Matplotlib and pytest in the project virtual environment. The analysis additionally uses SciPy. The final manifest covers this folder's files except itself. The earlier design manifests record the historical versions discussed in the reviews.

```bash
bundle=notes/research/predictive_attribution_2026-12-25
(cd "$bundle" && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -m pytest -q "$bundle/test_factorial.py" "$bundle/test_order_reach.py"
out=$(mktemp -d)
.venv/bin/python "$bundle/figure_factorial.py" "$bundle/factorial_metrics.json" "$out/factorial_figure"
.venv/bin/python "$bundle/figure_forecast.py" "$bundle/aggregate_metrics.json" "$out/prediction_figure"
```

## Replaying the analyses with authorized archived inputs

Full replay uses the [CED-Craft release](../ced_craft_2026-12-24/protocol.md) at commit `217ac6eb306670eb0e5d4e8e489c64217c906ca2`. The repository needs that commit in its history. The following commands use the previously released role projections, prior forecast, order projection and archived interactive episode files. These inputs are held separately. Set `archive` to the archive root and use the bundle and output directories from the preceding commands. The archived fallback forecast has SHA-256 `dc4cd8f39de51f5e95cc89c6d84affdc56e43421db397b2dcc89c4305cc7c9b4`.

```bash
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
panels="$archive/conditional_execution_2026-12-24/ced_empirical/panels"
fallback="$archive/paperA_fallback_2026-12-24/run-v1"
.venv/bin/python "$bundle/factorial.py" "$PWD" "$panels" "$out/factorial_metrics.json"
.venv/bin/python "$bundle/verify_factorial_independent.py" --archive "$archive" --metrics "$out/factorial_metrics.json"
.venv/bin/python "$bundle/development.py" "$PWD" "$panels" "$out/development_metrics.json"
.venv/bin/python "$bundle/aggregate.py" "$PWD" "$panels" "$fallback" "$out/aggregate_metrics.json"
.venv/bin/python "$bundle/learner_replay.py" "$PWD" "$panels" "$out/predictor_metrics.json" --refits 200
.venv/bin/python "$bundle/order_reach.py" "$archive" > "$out/order_reach.json"
```

The fixed-menu programs use the original projections and cutoffs. The interactive replay verifies the episode and metadata digests, reconstructs proposals and transitions and checks the native decisions before computing bounds. Exact-history score reuse assumes deterministic observations and unchanged rounded scores when candidate order changes. The reported ranges quantify missing counterfactual scores. The bootstrap intervals quantify variation across games.
