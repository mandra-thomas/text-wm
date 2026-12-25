# Predictive downstream analysis

Read the [results](RESULTS.md) and [definitions and methods](METHODS.md). The fixed-menu test uses the original [CED-Craft](../ced_craft_2026-12-24/RESULTS.md) projections. The episode test replays the original [DS-CL](../DS/dscl_depdag/report.md) simulator trajectories. Both populations were previously examined. These estimates are exploratory.

| File | Contents |
|---|---|
| [forecast_metrics.json](forecast_metrics.json) | Per-model forecasts, common and separate cutoff comparisons, conditional-event support, calibration, rank probabilities scored by Brier and clipped log loss, and signed regret errors |
| [visible_cost_metrics.json](visible_cost_metrics.json) | Exact action costs reconstructed from visible text and known rules, with matched regression controls |
| [episode_metrics.json](episode_metrics.json) | History-specific replay, divergence timing, bounds on mixed continuations, observed path accounting and reference-trace forecasts |
| [episode_accounting.png](episode_accounting.png) | First-action, later and total interaction differences against both references |

In each contrast the first condition is compared with the second. The actual goal is named `aware`, the different goal `swapped`, the exploration line `neutral`, and task omission `blind`. For fixed menus, `native` uses condition-specific cutoffs and `common` uses the reference cutoff for both conditions. The learner games supply intact five-action score changes or their independent position-specific marginals. `oracle_cost` uses the exact candidate regrets. The separately fitted `visible_cost` proxy learns from reference features. The text decoder in the matched-cost sensitivity reconstructs exact costs using the known environment rules.

Paired summaries with three entries give the estimate, lower endpoint and upper endpoint. Two-entry refit summaries give the lower and upper endpoints. Intervals are 95% pointwise percentile intervals. The fixed-menu analysis uses 4,000 paired evaluation-game draws. Selected actual-goal comparisons also have 200 paired learner and evaluation refits at fixed calibration cutoffs. The matched-cost sensitivity holds the learned models fixed during evaluation resampling. The episode replay uses 4,000 stratified paired draws, with 800 paired refits for episode prediction. Each identification endpoint has its own sampling interval. Event reliability rows give bin limits, menu count, weighted mass, predicted frequency and observed frequency. Conditional scores omit undefined factors with zero conditioning mass and record the exclusions. Log losses clip probabilities at $10^{-12}$ for numerical stability.

## Checks available from the repository

Run these commands at the repository root with NumPy, SciPy and Matplotlib installed. The analysis used Python 3.14.3, NumPy 2.4.6, SciPy 1.18.1 and Matplotlib 3.11.2.

```sh
study=notes/research/predictive_downstream_2026-12-25
export PYTHONPATH="$PWD"
(cd "$study" && shasum -a 256 -c SHA256SUMS)
python -B "$study/test_extensions.py"
python -B "$study/verify_metrics.py"
MPLBACKEND=Agg python -B "$study/plot.py" "$study/episode_metrics.json" /tmp/episode_accounting.png
```

The seven controls cover threshold ties, fallback, exact enumeration of independent acceptances, event accounting, empty conditional fits, physical bounds, missing scores and fork symmetry. The aggregate check verifies the cost identities, model and game coverage, shared forecast outputs and agreement with the earlier executed study. The main episode replay was also checked independently on the original traces. All 20 prompt-by-model comparisons matched. Independent enumeration of donor probabilities and the original forecast losses agreed with the fixed-menu analysis.

## Recomputing from source records

Full empirical replay requires access to the original CED-Craft role projections and DS-CL episode shards. These inputs are distributed separately from this aggregate release. Set `CED_PANELS` to the projected directory containing the fit, blind, neutral, current and outcomes panels, and `DSCL_ARCHIVE` to the episode directory containing SHA256SUMS.txt and model subdirectories. Use a checkout with the original Git history, including commits 217ac6eb and a240f399. The scripts check input digests and use the archived thresholds.

```sh
study=notes/research/predictive_downstream_2026-12-25
out=$(mktemp -d)
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python -B "$study/forecast.py" "$PWD" "$CED_PANELS" "$out/forecast_metrics.json" --refits 200
python -B "$study/visible_cost.py" "$PWD" "$CED_PANELS" "$out/visible_cost_metrics.json"
python -B "$study/episode.py" "$DSCL_ARCHIVE" "$PWD" "$out/episode_metrics.json"
```

The episode analysis only uses cached scores at an identical full history within a game and model. The physical search can share equivalent simulator states when bounding the remaining work. It never transfers verifier scores across those states.
