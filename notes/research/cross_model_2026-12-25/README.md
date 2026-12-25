# Reproducing the cross-model analysis

Start with the [results note](../cross_model_results_2026-12-25.md). This directory contains aggregate measurements, figures, tests and analysis code. The original eligibility decisions are fixed. No model inference is needed.

## Verify the release

From the repository root, use a Python environment with NumPy, SciPy, Matplotlib and pytest. The aggregate checks use only the standard library. Verify the manifest before regenerating anything. It also covers the results note.

```sh
D=notes/research/cross_model_2026-12-25
(cd "$D" && shasum -a 256 -c SHA256SUMS)
python -B "$D/verify_metrics.py"
```

The verifier checks the 39 eligible tests, reversal counts, utility decomposition, numerical tie sensitivity, 78 qualification rows, intersections of eligible models, household contrasts, generation bounds, 465 cancellation comparisons, episode totals and cutoff bounds. The analysis reports give each checkpoint separately. The [coverage table](coverage/matrix.tsv) is a synthesis of historical decisions. Its rows overlap and do not constitute independent replications. See the [gate audit](https://github.com/mandra-thomas/text-wm/tree/8ff93d8d/notes/research/competence_gate_audit_2026-12-25) for the underlying eligibility rules.

## Replay with public Git objects

Use a full clone with the study branches fetched. Run from the repository root. The scripts write derived files beside the code, so the commands below work in a temporary copy and keep the published files intact. The simulator and episode helper are the versions used in the earlier [downstream study](../predictive_downstream_2026-12-25/README.md). The preparation step reads selected simulator files at `053dfafc` and evaluation inputs at `c8f6a041` and `4a8510ef`. The primary house scores come from `a60c9e33`. The cancellation tests use `fce9fde2`.

```sh
set -e
D=notes/research/cross_model_2026-12-25
T=$(mktemp -d)
cp -R "$D" notes/research/predictive_downstream_2026-12-25 "$T/"
X="$T/cross_model_2026-12-25"
python -B "$X/prepare.py"
python -B "$X/house/verify.py"
python -B "$X/house/extend.py"
python -B "$X/house/check.py"
python -B "$X/figure.py"
python -B "$X/cancel/summarize.py"
python -B "$X/verify_metrics.py"
python -I -B -m pytest -q -p no:cacheprovider "$X/house/test_verify.py" "$X/cancel/test_cancel.py" "$X/craft/test_analysis.py" "$X/cross/test_cross.py"
```

The house scripts regenerate the prompts and recompute the estimates. The two reference CSV files contain only the columns used for comparisons with a prior calculation. Use `exact_readouts.csv` for alternative scores. CSV line endings and plot metadata can vary. Two integration tests require regenerated game records and opening menus. They skip until those files exist. The other tests include 672 comparisons with published household endpoints.

## Replay with the archived evaluation inputs

The raw household score panels, simulator trajectories and random control runs are separate inputs. Set `WM_DATA_ROOT` to the root of the historical run collection. The scripts expect the original manifests and directory layout, including `research_2026-12/DSPA/runs/dscl_depdag`, `dscl_depdag_sham`, and the PA67, X2 and EXP3 panels. The cancellation analysis also requires the earlier transition and score collections named in `cancel/failure.py`. Set `WM_EXCLUSIONS` to the original crafting exclusion list. The loader applies it before decoding outcomes and uses only the 81 previously opened games for that comparison. Keep generated row records and input inventories in the temporary directory.

```sh
python -B "$X/coverage/neutral.py"
python -B "$X/replay/audit.py" "$WM_DATA_ROOT/research_2026-12/DSPA/runs"
python -B "$X/craft/analysis.py"
python -B "$X/craft/independent.py" --check
python -B "$X/craft/tables.py"
python -B "$X/cross/cross.py"
python -B "$X/cross/parity.py"
for script in forecast episode_transfer; do
  python -B "$X/cross/$script.py" predict
  python -B "$X/cross/$script.py" assess
done
python -B "$X/cross/report.py"
python -B "$X/cancel/run.py"
python -B "$X/cancel/failure.py"
python -B "$X/cancel/omission.py"
python -B "$X/cancel/summarize.py"
python -B "$X/figure.py"
python -B "$X/verify_metrics.py"
python -I -B -m pytest -q -p no:cacheprovider "$X/house/test_verify.py" "$X/cancel/test_cancel.py" "$X/craft/test_analysis.py" "$X/cross/test_cross.py"
```

The replay verifies the calibration digest and source manifests. It records the original protocol digest for provenance. The aggregate release does not include that protocol file. The main estimates use the original trajectories. In [effects.csv](cross/effects.csv), use the primary panel for episode bounds. The augmented Qwen rows are excluded because repeated inputs failed the [score agreement check](cross/parity.csv). For a forecast comparison use the final [opening](cross/opening_comparison.csv) and [episode](cross/episode_forecasts.csv) tables. The [crafting results](craft/results.json) contain the underlying totals and paired bootstrap estimates.
