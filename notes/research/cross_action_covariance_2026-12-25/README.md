# Cross-action covariance on CED-Craft

Does fitting dependence between errors in predicted score changes help forecast which decisions become more costly when the verifier sees the actual goal? In 552 five-action menus from 81 previously opened games, the matched Gaussian comparison found little change in harm prediction for either model. The [results and interpretation](report.md) cover choice, switching, local regret and the cross-model gap. The [frozen design](design.md) and [prior comparisons](overlap.md) describe the study.

## Inspect the released results

From this directory, verify the published files and regenerate the tables from the [aggregate metrics](analysis/metrics.json). Each model has five directed task comparisons. The primary comparison is `aware-blind`, meaning actual task versus omission. Positive gains favor the dependent forecast.

```bash
shasum -a 256 -c SHA256SUMS
python3 report_tables.py analysis/metrics.json
python3 readout.py analysis/metrics.json
```

## Test the method on synthetic menus

The analysis uses the CED-Craft source at commit `217ac6eb306670eb0e5d4e8e489c64217c906ca2`. From this directory in a checkout containing that commit, export its exact source and run the tests. The recorded environment used Python 3.14.3, NumPy 2.4.6, SciPy 1.18.1 and pytest 9.2.0.

```bash
export CED_PYTHON=/absolute/path/to/python
mkdir parent
git -C ../../.. archive 217ac6eb306670eb0e5d4e8e489c64217c906ca2 \
  wf notes/research/ced_craft_2026-12-24/protocol.md \
  notes/research/structural_measurement_2026-12-23/ranking_loader.py \
  tests/test_ced_craft.py tests/test_ced_craft_locks.py | tar -x -C parent
PYTHONPATH=parent:. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$CED_PYTHON" -m pytest -q test_covariance.py parent/tests/test_ced_craft.py \
  parent/tests/test_ced_craft_locks.py
```

## Replay with authorized projected inputs

Full numerical replay requires the private CED-Craft projections and earlier collective-fallback forecast. The first location supplies the five pinned panel files under `panels/<role>/panel.json` and both prospective locks under `locks/`. The second supplies the prior factorized forecasts used by the evaluator. Use absolute paths and a new output directory. Check the forecast against the published digest before evaluation.

```bash
export CED_RELEASE=/absolute/path/to/ced_empirical
export CED_FALLBACK_LOCK=/absolute/path/to/earlier/forecast.json
export COV_OUTPUT=/absolute/path/to/new/run
LC_ALL=C ./run.sh forecast
cmp FORECAST_SHA256 "$COV_OUTPUT/FORECAST_SHA256" && LC_ALL=C ./run.sh evaluate
"$CED_PYTHON" verify_results.py "$COV_OUTPUT"
cmp analysis/metrics.json "$COV_OUTPUT/analysis/metrics.json"
```

The [input hashes](input_pins.json), [parent lock hashes](parent_lock_pins.txt), [pre-fit manifest](freeze.sha256) and [forecast digest](FORECAST_SHA256) identify the original computation. The evaluator checks the reference projections against the full score panel before joining outcomes. Per-menu predictions and per-game records remain in the private archive.
