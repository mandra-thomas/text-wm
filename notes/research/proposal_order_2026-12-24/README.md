# Paper A proposal order replay

See the [results](RESULTS.md), [aggregate metrics](analysis/metrics.json), [figure](analysis/order_effects.png), and [independent verification](verification.md). The authorized input projections, per-menu forecast, per-game sufficient statistics and internal custody records are retained in the private research archive. Its independent forecast receipt is recorded in the aggregate metrics.

The engine reconstructs the previously frozen residual simulation and verifies that its all-reject marginals match the parent forecast lock for every menu and simulated arm. The additional 64-slot sufficient statistic identifies the passing subset or, when all reject, the tied best-score subset. The two impossible slots are always zero. Exact enumeration averages all 120 orders and couples the permutation across prompt conditions and policies. See the [protocol](protocol.md), [prompt audit](prompt_audit.md) and [selective-mitigation audit](mitigation.md).

Set CED_PARENT to the checkout at 217ac6eb, FALLBACK_CODE to the collective_fallback_2026-12-24 results code under notes/research in the GitHub checkout at fe0ffdcc, FALLBACK_PREVIOUS to the verified private fallback forecast.json, CED_RELEASE to the authorized ced_empirical release, CED_PYTHON to the pinned interpreter and ORDER_OUTPUT to a new directory. The 81 replay games were previously open. This command sequence runs the two custody stages separately.

```bash
./run.sh forecast
shasum -a 256 "$ORDER_OUTPUT/forecast.json"
./run.sh evaluate
PYTHONPATH="$FALLBACK_CODE:$CED_PARENT" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 "$CED_PYTHON" -m pytest -q test_order.py
```

The forecast lock includes game-averaged predictions, forecasts of differences between models and paired resampling intervals before the evaluation join. The final metrics keep independent, covariance and simpler control comparisons separate. Run `shasum -a 256 -c SHA256SUMS` to verify the delivered artifacts.
