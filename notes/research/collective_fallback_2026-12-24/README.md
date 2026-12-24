# Collective rejection and fallback

See [results](RESULTS.md), [frozen protocol](protocol.md), and [aggregate metrics](analysis/metrics.json). The independent replay verified the primary cutoff, counts, losses and intervention identities for both models. The forecast lock digest is recorded in the aggregate metrics. Private data projections, per-menu forecasts, per-game sufficient statistics and internal custody records are retained in the private research archive.

The scripts reuse the exact CED-Craft parent at commit 217ac6eb306670eb0e5d4e8e489c64217c906ca2 and the authorized projected release. Set CED_PARENT to that checkout, CED_RELEASE to the private ced_empirical release, CED_PYTHON to its project interpreter, and FALLBACK_OUTPUT to a new directory. Run `./run.sh forecast`, verify the forecast receipt, and then run `./run.sh evaluate`. Python 3.14.3, NumPy 2.4.6 and SciPy 1.18.1 were used with one numerical thread.
