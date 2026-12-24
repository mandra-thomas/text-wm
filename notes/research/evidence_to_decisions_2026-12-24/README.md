# Evidence to decisions — 24 December 2026

Read [the scientific assessment](ASSESSMENT.md) first. This package completes the nonduplicative CPU implementation and programmed validation for a prospective single-action-to-joint-decision transfer test. It contains no new language-model efficacy result. Technical validation, pending native qualification and a future primary evaluation are distinct stages.

| Artifact | What it provides |
|---|---|
| [Overlap audit](audit/OVERLAP.md) | Scientific comparisons, owners and immutable source pins |
| [Independent design assessment](audit/REVIEW.md) | Identification, qualification, support and stopping requirements |
| [Joint instrument](joint/REPORT.md) | Exact sensor/oracle, prompt inventory, native adapter and qualification checker |
| [Forecasts](forecasts/README.md) | Source-only fits, neutral-input choice distributions, separate harm evaluation and planted controls |
| [Matched-source supplement](source/REPORT.md) | Held-level and conflict predictions, ten comparators and custody checks |
| [Posterior-class supplement](secondary/REPORT.md) | Equal weighting of equivalent-posterior classes |
| [Validation record](VALIDATION.md) | Executed checks, independent reviews and native preflight status |
| [Native token audits](tokens/summary.json) | Verified prompt counts, token identities, lengths and CPU cost |
| [Checksums](SHA256SUMS) | Raw-file SHA-256 checksums for this release |

## Reproduce CPU checks

Use the project Python environment with NumPy, SciPy and pytest. The original EPROC backend must be checked out at `2165a7a3e4bbc18591b03fb06cfee9a9448853be`. Run from this package directory, with that checkout on the import path:

```sh
export PYTHONPATH="/path/to/pinned-eproc:$PWD"
export OPENBLAS_NUM_THREADS=1
python -m pytest -q joint/test_joint.py forecasts/test_forecast.py source/test_matched_prediction.py secondary/test_posterior_classes.py
python -m joint.adapter verify
python -m forecasts.controls > reproduced-programmed.json
python source/controls.py
```

Run `python audit/verify.py` inside a Git checkout containing the audit's referenced objects. It verifies 48 document pins and reproduces the residual-dependence counterexample. The source exporter additionally requires the original conditional campaign at `217ac6eb306670eb0e5d4e8e489c64217c906ca2`; follow its own report for the separated export, forecast commitment and evaluation sequence. No command in this reproduction block runs inference or opens reserved outputs.

The instructions for authorized native use are in each module's report. Scoring primitives are not a complete custody supervisor or permission to release a stage. Current technical manifests do not authorize development or confirmation. Preserve the original gates and separate all rehearsal outcomes from future tests.
