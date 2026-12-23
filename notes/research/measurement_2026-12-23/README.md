# Measurement framework reanalysis, 2026-12-23

Start with **[SYNTHESIS.md](SYNTHESIS.md)** for the questions, findings, interpretation and limits. This is a CPU-only exploratory reanalysis of previously examined data. It preserves all original gates and verdicts. Raw task text, active-study holdouts and manuscripts were not modified. This is the public research bundle, prepared after the analyses were complete. [PUBLICATION.md](PUBLICATION.md) distinguishes historical run records from path-portability and publication changes.

## Deliverables

| File | Purpose |
|---|---|
| [FRAMEWORK.md](FRAMEWORK.md) | Revised mathematical framework, identifiability, score scale, correctness turnover and the connection to choices |
| [COVERAGE.md](COVERAGE.md) | Requested-analysis coverage and the audit’s scope decisions |
| [CORE_RESULTS.md](CORE_RESULTS.md) | Matched ALFWorld tables, numerical repeatability, scales, support limits and figures |
| [core/metrics.json](core/metrics.json) | All 48 core cells, intervals, distributions, strata, thresholds, standardized comparisons and 32 Holm sensitivity tests |
| [core/items.csv](core/items.csv) | Paired derived scores and outcomes, without raw histories; benchmark identifiers retained for reproducibility |
| [core/threshold_curves.csv](core/threshold_curves.csv) | Threshold functions and gross corruption/correction in a flat table |
| [downstream_results/table.md](downstream_results/table.md) | Four-model crafting choice accounting and retrospective marker comparisons |
| [downstream_results/metrics.json](downstream_results/metrics.json) | All 16 crafting cells, support, sparse-interval exclusions, ranks, paired differences and deletion diagnostics |
| [X2_RESULTS.md](X2_RESULTS.md) | Exploratory transport check in paired TextWorld and ALFWorld data, with original qualification gates |
| [x2_metrics.json](x2_metrics.json) | All 16 neutral-referenced X2 cells, distributions, intervals, thresholds, source checks and repeat diagnostics |
| [PAPER_IMPLICATIONS.md](PAPER_IMPLICATIONS.md) | Proposed implications for the next reviewed revisions of Papers A and B |
| [PREDICATE_PILOT.md](PREDICATE_PILOT.md) | Minimal future inventory-predicate pilot with CPU-first gold/extraction gates; no model scoring launched |
| [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md) | Prioritized remaining evidentiary gaps and stopping conditions |

The separate audit records are [AUDIT_MEASUREMENTS.md](AUDIT_MEASUREMENTS.md) and [AUDIT_HARM_PREDICATES.md](AUDIT_HARM_PREDICATES.md). They identify previous experiments that already cover discrimination, margins, proper losses and planner effects. Their late metadata clarification corrects an overly simple description of the secondary X1 histories; the analysis populations are unchanged.

## Methods and independent reviews

The core protocol is PLAN.md. Its pre-run version is snapshots/core_plan_at_run.md; publication copies omit coordination text. Original digests remain in CORE_PREFLIGHT.json and PUBLICATION_MANIFEST.json. METHODS_REVIEW.md, CODE_REVIEW.md, CODE_CONFIRM.md and CORE_RESULTS_REVIEW.md record design, implementation, confirmation and output reviews. Post-run corrections concern interpretation and metadata wording, not selected outcomes or estimands.

The crafting protocol and safeguards are DOWNSTREAM_PLAN.md and DOWNSTREAM_REVIEW.md. DOWNSTREAM_IMPLEMENTATION.md, DOWNSTREAM_CODE_REVIEW.md, DOWNSTREAM_CODE_CONFIRM.md and DOWNSTREAM_RESULTS_REVIEW.md record the implementation and its independent review. The loader filters the 69 reserved games before numeric decoding and verifies keys, prompts, source hashes, frozen gates and published development cutoffs. Only 81 permitted games, 552 states and 2,760 candidates enter the calculations.

The completed X2 extension is separately documented by X2_ADDENDUM_PLAN.md, X2_REVIEW.md, X2_CODE_REVIEW.md and X2_RESULTS_REVIEW.md. It was selected after X1, so even its archived-data transport check is exploratory, not a preregistered independent replication.

All figures are standalone PNG and PDF files. Signed/absolute geometry is illustrated in measurement_summary, correctness turnover in decision_turnover, and fixed-threshold balanced accuracy in threshold_curves. Cross-model nats are not a common calibrated scale.

## Reproduction

Run from the main text-wm-pilot checkout so immutable Git objects and the project Python environment are available. The archive is the sibling text-wm-runs-archive directory. No network or GPU is required. Use a clone containing the pinned source revisions.

Use the supplied test_analysis.py, test_downstream.py and test_x2_analysis.py with `.venv/bin/python -m pytest -q`, passing their absolute paths. The analysis scripts import only ordinary CPU numerical libraries. analyze.py uses its adjacent source helpers; downstream.py is standalone. Always use a new output directory for reproduction, preserving the delivered outputs. Pass a fresh --out directory to X2 to avoid overwriting delivered results.

See [PUBLIC_CODE_CHANGES.md](PUBLIC_CODE_CHANGES.md) for complete current commands. For the tests, run from this artifact directory:

```sh
python -B -m pytest -q -p no:cacheprovider test_analysis.py test_downstream.py test_x2_analysis.py
```

The crafting CLI requires an explicit exclusion-metadata path and checks its fixed digest. Raw input archives are not redistributed. The published scores, aggregates, figures and scientific conclusions are unchanged.


Core input digests are in core/SOURCE_SHA256SUMS and are checked against the original archive manifest. Crafting provenance, exclusions, versions, thresholds and source digests are in downstream_results/manifest.json. Historical source snapshots are under snapshots; any path-only publication changes are recorded in PUBLICATION_MANIFEST.json. The top-level SHA256SUMS covers the delivered artifacts and FINAL_VERIFICATION.json records archival verification.

## Reading limits

Original competence gates qualify the original populations and readouts only. No nonsignificant signed mean, net error or zero observed flip rate is evidence of invariance or competence. Same-input repeats establish local reproducibility, not high-precision accuracy. Candidate response likelihoods are not calibrated success probabilities. The supported margin comparisons condition on limited common support. The crafting rankings describe already realized changes with some label-dependent markers; they are not deployment forecasts or closed-loop outcomes. All new numerical conclusions remain exploratory.

## Later work in this session

The [structural-measurement study](../structural_measurement_2026-12-23/README.md) follows this analysis. It directly tests action-pair turnover, resolving this report's open question about Gemma's constant discrimination-loss marker. Both studies remain exploratory and retain their own populations and estimands.
