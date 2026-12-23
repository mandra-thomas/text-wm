# Project-wide scientific audit, 23 December 2026

Read the [scientific synthesis](scientific_synthesis.md) first. This audit covers both papers' experiments and claims, including stopped studies, qualification failures and inconvenient findings. Paper B has no manuscript yet; its claims register, theory documents and completed studies supply the audited account. Frozen manuscripts, verdicts and holdouts remain unchanged.

The inventory has **167 experiment/design records and 213 claims**, including two new CPU archival analyses. It covers all 114 indexed results notes and 167 original numbered claim headings in the pinned source inventory. Records include designs, dependent reanalyses and exclusions: these totals are not counts of independent replications. [Coverage and source limits](duplication_and_availability.md) explain the snapshot, overlapping data and unverified archives. Later active studies were not added opportunistically.

## Reading guide

| Question | Artifact |
|---|---|
| What does the program establish now? | [Scientific synthesis](scientific_synthesis.md) |
| What happened in each study? | [Experiment matrix](experiment_matrix.md), [JSON](experiment_matrix.json), [TSV](experiment_matrix.tsv) |
| Which claims survive and in what form? | [Revised claims register](claims_register.md), [JSON](claims_register.json), [TSV](claims_register.tsv) |
| Which measurements are interpretable? | [Measurement interpretation](measurement_interpretation.md) |
| What is dependent, unavailable or excluded? | [Duplication and availability](duplication_and_availability.md), [coverage gaps](coverage_gaps.json), [pinned source index](source_index.json) |
| Do mitigations reduce absolute movement? | [Mitigation results](mitigation_results.md), [complete magnitude table](MIT_summary/magnitude_table.md) |
| Do training forecasts predict constituent changes? | [Training results](training_results.md), [sealed numeric report](PB_analysis/report.md) |
| What should future revisions say? | [Manuscript recommendations](manuscript_recommendations.md) |
| What work would resolve the largest uncertainties? | [Follow-up portfolio](followup_portfolio.md), [planning scenarios](planning_scenarios.json) |

The underlying [behavior](behavior_audit.md), [training](training_audit.md) and [mitigation](mitigation_audit.md) inventories are source audits. Where their early assessments differ from the final combined register, the [review response](reviews/AUDIT_REVIEW_RESPONSE.md), final register and synthesis take precedence. The complete session also includes the earlier [measurement and structural analyses](../measurement_session_2026-12-23.md), inherited on this branch with their code, metrics, figures and reviews.

## New results and provenance

The mitigation analysis uses seven house models and four TextWorld models, preserving all historical practice and generation gates. It reproduces 1,340 historical quantities and reports 204 exploratory comparison slots. Six model-by-method entries pass the sensitivity-resistant screening rule; five carry additional descriptive cautions. The sole unflagged intervention supplies true state to Qwen3.5-9B TextWorld. None establishes deployable selective mitigation: method-specific neutral competence and downstream decisions are missing. Nominal small-sample bands do not establish familywise coverage or practical equivalence.

**Use `MIT_analysis_v2` for mitigation numbers.** `MIT_analysis` preserves the sealed original run, whose directional-consistency field incorrectly discarded negative signs. The [documented correction](reviews/MIT_CONSISTENCY_FIX.md) changes 3,463 consistency signs and no other numerical results. Both runs are retained so that the correction is auditable. [Presentation figures](MIT_presentation/) improve caption spacing and labeling without changing data; their provenance binds the corrected inputs. [Summary extraction](MIT_summary/) presents every available method/group, not only favorable cases.

The training analysis uses OLMo-2-0425-1B, twelve paired seeds, two worlds and a fixed 900-ID panel per world. Its fixed episode-source forecast beats step-source and zero-change forecasts in all six world/pooled comparisons under the nine-test Holm correction. All three comparisons with a history-length-only forecast remain unresolved. Most advantage over zero arises at empty histories. These are retrospective comparisons conditional on the probe panel, not prospective validation or an identified internal mechanism.

Protocols and implementations were frozen and independently reviewed before new contrasts. The [final integrated review](reviews/FINAL_INTEGRATED_REVIEW.md) recommends publication after resolving the scientific and planning findings. The [final numerical checks](reviews/FINAL_BUNDLE_CHECKS.md) verify all 65 tests and output seals. The results have separate [mitigation](reviews/MIT_RESULTS_REVIEW.md) and [training](reviews/PB_RESULTS_REVIEW.md) reviews. The new analyses used CPU only, with **zero GPU hours and no new model scoring**. Runtime and code pins appear in [execution provenance](execution_provenance.json). Public numeric blocks omit private transcripts and raw individual reply scores.

## Reproduction

Use Python with NumPy, SciPy, Matplotlib and pytest. The recorded environment was Python 3.14, NumPy 2.4.6, SciPy 1.18.1 and Matplotlib 3.11.2. Commands below run from this bundle unless specified otherwise. Set `MPLCONFIGDIR` to a writable temporary directory if needed.

```sh
python -m pytest -q tests/test_mit_audit.py tests/test_pb_audit.py
python code/render_inventory.py --root .
python code/check_planning_scenarios.py planning_scenarios.json
python code/planning_precision.py --output /tmp/audit-planning-check.json
python reviews/check_mit_correction.py MIT_analysis MIT_analysis_v2 MIT_presentation
(cd PB_analysis && python ../reviews/check_pb_results.py)
PYTHONPATH=code python reviews/PB_REVIEW_ORACLE.py
python code/build_mit_summary.py --input MIT_analysis_v2 --output /tmp/audit-mit-summary
python code/render_mit_figures.py --input MIT_analysis_v2 --output /tmp/audit-mit-figures
```

The independent training checker uses pinned Git objects for its historical aggregate checks; a checkout with that research history is required. Check `SHA256SUMS` in each output directory, and the top-level bundle seal, using `shasum -a 256 -c SHA256SUMS` from the corresponding directory. The corrected mitigation's detailed numerical results and the training seed blocks permit public numerical checks. Fully rerunning input admission requires the existing private archived scores; the archive is not bundled here.

For archive owners, supply the MIT `runs` directory or the parent research archive for training. Use a new output directory: existing output identities refuse drift. First run each command with `--verify-only`, then without it.

```sh
python code/mit_audit.py --archive-root "$MIT_ARCHIVE_RUNS" --output /tmp/audit-mit-new --verify-only
python code/mit_audit.py --archive-root "$MIT_ARCHIVE_RUNS" --output /tmp/audit-mit-new
python code/pb_audit.py --archive-root "$TRAINING_ARCHIVE_ROOT" --output /tmp/audit-pb-new --verify-only
python code/pb_audit.py --archive-root "$TRAINING_ARCHIVE_ROOT" --output /tmp/audit-pb-new
```

The allowlists, code hashes, input hashes and reviewed protocols govern these reruns. Do not add newer scores or reserved games. Arithmetic reproducibility does not bound low-precision scoring error, repair a failed qualification gate, or turn candidate-string likelihoods into calibrated event probabilities.
