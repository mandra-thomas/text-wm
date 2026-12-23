# Structural characterization of evidence processing

This workstream tests whether an irrelevant task changes the relationship between environmental evidence and an elicited action-outcome score. It follows the [archival structural analysis](../structural_measurement_2026-12-23/evidence_report.md) and [program audit](../program_audit_2026-12-23/README.md). The [coverage matrix](coverage.md) identifies the new contrasts and the existing studies that should not be repeated.

The [reviewed design](DESIGN.md) was frozen at commit `90871979` before model scoring. The [review](reviews/DESIGN_REVIEW.md), [response](reviews/DESIGN_RESPONSE.md) and [confirmation](reviews/DESIGN_CONFIRM.md) document the changes made before that freeze. Implementation and actual model qualification are separate stages.

## What is new

One fixed five-symbol sensor supplies strong and weak positive evidence, strong and weak negative evidence, and an actual zero-information report. Every report appears under a randomly selected matching task, an other-object task and exploration, with identical task-generation rules. Comparing informative reports to the zero-information report controls the transcript structure more closely than adding an observation to an otherwise shorter history. Comparing the zero-information report to no observation separately measures the response to adding that report package.

The new experiment cannot retrospectively divide the original Gemma noisy-look effect into informational and linguistic causes. It tests a new controlled channel. Report symbols and table positions are counterbalanced within each independent family, but report interpretation can still depend on language. Elicited Yes/No scores are not assumed to be calibrated event probabilities or internal beliefs.

The first panel includes Gemma-4-31B-IT, Qwen3-8B, OLMo-2-7B-Instruct and Qwen3.5-9B. Each model has two disjoint timing-smoke families and 48 development families. Each family has 180 uncertain prompts and four settled controls. The base pilot therefore requires 8,832 prompts per model, plus 368 for each smoke scoring path. Question polarity, symbol remapping and task variants are repeated measurements within a family, not independent samples.

See the [smoke manifest](smoke_manifest.json), [development manifest](dev_manifest.json) and [22 prompt examples](prompt_examples.json). These are generated inputs, not model results. The exact oracle uses rational state probabilities. Both independent repeated readings and copied readings are represented explicitly; a copy contributes no additional evidence.

## Conditional next stages

The prior extension crosses five independently specified starting probabilities with the same channel. It checks prior uptake, overlapping starting scores and a common nonlinear mapping before interpreting task-specific slopes. A separately qualified percentage-prior presentation tests how the initial probability is disclosed; it does not supply the posterior after observing a report.

The sequence extension first checks recognition of new versus copied observations. Only then does it compare two independent readings, contradictions, order reversals, copies and matched zero-information histories. Neither extension can override a failed prerequisite. Prospective confirmation requires separately frozen sample sizes and predictors after development; the initial scoring CLI refuses confirmation.

All updates use **after minus before**. The earlier structural report used decreases, with the opposite sign. Mean absolute interactions are computed before averaging away symbol and item heterogeneity, alongside signed effects and the separate question forms. A bounded signed mean is never treated as sufficient evidence of invariance.

## Reproduction and execution

The implementation is in `wf/evidence_processing/`; tests are in `tests/test_evidence_model.py` and `tests/test_evidence_processing_*.py`. CPU oracle and synthetic checks do not load model weights. Real scoring uses four pinned model revisions, exact continuation-token checks, atomic family checkpoints and immutable identities. A full-float32 comparison is distinct from higher-precision log-softmax or an output-head check.

The staged launch code is in `pace/EPROC_gpu.sbatch`, `pace/EPROC_analyze.sbatch` and `pace/EPROC_control.py`. Machine paths and scheduler allocations are supplied through a private execution specification. The measured smoke must pass its exact numerical and integrity checks before a development job can be scheduled from its measured throughput. Failed feasible precision checks stop dependent stages. The automated pipeline does not substitute a missing precision comparison for success or launch conditional prior, sequence or confirmation panels.

No frozen manuscript or historical experimental verdict is changed by this workstream. Interpret model results only from completed, qualified reports with their input hashes and review records. Synthetic recovery establishes the correctness of the measurement procedure, not a finding about any language model.

## CPU validation and current scope

The [synthetic report](synthetic_validation/report.md), [metrics](synthetic_validation/metrics.json) and [checksums](synthetic_validation/SHA256SUMS) exercise all six behavioral accounts and additional cancellation controls. One consequential result is methodological: a common monotone nonlinear readout produces both an evidence-response interaction and a nonzero independent-versus-copy sensitivity contrast without task-specific latent evidence weighting or copy double counting. These contrasts alone therefore do not distinguish the explanations. The prior and supported-readout comparisons are necessary follow-ups, subject to their own qualification gates.

The [core confirmation](reviews/CORE_CODE_CONFIRM.md) verifies checkpoint integrity, exact completion-file binding, source-weight checks and sampled activation precision. The [analysis and operations review](reviews/ANALYSIS_OPERATIONS_REVIEW.md) independently checks the equations, simultaneous interval allocation, support boundaries and a complete synthetic smoke-to-development execution. The [final response](reviews/ANALYSIS_RESPONSE.md) and [confirmation](reviews/ANALYSIS_OPERATIONS_CONFIRM.md) close the planning, numerical-conditioning and publication issues. All 104 focused CPU tests passed. Its fixture is not a GPU benchmark. Real model qualification and evidence-response curves remain pending until measured scoring is complete.

From the repository root, with its Python dependencies installed:

```sh
python -m pytest -q tests/test_evidence_model.py tests/test_evidence_processing_core.py tests/test_evidence_processing_analysis.py tests/test_evidence_operations.py
bash -n pace/EPROC_gpu.sbatch
bash -n pace/EPROC_analyze.sbatch
python -m wf.evidence_processing.synthetic --out /tmp/eproc-synthetic-reproduction
```

Use a fresh destination for reproduction. For actual completed scores, the report command is:

```sh
python -m wf.evidence_processing.report --root SCORES_ROOT --model MODEL_TAG --stage smoke --out FRESH_REPORT_DIRECTORY
```

Repeat for development only after the smoke gate and measured allocation authorize it. The scheduling controller uses the slowest measured family, required loading and weight-preparation costs, a 30 percent allowance, five minutes for execution overhead and five minutes for the scheduler's advance signal. It rounds up and requires at least 15 minutes. The descriptive timing preview inside the smoke report is not the scheduling authorization. No interval or qualification decision from synthetic inputs is a claim about the four models.
