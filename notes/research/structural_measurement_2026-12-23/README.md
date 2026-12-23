# Structural measurement of world-model behavior

This investigation asks which measurements can distinguish how a predictor responds to evidence, state and action structure, beyond the size of its task-line effect. It audits completed work before adding analyses. All new score analyses reuse existing data and are exploratory; no frozen result or qualification gate is changed.

The [session index](../measurement_session_2026-12-23.md) also links the complete [earlier measurement reanalysis](../measurement_2026-12-23/README.md), including its code, metrics, figures, plans and reviews.

Start with the [results synthesis](../structural_measurement_results_2026-12-23.md). The [evidence report](evidence_report.md) gives all seven models, both wordings, neutral splits and question sensitivities. The [ranking report](ranking_report.md) gives all four models, both task lines, pair-transition tables, numerical sensitivity and fixed-objective one-step regret. [Validation and reproduction](validation.md) records checks and commands.

## Coverage and decisions

| Proposed question | Existing coverage | Unresolved identification issue | Action here |
|---|---|---|---|
| Does context change response to valid evidence? | Bayesian house; task-reliability slopes; neutral noisy-look response; evidence-suppression ladder | Prior open-history averages do not determine contextual modulation of the same finite observation | Analyze the matched no-look versus noisy-empty-look contrast in seven models, with two random-task wordings |
| Is interference equivalent to a fixed amount of evidence? | Goal-to-evidence ratios and graded priors | A non-flat monotone baseline with overlapping range is not established; two observations do not identify an inverse curve | Define the quantity, do not estimate an invalid ratio |
| Does context change a two-prerequisite rule? | Mechanism battery, one-state/action crossings, crafting menus | No audited dataset has four matched prerequisite states for one action and history | Design a small conjunction study; validate its simulator oracle and contrast algebra on CPU |
| Does an effect arise in state reports, conditional forecasts or their compatibility? | Graded Bayesian study already computes the exact symmetric decomposition; forced-fact, state-belief and localization studies | All seven graded-study residual tests fail a prerequisite; separately elicited answers need not form a joint distribution | Preserve not-assessable readings; coordinate future analysis with existing action-relevance and factorized-predictor designs |
| Does mitigation remove nuisance effects while preserving valid information? | Presentation mitigation, selective-invariance studies, training correction | Skill failures and privileged-information requirements; response magnitude can reward blanket insensitivity | Audit existing findings and give precise response-error definitions; no redundant mitigation score sweep |
| Does stable action discrimination hide reversals? | Within-state AUROC, decision flips, logged and closed-loop policies, score/cutoff transplantation | Net discrimination does not expose the fate of individual pairs; a threshold scanner can fail with unchanged order | Analyze pair transitions and preserved-order harms on 81 permitted crafting games, all four models |
| Is uncertainty due to state or dynamics? | Graded state and conditional reports | Necessary coherent distributions are not qualified; direct entropy need not equal reconstructed entropy | Defer entropy; no proxy decomposition |

The detailed [evidence audit](evidence_coverage.md) and [rules/state audit](rules_state_coverage.md) identify branches, revisions, schemas, original gates and model-specific limitations. The coverage claim concerns the inspected studies, not every possible file in the repository. [Mathematical definitions](framework.md) explain what each estimand identifies. [Remaining experiments](next_experiments.md) give minimal identifying changes, pilot stopping rules, sample-size scenarios and prompt costs. [Manuscript implications](manuscript_implications.md) separate useful clarifications from separate research directions.

## Analyses and validation

The [evidence plan](evidence_plan.md) and [ranking plan](ranking_plan.md) were independently reviewed before the new contrasts were computed. Historical results were already known, so this ordering does not make the reanalyses confirmatory. Each plan fixes populations, references, margins, dependencies, multiplicity and numerical limitations. The two primary families address different questions and are not a single omnibus test of world-model structure.

Evidence analysis uses all seven models and a joint family of 42 contrasts. Adjacent items share object names; paired circular blocks and wording-group sensitivity checks preserve more of this dependence than an independent-row analysis. The added observation is also an added transcript package. Its interaction with task wording cannot uniquely identify likelihood weighting.

Ranking analysis uses only the previously permitted 81-game subset: 552 menus and five candidates per menu. It excludes the 69 reserved games and all qualification games before numerical score decoding. The primary family has 16 slots: two quantities, two task lines against neutral exploration, and four models. The actual objective and chooser stay fixed. Pair ranks are properties of stored Yes/No score differences; they are not calibrated event probabilities.

The [CPU conjunction pilot](rule_pilot_metrics.json) checks 192 cloned simulator transitions in 48 generated worlds against independent ingredient-count arithmetic and eight planted response scenarios. It demonstrates that a common logit shift can change the probability-scale conjunction interaction and that a zero three-way interaction can coexist with a changed prerequisite effect. It does not establish model competence, prompt validity, numerical accuracy or power. No model calls or GPU runs were made for this pilot.

All final numbers are in the metrics JSON files; if prose and JSON disagree, the JSON is authoritative. Source manifests, analysis programs, planted tests, readable reports and checksums accompany the analyses.
