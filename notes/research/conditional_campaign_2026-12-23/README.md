# Conditional evidence, selective mitigation and prospective decision cost

This campaign asks three linked questions: how an objective changes the response to real evidence, whether an intervention can remove only inappropriate influence, and whether the remaining distortion predicts costly decisions on unseen worlds. It consolidates existing experiments rather than replacing them. **The present deliverables are CPU analyses, a shared measurement implementation and development specifications. They are not new model qualification or confirmation results.**

Start with the [claims matrix](claims.md) and [novelty boundary](novelty.md). The [source and mitigation specification](source_and_mitigation.md) covers source-role interpretation, action-dependent transitions and selective intervention. The [downstream specification](downstream_plan.md) covers prediction, controlled score perturbations, environmental costs and natural exposure. The [evidence coordination note](evidence_coordination.md) preserves the frozen EPROC implementation and identifies the additional lexical-carrier request that it does not yet cover.

## What the CPU work adds

The [measurement module](../../../wf/conditional_measurement.py) reports signed movement alongside its absolute, positive and negative components; explicitly labels neutral and omitted references; and separates candidate classification, pair ranking and selected-action corruption. It reconstructs the actual ordered policy, including fallback and cutoff changes. Neutral calibration and equivalent-evidence transformations require independent development families and explicit support checks. The [measurement guide](measurement.md) states the estimands, weighting, uncertainty and limitations. [Planted examples](planted/measurement/report.md) are synthetic instrument checks, not model results.

The [opened crafting replay](crafting_replay/report.md) applies the same code to the previously inspected 81 games. It reproduces all 16 historical corruption/correction counts. For Gemma under the alternative task, the small signed score shift hides substantially larger absolute movement and both harmful and beneficial selection changes. Mistral under the true task has more failure-producing switches than corrections, while its point estimate of one-step regret change is slightly negative and unresolved. These are useful reminders that neither signed movement nor a failure count alone measures cost. They reuse earlier data and cannot be called new confirmation. Every model and both task contrasts are reported.

The [source audit](source_and_mitigation.md#the-transition-study-has-two-independent-failures) reproduces ADR's writer–reader mass-tolerance discrepancy on public development records. It does not repair those records, recompute hypotheses or erase the reversed-transition admission failure. The [natural-exposure sizing audit](downstream_sizing/report.md) finds no unused single-batch tasks in the proposed long-horizon range. A repeated-production extension yields far fewer distinct groups than target IDs and requires new qualification. This prevents an unjustified large loop experiment.

The [forecast contract](forecast_contract.md) implements separate prospective and contemporaneous inputs, family-disjoint development fits, sealed predictions and a later outcome join. It includes constant, menu-size and confidence/margin baselines, with observed-shift and geometry additions only in contemporaneous mode. Its [synthetic validation](planted/forecast/report.md) checks leakage and accounting. Development-donor forecasts, CED correction and the reserved-sample release remain separate work; this contract is not a completed CED experiment.

## Scientific dependency map

“Established” below always refers to the stated population and instrument. “Not assessable” is a failed prerequisite, not a null effect. Running/queued descriptions in source notes are historical snapshots, not verified current scheduler states.

| Question or study | State at campaign start | Next action and dependency |
|---|---|---|
| Structural LS observation interaction | Established exploratory model/wording results | EPROC separates matched report structure from evidence strength. |
| EPROC evidence curve and sham | Reviewed, frozen; no model scores | Run its existing two-family smoke, then gated 48-family pilot. |
| EPROC starting priors and sequences | Conditional implementation prepared | Require base qualification, supported prior response and source checks; no automatic expansion. |
| Lexical non-goal companion | Missing from original EPROC | Separate matched-carrier development specification; coordinate with CSA carrier work. |
| CSA source reliability | Completed; Gemma qualified; Qwen comparisons not assessable | Use existing results; test carrier and source-order explanation on new families. |
| ADR action-dependent kernel | Qwen3-8B failed admission; others require status reconciliation | Diagnose numerical validation separately; finish existing jobs before any new presentation. |
| BG state/kernel decomposition | Prerequisites failed for residual claims | Do not relabel a new decomposition as assessable without new qualification. |
| EXP1 house question-free reply | Completed model-specific results | Gemma qualifies for its instrument; no universal response-format transfer. |
| EXP1b state and explicit posterior | Completed Qwen results; Gemma separate | Existing posterior presentation differs from a pre-observation prior; preserve number-reading failures. |
| EXP2 natural grounded completion | Existing pipeline, latest published smoke and execution snapshot only | Reconcile completion before any duplicate collection; no campaign verdict yet. |
| EXP3 question-free ALFWorld | Completed model-specific results | Gemma meets its no-material-change rule; Qwen3-8B/Mistral failures remain unassessable. |
| MIT mitigation | Completed, reanalyzed; deployable selectivity not established | FACT extension must retain positive and reversed information use, not only shrink means. |
| FACT | Latest component design and partial implementation already exist | Preserve original estimand; implement separate absolute-distortion extension and component controls. |
| TRANSPLANT | Completed controlled replay and bounded transfer results | New menus and pre-outcome forecasts, not another same-sample reconstruction. |
| CED counterfactual detection | Exploratory draft results; reserved half closed | Finish predictor and evaluation freeze; separate candidate detection, new corruption and signed cost. |
| STAMP / SGU | Designed, not new qualified results | CPU exact-cost simulator checks before native decisions; require evidence selectivity for SGU. |
| QFL | Existing frozen protocol and pipeline | Finish unchanged after live status reconciliation. |
| CLX | Completed development pilot; diversity/competence limitations | Fresh inventory first; current long single-batch population exhausted. |
| TJF | Existing demonstrations and exposure diagnostic | Do not treat engineered exposure as natural prevalence or start a duplicate. |

```mermaid
flowchart TD
  A[Reconcile existing CSA and ADR records] --> B[Qualified source and action predictions]
  E[Frozen EPROC smoke and development] --> C[Supported prior and nonlinear comparisons]
  C --> D[Qualified two-observation accumulation]
  B --> F[FACT selective component pilot]
  E --> F
  M[Common measurements and policy replay] --> P[CED and strict downstream forecasts]
  F --> P
  P --> S[STAMP and SGU: exact costs and executed trajectories]
  Q[Finish QFL unchanged] --> N[Natural-exposure qualification]
  X[CLX fresh inventory and precision screen] --> N
  S --> H[Separately frozen prospective confirmation]
  N --> H
```

The diagram shows scientific dependencies, not permission to bypass each study's gates. Independent paths can proceed on CPU. Source-role follow-up is useful, but repeating the already-completed CSA factorial would add little. The next native priority is finishing the existing action/source qualifications and executing EPROC; selective mitigation comes before a broad new natural-exposure loop.

## Costed sequence and stopping

[execution.md](execution.md) distinguishes exact prompt counts, measured historical rates, prospective timing measurements and hard accounting ceilings. No new package receives a full allocation from another study's throughput. A two-family technical check precedes each new development expansion. Measured precision, semantic gates, family support and expected interval width determine whether to continue. Unavailable precision, failed competence, no fresh families or unattainable precision must remain explicit stopping outcomes.

The new specifications identify the remaining implementation work. Their development targets are screens, not confirmatory margins. No generic 50-percent mitigation threshold is substituted for FACT's frozen criterion. Confirmation requires a separately reviewed complete set of endpoints, noninferiority margins, model and family populations, resource bound and prediction freeze. An untouched file is not necessarily an untouched population when parent aggregates have already been published.

## Reproduce and inspect

From the repository root with NumPy, SciPy and pytest installed:

```sh
python -m pytest -q tests/test_conditional_measurement.py tests/test_conditional_forecast.py
python notes/research/conditional_campaign_2026-12-23/verify_replay.py notes/research/conditional_campaign_2026-12-23/crafting_replay/metrics.json
python notes/research/conditional_campaign_2026-12-23/source_audit.py > /tmp/campaign-source-audit.json
```

The [measurement guide](measurement.md) documents fixture regeneration. The [downstream specification](downstream_plan.md) gives the pinned source checkout and exact inventory command. Archive owners can run the [crafting adapter](replay.py) with `--repo`, `--dspa`, `--excluded` and a fresh `--out`; the exclusion manifest is mandatory. Sealed metrics accompany every numerical report. Reviews are in [reviews/](reviews/). Historical outcomes and frozen manuscripts remain unchanged.
