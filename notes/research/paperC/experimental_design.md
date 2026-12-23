# Diagnostic benchmark: proposed experiments and stopping rules

Status: proposed research direction under feasibility evaluation, 23 December 2026. The current deliverable is a CPU instrument check. No new language-model outcomes or independent planning results are available. This design distinguishes candidate experiments from authorized runs; it is not a frozen model-evaluation registration.

## Scientific question and bounded contribution

The broad question—whether predictive models respond appropriately to relevant and irrelevant changes—is already addressed by several benchmarks. A possible narrower experiment holds the visible cue values, queried event and action fixed while changing the cue's generative role: physical input, noisy observation, or independent metadata. It then asks whether the predictor follows the mathematically required probability change. Revealing the state offers an additional discriminating intervention: evidence about that state becomes redundant, but a physical control can still affect the outcome.

The distinction is useful only if it yields an actionable diagnosis beyond conventional proper losses stratified by task. A more elaborate score or a different toy environment is insufficient. Same-cue relevance switches in other forms already exist; the literature review limits the priority claim. The intended contribution would be a verified measurement contrast with external predictive value, not a general-purpose leaderboard.

## Full generator specification beyond the prototype

Represent a world as state variables, observation channels, executable action kernels and an explicit information set. Separate the machine-readable world, prompt renderer and reference solver. Preserve paired world identifiers through every transformation. The full generator should vary the following independently where the probability model permits it:

| Factor | Controlled change | Reference and checks |
|---|---|---|
| State and uncertainty | Different priors, partial evidence, explicit state revelation | Exact posterior; exclude zero-support evidence |
| Candidate action | Fixed action alternatives and multi-action sequences | Execute each branch from a restored state |
| Transition rule | Default, explicit alternative, gated permission | Printed rule agrees with execution; no appeal to common sense |
| Observation channel | Positive, null, reversed and redundant reports | Joint enumeration with channel stated in the prompt |
| Cue role | Physical input, observation, independent tag | Distinguish setting a cue from observing it |
| Objective and utility | Preferences or reward function only | Changes decision value, not physical truth unless a selection policy is specified |
| Surface form | Label swaps, order, prose/formal rendering, harmless filler | Reference unchanged; semantic audit independent of generation |
| Temporal structure | One-step, two-step and new graph composition | Direct and composed transition agree under a joint distribution |

The present CPU implementation is small: one binary transition family with three cue roles, hidden and exactly revealed state views, exact references and deliberate failure baselines. Authorization, goal selection, more complex graph composition and naturalistic validation are extensions, not advertised implemented features. Objectives are absent from the core experiment so removing goal-induced bias results leaves it intact.

A more informative model test must add state and action-outcome questions without assuming the former reveals an internal belief. Cross hidden and revealed states, and include equal-output cases across roles to demonstrate that numerical success alone cannot identify a strategy. Match marginal cue frequency and true effect magnitude where feasible, or stratify them explicitly. The initial factorial grid is balanced by design, not sampled from the generator's natural cue frequency; report this evaluation distribution.

The current grid does not match nonzero physical and informational shifts: their nonzero absolute-effect sets are disjoint within each split. All hidden physical test pairs move, all metadata pairs are null, and one third of hidden observation pairs are null. Role, magnitude, initial uncertainty and difficulty therefore remain confounded for model comparisons. This grid validates arithmetic and reporting. Future common-support cases require a different design; regression or reweighting cannot create the missing overlap. A physical marginal null can still flip individual outcomes, unlike independent metadata.

## Hypotheses, alternatives and falsification

| Hypothesis | Estimand and experiment | Controls and competing explanation | Result that defeats the proposed claim |
|---|---|---|---|
| H1: different profiles at similar conventional accuracy | Paired differences in role-stratified Brier regret and response error among models in a preregistered accuracy band, with uncertainty for the matching itself | Same items, readout, precision, inference budget; compare continuous endpoint loss rather than cherry-picked equal accuracy | Differences vanish after proper-loss/difficulty controls, lack reliability, or do not transfer to fresh worlds |
| H2: sensitivity and invariance dissociate | Error on true non-null pairs versus true-null pairs, including null physical pairs and reversed observation channels | Constant predictors, common offsets, shared competence failures; all models retained with admission status | One endpoint-loss/difficulty model explains both on held-out data; only engineered baselines dissociate |
| H3: failure to distinguish relevance from desirability | Secondary extension crossing preference text with explicit selection-policy informativeness and physical rules | Neutral line plus each preference separately; same words as independent metadata; lexical priming, pragmatics and arithmetic | Effects disappear under unambiguous process descriptions or are explained by known Paper A contrasts; then exclude this from Paper C |
| H4: diagnostics predict independent decisions | Incremental out-of-sample reduction in decision-regret prediction error after baseline accuracy, proper loss, calibration, difficulty and cost | Diagnostic worlds separate from policy worlds; fixed common planner; leave model families out; compare simple decision-weighted losses | No reliable incremental predictive value, only same-item algebra, or benefit disappears on new structures |
| H5: post-training changes specific capabilities | Within-backbone change in locked diagnostic profile, matched base/instruction/reasoning variants; causal claim only with randomized training intervention | Template and output competence, checkpoint provenance, reasoning budget and capacity; different vendors are not treatment arms | Uniform loss improvement suffices, output compliance explains changes, or training changes cannot be isolated |

H3 and H5 are separate research questions outside the core inference family, retained above to answer the initial proposal and identify ownership. H1 and H2 are instrument behavior checks, not a sufficient new paper by themselves. H3 primarily overlaps existing work and is not needed for the core. H4 is the most consequential but most demanding test. H5 should be postponed until a reliable instrument exists and must coordinate with existing training studies rather than duplicate them.

For model inference, use independent development families to fix parsing and any calibration. Freeze inclusion, weights, equivalence margins and uncertainty procedure before test forecasts. A candidate meaningful dissociation threshold is not selected from this CPU run: engineered predictors supply no empirical effect-size estimate for language models. Simulate power over a range of effects and cluster correlations, then choose a decision-relevant margin before collecting scores. Bootstrap or randomization should operate on complete worlds and preserve paired interventions. Count separate model families, not merely checkpoints, when assessing generalization across models.

## Cross-model feasibility stage, not yet run

Use at least three distinct model families with documented local checkpoints and the same short numeric interface. This can discover gross failures but cannot support a cross-model regression for H4 or a causal post-training claim. A diagnostic-only initial collection can use the predefined 24-request transport smoke from the released exploratory test corpus, counted within its 5,184 requests per model. It checks interface operation. Any parsing, calibration, model or template choice informed by these requests precludes calling this corpus untouched. Prepare a later sealed test using independent development families. Do not select only models passing a favorable response pattern. Record invalid responses and development competence separately. If a model cannot express the required forecast, mark its probability-profile interpretation unavailable and report the failure.

Compare the same reference probabilities under numeric reporting and a separately validated forced-choice interface on a fixed subset. No fitted conversion from raw logits is assumed. Keep label swaps, complements and reasoning budgets separate. Require qualitative error patterns to survive a fresh prose template and unseen parameter combinations before interpreting them. The released feasibility test set is no longer a sealed future holdout. A publication-scale design needs new structures and language, not merely new random identifiers.

The archival three-model bridge is limited to published CSA qualification outcomes. All three models passed interface checks. Gemma-4-31B-it passed all admission checks; Qwen3-8B failed deterministic-rule competence; Qwen3.5-9B failed deterministic-rule and positive-control competence. These are historical study-specific facts, not Paper C scores or evidence of a new capability dissociation. No refused ADR score records are reanalyzed. See [infrastructure inventory](infrastructure.md) for source commits.

## Naturalistic validation and independent utility

The existing crafting simulator is the lowest-cost executable transfer environment. Restore and clone inventory, intervene on a printed recipe or permission, and compare a physical change with an independent tag. It does not by itself validate posterior inference: add an explicit hidden-state and observation mechanism or limit the claim to deterministic transitions. ALFWorld requires its actual server and assets and a semantic audit of counterfactual replay. A simulated continuation or fixed-menu score edit is not a newly executed trajectory.

For independent utility, generate new worlds and action menus after fixing diagnostics. Compare a baseline fit using diagnostic-side role-stratified proper loss, difficulty, response propensity, calibration, arithmetic/readout controls, cost and decision-weighted errors with the same fit augmented by preregistered paired contrasts. Give both comparable flexibility and the same diagnostic information, without target decision forecasts. Evaluate incremental predictive loss on unseen structures and model families with a practical margin and uncertainty over both worlds and models. Matching ranks alone do not exclude quantitative improvement; an imprecise null leaves the question unresolved. Evaluate a fixed action-selection rule with true environment returns and complete action support. Compare models matched in aggregate forecast quality as well as a regression with preregistered baselines. Do not condition on a post hoc subset with favorable diagnostic-to-regret correlations. Require a prospective improvement on held-out structures and model families; if the diagnostic adds no useful information, the separate benchmark rationale fails.

## Sequence and stop conditions

1. Finish primary-source and project audits. Stop broad novelty claims when close precedents exist.
2. Validate exact references, paired construction, metrics and data accounting using a small CPU prototype and independent review. Fail closed on oracle disagreement or malformed predictions.
3. Before inference, identify a specific diagnosis the closest benchmarks and simple stratified losses cannot provide. Obtain independent novelty review and approve a bounded collection budget. If that argument fails, retain the code as shared measurement tooling and stop the separate benchmark.
4. Run the limited cross-model feasibility collection only after that decision. Lock readouts, controls and failure criteria beforehand. Stop escalation if all patterns reduce to formatting, general competence or proper-loss differences.
5. Only after a reliable non-goal finding, run fresh structures and independent decisions. Scale models and domains only to resolve an identified uncertainty.

## Separation from existing studies

Paper A's existing task-context effects, evidence-use experiments, mitigation tests, archived action comparisons and ongoing closed-loop work remain Paper A. Paper B's logging-policy interventions, training-origin tests and corrective training remain Paper B. Shared exact oracles, environment adapters and scoring infrastructure should be credited and reused, but shared code does not make old results new evidence.

Paper C would need fresh non-goal role-switch data, independently validated interfaces, reproducible behavioral distinctions, and a new external-validity result. Reusing a Paper A table as a new benchmark result, or splitting the same intervention into a third narrative, would create substantive overlap. If removing every goal-induced-bias result eliminates the scientific finding, this direction has failed its independence requirement.
