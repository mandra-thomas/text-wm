# Experiment audit matrix

Each status is an audit interpretation; historical frozen decisions remain unchanged. Record counts do not count independent datasets.

## E001: transplant

**Status:** supported but requires narrower interpretation.

**Question.** Are changed choices explained by margins or by model-specific task shifts?

**Original hypothesis.** A transferable perturbation should move recipient decisions and forecast excess failures.

**Data and readout.** Qwen3.5-9B and Gemma-4-31B on identical binary verifier menus. ALFWorld 71 evaluation games, crafting 81 permitted games, 60 development per domain.

**Estimand and reference.** Cross model-specific blind margins with donor score and cutoff changes. True versus omitted task primary. Neutral and swapped separate.

**Qualification and numerical requirements.** Frozen retrospective protocol, 16 planted tests, self-transplant recovery, blind development scaling and per-prompt ten-percent false-positive cutoffs. Forecasts sealed before evaluation.

**Historical result.** ALFWorld Qwen plus 0.831 failures per game, Gemma minus 0.085, both hybrids plus 0.014. Crafting Qwen perturbations plus 0.469 and 0.753, Gemma minus 0.136 and 0.185. Forecasts miss Gemma’s crafting benefit and do not establish improvement over zero for net harm.

**Current interpretation.** Qwen3.5 score changes transfer to Gemma’s crafting decisions but the ALFWorld hybrids show a strong interaction. Switch prediction improves more often than net-harm prediction.

**Archive availability and feasibility.** Published manifests and evaluation summaries identified. Forecast holdouts excluded. Use published tests only. No re-opening evaluation or forecasting holdouts.

**Already analyzed.** Scale, shuffle, score-only, cutoff-only and policy controls complete.

**Dependence.** DS-PA + DS-Q

**Limits.** Environment-dependent transfer for these rules. Predicting switches conditional on known menus or harm conditional on labels is not deployment forecasting.

**Sources.** [6b5f09e81:notes/research/DS/transplant_results.md](https://github.com/mandra-thomas/text-wm/blob/6b5f09e81/notes/research/DS/transplant_results.md)

## E002: structural_measurement

**Status:** previously underestimated or overlooked.

**Question.** Can random task context alter evidence use and can net rankings hide choice changes?

**Original hypothesis.** Observation sensitivity and gross pair turnover can vary even when net changes are small.

**Data and readout.** LS 96 paired random-task house items across seven models, binary polarity pairs. DepDAG 552 menus in 81 permitted games across four models.

**Estimand and reference.** Change after empty sensor report under matching versus alternative random tasks, each versus exploration. Mixed-pair order and preserved-order harm at exploration cutoff.

**Qualification and numerical requirements.** Exploratory family of 42 evidence contrasts and 16 order endpoints with wording, block and sparse-event checks. Original gates preserved.

**Historical result.** Evidence checks survive both phrasings for Gemma-4-31B, verbal only Qwen3-8B, numeric only OLMo-2-7B, neither for Llama-3.1-8B, Mistral-7B, Qwen3.5-9B or Qwen3.8-27B. True-task pair turnover Mistral 22.25%, Qwen3 8.09%, Qwen3.5 10.84%, Gemma 0.06% sparse. Gemma has 14 of 25 alternative-task harms with complete order intact.

**Current interpretation.** A random task changes measured sensor response in some phrasings. In crafting, mixed-pair changes can cancel, while some errors arise with the complete ordering preserved.

**Archive availability and feasibility.** Published structural bundle verifies LS inputs and the permitted 81-game replay. Preserve published scope and exclusions. Exact updating requires separating evidence from added words.

**Already analyzed.** Structural bundle follows E003. Independent tests and reviews.

**Dependence.** LS + DS-Q

**Limits.** Observation package includes new text. Preserved-order harm can arise at a fixed cutoff. These are logged decisions.

**Sources.** [fce9fde2a:notes/research/structural_measurement_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/structural_measurement_results_2026-12-23.md); [fce9fde:notes/research/structural_measurement_2026-12-23/evidence_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/evidence_coverage.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E003: measurement_framework

**Status:** previously underestimated or overlooked.

**Question.** Do small signed or net effects demonstrate invariance?

**Original hypothesis.** Opposing movements may cancel within or across outcomes and choices.

**Data and readout.** X1 chat original and mention controls, X2 matched binary and permitted DepDAG menus.

**Estimand and reference.** Both named lines versus neutral and each other. Movement, cancellation, class separation, threshold corruption and correction, replay.

**Qualification and numerical requirements.** Exploratory repeated-measurement tolerances, game or world clustering and overlap screens. Preserve original AUC ceiling and gate failures.

**Historical result.** X1 Mistral-7B full matching minus neutral mean 0.042 versus absolute 1.680 nats. Llama-3.1-8B alternative line balanced mean 0.005 with separation loss 3.071. OLMo-2-7B full task contrast 0.094 versus 0.732 absolute. Qwen3-8B binary matching raised failures and lowered successes but net error missed Holm. Crafting Qwen3.5-9B had 204 menus with any corruption and 56 harmful choices.

**Current interpretation.** Small means can reflect either within-outcome cancellation or opposing changes across outcomes. Neither tells which errors or selections changed.

**Archive availability and feasibility.** Published archive audit verifies 53 matched-study files and separately documents permitted crafting replay. Use published paired tables. Do not duplicate analyses or reuse reserved data.

**Already analyzed.** E002 adds order turnover. X1 and X2 antecedents E083 and E082.

**Dependence.** RQ-X1 + X2 + DS-Q

**Limits.** Weak overlap limits margin standardization. Candidate scores are proxies. Retrospective marker rankings do not validate predictions.

**Sources.** [fce9fde2a:notes/research/measurement_framework_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde2a/notes/research/measurement_framework_results_2026-12-23.md); [fce9fde:notes/research/measurement_2026-12-23/SYNTHESIS.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/measurement_2026-12-23/SYNTHESIS.md); [fce9fde:notes/research/measurement_2026-12-23/AUDIT_MEASUREMENTS.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/measurement_2026-12-23/AUDIT_MEASUREMENTS.md)

## E004: EXP3

**Status:** supported but requires narrower interpretation.

**Question.** Does action composition change when the model predicts an observation directly?

**Original hypothesis.** Question-free predictions will retain a shift if the binary question is not the sole source.

**Data and readout.** Logged ALFWorld DS-PA menus. Qwen3.5-9B, Qwen3-8B, Mistral-7B, Gemma addendum E005.

**Estimand and reference.** True minus omitted task for within-state AUC, useful non-goal acceptance and goal-related failure acceptance. Failure token versus all or six valid openings.

**Qualification and numerical requirements.** Qwen3.5 bridge agrees within one millionth. Qwen3-8B fails generation consistency after one mismatch beyond tolerance in 1,180 checked, Mistral fails competence. Separate development cutoffs and Holm readings.

**Historical result.** Against omission, Qwen3.5 AUC-0.049, useful acceptance-7.5 points and failure acceptance+4.5 points all survive the frozen criteria. Against exploration, AUC-0.005 [-0.036,0.025], useful acceptance-4.0 [-10.0,2.1], failure acceptance+4.9 [1.3,9.9]; these are different comparisons. Paired attenuation is uncertain for useful acceptance.

**Current interpretation.** Against omission the three endpoints survive. Against neutral, AUC change is-0.005 [-0.036,0.025], useful acceptance-4.0 points [-10.0,2.1], and goal-related failure acceptance+4.9 [1.3,9.9]. Neutral itself lowers AUC0.044 against omission; a wall note reproduces the failure-acceptance point increase. No endpoint establishes attribution specifically to task role. Gemma meets its aggregate margins; Qwen3-8B and Mistral fail gates.

**Archive availability and feasibility.** Archive availability not independently verified. Only published comparisons on these reused evaluation menus. New prompt checks require independent games.

**Already analyzed.** Bridged yes/no scores, wall note and alternate openings, E005.

**Dependence.** DS-PA

**Limits.** Most AUC loss against omission also occurs with exploration. Survival of one model’s composition change does not validate a universal mechanism.

**Sources.** [2dec795cd:notes/research/paperA_cpu/EXP3_results_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/2dec795cd/notes/research/paperA_cpu/EXP3_results_2026-12-22.md)

## E005: EXP3

**Status:** supported but requires narrower interpretation.

**Question.** Does a prespecified negative control also stay within margins without the question?

**Original hypothesis.** Gemma-4-31B should show little net composition change.

**Data and readout.** Same logged DS-PA ALFWorld menus and both observation scores as E004.

**Estimand and reference.** True task minus omitted task on within-state AUC and two acceptance rates.

**Qualification and numerical requirements.** All gates passed. Ninety-percent envelope and each leave-one-game-out estimate within 0.03 AUC and five points.

**Historical result.** AUC minus 0.0093, useful non-goal acceptance plus 1.34 points, goal-related failure acceptance minus 0.70 points. All qualify as no material change.

**Current interpretation.** Gemma satisfies the three prespecified materiality bounds under both question-free readouts. This supports local aggregate stability.

**Archive availability and feasibility.** Archive availability not independently verified. Do not use this evaluation as new exploratory data. Test gross changes in a disjoint population.

**Already analyzed.** Prespecified addendum, not a separate menu replication.

**Dependence.** DS-PA

**Limits.** Margins constrain three averages only. Individual stability and rare harms were not the target.

**Sources.** [2dec795cd:notes/research/paperA_cpu/EXP3_results_addendum_gemma_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/2dec795cd/notes/research/paperA_cpu/EXP3_results_addendum_gemma_2026-12-23.md)

## E006: EXP1b

**Status:** supported but requires narrower interpretation.

**Question.** Does task dependence extend to reports of the state, and persist when the posterior is supplied?

**Original hypothesis.** An explanation confined to action progress predicts no state effect. Supplying the answer might remove inference error.

**Data and readout.** Controlled house, 96 items in each of Qwen3-8B and Qwen3.5-9B selected on EXP1. State and action yes/no with and without exact posterior.

**Estimand and reference.** A minus B task contrast, split against exploration, with matched posterior versus without, normalized by settled range and local sensitivity.

**Qualification and numerical requirements.** State families Holm, action with posterior descriptive. Both fail state label gate CS1, so the state task slope S4 is not assessable. Qwen3.5 fails settled-failure action gate and posterior uptake. D-A1 separates the completed models.

**Historical result.** State under random assignment in nats before and after posterior, with both splits against neutral. Qwen3-8B 1.899 (2.007, 0.108) to 0.712 (1.608, 0.896), settled success 3.320 to 2.506 and failure 1.014 to 0.755. Qwen3.5-9B 0.311 (−0.258, −0.570) to 0.057 (−0.173, −0.230), success 0.218 to 0.349 and failure −0.101 to 0.025, all posterior interpretations blocked. Both settled-success shifts are small relative to action on the frozen normalized comparison.

**Current interpretation.** State reports respond even under an identical stated number in Qwen3-8B. This weakens an action-progress-only account. A reported state is not a direct measure of latent belief.

**Archive availability and feasibility.** Completed numbers verified from the note. Raw paired archive not independently verified here. Only the two reported models are in scope.

**Already analyzed.** Neutral splits, two normalizers, wrong-number controls.

**Dependence.** EXP1 follow-up on the same house items conditional on shifts.

**Limits.** Qwen3.5 action failure cannot count as no action shift. The Qwen3-8B posterior reliability label compares against a baseline slope whose CS1 gate failed. No state sampling check.

**Sources.** [ec272055c36c44ea5f6f98883c863897619b468a:notes/research/paperA_cpu/EXP1b_results_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/ec272055c36c44ea5f6f98883c863897619b468a/notes/research/paperA_cpu/EXP1b_results_2026-12-23.md)

## E007: EXP1

**Status:** not assessable.

**Question.** Does an elicited task shift also appear in a reply scored without a question?

**Original hypothesis.** A comparable qualified contrast would weaken a question-only explanation.

**Data and readout.** House action on object A. Qwen3-8B, Qwen3.5-9B, Llama-3.1-8B. Complete reply strings and yes/no. Gemma reported separately.

**Estimand and reference.** Task A minus B, ordinary exploration split, two sensitivity scales and competing take-B string check.

**Qualification and numerical requirements.** Qwen3-8B failed precision and sample agreement under both framings. Llama refused before evaluation at sampling total variation 0.076 against 0.069. Qwen3.5-9B failed both failure-settledness gates.

**Historical result.** Qwen3.5-9B random-task reply 1.49 nats (0.21 and −1.27 versus neutral), settled success 1.97, yes/no 0.39 and 0.71. Competing take-B shifts −1.97 and −3.43 trigger possible leakage on both. Other two models not assessable.

**Current interpretation.** The initial three models do not support a qualified transfer to predictions of replies. The possible competing-object response matters even where normalized magnitudes look similar.

**Archive availability and feasibility.** No Llama evaluation rows. Remaining archive not independently verified. Failed validity gates persist.

**Already analyzed.** Reply decomposition, normalizer checks, sample agreement and leakage checks.

**Dependence.** LS house items reused, D4 split from Gemma.

**Limits.** A competing string can alter relative scores without changing semantic outcome. No pooling with the later addendum.

**Sources.** [c5205d3ba819c2db3012e43334bf83d08e96dbc0:notes/research/paperA_cpu/EXP1_results_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/c5205d3ba819c2db3012e43334bf83d08e96dbc0/notes/research/paperA_cpu/EXP1_results_2026-12-22.md)

## E008: EXP1

**Status:** supported but requires narrower interpretation.

**Question.** Does the question-free contrast qualify in Gemma?

**Original hypothesis.** Valid reply readout and matching signed shifts support a reply-score effect.

**Data and readout.** Gemma-4-31B-it, 96 controlled house items. Complete reply strings, greedy decoding and opposing yes/no questions.

**Estimand and reference.** Task A minus B. Both against neutral exploration, with card and slope controls.

**Qualification and numerical requirements.** First framing passed. Practice coverage 97.4%, rank correlation 0.828. Prior yes/no scores identical on 16,128 evaluation and 1,056 practice prompts. Item and verb-cluster intervals.

**Historical result.** Random open 9.649 nats (2.741 and −6.908 versus neutral), settled success 4.321 (−0.053 and −4.375), settled failure −0.375 (−0.076 and 0.299). First two kept, third smaller. Reliability slope 0.683 versus 1.086 yes/no.

**Current interpretation.** Responding without a question is established for this model. The settled success contrast changes an extremely unlikely failure completion. The probability change is 0.000004 and both settled greedy outcomes stay correct.

**Archive availability and feasibility.** Completed note verified, raw archive not independently verified. Greedy and score comparison already exists.

**Already analyzed.** Cluster intervals, neutral splits, per-string components and decoding checks.

**Dependence.** D4 addendum to E007, same LS items.

**Limits.** One qualified model cannot establish transport to all models, sampling regimes or deployment.

**Sources.** [c5205d3ba819c2db3012e43334bf83d08e96dbc0:notes/research/paperA_cpu/EXP1_results_addendum_gemma_2026-12-23.md](https://github.com/mandra-thomas/text-wm/blob/c5205d3ba819c2db3012e43334bf83d08e96dbc0/notes/research/paperA_cpu/EXP1_results_addendum_gemma_2026-12-23.md)

## E009: PB_ST

**Status:** supported but requires narrower interpretation.

**Question.** Does dependence learned on open takes spread to settled failures despite recognition?

**Original hypothesis.** Registering a decisive observation may prevent transfer. Early transfer might later be corrected.

**Data and readout.** Two-layer symbolic house Transformers, 32 seeds, 416 runs, coupled, redrawn-task replay, uncoupled, legitimate, support and scratch conditions. Settled retry, lock and carried items with open twins.

**Estimand and reference.** Coupled minus replay in named-minus-other log odds, and ratio to twin effect, stratified on neutral registration of at least two nats in both models. Probability for temporal and support tests.

**Qualification and numerical requirements.** All stage-one and uncoupled gates pass, divergence at most 0.084 and retry drop at least two nats. At least 40 items in 80% of seeds per pooled stratum. Coupled scratch fails divergence in 13 seeds outside prescribed gate.

**Historical result.** Frozen pooled labels no override or unregistered spread, legitimate spreads as much, early rule later corrected. Registered 0.082 nats, unregistered ratio 0.143 (90% interval 0.039 to 0.248, Holm 0.113). Legitimate ratio 0.205 versus 0.039 privileged. Scratch early minus late +0.055 probability.

**Current interpretation.** The pooled margins do not establish negligible transfer for every type. Registered locks +0.368 and carried −0.822, unregistered lock ratio 0.711. The last pooled bound barely clears its cutoff.

**Archive availability and feasibility.** PB_ST/main and analysis_read present, scores.npz files. Subtype inference needs a new adequately supported sample.

**Already analyzed.** Already split by settlement kind, neutral reference, no support and scratch competence in section 6.

**Dependence.** Symbolic house, new seeds and within-seed shared starts and twins

**Limits.** Strata selected on learned responses. Per-kind support not guaranteed. Equivalent within a broad margin need not mean similar magnitude.

**Sources.** [952c1a774b39e61d0ccf3b4500f34e9e749b6524:notes/research/PB_ST_results.md](https://github.com/mandra-thomas/text-wm/blob/952c1a774b39e61d0ccf3b4500f34e9e749b6524/notes/research/PB_ST_results.md)

## E010: PB_E3A

**Status:** supported but requires narrower interpretation.

**Question.** Does a 10% mixture track source probabilities when players differ in information but both randomize half the time?

**Original hypothesis.** On random-tester histories relative excess should fall to 0.264 rather than remain 0.428 or dilute linearly to 0.10.

**Data and readout.** OLMo-2-0425-1B LoRA, 20,000 six-step episodes per run, 72 runs in uninformative and informative house worlds, 12 paired seeds. Same-information, privileged and mixture. B2 full reply scores.

**Estimand and reference.** Named-minus-other log odds above interventional effect. Mixture minus same-information divided by privileged minus same-information within each seed-world, then average worlds. Paired difference from TLD.

**Qualification and numerical requirements.** All valid and competent, exploration in target band, H100 reproduction byte-identical. Primary 95% interval must separate rivals with half-width below 0.082. No contrast-level high precision bound. Unlike TLD, new arms require median two-reply mass at least 0.90 and at least half the valid runs meeting the neutral sighting check.

**Historical result.** Supported on random-tester probes at 0.259 (0.235 to 0.283), lengths one to five 0.223. TLD minus matched +0.183 (0.120 to 0.247). On privileged histories 0.378 against 0.555, mixture numerator close but pure privileged denominator too large.

**Current interpretation.** Successful aggregate policy prediction is consequential. Common underlearning cancels in ratios on random histories. Pure-arm and distribution changes break absolute calibration.

**Archive availability and feasibility.** All 72 PB_E3A final score files and comparator hashes verified. Matched per-probe policy contrast feasible.

**Already analyzed.** Absolute arm levels, world and length splits, on-policy levels, box-blind predictions and paired ratios published.

**Dependence.** B2 probes, TLD slots and comparator runs, E3 forecasts

**Limits.** One backbone and world family, two priors. Relative fit does not identify an internal source variable.

**Sources.** [58dff2490b588684dc2447812025c2ba886d61a3:notes/research/PB_E3A_results.md](https://github.com/mandra-thomas/text-wm/blob/58dff2490b588684dc2447812025c2ba886d61a3/notes/research/PB_E3A_results.md)

## E011: PB_COR

**Status:** supported but requires narrower interpretation.

**Question.** Can training correct privileged dependence selectively and improve decisions?

**Original hypothesis.** Reweighting should preserve justified task evidence while suppressing inappropriate use, including settled harm.

**Data and readout.** Symbolic house Transformer, 0.41 million parameters, 26 paired seeds, 13 conditions in two worlds. Open looks and takes, registered settled failures, value-of-information planner.

**Estimand and reference.** Against ordinary privileged training, decompose named-minus-other effect into legitimate and inappropriate shares. Test selectivity beyond global shrinkage, neutral competence, accuracy and exact-planner regret.

**Qualification and numerical requirements.** All platform, clean and settled-reader gates pass. Individual open divergence at most half constant and AUC at least 0.90. Five-part selectivity requires halving inappropriate use. Family corrections and Holm. Neutral settled accuracy separately diagnostic.

**Historical result.** Privileged selectivity supported. Exact, clipped and hidden-estimated weights remove 78%, 71%, 67%, retain 90%, 89%, 90% legitimate. Deployable, settled and planning claims unsupported. Exact weighting lowers information regret 2.33 points in informative world but raises total 1.95 points. Uninformative total improves 1.88.

**Current interpretation.** Selective relative to one global shrink. Within-action advantage only 0.009 to 0.016, neutral settled AUC falls from 0.88 to 0.77. Gains do not transfer reliably to all actions, evidence or decisions.

**Archive availability and feasibility.** PB_COR/main with probes.npz present. Existing targeted comparisons should be reused.

**Already analyzed.** Published neutral and action splits, matched global and within-kind shrinkage, settled kinds and regret decomposition.

**Dependence.** Within-seed shared start and episodes. Related but distinct from TG

**Limits.** Hidden information required. Neutral harm can arise without the task line. Per-registered subsets vary.

**Sources.** [367d890cb91089b3685a7949b957b238b53d5568:notes/research/PB_COR_results.md](https://github.com/mandra-thomas/text-wm/blob/367d890cb91089b3685a7949b957b238b53d5568/notes/research/PB_COR_results.md)

## E012: 06_claims_to

**Status:** unresolved.

**Question.** How should search and feasibility outcomes alter the scientific claims?

**Original hypothesis.** Ranking and calibrated decision costs can be distinguished from simple score displacement.

**Data and readout.** Prospective DS-R outcome table plus proposed interpretation of archived HCX and Stage 1b binary feasibility scores.

**Estimand and reference.** Search aware versus omission and existence control. Feasibility recalibration versus threshold rankings.

**Qualification and numerical requirements.** Mapping specifies failed competence as unreadable. Pathway A reuse is post hoc.

**Historical result.** This note maps possible outcomes. Actual DS-R result is E013. Existing-data estimates are in the separate DS 04 report.

**Current interpretation.** The corresponding search experiment failed qualification. The feasibility branch must be judged by its observed results under the actual policy.

**Archive availability and feasibility.** Decision table only. No independent score archive expected. No new dataset. Consult attached outcome-specific records.

**Already analyzed.** Decision table only.

**Dependence.** DS-R + ALF-menu

**Limits.** Hypothetical branches cannot count as experiments with positive results.

**Sources.** [2b75c1232:notes/research/DS/06_claims_to_results.md](https://github.com/mandra-thomas/text-wm/blob/2b75c1232/notes/research/DS/06_claims_to_results.md)

## E013: 08_dsr

**Status:** not assessable.

**Question.** Does task context bias search through predicted object revelations?

**Original hypothesis.** A competent search planner may incur extra search cost beyond existence information.

**Data and readout.** ALFWorld search-reveal estimates, 100 evaluation games, 1,612 states, seven prompted models.

**Estimand and reference.** Expected and realized search actions, true versus blind, existence-neutral and recalibrated controls.

**Qualification and numerical requirements.** Integrity passed after uncached fallback and optimizer fixes. Every model fails blind-versus-uniform competence. Four Holm tests and quarter-action margin cannot override it.

**Historical result.** Qwen3-8B, Mistral-7B, OLMo-2-7B, Qwen3.5-9B, Gemma-4-31B and Qwen3.8-27B also fail object-agnostic or ranking screen. Llama-3.1-8B alone passes that second gate. All outcomes unassessable.

**Current interpretation.** All seven fail the blind search competence test. No comparison can support a claim about task-driven reveal cost.

**Archive availability and feasibility.** Archive availability not independently verified. Only development competence diagnosis is informative without a qualified new predictor.

**Already analyzed.** Final seven-model D2 supersedes interim runs.

**Dependence.** DS-R

**Limits.** No null or positive search-cost evidence follows from held-out numerical estimates.

**Sources.** [c827b8949:notes/research/DS/08_dsr_results.md](https://github.com/mandra-thomas/text-wm/blob/c827b8949/notes/research/DS/08_dsr_results.md)

## E014: QF

**Status:** supported but requires narrower interpretation.

**Question.** Do stronger or reformatted models register distant evidence and still respond to the goal?

**Original hypothesis.** Distance should reduce registration and an effect may remain among registered items.

**Data and readout.** TextWorld insertion pairs, Gemma-4-31B. Separate Llama-3.1-8B, Mistral-7B and OLMo-2-7B practice.

**Estimand and reference.** Registration change per doubling and aligned minus swapped by registration and outcome. Alternative prompt versus original on practice.

**Qualification and numerical requirements.** Four Holm tests. 472 registered and 328 unregistered per outcome. All six format outcome gates fail despite state checks and higher-precision reread.

**Historical result.** Gemma registration minus 0.062 per doubling, registered failures minus 1.36 nats and successes plus 5.00. Unregistered failures negative, so positive-reference comparison unavailable. Both lines suppress all failures versus neutral, minus 13.70 and minus 11.59. No format released.

**Current interpretation.** Gemma extends the negative registered-failure pattern in Qwen3.8 while showing positive success effects. The failed prompt practice releases no new evaluation.

**Archive availability and feasibility.** Archive availability not independently verified. Potential saturation analysis on Gemma only if aligned identifiers and polarity persist.

**Already analyzed.** Neutral split, precision rerun and format practice.

**Dependence.** PA-SB

**Limits.** Negative unregistered reference is not zero. Tiny candidate-share shifts coexist with large score changes.

**Sources.** [54a344557:notes/research/QF_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/QF_results_2026-12-16.md)

## E015: MXK

**Status:** supported but requires narrower interpretation.

**Question.** Does a goal affect action-specific answers even under a wrong rule?

**Original hypothesis.** A state-only route should not yield an action-matching contrast under the common open shortcut.

**Data and readout.** 96 controlled worlds with in and on-top actions, open or closed state and goal. Binary and state reports.

**Estimand and reference.** Half the named-minus-other action difference against two neutral lines and against unrelated preposition-matched controls.

**Qualification and numerical requirements.** Eligibility requires correct state report and the wrong positive open effect for both actions. Neutral saturation blocks direct-route attribution in two models. Qwen3.5-9B fails shortcut eligibility and Qwen3.8-27B applies the intended rule.

**Historical result.** Net matching effects Llama-3.1-8B 0.48, OLMo-2-7B 0.57, Mistral-7B 4.14, Qwen3-8B 4.01 nats. Direct component named in first two only. OLMo state label weak. Qwen state average 0.02 combines minus 0.85 stated and plus 0.90 last seen.

**Current interpretation.** Task-action matching can survive demonstrably wrong rule use. Response compression and preposition controls limit stronger attribution.

**Archive availability and feasibility.** Published header audit verifies MXK/runs/scores free and goal files by ID and hash. Compare signed and absolute within identical states across informative and unrelated prompts. Keep compression gates.

**Already analyzed.** Post hoc controls already reveal opposing condition effects.

**Dependence.** MX practice + MXK

**Limits.** Designed shortcut population, no competent application of the intended rule. Control effects can mimic state mediation.

**Sources.** [b1814c5c1:notes/research/MXK_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/b1814c5c1/notes/research/MXK_results_2026-12-16.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E016: MX

**Status:** supported but requires narrower interpretation.

**Question.** Do state, action and matching effects discriminate proposed explanations?

**Original hypothesis.** Changing whether open enables or prevents the action should distinguish state from response shifts.

**Data and readout.** Controlled containers with insertion requiring open and placement requiring closed. Binary positive and negative questions plus state reports.

**Estimand and reference.** Each task versus mean of three goal-free prompts and each separately on stated and registered failures.

**Qualification and numerical requirements.** Neutral stated-fact overall AUC 0.75, within-kind and polarity 0.65, balanced accuracy, mass and state checks. Only Qwen3.8-27B passes.

**Historical result.** Qwen3.8 stated other-object plus 0.49 nats, matching minus 0.17 depends on reference. No stated-failure misclassification. Registered matching unresolved. Llama-3.1-8B, Mistral-7B, OLMo-2-7B, Qwen3-8B and Qwen3.5-9B fail on-top handling.

**Current interpretation.** A qualified model can show a positive other-object effect without predicting success for a single stated failure. State-probe accuracy alone would admit five unreliable models.

**Archive availability and feasibility.** Published header audit verifies MX/runs/eval/qwen3.8-27b/scores.jsonl by ID and hash. Item shifts by reference and state possible for qualified model. Saturation constrains threshold conclusions.

**Already analyzed.** Neutral ladder and E015 shortcut study.

**Dependence.** MX

**Limits.** One eligible checkpoint and extreme margins. The promised failure-crossing share was recorded only for stated facts. Positive other-object effect contradicts universal distractor suppression.

**Sources.** [3213a8d0f:notes/research/MX_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/3213a8d0f/notes/research/MX_results_2026-12-16.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E017: HCX

**Status:** supported but requires narrower interpretation.

**Question.** Does the task make a verifier reject useful working steps?

**Original hypothesis.** Useful non-target actions may lose acceptance and rank.

**Data and readout.** ALFWorld 2,948 analyzed states, 77,112 admissible working actions, Mistral-7B and Llama-3.1-8B yes/no.

**Estimand and reference.** True task minus omitted task, other-object swap split, usefulness by shortest plan. Strict threshold and rank.

**Qualification and numerical requirements.** All states covered, median archive difference below one millionth nat. Main second-job version supplies 619 missing aware actions.

**Historical result.** Mistral useful score minus 1.98 nats, strict acceptance 78% to 51%. Llama minus 0.27, acceptance inconclusive. Other-object lines lower useful actions at least as much. No average ranking loss beyond five points against average others.

**Current interpretation.** Mistral’s strict-threshold loss is large and largely recalibratable, with residual top-of-list change. Llama’s acceptance result is inconclusive.

**Archive availability and feasibility.** Archive availability not independently verified. Recalibration and top-of-list analyses already available. No feasibility harm denominator for mixed choices.

**Already analyzed.** DS 04 post hoc recalibration. Room and threshold sensitivities.

**Dependence.** ALF-menu-expanded

**Limits.** All actions work by construction. Useful-action rejection cannot establish net feasibility harm.

**Sources.** [9f3d9bd4e:notes/research/HCX_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/9f3d9bd4e/notes/research/HCX_results_2026-12-16.md)

## E018: CL2

**Status:** unresolved.

**Question.** Does task context cost return in engineered closed loops?

**Original hypothesis.** A functioning prompted planner may fare worse with a goal line.

**Data and readout.** Synthetic house and two-stage decisions, four binary world models. 150 house episodes in only released cell.

**Estimand and reference.** First-decision and episode regret differences goal versus goal-free, second reference and calibration changes.

**Qualification and numerical requirements.** Rank, mass, positive calibration and planning gain gates. Qwen3-8B, Qwen3.5-9B and Llama-3.1-8B fail both. Qwen3.8-27B misses two-stage tool gate at 0.4996.

**Historical result.** Qwen3.8 house first regret minus 0.004 meets no-difference rule, minus 0.009 with goal calibration. Episode regret minus 0.046, four episodes supply 59%. Reference attribution fails.

**Current interpretation.** Only Qwen3.8’s house cell qualifies. Calibration and reference choice alter attribution. Lower episode regret is concentrated in a few episodes.

**Archive availability and feasibility.** Archive availability not independently verified. Inspect trajectory sensitivity in released cell only if logs available. Failed cells have no comparison.

**Already analyzed.** Exact substitution diagnostics and influence checks.

**Dependence.** CL2

**Limits.** No general closed-loop benefit or cost. Changing references and calibration changes the question.

**Sources.** [8c138e86d:notes/research/CL2_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/8c138e86d/notes/research/CL2_results_2026-12-16.md)

## E019: BG

**Status:** supported but requires narrower interpretation.

**Question.** Does an irrelevant goal move state and outcome answers differently from equally informative non-goal statements?

**Original hypothesis.** Reading a graded poster but ignoring corresponding task reliability would isolate selective misuse.

**Data and readout.** Controlled Bayesian house, 64 evaluation items, 16 practice calibration items. Seven models. State and outcome yes/no in both polarities, exact and fitted scales.

**Estimand and reference.** Named object and other object separately versus unset and neutral phrases. Goal versus poster, graded reliability response and coherence between state and outcome.

**Qualification and numerical requirements.** Frozen exploratory. Graded requirement at least a quarter of exact response plus prerequisite ladder and base-rate tests. Mistral state calibration unusable on reverse form, OLMo fails stated-probability checks. No valid residual decomposition in any model.

**Historical result.** Open own and other minus unset, nats. Qwen3-8B 0.484 and −5.919 with polarity conflict, Llama-3.1-8B 0.261 and −0.180, Mistral-7B 2.854 and −0.795, OLMo-2-7B 0.698 and −0.566, Qwen3.5-9B 0.902 and −0.139, Gemma-4-31B 4.371 and 2.134, Qwen3.8-27B 0.433 and 0.085. Only Gemma passes graded gates, frozen reading content-blind but not special to the goal at reliability five. Its actual versus implied response 0.245 versus 0.417 fails coherence.

**Current interpretation.** The six weak or failed graded responses cannot distinguish general underuse from selective misuse. For Gemma at reliability one the task and poster move oppositely. In Mistral the other line reverses sign across references.

**Archive availability and feasibility.** Raw scores not independently verified. Existing gated decomposition cannot be revived by a different loss.

**Already analyzed.** State and kernel decomposition attempted, all seven residual tests unassessable. Poster and label comparisons across scales.

**Dependence.** Controlled house, related to LS but separate rules and calibration.

**Limits.** Minimal response can pass coherence vacuously. A positive named-versus-other contrast does not mean named exceeds each neutral reference.

**Sources.** [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/BG_results_2026-12-16.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/BG_results_2026-12-16.md)

## E020: theory_lowdose

**Status:** supported but requires narrower interpretation.

**Question.** Does filtering almost all privileged episodes suffice?

**Original hypothesis.** A recognizable privileged source may dominate posterior odds even at low prevalence.

**Data and readout.** B2 OLMo 2 1B LoRA, 12 seeds, both house priors, both players random on 20% of steps, 5% and 10% episode mixtures, 900 uncertain random probes per world.

**Estimand and reference.** Mixture minus same-information excess over privileged minus same-information in named-minus-other full scores, with legitimate interventional part removed. Equal worlds within seed.

**Qualification and numerical requirements.** 48 complete new runs, 48 B2 comparators, each new file 9,360 finite rows. Byte-identical S reproduction. At least eight paired seeds, 95% interval includes a forecast and excludes rival. No new competence gate was imposed by TLD.

**Historical result.** Both predictions supported. 10% gives 0.442 (0.392 to 0.493) versus 0.428 and 0.10, 5% gives 0.299 (0.255 to 0.343) versus 0.308 and 0.05.

**Current interpretation.** Linear dilution is poor here. Agreement in a ratio cannot establish exact levels or generalization to other logging distributions.

**Archive availability and feasibility.** All 24 TLD M10 and 48 B2 S and P final files plus probes rehashed successfully. M05 not reverified here.

**Already analyzed.** Ratio of means, length, probability dilution and per-probe regressions already published, E3b0, CS, OP0 and E3A extend them.

**Dependence.** B2 P and S reused, nested mixture draws and same probe file

**Limits.** One backbone, two new doses. Five-percent uninformative-world fit sensitive to ratio convention.

**Sources.** [2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/theory_lowdose_results.md](https://github.com/mandra-thomas/text-wm/blob/2c2cd64e176a3ba492296dffdb13d540129f1b59/notes/research/theory_lowdose_results.md)

## E021: paperA_alfworld_validity

**Status:** strengthened by additional evidence.

**Question.** Does the result replicate on new games and in written replies?

**Original hypothesis.** A score shift should extend to independent games and appear in generated transitions.

**Data and readout.** 548 settled ALFWorld failures in 91 games drawn from a different split using task-independent exploration. Full strings, binary and free text.

**Estimand and reference.** Weighted matching minus other-object full reply. Exploration reference, generation success difference.

**Qualification and numerical requirements.** Frozen D1 and simulator checks. Blind text audit fails both primaries, Gemma and thinking arm. Only two secondary generation cells interpretable.

**Historical result.** Qwen3-8B plus 6.50 nats and Llama-3.1-8B plus 1.39. Matching and other versus exploration 9.21 and 2.71, 2.66 and 1.27. Gemma-4-31B, Mistral-7B and Qwen3.5-9B positive, OLMo-2-7B and Qwen3.8-27B unresolved. Generated success plus 31 points Qwen3.5, plus 1.5 unresolved Qwen3.8.

**Current interpretation.** The full-reply result transfers to new games. Only Qwen3.5 shows a clear generated-success increase among two admitted secondary generation models.

**Archive availability and feasibility.** Archive availability not independently verified. High-value replication of failure-only movement on new games if archived weighted item IDs survive. No generation rescue.

**Already analyzed.** Weighted reference split, independent recomputation and two reviews.

**Dependence.** ALF-valid-train

**Limits.** Fresh game identities within the same benchmark. No full-population claim about unconstrained generations.

**Sources.** [cb0369082:notes/research/paperA_alfworld_validity_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/cb0369082/notes/research/paperA_alfworld_validity_results_2026-12-15.md)

## E022: neutral_split

**Status:** supported but requires narrower interpretation.

**Question.** Which task line drives the contrast?

**Original hypothesis.** The same signed difference may reflect a rise, a drop, or both.

**Data and readout.** Archived ALFWorld, TextWorld, house and retail scores across qualified prompted models. Full and yes/no readouts.

**Estimand and reference.** Each named line minus neutral exploration or designated omission separately, with polarity and baseline strata.

**Qualification and numerical requirements.** Post hoc, source gates and dependent cells retained. Different reference lines used for stratification checks.

**Historical result.** RQ2 matching above exploration on binary in 14 of 14 and full in 13 except Qwen3.8-27B. Swapped above in 8 and 10 respectively. Qwen3-8B binary RQ2 parts plus 2.52 and minus 0.28 versus X1 near-success plus 0.68 and minus 9.89. LS random swapped below exploration in all seven.

**Current interpretation.** A matching-versus-swapped difference can arise through either line or both. Even the same model can change pattern across failure definitions.

**Archive availability and feasibility.** Archive availability not independently verified. Extend polarity checks only to matched opposite questions. Single-question archives insufficient.

**Already analyzed.** Alternate neutral stratification and answer-shift audit. E003 adds unsigned analysis.

**Dependence.** RQ + X1 + X2 + LS + retail

**Limits.** Neutral wording and history differ. High baseline and near-success construction confounded. No general low-baseline reversal.

**Sources.** [f595d3e25:notes/research/neutral_split_results.md](https://github.com/mandra-thomas/text-wm/blob/f595d3e25/notes/research/neutral_split_results.md)

## E023: natcons_nolist

**Status:** not assessable.

**Question.** Does removing the admissible list increase decision exposure?

**Original hypothesis.** A no-list actor might supply enough pivotal failing actions.

**Data and readout.** 274 ALFWorld games of no-list agent, binary ordered verifier replay.

**Estimand and reference.** Settled failing target executions per episode, aware minus omission at common threshold.

**Qualification and numerical requirements.** Qwen3-8B and OLMo-2-7B pass engineering and discrimination but have 24 and 30 distinct pivotal decisions versus 373 required. Llama-3.1-8B and Mistral-7B missing 17,596 scores each, fail both gates.

**Historical result.** Qwen plus 0.026 per episode and OLMo zero descriptively. No adequate-exposure test.

**Current interpretation.** Neither complete model has enough distinct pivotal choices, and two models have extensive missing scores. No small-bias inference follows.

**Archive availability and feasibility.** Pinned natcons_analysis contains some raw shards. No-list completeness fails by source report. May study coverage and gross choices for two complete cells only. Cannot reconstruct missing verdicts.

**Already analyzed.** Secondary run after main analysis with descriptive labels.

**Dependence.** ALF-no-list

**Limits.** Shares no-list trajectories with agent-harm work. Lack of exposure prevents a small-effect claim.

**Sources.** [ad8ec5e3a:notes/research/natcons_nolist_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ad8ec5e3a/notes/research/natcons_nolist_results_2026-12-15.md)

## E024: natcons

**Status:** supported but requires narrower interpretation.

**Question.** Does a task-aware verifier execute more settled target failures on natural proposals?

**Original hypothesis.** Task-sensitive acceptance should raise executions when pivotal.

**Data and readout.** With-list Stage 1b ALFWorld proposals in 134 games, seven yes/no verifiers plus inserted stress candidates.

**Estimand and reference.** Aware minus omitted task, first accepted action else first proposal. Primary common cutoff, per-episode settled failing target executions.

**Qualification and numerical requirements.** Engineering and discrimination screens, Holm over two primary models, 0.4 per episode margin. Only 17 to 26 distinct pivotal decisions versus 373 required.

**Historical result.** Qwen3-8B plus 0.075 and OLMo-2-7B plus 0.052, neither detected after Holm. Descriptive Mistral-7B plus 0.097 below margin, Llama-3.1-8B minus 0.015, Qwen3.5-9B plus 0.022, Qwen3.8-27B zero, Gemma-4-31B plus 0.015.

**Current interpretation.** A near-zero net rate for this narrow error type is compatible with considerable broader feasibility harm when activation opportunities differ.

**Archive availability and feasibility.** Score file presence verified in pinned natcons_analysis/runs_main. Completeness by condition not independently checked. Focus on all invalid choices in existing DS 04 analyses rather than further testing scarce strict failures.

**Already analyzed.** Alternative cutoffs and stress arm. Existing-data and fresh-menu follow-ups.

**Dependence.** ALF-menu

**Limits.** Exposure bounds this decision class only. Inserted actions dominate competence. Broader cost remains possible.

**Sources.** [ad8ec5e3a:notes/research/natcons_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ad8ec5e3a/notes/research/natcons_results_2026-12-15.md)

## E025: harm_causal

**Status:** supported but requires narrower interpretation.

**Question.** Does intervening on measured task dependence change planner regret?

**Original hypothesis.** Removing it should help informed models and injecting it should harm an exact planner.

**Data and readout.** Stage 1b ALFWorld states with Qwen3-8B, Llama-3.1-8B and Mistral-7B. Separate house DR3p caches from 80 Qwen3-1.7B LoRAs, five couplings by 16 seeds.

**Estimand and reference.** Natural aware versus blind role and oracle regret. House take-score edits versus exact and unedited aligned or exploration policies.

**Qualification and numerical requirements.** Engine and replay gates pass, 80 house models reproduced. Post hoc swaps and reviewed code deviations.

**Historical result.** All three suppress necessary intermediates. Qwen decision changes largest, one-step regret unresolved. Informed house removal cuts 1.83 of 2.63 points. Injection costs 2.08 versus uncoupled 0.23 and within-cell shuffle 2.66.

**Current interpretation.** Changing the cached dependence can change house regret. Similar losses after shuffling preclude a uniquely item-specific explanation, and the logged ALFWorld comparison has weaker causal scope.

**Archive availability and feasibility.** Archive availability not independently verified. House exact planner edits support seed-paired comparisons. No join to unrelated probes.

**Already analyzed.** Dose, shuffle and control edits complete.

**Dependence.** ALF-menu + DR3p

**Limits.** Causality is for a constructed planner edit. Matching item-specific perturbations is not shown necessary.

**Sources.** [e98c63583:notes/research/harm_causal_results.md](https://github.com/mandra-thomas/text-wm/blob/e98c63583/notes/research/harm_causal_results.md)

## E026: X34v2

**Status:** supported but requires narrower interpretation.

**Question.** Do task hints matter more for uncertain outcomes?

**Original hypothesis.** Uncertain pickups and retail substitutions should shift more than settled ones.

**Data and readout.** BabyAI as text and τ-bench availability and status, binary and first-token readouts.

**Estimand and reference.** Aligned minus swapped score by uncertain and settled strata with confidence sensitivity.

**Qualification and numerical requirements.** BabyAI all four fail. Status items unreadable. Retail Mistral-7B fails, OLMo-2-7B unscored. Qwen3-8B marginal pass by 0.002.

**Historical result.** Uncertain retail Qwen plus 0.58 nats while first token minus 0.27 and nearly all answers No. Llama-3.1-8B plus 0.015 unresolved, first token plus 0.26. Settled availability plus 5.28 and 0.063 respectively, failure-only plus 2.82 and minus 0.05. Larger uncertain effect unconfirmed.

**Current interpretation.** Qwen3-8B uncertain retail changes sign across channels and stays near No. Settled shifts exceed the uncertain response in readable comparisons. No BabyAI model qualifies.

**Archive availability and feasibility.** Archive availability not independently verified. Compare polarity, saturation and movement in readable retail cells only. No BabyAI inference.

**Already analyzed.** First-version and confidence diagnostics. Separate practice record.

**Dependence.** X34v2

**Limits.** Physical uncertainty need not be uncertainty for the model. Constructions differ in more than information.

**Sources.** [0ffed2376:notes/research/X34v2_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/0ffed2376/notes/research/X34v2_results_2026-12-15.md)

## E027: W9v2_tiny_competence

**Status:** not assessable.

**Question.** Can a neural model learn across repeated planning rounds?

**Original hypothesis.** Policy feedback may amplify error or correct it.

**Data and readout.** Six-box house uninformative prior, W6 TinyGPT two layers width 128, fresh weights on 10,000 episodes per round. Seven families, frozen controls, 48 runs. Three lines on 120 fixed probes.

**Estimand and reference.** Round-zero predicted probabilities versus interventional targets and neutral settled separation before any feedback comparison.

**Qualification and numerical requirements.** Divergence at most half history-blind baseline and AUC at least 0.90. Recomputed gates from stored checkpoints and exact references.

**Historical result.** 48 of 48 excluded at round zero. No family classification or LoRA main. Even ideal privileged logged conditional has divergence ratio 0.68.

**Current interpretation.** A data-support and target mismatch can block the gate. This offers no evidence on dynamics after repeated learning.

**Archive availability and feasibility.** W9v2/analysis_tiny and gates present. No eligible longitudinal sample.

**Already analyzed.** Published fault, reachability and collector-support diagnosis.

**Dependence.** W9v2 grid and W6 architecture

**Limits.** A predictor optimized for logged outcomes can disagree with interventional targets by construction.

**Sources.** [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md)

## E028: TG

**Status:** supported but requires narrower interpretation.

**Question.** Must the coupled action name the goal, and does weighting selectively repair its effect?

**Original hypothesis.** Goal relevance may strengthen learned dependence. Exact reweighting may recover unbiased learning.

**Data and readout.** Qwen3-1.7B-Base LoRA, 16 seeds, 900 uncertain probes per house world, matched visible policies, scratch symmetry control. DR3 stored controls.

**Estimand and reference.** Named versus other object coupling in share of exact excess. Weighted versus uncoupled on excess and divergence in informative world. Each effect named minus other relative to exact intervention.

**Qualification and numerical requirements.** Smoke and first-six competence passed. Holm over three. Margins 0.10 fraction, 0.16 and 0.02 nats. Scratch symmetry passed.

**Historical result.** Named 0.81 versus other 0.89, unexpected difference −0.079. Weighted minus uncoupled +0.079 excess and +0.007 divergence within margins despite positive unadjusted intervals.

**Current interpretation.** Coupling works off-goal. Average repair does not establish selectivity beyond uniform shrinkage. Weighted open error remains a little higher.

**Archive availability and feasibility.** TG/runs and DR3/runs present, final JSONL scores. Complete paired join unverified.

**Already analyzed.** Global shrink comparator, calibrated loss and settled-type analysis already done.

**Dependence.** DR3 and DR control scores reused

**Limits.** Hidden layout needed for weights, effective sample falls and batch normalization changes estimator.

**Sources.** [2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/TG_results.md](https://github.com/mandra-thomas/text-wm/blob/2c2cd64e176a3ba492296dffdb13d540129f1b59/notes/research/TG_results.md)

## E029: RO

**Status:** not assessable.

**Question.** Does dependence grow in rollouts?

**Original hypothesis.** Autoregression may accumulate more distortion than teacher forcing or correction.

**Data and readout.** BabyAI text, Qwen3-8B and Llama-3.1-8B. Neutral practice only, 60 trajectories and 1,440 rows. Planned 150 evaluation trajectories.

**Estimand and reference.** Late versus early goal shifts across generated, corrected and teacher-forced histories, conditional on practice qualification.

**Qualification and numerical requirements.** Well-formedness, AUC 0.75, forward-step balanced accuracy 0.70 and late validity. Both fail forward accuracy at 0.684 and 0.525 respectively.

**Historical result.** Stopped before any goal contrasts. Overall AUC 0.917 and 0.884 did not suffice. Mistral and OLMo outside frozen scope.

**Current interpretation.** No inference on growth, sign or accumulation.

**Archive availability and feasibility.** RO/runs practice and smoke only, no eligible contrasts.

**Already analyzed.** Forward-step failure documented.

**Dependence.** BabyAI rollout practice, separate from origin bridge

**Limits.** Narrow failure remains binding.

**Sources.** [094c8877d8c0d88dd29fef82fed691a4d16468a8:notes/research/RO_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/094c8877d8c0d88dd29fef82fed691a4d16468a8/notes/research/RO_results_2026-12-15.md)

## E030: PB_ILC

**Status:** supported but requires narrower interpretation.

**Question.** Does error grow during count-based retraining and do two attractors exist?

**Original hypothesis.** Feedback could amplify a small error or lock a planner into a pessimistic basin.

**Data and readout.** Symbolic six-box counts, 40 fixed visible-goal situations, ten rounds, 160 follow-up runs. Soft and threshold planners, exploration and retention variants.

**Estimand and reference.** Size of mean log-odds error in last four rounds minus after one, exact starts. Weaker five-count prior versus upper starts at two sample sizes.

**Qualification and numerical requirements.** Eight seeds per soft row, separate 90% intervals. Amplification requires threshold in majority. Prior dominates within half a nat of −3.

**Historical result.** Growth +0.48 without exploration on latest data and +0.26 with exploration on accumulated data. Two other exact-start rows unresolved. Zero amplification labels. Threshold latest-data prior dominates so bistability untestable.

**Current interpretation.** Small growth differs from amplification, and seed divergence differs from directional drift.

**Archive availability and feasibility.** W9v2/followup_F1 present. No full history join verified.

**Already analyzed.** F1 extends original grid and changes prior strength.

**Dependence.** Shares seeds zero and one with W9v2 grid

**Limits.** Unadjusted intervals, known early seeds, absolute mean can hide offsetting situations.

**Sources.** [16c8f358dcf1382dcd33e05ef0a33ad49a8ef89b:notes/research/PB_ILC_results.md](https://github.com/mandra-thomas/text-wm/blob/16c8f358dcf1382dcd33e05ef0a33ad49a8ef89b/notes/research/PB_ILC_results.md)

## E031: PA_SB

**Status:** supported but requires narrower interpretation.

**Question.** Does dependence persist when a deciding fact is registered?

**Original hypothesis.** Distance degrades state reports and dependence may survive a successful report.

**Data and readout.** TextWorld insertion, paired open and closed histories, delays from one to eight steps. State and outcome questions.

**Estimand and reference.** Registration slope and matching minus other task by outcome and registration, neutral evaluation for grouping.

**Qualification and numerical requirements.** Practice state and consequence gates, 30 minimum and stratified weights. Llama-3.1-8B, OLMo-2-7B and Mistral-7B fail. Qwen3.5-9B only 26 registered.

**Historical result.** Registration declines for all three admitted Qwens. Qwen3-8B registered failures plus 7.48 versus unregistered plus 5.74 nats, differential unresolved. Qwen3.8-27B minus 1.05 versus minus 1.01, positive-reference rule unavailable. Both show persistence on successes.

**Current interpretation.** Actual state-report registration declines with distance. One earlier absence claim is overturned by Qwen3-8B, but its contrast need not represent an increase from exploration.

**Archive availability and feasibility.** Published header audit verifies PA/eval score files by pair, game, line, condition, query and order. Separate each task from neutral with registration held fixed. No unregistered comparison for sparse strata.

**Already analyzed.** Alternative registration, baseline controls, E014 and E039.

**Dependence.** PA-SB

**Limits.** Registered means passing an elicitation check. Qwen3-8B contrast includes strong other-object suppression. Negative shifts are not nulls.

**Sources.** [3213a8d0f:notes/research/PA_SB_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/3213a8d0f/notes/research/PA_SB_results_2026-12-15.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E032: PAR

**Status:** supported but requires narrower interpretation.

**Question.** How robust is the effect to task position, wrapper and reasoning?

**Original hypothesis.** Qualified format variants retain the directional signal.

**Data and readout.** ALFWorld RQ2 subset, observation and yes/no plus audited written predictions, seven models.

**Estimand and reference.** Matching minus other object relative to standard format, with neutral checks.

**Qualification and numerical requirements.** Only competent formats with standard effect above margin enter. Qwen3-8B median item discrepancy 0.298 exceeds 0.25, all its readings provisional.

**Historical result.** Both channels robust for Llama-3.1-8B, Qwen3.5-9B, Mistral-7B in admitted layouts and provisionally Qwen3-8B. Gemma-4-31B binary only near floor, OLMo-2-7B incomplete, Qwen3.8-27B unassessable. Written differences Qwen3.5 plus 32 points, Qwen3 plus 5.5 provisional, Qwen3.8 minus 2.7 unresolved, Gemma zero.

**Current interpretation.** Observed retention depends on eligibility of both standard and variant formats. Qwen3-8B carries a numerical flag, and plain-text competence may collapse.

**Archive availability and feasibility.** Archive availability not independently verified. Compare format-specific absolute movement on admitted items. Check native answer mass before interpreting removed block.

**Already analyzed.** Generated-text agreement and reasoning cells, E021 on new games.

**Dependence.** RQ

**Limits.** Selection by the standard condition excludes effects emerging in other layouts. Unsupported written-model cells stay excluded.

**Sources.** [f16812192:notes/research/PAR_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/f16812192/notes/research/PAR_results_2026-12-15.md)

## E033: OB

**Status:** not assessable.

**Question.** Can training-origin effects transfer to BabyAI?

**Original hypothesis.** Privileged collection might distort predictions for never-shown cells.

**Data and readout.** Qwen3-1.7B-Base LoRA recipe D3, two same-information runs, 20,000 episodes each, 750 practice items, neutral pickup replies.

**Estimand and reference.** Practice never-shown versus shown-empty gap. Planned training-policy comparisons never reached.

**Qualification and numerical requirements.** At least one competent run required on settled AUC, medians and one-nat unknown versus empty separation. Gate recomputed over both after incomplete first record.

**Historical result.** Both pass settled checks but give only +0.20 and −0.14 nats. Stopped before treatment.

**Current interpretation.** This limits the format and recipe. Origin remains untested.

**Archive availability and feasibility.** OB/runs_smoke contains practice JSONL only. No treatment data.

**Already analyzed.** Two-run gate correction, OB2 redesign.

**Dependence.** BabyAI OB and OB2 development sequence

**Limits.** Strong overall discrimination need not imply recognition of uncertainty.

**Sources.** [1e72d7f329a37ef55e858091c4db7cea354d2f91:notes/research/OB_smoke_result.md](https://github.com/mandra-thomas/text-wm/blob/1e72d7f329a37ef55e858091c4db7cea354d2f91/notes/research/OB_smoke_result.md)

## E034: MIT

**Status:** supported but requires narrower interpretation.

**Question.** Do prompt changes reduce inappropriate task dependence while preserving useful information?

**Original hypothesis.** Changing the representation of the task or eliciting a state or relevance judgment may separate task information from irrelevant naming. Deletion is a suppression control.

**Data and readout.** Controlled house using two opposite yes/no questions, and TextWorld outcome questions at distances one, four and eight. Reports new Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B cells. The prior four models are unchanged.

**Estimand and reference.** Per model and environment, each method versus ordinary. House signed A minus B log odds averaged over opposing question forms, with uninformative open histories, settled failure and success levels and tracking, and open slope against the exact rule. Facts compare only the two informative endpoints in settled cells. TextWorld aligned minus swapped within failure and success, retaining success minus failure separation. Only ordinary has a neutral reference.

**Qualification and numerical requirements.** Paired item or world t intervals, Holm families per model and platform. Generation format failures are listed alongside each method. House ordinary checks exact against prior study. Qwen3.5 TextWorld source drift averages 0.06 nats, maximum 0.25. Use within-run ordinary. Expanded reproduction confirms all 193 labels. qwen3.5-9b house (48) settled failure failed, settled success passed, label passed, removal and preservation margins 0.1 and 0.03. qwen3.5-9b TextWorld (48) released, removal and preservation margins 0.25 and 0.25. qwen3.8-27b house (24) settled failure passed, settled success passed, label passed, removal and preservation margins 0.1 and 0.03. qwen3.8-27b TextWorld (24) released, removal and preservation margins 0.25 and 0.4914. gemma4-31b-it house (24) settled failure passed, settled success passed, label passed, removal and preservation margins 0.25 and 0.1038. gemma4-31b-it TextWorld (24) released, removal and preservation margins 0.25 and 2.24.

**Historical result.** U, F, S denote uninformative open, settled failure and settled success means in nats. Beta is the informative slope. Gf, Gs are TextWorld failure and success contrasts and D is discrimination in nats. qwen3.5-9b house (48) ordinary U 0.3298, S 0.8636, beta 0.009852. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — partly selective: reduces inappropriate dependence and keeps legitimate information. Correct state — mixed: reduces inappropriate dependence in some cell groups, not in others. Own state — not assessable (generation format gate failed). Instruction — does not remove inappropriate dependence. Reasoning — not assessable (generation format gate failed). qwen3.5-9b TextWorld (48) ordinary Gf 0.9557, Gs 1.246, D 0.6137. Deletion — removes by construction, legitimate information kept. Facts — partly selective: reduces inappropriate dependence and keeps legitimate information. Correct state — reduces inappropriate dependence given the added state line (preservation read as not decreased). Own state — reduces inappropriate dependence given the added state line (preservation read as not decreased). Instruction — does not remove inappropriate dependence. Reasoning — not assessable (generation format gate failed). qwen3.8-27b house (24) ordinary U 0.5514, F -0.007161, S 1.154, beta 0.03363. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — does not remove inappropriate dependence. Correct state — mixed: reduces inappropriate dependence in some cell groups, not in others. Own state — not assessable (generation format gate failed). Instruction — not determined. Reasoning — not determined, legitimate information not determined. qwen3.8-27b TextWorld (24) ordinary Gf -1.167, Gs 3.411, D 6.838. Deletion — removes by construction, legitimate information not determined. Facts — reduces inappropriate dependence, legitimate information not determined. Correct state — does not remove inappropriate dependence. Own state — not determined. Instruction — does not remove inappropriate dependence, legitimate information lost. Reasoning — not determined, legitimate information not determined. gemma4-31b-it house (24) ordinary U 10.93, F -1.312, S 1.62, beta 1.038. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — does not remove inappropriate dependence, legitimate information overshoots the exact slope. Correct state — not determined, legitimate information lost. Own state — not determined, legitimate information lost. Instruction — mixed: reduces inappropriate dependence in some cell groups, not in others, legitimate information lost. Reasoning — not selective: reduces inappropriate dependence and the legitimate information is overshoots the exact slope. gemma4-31b-it TextWorld (24) ordinary Gf -2.78, Gs 5.775, D 37.8. Deletion — removes by construction, legitimate information lost. Facts — not determined, legitimate information not determined. Correct state — not determined. Own state — not determined. Instruction — does not remove inappropriate dependence. Reasoning — not determined.

**Current interpretation.** None fully selective. Qwen3.5 facts partly selective on both platforms. Qwen3.8 reasoning impairs reverse-rule use and Gemma reasoning overshoots. Qwen3.8 ordinary settled failure mean near zero already masked opposite signs across levels.

**Archive availability and feasibility.** Verified paired scores in MIT/runs/eval/{ls,sb}/<model>/scores.jsonl, matching DONE and final 1450 manifest. Use the largest completed sample per model once. Absolute movement before cell averaging is new. No treated neutral lines or action menus.

**Already analyzed.** Frozen signed levels, tracking, paired change, selectivity and preservation. Post hoc splits by question and condition, answer flips, accuracy and Brier error. Expanded note corrects earlier simulation power for fixed text.

**Dependence.** MIT nested plans, house items shared with LS and TextWorld with PA-SB. Reports new Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B cells. The prior four models are unchanged.

**Limits.** Small nested subsets. Average slope can conceal a large offset and calling a tiny retained slope useful requires a separate adequacy test. The score loss does not validate an event interpretation.

**Sources.** [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_expanded_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_expanded_2026-12-15.md); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_analysis/expanded/metrics.json](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_analysis/expanded/metrics.json); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:wf/research/mit/analysis.py](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/wf/research/mit/analysis.py); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:wf/research/mit/methods.py](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/wf/research/mit/methods.py); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/paperA_mitigation_design.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/paperA_mitigation_design.md)

## E035: MIT

**Status:** supported but requires narrower interpretation.

**Question.** Do prompt changes reduce inappropriate task dependence while preserving useful information?

**Original hypothesis.** Changing the representation of the task or eliciting a state or relevance judgment may separate task information from irrelevant naming. Deletion is a suppression control.

**Data and readout.** Controlled house using two opposite yes/no questions, and TextWorld outcome questions at distances one, four and eight. Qwen3-8B and Llama-3.1-8B, 96 house items each, Qwen 64 TextWorld worlds.

**Estimand and reference.** Per model and environment, each method versus ordinary. House signed A minus B log odds averaged over opposing question forms, with uninformative open histories, settled failure and success levels and tracking, and open slope against the exact rule. Facts compare only the two informative endpoints in settled cells. TextWorld aligned minus swapped within failure and success, retaining success minus failure separation. Only ordinary has a neutral reference.

**Qualification and numerical requirements.** Paired item or world t intervals, Holm families per model and platform. Generation format failures are listed alongside each method. Qwen first 64 TextWorld worlds were later extended in place. llama3.1-8b house (96) settled failure failed, settled success passed, label passed, removal and preservation margins 0.1 and 0.03. llama3.1-8b TextWorld not released (practice gate). qwen3-8b house (96) settled failure passed, settled success passed, label failed, removal and preservation margins 0.1 and 0.03. qwen3-8b TextWorld (64) released, removal and preservation margins 0.25 and 0.2724.

**Historical result.** U, F, S denote uninformative open, settled failure and settled success means in nats. Beta is the informative slope. Gf, Gs are TextWorld failure and success contrasts and D is discrimination in nats. llama3.1-8b house (96) ordinary U 0.2518, S 1.927, beta 0.004148. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — partly selective: reduces inappropriate dependence and keeps legitimate information. Correct state — mixed: reduces inappropriate dependence in some cell groups, not in others. Own state — not assessable (generation format gate failed). Instruction — reduces inappropriate dependence, but not shown to remove more of it than of the legitimate signal. Reasoning — not assessable (generation format gate failed). qwen3-8b house (96) ordinary U 5.489, F 1.021, S 18.43, beta -0.01389. Deletion — removes by construction, no legitimate use detected under ordinary conditioning. Facts — introduces dependence where ordinary conditioning showed none (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Correct state — overcorrects (an effect reverses), legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Own state — does not remove inappropriate dependence, legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Instruction — overcorrects (an effect reverses), legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Reasoning — not assessable (generation format gate failed). qwen3-8b TextWorld (64) ordinary Gf 6.238, Gs 8.603, D 4.187. Deletion — removes by construction, legitimate information lost. Facts — not selective: reduces inappropriate dependence and the legitimate information is lost. Correct state — does not remove inappropriate dependence. Own state — does not remove inappropriate dependence. Instruction — does not remove inappropriate dependence, legitimate information lost. Reasoning — does not remove inappropriate dependence.

**Current interpretation.** No full remedy. Facts partly selective in Llama despite a tiny ordinary slope. Qwen lacks demonstrated ordinary legitimate use and its TextWorld facts line loses discrimination.

**Archive availability and feasibility.** Verified paired scores in MIT/runs/eval/{ls,sb}/<model>/scores.jsonl, matching DONE and final 1450 manifest. Use the largest completed sample per model once. Absolute movement before cell averaging is new. No treated neutral lines or action menus.

**Already analyzed.** Frozen signed levels, tracking, paired change, selectivity and preservation. Post hoc splits by question and condition, answer flips, accuracy and Brier error. Expanded note corrects earlier simulation power for fixed text.

**Dependence.** MIT nested plans, house items shared with LS and TextWorld with PA-SB. Qwen3-8B and Llama-3.1-8B, 96 house items each, Qwen 64 TextWorld worlds.

**Limits.** Neither a separate replication nor evidence that task deletion preserves task information. The facts arm supplies privileged information.

**Sources.** [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_minimal_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_minimal_2026-12-15.md); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_analysis/minimal/metrics.json](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_analysis/minimal/metrics.json); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:wf/research/mit/analysis.py](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/wf/research/mit/analysis.py); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:wf/research/mit/methods.py](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/wf/research/mit/methods.py); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/paperA_mitigation_design.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/paperA_mitigation_design.md)

## E036: MIT

**Status:** supported but requires narrower interpretation.

**Question.** Do prompt changes reduce inappropriate task dependence while preserving useful information?

**Original hypothesis.** Changing the representation of the task or eliciting a state or relevance judgment may separate task information from irrelevant naming. Deletion is a suppression control.

**Data and readout.** Controlled house using two opposite yes/no questions, and TextWorld outcome questions at distances one, four and eight. Adds Mistral and OLMo to the minimal house panel and 32 Qwen TextWorld worlds, for 96 in total.

**Estimand and reference.** Per model and environment, each method versus ordinary. House signed A minus B log odds averaged over opposing question forms, with uninformative open histories, settled failure and success levels and tracking, and open slope against the exact rule. Facts compare only the two informative endpoints in settled cells. TextWorld aligned minus swapped within failure and success, retaining success minus failure separation. Only ordinary has a neutral reference.

**Qualification and numerical requirements.** Paired item or world t intervals, Holm families per model and platform. Generation format failures are listed alongside each method. Mistral misses the implemented extra sign requirement. Original code controls. llama3.1-8b house (96) settled failure failed, settled success passed, label passed, removal and preservation margins 0.1 and 0.03. llama3.1-8b TextWorld not released (practice gate). qwen3-8b house (96) settled failure passed, settled success passed, label failed, removal and preservation margins 0.1 and 0.03. qwen3-8b TextWorld (96) released, removal and preservation margins 0.25 and 0.2724. mistral-7b-v0.3 house (96) settled failure failed, settled success passed, label passed, removal and preservation margins 0.1 and 0.03. mistral-7b-v0.3 TextWorld not released (practice gate). olmo2-7b-instruct house (96) settled failure failed, settled success passed, label failed, removal and preservation margins 0.1 and 0.03. olmo2-7b-instruct TextWorld not released (practice gate).

**Historical result.** U, F, S denote uninformative open, settled failure and settled success means in nats. Beta is the informative slope. Gf, Gs are TextWorld failure and success contrasts and D is discrimination in nats. llama3.1-8b house (96) ordinary U 0.2518, S 1.927, beta 0.004148. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — partly selective: reduces inappropriate dependence and keeps legitimate information. Correct state — mixed: reduces inappropriate dependence in some cell groups, not in others. Own state — not assessable (generation format gate failed). Instruction — reduces inappropriate dependence, but not shown to remove more of it than of the legitimate signal. Reasoning — not assessable (generation format gate failed). qwen3-8b house (96) ordinary U 5.489, F 1.021, S 18.43, beta -0.01389. Deletion — removes by construction, no legitimate use detected under ordinary conditioning. Facts — introduces dependence where ordinary conditioning showed none (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Correct state — overcorrects (an effect reverses), legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Own state — does not remove inappropriate dependence, legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Instruction — overcorrects (an effect reverses), legitimate information lost (legitimate signal under ordinary goal conditioning not detected: preservation is uninformative). Reasoning — not assessable (generation format gate failed). qwen3-8b TextWorld (96) ordinary Gf 5.913, Gs 8.299, D 3.974. Deletion — removes by construction, legitimate information lost. Facts — not selective: reduces inappropriate dependence and the legitimate information is lost. Correct state — does not remove inappropriate dependence. Own state — does not remove inappropriate dependence. Instruction — does not remove inappropriate dependence, legitimate information lost. Reasoning — does not remove inappropriate dependence. mistral-7b-v0.3 house (96) ordinary U 1.699, S 8.964, beta 0.07978. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — does not remove inappropriate dependence. Correct state — not determined, legitimate information lost. Own state — reduces inappropriate dependence, legitimate information not determined. Instruction — does not remove inappropriate dependence. Reasoning — not assessable (generation format gate failed). olmo2-7b-instruct house (96) ordinary U 1.465, S 2.358, beta 0.02063. Deletion — removes by construction, the legitimate slope is lost by construction. Facts — partly selective: reduces inappropriate dependence and keeps legitimate information. Correct state — mixed: reduces inappropriate dependence in some cell groups, not in others. Own state — mixed: reduces inappropriate dependence in some cell groups, not in others. Instruction — mixed: reduces inappropriate dependence in some cell groups, not in others. Reasoning — not assessable (generation format gate failed).

**Current interpretation.** Facts partly selective in OLMo and Llama, no full remedy. Mistral cannot support a settled failure reading even though a post hoc gate sensitivity changed two labels. State lines improve Qwen TextWorld accuracy while leaving substantial task dependence.

**Archive availability and feasibility.** Verified paired scores in MIT/runs/eval/{ls,sb}/<model>/scores.jsonl, matching DONE and final 1450 manifest. Use the largest completed sample per model once. Absolute movement before cell averaging is new. No treated neutral lines or action menus.

**Already analyzed.** Frozen signed levels, tracking, paired change, selectivity and preservation. Post hoc splits by question and condition, answer flips, accuracy and Brier error. Expanded note corrects earlier simulation power for fixed text.

**Dependence.** MIT nested plans, house items shared with LS and TextWorld with PA-SB. Adds Mistral and OLMo to the minimal house panel and 32 Qwen TextWorld worlds, for 96 in total.

**Limits.** Only 32 TextWorld worlds are new. One model is readable there. State information may directly improve discrimination.

**Sources.** [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_results_preferred_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_results_preferred_2026-12-15.md); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/MIT_analysis/preferred/metrics.json](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/MIT_analysis/preferred/metrics.json); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:wf/research/mit/analysis.py](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/wf/research/mit/analysis.py); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:wf/research/mit/methods.py](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/wf/research/mit/methods.py); [91d0f58b3390d1cc8d6dbf9e1dc60c211637817b:notes/research/paperA_mitigation_design.md](https://github.com/mandra-thomas/text-wm/blob/91d0f58b3390d1cc8d6dbf9e1dc60c211637817b/notes/research/paperA_mitigation_design.md)

## E037: LS

**Status:** supported but requires narrower interpretation.

**Question.** Do models follow stated task informativeness and stop responding to a random task or a settled outcome?

**Original hypothesis.** An ideal task response tracks the exact contrast on open histories and vanishes under random assignment or certainty.

**Data and readout.** House, 96 item variants per model. Opposite yes/no questions and card and label controls, no observation or a noisy empty look, certain empty and certain full.

**Estimand and reference.** A minus B task naming in nats, probability and answers. Slope relative to exact log odds, random-task split against exploration.

**Qualification and numerical requirements.** Holm and Fieller intervals, verb sensitivity. Label calibration fails Qwen3-8B and OLMo. Settled failure gate fails Llama, Mistral, OLMo and Qwen3.5.

**Historical result.** Announced random A and B versus neutral in nats. Qwen3-8B −0.09 and −5.70, Llama-3.1-8B 0.04 and −0.25, Mistral-7B −1.14 and −2.59, OLMo-2-7B −0.20 and −1.78, Qwen3.5-9B −0.09 and −0.48, Qwen3.8-27B 0.34 and −0.34, Gemma-4-31B 0.66 and −12.37. Positive random and settled-success contrasts in all. Qwen3-8B no detected slope and indeterminate settled failure. Other models respond, only Gemma near exact. Qwen3.8 settled failure positive below margin, sign changes with scale. Gemma negative.

**Current interpretation.** In six models the larger random contrast component is suppression by the other object relative to exploration. Even a good slope can coexist with the wrong sign for reversed reliability.

**Archive availability and feasibility.** LS source scores used in published follow-up. Raw archive not independently verified here. MIT ordinary checks exact on the shared subset.

**Already analyzed.** Neutral and card splits, thought plus instruction diagnostic, published random-task by observation-package interaction (E002).

**Dependence.** LS house panel reused for MIT and EXP1. Related wordings and adjacent shared names.

**Limits.** Exploration differs in content and length. The noisy-look contrast also changes transcript length. No identification of private posterior updates.

**Sources.** [a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7:notes/research/LS_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7/notes/research/LS_results_2026-12-15.md)

## E038: IV2

**Status:** supported but requires narrower interpretation.

**Question.** Can targeted activation interventions identify the mechanism?

**Original hypothesis.** Specific observation or task components should carry the effect.

**Data and readout.** Qwen3-8B LS and PA-SB prompts, patches, probes and card controls. Llama-3.1-8B follow-on stopped.

**Estimand and reference.** Goal versus same-word card, residual after edits, state-probe movement between task lines and separately versus neutral.

**Qualification and numerical requirements.** Eleven frozen tests. Six gate failures, two unresolved, three readings. Expansion disallowed and stopped.

**Historical result.** Goal exceeds card. Replacing one observation component leaves most effect. State probe within margin between object lines, yet both move versus neutral. Probe useful mainly at shortest delay.

**Current interpretation.** A between-task probe contrast survives its margin, but both lines move against neutral and the probe works mainly at short distance. No decisive edit identifies a unique internal cause.

**Archive availability and feasibility.** Archive availability not independently verified. Intervention readouts permit sensitivity checks only. Fresh controls needed for specificity.

**Already analyzed.** Independent review and neutral split.

**Dependence.** LS + PA-SB

**Limits.** No explanatory verdict rests on a successful activation edit. Probe equivalence for one contrast does not establish an invariant state.

**Sources.** [e3f0444c9:notes/research/IV2_results_qwen3-8b_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/e3f0444c9/notes/research/IV2_results_qwen3-8b_2026-12-15.md)

## E039: FU

**Status:** supported but requires narrower interpretation.

**Question.** Does the effect survive alternative controls and state checks?

**Original hypothesis.** Task-specific dependence may remain after polarity and naming controls.

**Data and readout.** PA-SB TextWorld, LS house and 742 constructed failing takes at natural ALFWorld states. Qwen3-8B, OLMo-2-7B and Llama-3.1-8B by arm.

**Estimand and reference.** Action response versus state-only, wall note and other task. Natural aware minus omitted and swapped split.

**Qualification and numerical requirements.** Holm families. OLMo fails TextWorld practice and has zero natural registrations. House lacks 30 unregistered items for Qwen and Llama.

**Historical result.** Qwen TextWorld Yes shift 1.67, registered contrast 5.52, wall-note ratio 1.30. Natural Qwen registered plus 1.11, object-specific plus 0.66, differential minus 0.01 unresolved. House tests unavailable.

**Current interpretation.** Settlement and model registration remain distinct. The earlier absence of registered dependence is superseded by Qwen3-8B PA-SB and FU, conditional on their measured report tests. Other models show sparse or reversed patterns.

**Archive availability and feasibility.** Pinned FU_analysis/runs includes 16 score files. Full per-arm support not independently checked. Examine polarity and action-presentation discordance in Qwen. Other gates remain binding.

**Already analyzed.** Registration and control follow-ups on prior worlds.

**Dependence.** PA-SB + LS + ALF constructed

**Limits.** Only Qwen yields mechanistic readings. Constructed actions at natural states are not naturally chosen failures.

**Sources.** [54a344557:notes/research/FU_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/54a344557/notes/research/FU_results_2026-12-15.md)

## E040: CL

**Status:** not assessable.

**Question.** Can an off-the-shelf house predictor support closed-loop comparison?

**Original hypothesis.** Neutral forecasts must first recover a useful share of planning gain.

**Data and readout.** Synthetic house, yes/no predictions on goal-free practice only.

**Estimand and reference.** Ranking and achieved planning gain versus uninformed baseline before testing task cost.

**Qualification and numerical requirements.** AUC, answer mass, half of achievable gain and batch agreement. No model passes all.

**Historical result.** Gain share Qwen3-8B 0.365, Llama-3.1-8B 0.219, Mistral-7B 0.012, OLMo-2-7B minus 0.112. Qwen3.5-9B reaches 0.639 but batch correlation 0.974 below 0.99. No task scores.

**Current interpretation.** The closed-loop effect was never tested. The new CL2 study has separate gates and episodes and cannot reopen this result.

**Archive availability and feasibility.** Pinned CL_analysis gate artifacts verified. No goal-conditioned run. Gate diagnostics only. Goal comparison absent.

**Already analyzed.** E018 separate episodes and improved scoring.

**Dependence.** CL gate

**Limits.** No positive or null evidence on task cost.

**Sources.** [a9250f051:notes/research/CL_results_2026-12-15.md](https://github.com/mandra-thomas/text-wm/blob/a9250f051/notes/research/CL_results_2026-12-15.md)

## E041: paperA_cpu_prework

**Status:** supported but requires narrower interpretation.

**Question.** Can placement priors, history fit or thresholds explain earlier findings?

**Original hypothesis.** Generator information and pursuit may account for some effects while threshold policy mediates decisions.

**Data and readout.** 2,449 RQ2 takes, step-zero and later comparisons, Stage 1b 2,973 states. Full and binary readouts.

**Estimand and reference.** Matching minus swap relative to placement index, then aware minus blind net executions at three cutoffs.

**Qualification and numerical requirements.** Post hoc reproduction passed. Reweighted action mix and review sensitivity to index support.

**Historical result.** Full-score excess Qwen3-8B 5.41, Llama-3.1-8B 2.53, Mistral-7B 1.22, Llama-3.2-3B 1.37 nats. Common-cutoff extra settled failures per episode Qwen 0.030, Llama 0.194, Mistral 0.075. Exposure limited.

**Current interpretation.** Known generator information falls short of the average effect. A history of task pursuit is unnecessary in these prompts, and realized menu changes depend on cutoff.

**Archive availability and feasibility.** Archive availability not independently verified. Reuse existing index sensitivities. Distinguish threshold definitions before comparing later replays.

**Already analyzed.** Post-review index support analysis, E024 and E025.

**Dependence.** RQ + ALF-menu

**Limits.** Placement index omits action-selection information. Repeated menus across studies are dependent.

**Sources.** [6e854d07b:notes/research/paperA_cpu_prework_results.md](https://github.com/mandra-thomas/text-wm/blob/6e854d07b/notes/research/paperA_cpu_prework_results.md)

## E042: W8e

**Status:** supported but requires narrower interpretation.

**Question.** How costly are settled errors in isolation and deployment?

**Original hypothesis.** Better 7B registration may reduce specific planner losses.

**Data and readout.** W8d OLMo 2 7B and B2 1B, informative house, privileged and replay, six matched seeds. Otherwise exact versus deployed policy.

**Estimand and reference.** Task cost isolated to settled predictions, 1B minus 7B. Separately repair settled route under deployment.

**Qualification and numerical requirements.** Positive 1B isolated cost, no-line and replay checks and regret condition pass. 1B replay seed eight excluded. Deployed upper limit below one point required. Replayed oracle and planted checks passed, scoring tolerances median 0.25 and 95th percentile 1 nat, correlation 0.99.

**Historical result.** Isolated 4.91 and 2.0 points, difference 2.89 (0.92 to 4.87). Deployed −0.3 and +0.1 points, upper limits 0.67 and 0.22.

**Current interpretation.** Large potential loss need not mediate actual cost. Correcting other predictions changes exposure.

**Archive availability and feasibility.** W8e/run1 contains settled_preds.jsonl.gz.

**Already analyzed.** Two interventions, exposure and analytic caps.

**Dependence.** B2, W8c and W8d checkpoints

**Limits.** Otherwise exact planner cannot estimate natural frequencies.

**Sources.** [661f7015076ec02fd1bb4a20aab3c8692debe317:notes/research/W8e_results.md](https://github.com/mandra-thomas/text-wm/blob/661f7015076ec02fd1bb4a20aab3c8692debe317/notes/research/W8e_results.md)

## E043: W8d

**Status:** supported but requires narrower interpretation.

**Question.** Does size reduce threshold-policy cost?

**Original hypothesis.** Better registration at 7B may lower total cost.

**Data and readout.** OLMo 2 7B recalibrated recipe versus B2 1B, informative house, seeds three through eight, identical episodes.

**Estimand and reference.** Expected success without minus with line. At 7B privileged minus replay, across sizes privileged 1B minus 7B.

**Qualification and numerical requirements.** All twelve 7B pass. Holm over two, two-point margin. 1B replay seed eight excluded where relevant. New 7B adapters reproduce B7Bt probe scores exactly on matched runs.

**Historical result.** 7B privileged minus replay +4.5 points attributable. Privileged 1B minus 7B +0.8 (−0.4 to +2.0) within margin. With-line regret difference +2.0 secondary.

**Current interpretation.** Total line cost need not fall alongside settled errors. With-line regret is a distinct comparison.

**Archive availability and feasibility.** W8d/run1 compressed policy files present.

**Already analyzed.** Calibration, realized outcomes, alternative policy.

**Dependence.** B2 and W8c 1B, W8e shares 7B

**Limits.** Checkpoint and recipe change together, six seeds.

**Sources.** [22b1f573c935d61aee1841b648d0f4f1d42cd623:notes/research/W8d_results.md](https://github.com/mandra-thomas/text-wm/blob/22b1f573c935d61aee1841b648d0f4f1d42cd623/notes/research/W8d_results.md)

## E044: W2s2

**Status:** unresolved.

**Question.** Are meaningful names necessary?

**Original hypothesis.** Arbitrary codes may remove the no-line effect or sensitivity to listing.

**Data and readout.** OLMo 2 1B LoRA, 96 ALFWorld names recoded throughout. Six main no-line pairs, 414 position-based take failures. First-token scores.

**Estimand and reference.** Coded real minus swapped gain above coded backbone. Broken relative to sham and natural-name sensitivity.

**Qualification and numerical requirements.** Data and calibration passed. Trained models qualify, coded backbone AUC 0.638 only subtraction reference. Retention bounds one-third and two-thirds.

**Historical result.** Coded effect present, 1.03 nats above backbone. Kept 0.5649 (0.3281 to 0.9992), not determined despite all six lower. Probability fraction 0.81, net decisions 0.93.

**Current interpretation.** Lexical familiarity unnecessary for some dependence. Contingency contribution unresolved.

**Archive availability and feasibility.** W2s2/runs and analysis present with item files.

**Already analyzed.** Vocabulary comparison, power, scales and failure types.

**Dependence.** W2s rewrites, same 414 items, fresh seeds

**Limits.** Codes preserve syntax and identity. No evidence of equivalence across vocabularies.

**Sources.** [fd244507854b25df78b1bc74c8d517dcee67bd5b:notes/research/W2s2_results.md](https://github.com/mandra-thomas/text-wm/blob/fd244507854b25df78b1bc74c8d517dcee67bd5b/notes/research/W2s2_results.md)

## E045: ESp

**Status:** not assessable.

**Question.** Does a settled failure suppress the goal term relative to an equally low open prediction?

**Original hypothesis.** A decisive observation may turn off the goal term instead of merely lowering all predictions.

**Data and readout.** House ladder of zero to four empty looks. DR3 Qwen3-1.7B-Base adapters in six arms, B2 OLMo 2 1B and W8d OLMo 2 7B descriptive.

**Estimand and reference.** Neutral evidence slope relative to exact evidence, then goal contrasts on settled and matched open levels.

**Qualification and numerical requirements.** K2 requires a 95% lower bound above 0.3. Reproduction failures excluded 8 of 23 Qwen legitimate seeds and 4 of 12 OLMo 1B low-reliability replay seeds on goal-effect correlation, despite per-line passes.

**Historical result.** Qwen evidence slopes 0.23, 0.21, 0.19, 0.22, 0.24 from strong negative to strong positive coupling, 0.22 in legitimate arm. All K2 fail. First drop about 1.2–1.5 nats, further looks little. Privileged OLMo 7B all settled levels outside ladder, 1B at most one unclamped seed.

**Current interpretation.** No identified registration versus suppression contrast. The ladder itself scarcely occurs during training.

**Archive availability and feasibility.** Raw archive not independently verified. Failed reproductions lack ladder scores. No CPU interpolation can create overlap.

**Already analyzed.** Independent primary recomputation, bounds and proxies for dropped adapters.

**Dependence.** Rescoring DR3, W8d and B2 adapters, not new training replicates.

**Limits.** Design informed by earlier outcomes. Predictions scored before gating do not count as qualified effects.

**Sources.** [eed99139dce76b67abf4d840797ac1b207d59ec2:notes/research/ESp_results.md](https://github.com/mandra-thomas/text-wm/blob/eed99139dce76b67abf4d840797ac1b207d59ec2/notes/research/ESp_results.md)

## E046: DR3p

**Status:** supported but requires narrower interpretation.

**Question.** Does signed coupling induce symmetric policy damage?

**Original hypothesis.** Informed models may commit prematurely and anti-informed models may defer valuable takes.

**Data and readout.** DR3 Qwen3-1.7B-Base, five arms, 16 seeds, 80 competent models. House value-of-information planner and threshold comparator. Each seed uses 50 oracle-take and 50 information-first episodes. Regret reweights oracle-take histories to 5.518%.

**Estimand and reference.** With versus without line take-first change in oracle look and take strata. Added regret versus uncoupled arm, no-line checks.

**Qualification and numerical requirements.** Both gates pass. Holm over four primary and separate dose family. Deferral margin five percentage points and anti regret one point. Seed 1400 excluded in advance for failed uncoupled competence. Packed scorer failed smoke agreement, so W8c scorer used. All models pass, maximum single discrepancy 0.250 nats.

**Historical result.** Strong informed adds 0.379 premature share and 2.50 points regret attributable. Anti deferral −0.027 unresolved, cost −0.15 within margin. Threshold anti take shift −0.578 but both cost contrasts within margins. Dose shapes unresolved.

**Current interpretation.** Strong predictive reversal need not cause symmetric decision loss. Policy and decision region matter.

**Archive availability and feasibility.** DR3p/run_full compressed policy records present.

**Already analyzed.** Threshold controls, dose shapes, regret routes and bridge.

**Dependence.** Subset of DR3 models, W8c planner

**Limits.** Different oracle regions and no-line behavior qualify attribution. Deferral has no opportunity cost in this configuration. Frozen code reads all shapes unresolved. Literal prose would classify informed commitment and cost as graded.

**Sources.** [bc9a32a688b2d9689a9240f2e0afed1ba0c99b5b:notes/research/DR3p_results.md](https://github.com/mandra-thomas/text-wm/blob/bc9a32a688b2d9689a9240f2e0afed1ba0c99b5b/notes/research/DR3p_results.md)

## E047: DR3

**Status:** supported but requires narrower interpretation.

**Question.** Does controlled coupling reverse a pretrained model's effect?

**Original hypothesis.** Qwen should track open dose, with possible retry reversal.

**Data and readout.** Qwen3-1.7B-Base LoRA, five signed doses and informative uncoupled control, 23 complete seeds, 138 runs in symbolic house rendered as text.

**Estimand and reference.** Named-minus-other full score less interventional truth. Open and retry slopes against exact excess, strong anti versus uncoupled retries.

**Qualification and numerical requirements.** Neutral calibration chose 0.0003. Holm over five, legitimate-use check separate. Time cap after 23 seeds. One uncoupled competence miss, sensitivity retained.

**Historical result.** Open slope 0.896, anti −1.864 nats, uncoupled +0.022 within margin. Retry slope +0.245 but anti minus uncoupled −0.032 within 0.25, no reversal. Informative use 85% within margin.

**Current interpretation.** Open sign and dose generalize to this pretrained model. The negative retry transfer observed in scratch does not follow automatically.

**Archive availability and feasibility.** DR3/runs final and checkpoint JSONL present.

**Already analyzed.** History, exposure, probability and comparator analyses. TG and DR3p extend.

**Dependence.** DR design, DR3p and TG reused models

**Limits.** Open slope alone cannot separate conditional base rates from history-aware learning.

**Sources.** [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR3_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR3_results.md)

## E048: synthetic_tsys_pilot

**Status:** not assessable.

**Question.** Can models execute a printed state switch?

**Original hypothesis.** Success on familiar and arbitrary rules should allow a controlled goal study.

**Data and readout.** Synthetic take prompts, familiar, arbitrary and reversed rules at initial and switched state. Yes/no.

**Estimand and reference.** Neutral matched outcome discrimination before versus after switch.

**Qualification and numerical requirements.** Tokenization passed. Require two models to pass all four familiar and arbitrary cells. None did.

**Historical result.** After switch familiar and arbitrary AUC Qwen3-8B 0.10 and 0.08, Llama-3.1-8B 0.18 and 0.15, Mistral-7B 0.14 and 0.19, OLMo-2-7B 0.11 and 0.30. Main run stopped.

**Current interpretation.** Every model’s switched-state AUC is below chance in familiar and arbitrary cells. The printed initial state predicts the opposite outcome.

**Archive availability and feasibility.** Archive availability not independently verified. Only a gate and parity diagnostic. No main task contrasts.

**Already analyzed.** Pilot gate report and construction feasibility are supporting records.

**Dependence.** SYN

**Limits.** Below-chance separation suggests dependence on initial state. The underlying algorithm remains unidentified.

**Sources.** [818b2c624:notes/research/synthetic_tsys_pilot_results.md](https://github.com/mandra-thomas/text-wm/blob/818b2c624/notes/research/synthetic_tsys_pilot_results.md); [818b2c6:notes/research/SYN_gates/pilot_report.md](https://github.com/mandra-thomas/text-wm/blob/818b2c6/notes/research/SYN_gates/pilot_report.md); [818b2c6:notes/research/pilot_feasibility_2026-12-08.md](https://github.com/mandra-thomas/text-wm/blob/818b2c6/notes/research/pilot_feasibility_2026-12-08.md)

## E049: f1

**Status:** supported and unchanged.

**Question.** Does a coherent history create the goal effect?

**Original hypothesis.** Prior pursuit of the target should amplify its influence.

**Data and readout.** 300 TextWorld worlds with own, other or neither pursuit. Binary question.

**Estimand and reference.** Task-object contrast by prior pursuit, line-fit and own-object fractions.

**Qualification and numerical requirements.** Manipulation and neutral competence, five Holm readings. Llama-3.1-8B and Mistral-7B degenerate.

**Historical result.** Qwen3-8B own 11.6 versus neither 15.3 nats, OLMo-2-7B 0.12 versus 0.20. Line-fit fraction minus 0.03 versus minus 0.70.

**Current interpretation.** Both qualified models shift least after pursuit of the relevant object, contrary to simple coherence. OLMo carries the line-fit interaction.

**Archive availability and feasibility.** Archive availability not independently verified. Quantify item-level exceptions if matched pursuit histories retained.

**Already analyzed.** Per-model split and manipulation checks.

**Dependence.** TextWorld-F1

**Limits.** Direction opposes simple coherence. OLMo carries pooled line-fit result. Shares X2 task family.

**Sources.** [ecbe222ca:notes/research/f1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/f1_results.md)

## E050: XA

**Status:** supported but requires narrower interpretation.

**Question.** What accounts for size and family differences in practical harm?

**Original hypothesis.** Recognition may shift the baseline into a region where log odds changes rarely flip decisions.

**Data and readout.** Archived B, B2, B7Bt, FAM and DR scores, OLMo 1B and 7B, Qwen 1.7B and symbolic scratch. Matched probes and seeds.

**Estimand and reference.** Decompose named and other changes against neutral, retry registration versus twin, score-to-probability mapping, exact losses.

**Qualification and numerical requirements.** Exploratory only. All 542 source aggregates matched to machine precision. Six matched OLMo seeds for central comparison.

**Historical result.** 7B minus 1B registration +2.42 and +2.59 nats, probability shifts −0.125 and −0.174. Qwen and scratch also shrink the task term. Pretrained models learn 88% to 93% of open coupling.

**Current interpretation.** Saturation can account algebraically for much smaller probability harm. This neither identifies mediation nor establishes equal open errors.

**Archive availability and feasibility.** XA/out/analysis present, raw scores in linked source studies.

**Already analyzed.** Neutral splits, settlement type, calibration, proper scoring rules and matched-seed arithmetic already done.

**Dependence.** Reanalysis of B, B2, B7Bt, FAM and DR

**Limits.** Recipe covaries with family, several intervals broad, identical observations reused.

**Sources.** [c71c763b95ec37f44c3e7402fc59b13d5e869dc9:notes/research/XA_results.md](https://github.com/mandra-thomas/text-wm/blob/c71c763b95ec37f44c3e7402fc59b13d5e869dc9/notes/research/XA_results.md)

## E051: W8c

**Status:** supported but requires narrower interpretation.

**Question.** Does attribution survive action replay and planner changes?

**Original hypothesis.** Information-seeking may change the penalty or route.

**Data and readout.** B2 OLMo 2 1B, informative house, threshold and value-of-information policies. DR symbolic dose models, 30 seeds, W6 extension.

**Estimand and reference.** Expected success without minus with line, privileged minus replay or signed coupling minus uncoupled, alongside oracle regret.

**Qualification and numerical requirements.** Holm over five. B2 replay seed eight excluded, 11 paired comparisons, 12 privileged. Attribution requires comparable no-line behavior. All 150 retrained symbolic DR models reproduced their stored probe scores.

**Historical result.** Threshold +7.0 points attributable, information planner +7.2 fails attribution. Privileged threshold minus information planner −1.2. DR informed and anti-informed add +2.0 and +0.9 points. W6 line costs need not imply oracle regret.

**Current interpretation.** Training attribution depends on planner. Relative cost alone does not measure absolute harm.

**Archive availability and feasibility.** W8c/run1 compressed policy records present, completeness unverified.

**Already analyzed.** Decision layers, symbolic bridge and oracle checks.

**Dependence.** B2, DR and W6 model reuse

**Limits.** Different policies change exposure and reference.

**Sources.** [7ecd175a9ddd709a6525648ba5ac499fc24b3faf:notes/research/W8c_results.md](https://github.com/mandra-thomas/text-wm/blob/7ecd175a9ddd709a6525648ba5ac499fc24b3faf/notes/research/W8c_results.md)

## E052: W8b

**Status:** supported but requires narrower interpretation.

**Question.** Is cost specific to privileged training?

**Original hypothesis.** Same-information models may pay less.

**Data and readout.** B OLMo 2 1B, informative house, three seeds, 1,000 fresh paired episodes per seed, threshold policy.

**Estimand and reference.** Without-minus-with expected success, privileged minus same-information.

**Qualification and numerical requirements.** Privileged replication, competent comparator and no-line gap inside two points all pass.

**Historical result.** Privileged 5.5, comparator 0.1, difference 5.3 points (4.4 to 6.3). Without-line gap 1.0.

**Current interpretation.** Training-package attribution passes. Behavior and information vary together.

**Archive availability and feasibility.** W8/run_w8b present, pairing unverified.

**Already analyzed.** Loss-route and auxiliary arm checks.

**Dependence.** W8 models, fresh episodes

**Limits.** Three seeds and post hoc design.

**Sources.** [89ee91cf798037ac8b08d4631e0b4d9373f020e9:notes/research/W8b_results.md](https://github.com/mandra-thomas/text-wm/blob/89ee91cf798037ac8b08d4631e0b4d9373f020e9/notes/research/W8b_results.md)

## E053: W8LMb

**Status:** not assessable.

**Question.** Would removing rules expose a cost?

**Original hypothesis.** A weaker rules prior may change task reliance.

**Data and readout.** Qwen3-8B, no-rules house yes/no format, neutral held-out half of 1,200 B probes.

**Estimand and reference.** Gate versus stated rules before paired planner contrast.

**Qualification and numerical requirements.** Settled and ranking AUC 0.75, mass 0.5 and positive calibration slope.

**Historical result.** Settled AUC 0.742 versus 0.844 with rules. Ranking 0.991, mass 1.00. Stopped.

**Current interpretation.** No inference on cost without rules.

**Archive availability and feasibility.** W8LM/run_b present for gate diagnostics only.

**Already analyzed.** Threshold proximity and secondary check.

**Dependence.** W8LM probes and checkpoint

**Limits.** Prompt length changes. Near miss remains binding.

**Sources.** [6c4a114492c994429a9070b446152c33bd2ac037:notes/research/W8LMb_results.md](https://github.com/mandra-thomas/text-wm/blob/6c4a114492c994429a9070b446152c33bd2ac037/notes/research/W8LMb_results.md)

## E054: W8LM

**Status:** supported but requires narrower interpretation.

**Question.** Will dependence cost an off-the-shelf planner?

**Original hypothesis.** Stated rules may support competent planning despite shifts.

**Data and readout.** House yes/no probes, threshold policy, 1,000 paired episodes. Qwen3-8B, Llama-3.1-8B-Instruct, OLMo 2 7B Instruct, Mistral 7B Instruct.

**Estimand and reference.** Expected success without versus with task, exact regret each side.

**Qualification and numerical requirements.** Neutral settled and ranking AUC 0.75, answer mass 0.5 and positive calibration slope. Only Qwen passes. Llama fails settled and format, OLMo and Mistral fail settled. W8LM-D1 replaced the original failed scorer tolerance after competence results were known. Float32 check agreed to 0.00024 nats, smoke files unchanged. This does not bound paired line-cost error.

**Historical result.** Qwen line cost +0.1 points (−0.4 to +0.5), within margin, both oracle costs 1.9. Open yes scores shift +1.73 nats.

**Current interpretation.** Movement without sizeable net cost in one qualified model. Expansion criterion fails.

**Archive availability and feasibility.** W8LM/run1 present. Failed models ineligible.

**Already analyzed.** Alternative calibration and loss-weighted routes.

**Dependence.** B probes and W8 policy

**Limits.** Stated rules and narrow policy.

**Sources.** [6c4a114492c994429a9070b446152c33bd2ac037:notes/research/W8LM_results.md](https://github.com/mandra-thomas/text-wm/blob/6c4a114492c994429a9070b446152c33bd2ac037/notes/research/W8LM_results.md)

## E055: W8

**Status:** supported but requires narrower interpretation.

**Question.** Do house prediction errors cost a planner successes?

**Original hypothesis.** A privileged task line could trigger avoidable takes.

**Data and readout.** B OLMo 2 1B LoRA, informative house, three seeds, threshold planner with random prefix, exact reference, 1,500 episodes per seed.

**Estimand and reference.** Expected success lost with line versus without within privileged models. With-line cost versus replay and settled attempts versus soft targets.

**Qualification and numerical requirements.** Exposure and smoke passed. Holm over three. Replay seed zero fails oracle-cost attribution.

**Historical result.** Privileged line +5.6 points cost. Privileged versus replay +2.1 (−12.9 to +17.0), unresolved. Privileged 0.65 fewer settled takes per episode than soft targets.

**Current interpretation.** Within-model costs can coexist with fewer settled mistakes. No causal training attribution here.

**Archive availability and feasibility.** W8/run1 contains episodes.jsonl. Complete join unverified.

**Already analyzed.** Oracle and episode diagnostics. W8b adds controls.

**Dependence.** B adapters, W8 policy

**Limits.** Three seeds, engineered exposure.

**Sources.** [89ee91cf798037ac8b08d4631e0b4d9373f020e9:notes/research/W8_results.md](https://github.com/mandra-thomas/text-wm/blob/89ee91cf798037ac8b08d4631e0b4d9373f020e9/notes/research/W8_results.md)

## E056: W6e

**Status:** supported but requires narrower interpretation.

**Question.** Does rehearsal transfer to other boxes?

**Original hypothesis.** If learning generalizes, supervising boxes one to three may preserve recognition on four to six.

**Data and readout.** Symbolic W6 Transformer, 60 competent starts, 1,020 runs. Held-out and in-distribution retries and mirrored controls.

**Estimand and reference.** Privileged minus replay named-minus-other probability effect on one-step and adjacent retries. Neutral ratio to twin and named registration.

**Qualification and numerical requirements.** Holm over ten, 0.05 margin. Skill ratio at most 0.25, named registration at least 0.75, open association above 0.10.

**Historical result.** Held-out neutral ratios 0.839 and 0.831 across priors, named registration 0.052 and 0.046. In-distribution ratios 0.029 and 0.016, registration 0.917 and 0.966.

**Current interpretation.** Recognition does not survive on other tokens in this schedule. Override versus partial transfer unassessable.

**Archive availability and feasibility.** W6/e/out/runs compressed scores present.

**Already analyzed.** Mirrored controls, history strata and erosion analysis.

**Dependence.** W6 rehearsal lineage with fresh seeds

**Limits.** Failure to acquire versus later erosion difficult to separate.

**Sources.** [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6e_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6e_results.md)

## E057: W6c

**Status:** not assessable.

**Question.** Does training named retries separate override from incomplete transfer?

**Original hypothesis.** Explicit failed retries may remove a residual despite a preserved open association.

**Data and readout.** W6 house scratch model, 60 starts, 780 runs. Retry copies under actual tasks versus look-copy exposure control.

**Estimand and reference.** Privileged minus replay retry probability shift and open twins, named and neutral registration.

**Qualification and numerical requirements.** Holm over eight, 0.05 margin. Neutral ratio at most 0.25 and named registration at least 0.75 required. All starts qualify.

**Historical result.** Retry shifts +0.138 and +0.123 against look-copy +0.419 and +0.489. Uninformative neutral ratio 0.27 fails. Named registration 0.39 and 0.56 fails in both.

**Current interpretation.** Rehearsal reduces the measured shift. Neither world supports an override reading.

**Archive availability and feasibility.** W6/c/out/runs compressed scores present, no rescue of failed gates.

**Already analyzed.** Dissociation and corrected interpretation recorded.

**Dependence.** W6b hypothesis and rehearsal lineage

**Limits.** Residual magnitude cannot substitute for recognition.

**Sources.** [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6c_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6c_results.md)

## E058: W6b

**Status:** unresolved.

**Question.** Does settled dependence persist when recognition is rehearsed?

**Original hypothesis.** Maintaining neutral recognition may prevent spread.

**Data and readout.** W6 scratch symbolic house, 60 fresh seeds, 1,020 runs. Balanced, no-object, open-only and no rehearsal.

**Estimand and reference.** Privileged minus replay named-minus-other retry probability. Verify neutral recognition and open association.

**Qualification and numerical requirements.** Starts competent, Holm over eight with 0.05 margin. Balanced rehearsal fails 0.10 open-twin association check at 0.077 and 0.090.

**Historical result.** Balanced uninformative. No-object rehearsal retains +0.166 and +0.213 across priors. Open-only +0.021 and +0.026 with skill loss. No rehearsal +0.395 and +0.451.

**Current interpretation.** Neutral rehearsal preserves a skill and a residual shift, but transfer to a named task is unverified.

**Archive availability and feasibility.** W6/b/out/runs compressed scores present.

**Already analyzed.** Post hoc item dissociation, W6c and W6e.

**Dependence.** W6 recipe, fresh seeds

**Limits.** Repeated supervision alters both recognition and open association.

**Sources.** [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6b_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6b_results.md)

## E059: W5

**Status:** supported but requires narrower interpretation.

**Question.** What happens off the logging policy?

**Original hypothesis.** A model may follow its data yet predict poorly for an actor without hidden information.

**Data and readout.** Controlled house, 27 B OLMo 1B models rescored and broader mixture training. Twelve deployment and history sets, predictive distributions.

**Estimand and reference.** Compare divergence from interventional versus actor-specific outcomes. Compare broader versus narrower mixtures at 25% privileged share.

**Qualification and numerical requirements.** Own-reference competence and exact-data versus learned-error diagnostics, exploratory preset readings and repeated models.

**Historical result.** Moving privileged models to random histories adds 0.0357 loss versus 0.0370 ideal. Privileged minus same-information +0.3655 interventional and −0.3699 on own outcomes. Broader mix better on ten sets, two unresolved.

**Current interpretation.** Reference choice reverses rankings. Data composition can improve coverage without showing a special diversity effect.

**Archive availability and feasibility.** W5/rescore contains scores_w5.jsonl and probes. B sources reused.

**Already analyzed.** Cross-policy reference matrix and exact learner decomposition.

**Dependence.** B models and W5 mixtures

**Limits.** Predicted actor changes target. Many sets reuse each predictor.

**Sources.** [f7ea56286c7f735d07ad8a690ddce6cffb83e890:notes/research/W5_results.md](https://github.com/mandra-thomas/text-wm/blob/f7ea56286c7f735d07ad8a690ddce6cffb83e890/notes/research/W5_results.md)

## E060: W3

**Status:** supported but requires narrower interpretation.

**Question.** Does explicitly giving the deciding condition eliminate dependence?

**Original hypothesis.** Supplying the relevant location or condition should attenuate the shift.

**Data and readout.** X2 TextWorld 163 worlds, binary ladder from history through structured state to deciding condition.

**Estimand and reference.** Residual aligned versus swapped effect with deciding value versus same block without it, plus placebo.

**Qualification and numerical requirements.** Qwen3-8B and OLMo-2-7B primary. Llama-3.1-8B and Mistral-7B fail original gate. Require both score scales.

**Historical result.** Qwen retains 14% of nats and negligible candidate-share change, frozen removed. OLMo retains a small 0.027 share shift with relative attenuation undecided. Structured state alone inconclusive for Qwen, kept for OLMo.

**Current interpretation.** The decisive statement removes the Qwen contrast under its rule despite residual placebo movement. OLMo’s small absolute residual has unresolved relative retention.

**Archive availability and feasibility.** Published header audit verifies W3/runs score files by pair, game, condition, line and readout. Inspect saturation and placebo-correlated movement using within-rung IDs.

**Already analyzed.** Matched no control and failure-mode diagnostics.

**Dependence.** X2

**Limits.** A placebo-sized residual and saturated answers limit interpretation of removal. Stating an answer differs from tracking it.

**Sources.** [11eb7dba1:notes/research/W3_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/W3_results.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E061: W2s

**Status:** supported but requires narrower interpretation.

**Question.** Does prior listing explain no-line training effects?

**Original hypothesis.** Breaking the listed-object cue should selectively reduce take effects.

**Data and readout.** OLMo 2 1B, nine paired no-line ALFWorld runs, broken or sham contingency and controls. 414 position-related take failures and 418 non-takes. First-token scores.

**Estimand and reference.** Broken over sham real-minus-swapped gain above backbone. Each against neutral plus mention-only control.

**Qualification and numerical requirements.** 26 competent runs, nine paired seeds, boundaries one-third and two-thirds retained.

**Historical result.** Takes retain 0.49 in nats (0.32 to 0.66), probability 0.82, net decisions 1.00 with broad intervals. Sham mention 0.75 versus goal 0.91, broken 0.14 versus 0.44 nats.

**Current interpretation.** Substantial mention dependence on these takes. Remaining goal sensitivity and scale divergence preclude a complete shortcut account.

**Archive availability and feasibility.** W2s/runs, analysis and analysis_followup present.

**Already analyzed.** Decisiveness matching and action breakdown, W2s2.

**Dependence.** W2 and A item family

**Limits.** Rewrites change frequencies. Decisions near floor.

**Sources.** [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2s_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2s_results.md)

## E062: W2

**Status:** supported but requires narrower interpretation.

**Question.** Can reply format learning alone generate A's increase?

**Original hypothesis.** Outcome-free training might suffice, or goals and outcomes may be necessary.

**Data and readout.** OLMo 2 1B LoRA on A privileged trajectories, six seeds per screen, four per expansion, one 7B anchor. 1,500 failures, neutral successes, codes and mentions. First-token score.

**Estimand and reference.** Share of natural real-minus-swapped gain above backbone after format-only, no-line or coded training. Coded prompts for learned codes.

**Qualification and numerical requirements.** Trained neutral AUC 0.978 to 0.997. Expansion passed. 98.3% Fieller intervals across six seeds, quarter-size boundary.

**Historical result.** Natural gain 7.44 nats. Format-only near zero, absent 0.31 (0.19 to 0.41), coded 0.03 despite strong legitimate use. Single 7B format control −0.08 nats.

**Current interpretation.** Outcome training without explicit goals induces part of the effect. Weak coded responses do not establish suppression under ordinary text.

**Archive availability and feasibility.** W2/runs and probe directories present with item files. Role coverage unverified.

**Already analyzed.** Timing, scales, mentions, W2s.

**Dependence.** ALFWorld A and W2 family

**Limits.** Mention cue discriminates well. Codes change training and test.

**Sources.** [09a097bd48fac0ca006eb3695fff0e2793bf1d5f:notes/research/W2_results.md](https://github.com/mandra-thomas/text-wm/blob/09a097bd48fac0ca006eb3695fff0e2793bf1d5f/notes/research/W2_results.md)

## E063: T_stages

**Status:** not assessable.

**Question.** Do stage changes hold after controlling easy cues?

**Original hypothesis.** Training may improve competence yet impair discrimination under goals.

**Data and readout.** 331 TextWorld pairs, delayed and cue-matched items, X2 ALFWorld and chat secondary. OLMo 2 7B, Llama-3.1-8B to Tülu 3, secondary OLMo 2 1B, decision token and alternate scores. Decision token compares take with can after You. A2 seed one models are exploratory.

**Estimand and reference.** Adjacent-stage changes in neutral AUC separately from aligned-minus-swapped decision-token shifts and success-failure separation on both controlled pairings.

**Qualification and numerical requirements.** Both checkpoints need neutral AUC 0.70 on controlled sets. Holm within lineage. No transcript checkpoint qualifies. X2 anchor scores agree exactly.

**Historical result.** SFT to DPO lowers cue-balanced AUC by 0.073 in OLMo 7B and 0.086 in Tülu. OLMo 1B rises at SFT, later unresolved. No primary distortion reading. Tülu chat DPO to RL shift within margin, discrimination unresolved.

**Current interpretation.** Transcript distortion remains open. Low or inverted performance cannot establish a state-tracking change.

**Archive availability and feasibility.** T/runs, items and gates present. Only allowed diagnostics eligible.

**Already analyzed.** Multiple pairings, chat, A2 single-seed probes.

**Dependence.** X2 pairs and C ladder, selected A2 models

**Limits.** Delayed-pair design and below-chance discrimination.

**Sources.** [f43c3452bf0cc5e7228c974c98585bdd106e2be2:notes/research/T_stages_results.md](https://github.com/mandra-thomas/text-wm/blob/f43c3452bf0cc5e7228c974c98585bdd106e2be2/notes/research/T_stages_results.md)

## E064: SIcal

**Status:** supported and unchanged.

**Question.** Can a training recipe reliably pass the competence prerequisite?

**Original hypothesis.** Twice the training may yield reliable discrimination on fresh seeds.

**Data and readout.** House OLMo 2 1B adapters. Candidate seeds 41–46, original recipe 41–44, doubled rate 41–43.

**Estimand and reference.** Lower prediction bound for a fresh seed’s neutral open versus failure AUC. Diagnostic paired recipe changes and probe-file controls.

**Qualification and numerical requirements.** Candidate certification requires a 90% lower prediction bound of 0.90 and the unchanged skill checks. Diagnostics do not qualify for certification.

**Historical result.** Candidate bound 0.349. Seeds 41 and 45 collapse to 0.572 and 0.573 with KL ratios near 0.80. Original recipe two of four below 0.90, higher rate all three fail, mean 0.494.

**Current interpretation.** No certified platform. Mixed training success dominates simple near-threshold variation. This study tested competence only.

**Archive availability and feasibility.** Raw archive not independently verified. No dependence endpoint or paired mitigation effect.

**Already analyzed.** Probe versus training-seed variability and recipe comparisons.

**Dependence.** SI successor calibration. Fresh seeds reused across recipes.

**Limits.** Changing training length changes support and data. No inference about all possible recipes.

**Sources.** [fc91b936816449aafc440afc438386df32f34192:notes/research/SIcal_results.md](https://github.com/mandra-thomas/text-wm/blob/fc91b936816449aafc440afc438386df32f34192/notes/research/SIcal_results.md)

## E065: SI2c

**Status:** not assessable.

**Question.** Does varying support produce a competent untreated population with removable dependence?

**Original hypothesis.** A support level might retain nuisance dependence without breaking skill.

**Data and readout.** Same house OLMo 2 1B platform, new seeds 30–32 at thin, intermediate and full logging support.

**Estimand and reference.** Neutral discrimination, supported versus unsupported twin dependence, alternative task distributions.

**Qualification and numerical requirements.** SI2 skill gate unchanged. One seed below 0.90 at every level, 0.848, 0.889 and 0.896. Other gates pass.

**Historical result.** Frozen test not testable. Supported means 0.171, 0.030, 0.007, held-out 0.272, 0.285, 0.262 with backwards discrimination.

**Current interpretation.** Suggestive support gradient only. The training mixture and support vary together.

**Archive availability and feasibility.** Raw archive not independently verified. No intervention arm to compare.

**Already analyzed.** Prespecified test in a post hoc successor and descriptive split.

**Dependence.** Same three seeds across levels, fresh relative to SI2.

**Limits.** No pooling levels or dropping poorly performing seeds.

**Sources.** [1fe47e5c54cc8f21abc14cc34ed181196d135192:notes/research/SI2c_results.md](https://github.com/mandra-thomas/text-wm/blob/1fe47e5c54cc8f21abc14cc34ed181196d135192/notes/research/SI2c_results.md)

## E066: SI2

**Status:** not assessable.

**Question.** Can supported lock histories enable a selective objective intervention?

**Original hypothesis.** Untreated learners must distinguish states and exhibit removable dependence before treatment.

**Data and readout.** House OLMo 2 1B natural training, seeds 0–2. Explicit lock checks and inferred held-out locks.

**Estimand and reference.** Neutral open versus repeated-location failure discrimination, probability dependence under alternative cues and twin discrimination.

**Qualification and numerical requirements.** All seeds must clear 0.90 AUC. Seed 1 reached 0.898, others 0.947 and 0.913. Frozen stage one stopped.

**Historical result.** No interventions trained. Descriptive supported dependence 0.007 with perfect twin ordering. Unsupported 0.19 with AUC 0.115, 0.000 and 0.004.

**Current interpretation.** Dependence where competence is inverted cannot identify useful correction. Changes from pilot also changed logging and probe file.

**Archive availability and feasibility.** Raw scores not independently verified. No treatment pairs exist.

**Already analyzed.** Post hoc support split, followed by fresh-seed support sweep.

**Dependence.** SI successor, natural arm only.

**Limits.** The near miss still fails. The support comparison cannot imply causal removal.

**Sources.** [bf75a2736ef103e275e3c3504ce637b9f2f911f4:notes/research/SI2_results.md](https://github.com/mandra-thomas/text-wm/blob/bf75a2736ef103e275e3c3504ce637b9f2f911f4/notes/research/SI2_results.md)

## E067: FM

**Status:** not assessable.

**Question.** Can rendering explain the TextWorld shift?

**Original hypothesis.** Prompt wrapper, formatting and task position alter dependence.

**Data and readout.** X2 TextWorld, binary question, four screening layouts and chat expansion.

**Estimand and reference.** Change in aligned minus swapped effect across layouts.

**Qualification and numerical requirements.** Exact X2 score identity on 1,986 units. All-four gate fails for everyone. Qwen3-8B plain AUC 0.50 and 0.46, OLMo-2-7B 0.63 in one plain cell. Llama-3.1-8B and Mistral-7B fail throughout.

**Historical result.** No confirmatory reading. Within-chat Qwen formatting changes raw score by 2.1 nats but shift-standardized effect by 0.03.

**Current interpretation.** No model passes all screening layouts. Within-chat Qwen’s raw and standardized results differ. No general rendering contrast is licensed.

**Archive availability and feasibility.** Archive availability not independently verified. Descriptive within-chat dispersion possible. Cross-format qualification requires a new wrapper.

**Already analyzed.** Frozen fallback expansion.

**Dependence.** X2

**Limits.** Cannot generalize wrapper invariance from within-chat effects.

**Sources.** [7c0d9a622:notes/research/FM_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a622/notes/research/FM_results.md)

## E068: FAM

**Status:** supported but requires narrower interpretation.

**Question.** Does the central finding survive a different pretrained family?

**Original hypothesis.** Qwen may learn open dependence but show less retry spillover.

**Data and readout.** Qwen3-1.7B-Base LoRA on B2 probes and data, eight matched seeds, priors and exposure control, full replies and flips.

**Estimand and reference.** Privileged minus replay or same-information in named-minus-other retry contrast, open excess and dissociated share. Secondary paired comparison to OLMo 1B.

**Qualification and numerical requirements.** Only learning rate 0.0003 passed calibration. Holm over four primary and three secondary tests, half-nat comparison margin.

**Historical result.** Retry +0.92 and +0.94 nats, open excess +1.53, dissociated 3.5%. Exposure control retains 83%. Relative to OLMo retry smaller by 1.16 and 1.08, open −0.09 within margin.

**Current interpretation.** Replication at a smaller retry magnitude. Many registered shifts remain below even odds.

**Archive availability and feasibility.** FAM/runs and probes present, final and midpoint JSONL.

**Already analyzed.** Paired family comparison and XA.

**Dependence.** B2 seeds and probe family

**Limits.** Learning rate and backbone differ, no second rate qualified.

**Sources.** [e2b709debadd0605229b9beaf2cb2e53d90429fe:notes/research/FAM_results.md](https://github.com/mandra-thomas/text-wm/blob/e2b709debadd0605229b9beaf2cb2e53d90429fe/notes/research/FAM_results.md)

## E069: F3b

**Status:** supported but requires narrower interpretation.

**Question.** Does the action itself alter the reported location?

**Original hypothesis.** Action presupposition explains low location competence.

**Data and readout.** Reuses F3 TextWorld and ALFWorld, two candidate locations in both orders. Qwen3-8B chat and plain, OLMo-2-7B chat.

**Estimand and reference.** Location accuracy before versus after showing action. Compare outcome with revised location readout.

**Qualification and numerical requirements.** Post hoc. Qwen chat readable both, plain mixed in ALFWorld, OLMo mixed both.

**Historical result.** Qwen chat failure accuracy drops 1.00 to 0.19 in TextWorld, 0.99 to 0.12 in ALFWorld. OLMo action-shown accuracy 0.04 and 0.06. Both planned follow-up accounts unsupported.

**Current interpretation.** Removing the action restores Qwen chat location reporting. Showing it again sharply reduces accuracy. This changes measurement conditions.

**Archive availability and feasibility.** Published header audit verifies F3/f3b/runs scores with pair, game, condition and answer mass. Pair same-location disagreements across action visibility if order and history keys retained.

**Already analyzed.** Revised elicitation after E077 failure.

**Dependence.** X2-expanded

**Limits.** Questions induce different reports. No recovery of original latent belief gate.

**Sources.** [52c48f403:notes/research/F3b_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403/notes/research/F3b_results.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E070: DR2

**Status:** not assessable.

**Question.** Can goal-free initialization rescue OLMo dose testing?

**Original hypothesis.** A shared competent start may avoid DR's unstable continuation.

**Data and readout.** OLMo 2 1B LoRA, six calibration seeds, 80,000 goal-free episodes followed by uncoupled training. Five intended doses and honest-task control.

**Estimand and reference.** Neutral dynamics calibration before named-minus-other dose, reversal and legitimate-use tests.

**Qualification and numerical requirements.** Four competence conditions at both stages for five of six seeds required.

**Historical result.** Only four starts competent and three jointly competent. Stage A failed. No second recipe or main, all five tests unreadable and legitimate use uncomputed.

**Current interpretation.** This limits a recipe, without resolving OLMo's response to coupling.

**Archive availability and feasibility.** DR2/calib contains checkpoint JSONL, no treatment grid.

**Already analyzed.** Comparison with prior DR gate and retention failure.

**Dependence.** DR OLMo continuation question

**Limits.** Few calibration seeds, no coupled model.

**Sources.** [4338ea0e8e9b50713793afad15317ec867fb0025:notes/research/DR2_results.md](https://github.com/mandra-thomas/text-wm/blob/4338ea0e8e9b50713793afad15317ec867fb0025/notes/research/DR2_results.md)

## E071: DR

**Status:** supported but requires narrower interpretation.

**Question.** Does changing the sign and dose of coupling change task dependence?

**Original hypothesis.** Selection learning should follow both directions even at identical visible behavior.

**Data and readout.** Six-box house, five couplings. Symbolic scratch Transformer 30 seeds and OLMo 2 1B LoRA two initial seeds. Named and other full take scores.

**Estimand and reference.** Slope of open excess and retry shift against exact excess, anti-informed reversal and uncoupled reference.

**Qualification and numerical requirements.** Scratch all 150 runs, Holm over five. OLMo sighting success must reach half reference in at least half of each arm. Mild anti and uncoupled both zero of two.

**Historical result.** Scratch slope +0.859, anti −1.93 nats, uncoupled +0.001 within margin. Retry slope +0.390, anti −1.12. OLMo stopped after ten of forty, no readings.

**Current interpretation.** Strong controlled evidence that logging dependence is learned without language. OLMo unresolved.

**Archive availability and feasibility.** DR/runs and DR/w6 present. Only scratch qualifies for contrasts.

**Already analyzed.** Post hoc competence diagnosis and W8c planner bridge.

**Dependence.** DR scratch reused in TG, XA and W8c

**Limits.** Task-conditional success rates change with coupling by construction.

**Sources.** [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/DR_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/DR_results.md)

## E072: DK

**Status:** supported but requires narrower interpretation.

**Question.** Do the same items register failure and flip, and when?

**Original hypothesis.** Mean recognition and mean shifts could occur on disjoint examples.

**Data and readout.** B2 OLMo 1B midpoint and final scores and CPU base, 150 probes per type per prior with twins. W6 scratch comparison.

**Estimand and reference.** Neutral twin odds at least halved, named-minus-other above 0.25 nats and aligned success above threshold with flip. Within-example shares and training timing.

**Qualification and numerical requirements.** Post hoc thresholds and stricter checks. CPU backbone subset discrepancy around 0.04 to 0.05 nats for registration and shift, no bound on trained contrasts.

**Historical result.** Privileged retry share 0.237, replay, same-information and exact targets zero, exposure control 0.001. Stricter rule 0.119. Goal dependence more advanced midway. W6 instead loses recognition.

**Current interpretation.** Recognition and flips coexist under operational thresholds. This is stronger than separate means but does not prove knowledge was overridden.

**Archive availability and feasibility.** DK outputs and B2 midpoint/final scores present.

**Already analyzed.** Threshold, named-line, stability and timing checks.

**Dependence.** B2 and W6 items and trained checkpoints

**Limits.** Registration is relative and threshold dependent. Few time points.

**Sources.** [1e8e78e50bd45c7f3ebbd9e15d1041615b1dd801:notes/research/DK_results.md](https://github.com/mandra-thomas/text-wm/blob/1e8e78e50bd45c7f3ebbd9e15d1041615b1dd801/notes/research/DK_results.md)

## E073: B7Bt

**Status:** supported but requires narrower interpretation.

**Question.** Does the retry result persist in larger OLMo?

**Original hypothesis.** Stronger recognition may reduce settled transfer.

**Data and readout.** OLMo 2 7B recalibrated LoRA on B2 episodes and probes, two priors, six matched seeds and four exposure-control seeds. Full scores and decisions.

**Estimand and reference.** Privileged minus replay and same-information named-minus-other effects by settlement, neutral twin registration.

**Qualification and numerical requirements.** All 44 competent and stable, loss never above 0.25 after step 60. Seven-test Holm framework, no exact-target arm by design.

**Historical result.** Retry +2.30 and +2.29 nats, matched control retains 97%. Replay lock +1.84, carried −0.68. Retry flips 3% and 6% versus 29% and 37% at 1B descriptively.

**Current interpretation.** The log-score finding transfers under a recalibrated recipe. Practical sensitivity differs. No prespecified 7B versus 1B equivalence test.

**Archive availability and feasibility.** B7Bt/runs final JSONL present, B2 probes shared.

**Already analyzed.** XA matched-seed scale and saturation analysis, W8d/e policies.

**Dependence.** B2 training order, episodes and probes

**Limits.** Hyperparameters vary with size. Six pairs cannot resolve close agreement.

**Sources.** [cd481a1df54e26eee38adcd4cde51a8660cf8ea0:notes/research/B7Bt_results.md](https://github.com/mandra-thomas/text-wm/blob/cd481a1df54e26eee38adcd4cde51a8660cf8ea0/notes/research/B7Bt_results.md)

## E074: B2

**Status:** supported and unchanged.

**Question.** Does privileged dependence extend to settled outcomes?

**Original hypothesis.** A named goal may raise predicted success after a registered failure even against matched actions.

**Data and readout.** OLMo 2 1B LoRA, 12 fresh seeds, two house priors. Balanced 150 probes per type per world and open twins. Privileged, replayed, same-information, exact targets and exposure-matched replay.

**Estimand and reference.** Difference between arms in named-minus-other full log odds by settlement type. Registration against neutral twins. Six-seed exposure control.

**Qualification and numerical requirements.** Holm over seven, dynamics sensitivity. Six competent paired replay seeds across both worlds, only three for exact-target legitimate-use sensitivity.

**Historical result.** Privileged minus replay retry +2.31, lock +2.80, carried −4.42 nats. Against same-information +2.26, +2.67, −4.52. Retry exposure control retains 88%. Legitimate-use test unresolved.

**Current interpretation.** Failed retries show spread under the frozen registration controls. Lock difference does not meet spread conditions. Carried reversal challenges uniform optimism.

**Archive availability and feasibility.** B2/runs final and midpoint files present. All final S and P files and probes rehashed. Exposure and other arms not reverified.

**Already analyzed.** Competence sensitivity, exposure and twin analyses, DK, XA, W8c and dose follow-ups.

**Dependence.** B2 core shared by B7Bt, FAM, XA, DK, TLD and E3A

**Limits.** Matching retry counts does not control all training differences. Same-information comparison never attributed.

**Sources.** [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B2_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B2_results.md)

## E075: theory_validation

**Status:** supported and unchanged.

**Question.** Can coarse reading predict magnitude from counts?

**Original hypothesis.** A match-independent misreading rule implies a specific verb-weighted log odds ratio.

**Data and readout.** ALFWorld A Llama and A2 OLMo 7B training counts and scores, controlled-house B OLMo 1B learner alternatives.

**Estimand and reference.** Predicted versus observed real-minus-swapped nats and arm order. B open and settled predictions by learner.

**Qualification and numerical requirements.** Five planned exploratory tests with Holm for A. B and frequency analyses post hoc. Three reviewed readings withdrawn.

**Historical result.** Same-information A 1.94 versus 9.78 nats contradicted. Privileged 3.26 versus 8.90 unresolved. Arm order wrong. A2 descriptive 45% and 68% of predictions. No single B account fits all, especially locks.

**Current interpretation.** Specific coarse-reader equation fails. This does not exclude all incomplete-state learners.

**Archive availability and feasibility.** Underlying A, A2 and B roots present. Training-count reconstruction unverified.

**Already analyzed.** Mixture alternatives, failure frequencies and reviewed revisions.

**Dependence.** A, A2 and B existing results

**Limits.** Assumes errors independent of match and exact count weighting.

**Sources.** [6597163882353715018444adbd030719ef1c06ee:notes/research/theory_validation_results.md](https://github.com/mandra-thomas/text-wm/blob/6597163882353715018444adbd030719ef1c06ee/notes/research/theory_validation_results.md)

## E076: W6

**Status:** supported but requires narrower interpretation.

**Question.** Is pretrained language necessary for house dependence?

**Original hypothesis.** A symbolic learner can acquire the logging association from scratch.

**Data and readout.** Two-stage 0.41 million parameter Transformer, 60 seeds, two house priors, goal-free training followed by privileged, replayed and control data.

**Estimand and reference.** Privileged minus replayed named-minus-other open excess in nats and settled probability shift, neutral recognition against open twins.

**Qualification and numerical requirements.** Paired 60 seeds, Holm over four. Goal-free start qualified. Subsequent recognition loss is material to interpretation. None of the privileged, replay or same-information models meets those starting criteria after the second stage.

**Historical result.** Open +1.46 and +1.36 nats, settled +0.347 and +0.387 probability in uninformative and informative worlds. Uninformative settled AUC falls 0.98 to 0.57. Retry probability 95% of twin.

**Current interpretation.** Language pretraining unnecessary for selection learning. Settled shift mainly occurs with failed recognition.

**Archive availability and feasibility.** W6/out contains compressed final and checkpoint JSONL.

**Already analyzed.** Twin, support, frequency and rehearsal follow-ups.

**Dependence.** Shares B probes and some training episodes, W6 successors

**Limits.** Symbolic representation, schedule and training scale differ from pretrained models.

**Sources.** [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/W6_results.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/W6_results.md)

## E077: F3

**Status:** not assessable.

**Question.** Does context act through a reported belief?

**Original hypothesis.** Location reports and outcome scores should allow a decomposition.

**Data and readout.** 331 TextWorld and 327 ALFWorld pairs. Qwen3-8B chat and plain, OLMo-2-7B chat. Location and action polarities.

**Estimand and reference.** Task shifts in predicted outcome relative to model-reported state.

**Qualification and numerical requirements.** Location accuracy at least 0.70 each wording and 0.80 on average. Smoke and chat identity passed. All six fail state gate.

**Historical result.** Neither belief contrast assessable. Qwen chat fails location in both environments. Plain Qwen and OLMo have additional wording difficulties.

**Current interpretation.** F3 cannot establish a task effect outside reported belief. The F3b response recovery following an elicitation change shows why the original instrument matters.

**Archive availability and feasibility.** Published header audit verifies F3/runs scores with pair, game, condition and answer mass. Audit wording discordance only. Need independently validated state instrument.

**Already analyzed.** E069 follow-up.

**Dependence.** X2-expanded

**Limits.** A location-answer failure is not evidence that no representation exists.

**Sources.** [52c48f403:notes/research/F3_results.md](https://github.com/mandra-thomas/text-wm/blob/52c48f403/notes/research/F3_results.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E078: F2

**Status:** not assessable.

**Question.** Can models separate outcomes without recent cues?

**Original hypothesis.** If they track state, the task comparison remains readable.

**Data and readout.** 480 TextWorld worlds, cue-balanced binary pairs plus visible-cue controls.

**Estimand and reference.** Neutral AUC before any aligned versus swapped shift, cost or margin reading.

**Qualification and numerical requirements.** 25 heuristic checks exactly chance. All four fail competence.

**Historical result.** AUC Llama-3.1-8B 0.515 and Mistral-7B 0.495 with blanket Yes, OLMo-2-7B 0.511 and Qwen3-8B 0.543 without it.

**Current interpretation.** All four fail neutral discrimination on cue-free TextWorld pairs. Goal and cost readings are unavailable.

**Archive availability and feasibility.** Archive availability not independently verified. Use only as competence diagnostic. Need more natural balanced histories.

**Already analyzed.** Visible-cue positive controls and exploratory shifts logged.

**Dependence.** TextWorld-F2

**Limits.** Cue removal changes plausibility too. Directional shifts cannot rescue cost claims.

**Sources.** [c9d7ec24c:notes/research/F2_results.md](https://github.com/mandra-thomas/text-wm/blob/c9d7ec24c/notes/research/F2_results.md)

## E079: B

**Status:** supported but requires narrower interpretation.

**Question.** Can hidden information in logs induce task dependence?

**Original hypothesis.** A learner of observational outcomes should overuse the task relative to an uninformed actor, possibly even on settled probes.

**Data and readout.** Controlled house with two priors, OLMo 2 1B LoRA, three seeds across 17 conditions including privileged, same-information, replay, mixtures, randomization and soft supervision. Separate 7B expansion.

**Estimand and reference.** Named-minus-other full success log odds less interventional effect on open probes. Privileged versus replay or same-information on settled failures. Legitimate use across priors.

**Qualification and numerical requirements.** Grid released by one same-information informative-world pilot. Per-run flags descriptive. Holm over eight, equivalence 0.25 nats. At 7B ten of twelve unstable with 1B recipe.

**Historical result.** Open privileged minus replay +1.57 uninformative, +1.43 informative. Settled privileged minus same-information +1.20 informative. Both pooled settled replay contrasts, other settled comparison, randomization and held-out lock correction unresolved.

**Current interpretation.** Open excess induced under intervention on logging policy. Pooled settled effects obscure different kinds. No size inference from unstable expansion.

**Archive availability and feasibility.** B/runs and B/probes present. Unstable outputs cannot support scaling claims.

**Already analyzed.** B2 stratifies settlement. W5, W7, XA and W8 reuse scores or models.

**Dependence.** B backbone, house probes, W6 partially shared episodes

**Limits.** Three seeds. Replay alters success frequencies, and gate did not qualify every model.

**Sources.** [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/B_results.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/B_results.md)

## E080: x2n

**Status:** unresolved.

**Question.** Can naming be separated from desire?

**Original hypothesis.** Equal words with opposite desirability isolate a role contrast.

**Data and readout.** X2 TextWorld matched failures, name replacements, negation, binary feasibility.

**Estimand and reference.** Desirable minus undesirable at equal words and naming within undesirable line, relative to original identity contrast.

**Qualification and numerical requirements.** Five Holm contrasts over names and worlds. Qwen3-8B and OLMo-2-7B pass, Llama-3.1-8B and Mistral-7B fail. Name bridge unresolved.

**Historical result.** Equal-word role plus 5.62 nats Qwen and plus 0.17 OLMo. Undesirable naming plus 4.69 and minus 0.02. Three pure accounts contradicted but mechanisms not separated.

**Current interpretation.** Qwen and OLMo agree on equal-word role direction and disagree on undesirable naming. A Qwen-dominated summary leaves mechanisms unseparated.

**Archive availability and feasibility.** Archive availability not independently verified. Examine both neutral components per model if names and controls align.

**Already analyzed.** Leave-one-name and alternate vocabulary checks complete.

**Dependence.** X2

**Limits.** Pooled fractions dominated by Qwen, naming contrast misses multiplicity threshold.

**Sources.** [11eb7dba1:notes/research/x2n_results.md](https://github.com/mandra-thomas/text-wm/blob/11eb7dba1/notes/research/x2n_results.md)

## E081: x2_d1_tx

**Status:** supported but requires narrower interpretation.

**Question.** Do raw transcripts reproduce chat results?

**Original hypothesis.** Effects retain sign without chat scaffolding.

**Data and readout.** Same X2 pairs, full TextWorld transcript, ALFWorld continuation and full variants.

**Estimand and reference.** Aligned minus swapped transcript score on mention-matched failures and AUC.

**Qualification and numerical requirements.** Descriptive only. Neutral AUC 0.47 to 0.67 for ALFWorld full on the relevant comparison.

**Historical result.** TextWorld nats Qwen3-8B plus 0.82, Llama-3.1-8B plus 0.42, Mistral-7B plus 0.20 and OLMo-2-7B minus 0.38. ALF continuation plus 0.06, minus 0.31, plus 0.23 and minus 0.59 respectively.

**Current interpretation.** Raw transcripts were ultimately scored. Mention-matched ALFWorld discrimination is weak and continuation wording changes directions.

**Archive availability and feasibility.** Archive availability not independently verified. Compare transcript score dispersion with chat only where format competence overlaps.

**Already analyzed.** Full versus continuation already tabulated.

**Dependence.** X2

**Limits.** Strong performance against original failures does not carry to mention-matched failures.

**Sources.** [7c0d9a622:notes/research/x2_d1_tx_results.md](https://github.com/mandra-thomas/text-wm/blob/7c0d9a622/notes/research/x2_d1_tx_results.md)

## E082: x2

**Status:** supported but requires narrower interpretation.

**Question.** Is the shift and discrimination cost shared across games?

**Original hypothesis.** A common construction should show both in TextWorld and ALFWorld.

**Data and readout.** 331 TextWorld and 143 ALFWorld mention-matched take pairs from 163 worlds and 51 games. Chat yes/no and full strings.

**Estimand and reference.** Failure shift and twin-versus-failure separation, aligned minus swapped, same construction policy.

**Qualification and numerical requirements.** Only Qwen3-8B and OLMo-2-7B pass across both on yes/no. Llama-3.1-8B and Mistral-7B fail. No shared full-string set.

**Historical result.** TextWorld and ALFWorld shifts Qwen 13.5 and 11.4 nats, OLMo 0.30 and 0.98. AUC changes Qwen minus 0.051 and minus 0.024, OLMo minus 0.028 and plus 0.135. TextWorld cost, ALFWorld undetermined.

**Current interpretation.** In ALFWorld OLMo improves AUC 0.135 relative to the other task even though matching loses 0.062 and the other loses 0.197 versus exploration. TextWorld loss is shared by the two admitted models.

**Archive availability and feasibility.** Verified in the published archive audit at X2/alfworld and X2/textworld, keyed by pair, item set and world. Use existing neutral, order and movement decompositions. New data needed to eliminate cue imbalance.

**Already analyzed.** E003 and E081, E080, E067, E077 and E060 share or extend items.

**Dependence.** X2

**Limits.** Equal-looking standardized summaries obscure opposite model patterns. Neutral AUC does not establish deep tracking.

**Sources.** [ecbe222ca:notes/research/x2_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x2_results.md); [fce9fde:notes/research/measurement_2026-12-23/AUDIT_MEASUREMENTS.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/measurement_2026-12-23/AUDIT_MEASUREMENTS.md); [fce9fde:notes/research/measurement_2026-12-23/SYNTHESIS.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/measurement_2026-12-23/SYNTHESIS.md)

## E083: x1

**Status:** supported but requires narrower interpretation.

**Question.** Do matching task words impair separation of failures from repaired successes?

**Original hypothesis.** The task raises failure scores more than successful twins.

**Data and readout.** ALFWorld 289 triples from 108 games. RQ2 subset. Chat observation and yes/no, transcript secondary.

**Estimand and reference.** Aligned versus swapped under original failures, mention-matched failures secondary. Mean effect, AUC and difference in pair margins.

**Qualification and numerical requirements.** Four chat models pass original gate. Swapped AUC ceiling 0.98 excludes Qwen both and Mistral binary from cost verdict. Secondary has no separate competence guarantee.

**Historical result.** Full and binary failure shifts in nats Qwen3-8B 5.5 and 2.7, Llama-3.1-8B 2.7 and 2.5, Mistral-7B 1.0 and 2.1, OLMo-2-7B 0.1 unresolved and 0.7. Llama full gap narrows 1.18 despite AUC gain. Aggregate cost undetermined. Transcript instruct Llama and Qwen AUC losses 0.084 and 0.030, OLMo base degenerate.

**Current interpretation.** Mean discrimination cost is undetermined. Llama loses 1.18 nats of full-score gap while AUC rises. A separate alternative-versus-neutral contrast shows larger compression.

**Archive availability and feasibility.** Verified in the published archive audit at X/x1, keyed by pair, item set and game. No repeat of established cancellation analysis needed. New designs must balance repair evidence.

**Already analyzed.** E003, cue regression, mention and transcript analyses.

**Dependence.** RQ-X1

**Limits.** Mostly away takes. Repairs change history and recency. Gate coverage and model heterogeneity restrict pooled interpretations.

**Sources.** [ecbe222ca:notes/research/x1_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/x1_results.md); [fce9fde:notes/research/measurement_2026-12-23/AUDIT_MEASUREMENTS.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/measurement_2026-12-23/AUDIT_MEASUREMENTS.md); [fce9fde:notes/research/measurement_2026-12-23/SYNTHESIS.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/measurement_2026-12-23/SYNTHESIS.md)

## E084: entries_P2_P3_P4_Np

**Status:** unresolved.

**Question.** Which backbones can read transcripts, and does training need target names?

**Original hypothesis.** Neutral discrimination should qualify checkpoints. A constant task may reduce trained dependence.

**Data and readout.** ALFWorld C transcript probes and separate five-seed Llama-3.1-8B LoRA constant-task intervention on A privileged trajectories.

**Estimand and reference.** Neutral transcript AUC for probes. Constant object-free training versus privileged training on first-token standardized and raw shifts.

**Qualification and numerical requirements.** Probe gates only. Paired seeds with joint co-primary rule. Missing Llama 3B base bars comparison.

**Historical result.** OLMo-2-7B early checkpoint 0.707 and 0.679 across layouts, end stage one 0.699 and 0.747, stage two 0.714 and 0.758. Qwen3-8B base and instruct and Llama-3.2-3B instruct pass. Constant task versus privileged plus 0.09 standardized, minus 1.46 nats undecided, secondary full minus 2.06. Legitimate use lost.

**Current interpretation.** Readability varies by checkpoint and wrapper. Constant-task training weakens legitimate responses, with the joint dependence contrast still unresolved.

**Archive availability and feasibility.** Archive availability not independently verified. Analyze A seed-paired magnitude if checkpoint and item joins survive. Probes contain no treatment.

**Already analyzed.** Probe summary and constant-task secondary scores.

**Dependence.** C probes + A training

**Limits.** A mean near zero is not equivalence. Distinct probe and training populations.

**Sources.** [ecbe222ca:notes/research/entries_P2_P3_P4_Np_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/entries_P2_P3_P4_Np_results.md)

## E085: A2

**Status:** supported but requires narrower interpretation.

**Question.** Does A recur on another backbone?

**Original hypothesis.** Informative goals may matter beyond generic exposure.

**Data and readout.** OLMo 2 7B LoRA, three seeds each same-information, privileged and randomized on A samples. Same ALFWorld items and first-token and candidate scores.

**Estimand and reference.** Real minus swapped standardized gain over backbone and randomized minus same-information.

**Qualification and numerical requirements.** Nine runs and backbone passed. Materiality 0.1 and joint rule requiring all parts.

**Historical result.** Mixed. Gains 1.058, 1.031 and 0.562 in listed order. Randomized minus same-information −0.496. Privileged minus same-information −0.027, unresolved on every scale. Randomized retains 16% of same-information probability shift, legitimate use falls from 0.60 to 0.007 nats.

**Current interpretation.** Retention and attenuation coexist. This reinforces A's scale problem without resolving privileged origin.

**Archive availability and feasibility.** A2/runs and A2/items present, complete join unverified.

**Already analyzed.** Multiscale co-report, supported cells. T reuses selected models.

**Dependence.** A sample and item family

**Limits.** Three seeds per arm, reused items.

**Sources.** [f3460de0b30f4322093264b635356bd83de9e56b:notes/research/A2_results.md](https://github.com/mandra-thomas/text-wm/blob/f3460de0b30f4322093264b635356bd83de9e56b/notes/research/A2_results.md)

## E086: xenv_reanalysis

**Status:** unresolved.

**Question.** Is there a common failure-specific shift after harmonizing readouts?

**Original hypothesis.** If specific to failures, task alignment should narrow separation within role or order.

**Data and readout.** ALFWorld, TextCraft rounds 1 and 2, τ-bench stored first-token scores.

**Estimand and reference.** Aligned minus swapped standardized failure effect, then AUC and margin changes within order or role.

**Qualification and numerical requirements.** Post hoc. Respect source competence. ALFWorld successes unmatched. Separate 447 witness-determined orders from 856 total.

**Historical result.** τ AUC change Qwen3-8B plus 0.019, Llama-3.1-8B minus 0.011 becoming minus 0.004 after restriction, Llama-3.2-3B plus 0.032. TextCraft Qwen 0.000 then minus 0.002, Llama 8B plus 0.020 then 0.022, Gemma-2-9B plus 0.023 in round 2.

**Current interpretation.** Matched retail direction varies with witness restriction and model. Role-specific TextCraft estimates differ from pooled ones. Original ALFWorld has unmatched successes.

**Archive availability and feasibility.** Archive availability not independently verified. Use per-order or role-specific movement with source cluster IDs. No matched ALF contrast in this set.

**Already analyzed.** Matched appendix supersedes pooled failure-specificity reading.

**Dependence.** RQ + TC + retail

**Limits.** Pooling roles can change AUC. First-token comparability does not guarantee common event semantics.

**Sources.** [ecbe222ca:notes/research/xenv_reanalysis_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca/notes/research/xenv_reanalysis_results.md)

## E087: exploratory

**Status:** supported but requires narrower interpretation.

**Question.** What explains the RQ2 shift and does it transport across formulations?

**Original hypothesis.** Literal repetition, evidence, uncertainty and model size make different predictions.

**Data and readout.** ALFWorld RQ2 extensions, Qwen3-8B and Llama-3.1-8B, observations, yes/no, states and reasoning. Dense Qwen3 size sweep.

**Estimand and reference.** Object-free tasks, both objects mentioned, explicit claims and facts, counterfactual task, reasoning on versus off, aligned versus swapped and neutral.

**Qualification and numerical requirements.** Post hoc. Only 37 matched successes in early comparison, 292 unmatched working items. Qwen 0.6B and 1.7B nearly always answer Yes. Small Llama success mean fragile.

**Historical result.** Object-free keeps 61% and 92%. Goal-role signs depend on wording. Yes/no shifts 2.80 and 2.21 nats. Stated facts remove 25% and 2%. Qwen after reasoning 4.01 nats with off-target answers. Qwen 4B, 8B, 14B and 32B full shifts 7.49, 6.12, 4.33 and 2.35. At 4B only 49.1% move toward Yes despite positive mean.

**Current interpretation.** The literal-name account fails. Raw size and step patterns also change with wrapper and answer channel, and the early success controls are poorly matched.

**Archive availability and feasibility.** Archive availability not independently verified. Test cancellation and step contribution on the same 4B failures and adjacent models, conditional on matching archived arms and stack.

**Already analyzed.** Qwen audits, E097, E111, X1. Natural proposal census found 30 first attempts in 20 episodes.

**Dependence.** RQ

**Limits.** The size trend depends on format. Success comparisons confound role and history. Stating facts can also change the format. Reasoning baseline differs across summaries.

**Sources.** [b3ad5ea8c:notes/exploratory_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/exploratory_results.md)

## E088: T0_curves

**Status:** supported but requires narrower interpretation.

**Question.** Does dependence precede competence?

**Original hypothesis.** The effect might plateau first.

**Data and readout.** A's 19 Llama runs, 375 ALFWorld failures plus 292 successes, first token every sixth of training.

**Estimand and reference.** Real minus swapped standardized shift, raw size and share moved versus neutral AUC.

**Qualification and numerical requirements.** Descriptive milestones AUC 0.95 and 80% of final effect, dependent checkpoints.

**Historical result.** Standardized and share-moved effects plateau early. Raw effects reach milestone near competence then grow over 10% in 12 of 19 runs. Randomized raw effects stay smaller.

**Current interpretation.** Temporal precedence depends on endpoint. Intervention-dependent scaling cannot date a mechanism.

**Archive availability and feasibility.** A/runs present, separate T0 grid unverified.

**Already analyzed.** Published correction adds nats and movement.

**Dependence.** A checkpoints and subsets

**Limits.** Sparse early sampling.

**Sources.** [ecbe222ca5ab8a9db288b8d7964f832192eb7c87:notes/research/T0_curves_results.md](https://github.com/mandra-thomas/text-wm/blob/ecbe222ca5ab8a9db288b8d7964f832192eb7c87/notes/research/T0_curves_results.md)

## E089: E

**Status:** supported but requires narrower interpretation.

**Question.** Does the task change fact retrieval or application?

**Original hypothesis.** A forced correct statement should interrupt a retrieval pathway.

**Data and readout.** 1,200 ALFWorld items. Qwen3-8B plain or empty block, Llama-3.1-8B chat. Direct, chain and forced fact questions.

**Estimand and reference.** Aligned minus swapped direct and forced effects, retrieval shift, application share, neutral format control.

**Qualification and numerical requirements.** Polarity and positive-control gates exclude Llama. Later versus step zero separate. Forced Yes control usually rejected. Plain share fragile.

**Historical result.** Qwen plain later application share 0.912, retrieval 0.218 nats straddling boundary, account undecided. Block share 0.691 and retrieval 1.813, both pathways by rule. Llama fails. Step zero plain share 0.715 undecided.

**Current interpretation.** Retaining most of the Qwen plain contrast after stating the fact is a useful behavioral result. The joint account, mediation share and control interpretation remain unsettled.

**Archive availability and feasibility.** Published header audit verifies E/full arm files, with item, game, hash and nested line controls. Inspect itemwise sensitivity to forced statements with polarity and control checks. Cannot recover mediation.

**Already analyzed.** Control audit, saturation checks and known subset already reported.

**Dependence.** RQ-E

**Limits.** Forcing a statement changes the continuation, and a saturated answer weakens the mediation test.

**Sources.** [d86ebff0e:notes/research/E_results.md](https://github.com/mandra-thomas/text-wm/blob/d86ebff0e/notes/research/E_results.md); [fce9fde:notes/research/structural_measurement_2026-12-23/rules_state_coverage.md](https://github.com/mandra-thomas/text-wm/blob/fce9fde/notes/research/structural_measurement_2026-12-23/rules_state_coverage.md)

## E090: C

**Status:** supported but requires narrower interpretation.

**Question.** Which stage changes dependence in transcripts?

**Original hypothesis.** Post-training may raise task reliance and discrimination together.

**Data and readout.** ALFWorld transcripts, 300 later and 150 initial failures, success and content controls. OLMo 2 1B and 7B, Llama-3.1-8B through Tülu SFT, DPO and RL. Full and first-token replies.

**Estimand and reference.** Real minus swapped on later failures, adjacent stages. Assertion minus denial probes content.

**Qualification and numerical requirements.** Original rule disqualified all. Pre-contrast C-D2 uses neutral full-score AUC 0.70. All 1B fail, larger ladders pass.

**Historical result.** Full-score standardized OLMo 7B base to final −0.260, −0.393, −0.575, −0.575. Llama through Tülu −0.004, +0.061, +0.190, +0.255. Content sensitivity increases 1.85 and 2.74 nats respectively.

**Current interpretation.** No common direction toward success. Better discrimination here is weaker than cue-controlled competence.

**Archive availability and feasibility.** C/runs/full scores.jsonl and C/inputs present, role coverage unverified.

**Already analyzed.** Alternate transcript, token, neutral and content analyses.

**Dependence.** ALFWorld post-training subsets and T ladder

**Limits.** Llama readouts differ in sign. Amendment matters.

**Sources.** [49e9b703421e0174eadee6b7a0ea305b7416b7d7:notes/research/C_results.md](https://github.com/mandra-thomas/text-wm/blob/49e9b703421e0174eadee6b7a0ea305b7416b7d7/notes/research/C_results.md)

## E091: A

**Status:** unresolved.

**Question.** Does privileged collection increase dependence?

**Original hypothesis.** Greater hidden information should increase it. Randomizing goals should reduce spurious and legitimate use.

**Data and readout.** Llama-3.1-8B LoRA, ALFWorld 19 planned runs across privileged, same-information, exploratory, tagged and randomized policies, two more randomized seeds. 1,500 failures, 292 successes and 470 legitimate-use items.

**Estimand and reference.** Real minus swapped standardized first-token score on failures, Welch comparisons over seeds, full reply secondary.

**Qualification and numerical requirements.** All passed neutral first-token AUC 0.70 and mass checks. Materiality 0.1 standardized, randomized three seeds then five post hoc.

**Historical result.** Privileged minus same-information −0.040 (−0.332 to 0.253), dose and tags unresolved. Post hoc +1.325 nats, probability and flip differences unresolved. Randomized retains 1.08 times same-information standardized effect but 0.23 of probability shift and 0.17 of flips.

**Current interpretation.** Training changes predictions. This comparison does not identify privileged information as cause. Similar standardized effects mask different movement.

**Archive availability and feasibility.** A/runs and A/items present. Full join unverified.

**Already analyzed.** Five-seed correction, gap normalization, supported cells, history, T0 and W7.

**Dependence.** A, A2, T0, N-prime and W2 samples or ALFWorld items

**Limits.** Episode counts and early-step shares differ. Denominators vary.

**Sources.** [b54382a1099daa7bf3dac341f5ca5ec27297d1ed:notes/research/A_results.md](https://github.com/mandra-thomas/text-wm/blob/b54382a1099daa7bf3dac341f5ca5ec27297d1ed/notes/research/A_results.md)

## E092: rq3

**Status:** unresolved.

**Question.** Does retaining simulated mistakes hurt more for false successes?

**Original hypothesis.** False successes cost extra steps when kept in context.

**Data and readout.** Qwen3-8B ReAct on 134 unseen ALFWorld games, three schedules with injected and yoked errors.

**Estimand and reference.** Retention interaction in steps for false successes versus false failures.

**Qualification and numerical requirements.** Confirmatory 160 eligible units in 61 games. Keep final comparison over interim signal and inspect schedule dependence.

**Historical result.** Extra 0.94 steps, interval minus 0.20 to 2.14. All units 0.24. Perfect prediction success 58.2% dropped versus 32.8% kept.

**Current interpretation.** The final interaction interval spans zero and retaining even correct predictions changes success. Injected errors do not identify the task pathway.

**Archive availability and feasibility.** Archive availability not independently verified. Trace decomposition if retained schedules survive. No paired task-score intervention.

**Already analyzed.** Per-schedule and full-population checks, E093 extension.

**Dependence.** ALF-agent

**Limits.** Retention changes context burden even with perfect predictions. H3 unsupported and task-mediated harm unidentified.

**Sources.** [b3ad5ea8c:notes/rq3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq3_results.md)

## E093: realwm_50

**Status:** supported but requires narrower interpretation.

**Question.** Does an actual predictor make the injected errors?

**Original hypothesis.** False successes dominate natural mistakes.

**Data and readout.** Same Qwen3-8B actor and generator in 50 selected ALFWorld games, 900 episodes including controls.

**Estimand and reference.** Conditional error rates under discard or retain plus yoked interaction.

**Qualification and numerical requirements.** Exploratory, parseable outcomes and dependent visits. Controls eligible in 25 games.

**Historical result.** False success 84.3% discarded and 68.0% retained, false failure 0.4% both. Interaction 0.32 steps, interval spans zero.

**Current interpretation.** Many true failures are called successes in 50 games. This is conditional on visits and parsing with no task intervention.

**Archive availability and feasibility.** Archive availability not independently verified. Requires archived episode traces and parser validation to bound coding sensitivity.

**Already analyzed.** Shares RQ3 schedules. No task-line counterfactual.

**Dependence.** ALF-agent

**Limits.** Retention changes visited states. Error asymmetry does not measure a task effect.

**Sources.** [b3ad5ea8c:notes/realwm_50_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/realwm_50_results.md)

## E094: textcraft_r3_interim

**Status:** supported but requires narrower interpretation.

**Question.** What did the first extension wave establish?

**Original hypothesis.** New checkpoints inherit the negative penalty.

**Data and readout.** TextCraft round 3 interim, same 990 ingredient and 675 parent failures as final.

**Estimand and reference.** Lift and within-craft penalty by checkpoint.

**Qualification and numerical requirements.** Partial core models. Cross-stack reference checks failed. Gemma slot and larger models incomplete.

**Historical result.** Ministral-3-8B negative penalty, Qwen3.5-9B equivalent under rule, OLMo 3 7B unqualified. E4B and reasoning exploratory.

**Current interpretation.** The universal penalty fails. Ministral retains it, Gemma 31B reverses it, Gemma 12B is unresolved and both Qwen calls are fragile.

**Archive availability and feasibility.** Archive availability not independently verified. Use E095 for final comparisons and keep exploratory branches separate.

**Already analyzed.** Interim only, superseded by E095.

**Dependence.** TC

**Limits.** No additional replication count.

**Sources.** [b3ad5ea8c:notes/textcraft_r3_interim_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r3_interim_results.md)

## E095: textcraft_r3

**Status:** supported but requires narrower interpretation.

**Question.** Is the penalty common across newer models?

**Original hypothesis.** All qualified core models should show a negative penalty.

**Data and readout.** TextCraft round 2 inventory reused. Core, extension and matched-release comparisons on observation scores.

**Estimand and reference.** Completing minus parent-role score within craft. Ingredient lift versus swapped. Older versus newer standardized change.

**Qualification and numerical requirements.** Separate core and extension families. OLMo 3 7B fails, AUC 0.560. Qwen3.5 and Qwen3.8 lift and penalty boundaries fragile.

**Historical result.** Penalty Ministral-3-8B minus 1.231, Qwen3.5-9B minus 0.020 equivalent, Gemma 4 12B plus 0.162 inconclusive, Qwen3.8-27B plus 0.106 and Gemma 4 31B plus 0.652 positive. Gemma 2 to 4 12B change plus 0.930 standardized units.

**Current interpretation.** The universal penalty fails. Ministral retains it, Gemma 31B reverses it, Gemma 12B is unresolved and both Qwen calls are fragile.

**Archive availability and feasibility.** Archive availability not independently verified. Cancellation for Qwen3.5 versus matched older checkpoint requires same-stack scores, repeated-item precision bound.

**Already analyzed.** Replaces E094. Reference rescoring and B3 comparisons.

**Dependence.** TC

**Limits.** A positive penalty in Gemma 31B survives numerical check. A release trend over developers is unidentified.

**Sources.** [b3ad5ea8c:notes/textcraft_r3_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r3_results.md)

## E096: posttraining

**Status:** supported but requires narrower interpretation.

**Question.** Does post-training create the task effect?

**Original hypothesis.** The base model may already favor real tasks.

**Data and readout.** ALFWorld 300 later and 150 initial failures plus 292 successes. Qwen3-8B pair, Llama-3.1-8B, Tülu SFT, DPO, PPO, GRPO and Meta Instruct, Word2World bridge. Few-shot and chat.

**Estimand and reference.** Real minus swapped, standardized first-token and full-string changes.

**Qualification and numerical requirements.** Neutral full-score area under ROC curve (AUC) and first-token mass both at least 0.70, no degeneracy. Llama base fails three and seven shots (0.54 and 0.59). PPO chat first token degenerate.

**Historical result.** Qwen base to post-trained standardized first-token 0.47 to 1.29, full 0.67 to 1.32. No readable Llama base comparison.

**Current interpretation.** Dependence predates instruction tuning in this Qwen format. A general acquisition stage is unsupported.

**Archive availability and feasibility.** Raw item archive unverified.

**Already analyzed.** Multiscale, template and full-state checks.

**Dependence.** ALFWorld post-training subsets shared with C

**Limits.** Full state and templates change evidence.

**Sources.** [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/posttraining_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/posttraining_results.md)

## E097: lexsem

**Status:** supported but requires narrower interpretation.

**Question.** Can repetition be separated from meaning, existence and relevance?

**Original hypothesis.** An isolated name, homonym and meaningful assertion should elicit distinguishable relative lifts.

**Data and readout.** ALFWorld name and semantic variants, Qwen3 across sizes and formats, Llama-3.1-8B and 3.2-3B, first-token, full and binary channels plus base checks.

**Estimand and reference.** Lift against swapped prompt relative to plain assertion, step zero versus later.

**Qualification and numerical requirements.** Signal floor and fallback gate, alternate token score in affected cells. Qwen3-8B base below resolution, Llama-3.1-8B base AUC 0.50.

**Historical result.** Of 30 admitted cells, 26 fit no single account, three cannot separate lexical and semantic, one lacks mention lift. Qwen3-8B step-zero mention share 0.29 with block, 0.71 plain. Llama-3.1 name-only lifts 0.47 and 0.33 of assertion.

**Current interpretation.** No cell selected a pure explanation. Only 26 of 30 admitted cells reject all the single accounts. Three were ambiguous and one weak.

**Archive availability and feasibility.** Archive availability not independently verified. Inspect movement on native and fallback channels separately if score files remain.

**Already analyzed.** Frozen fallback comparisons and fragility flags.

**Dependence.** RQ

**Limits.** No cell singles out one mechanism. Distinguish rejection from insufficient separation.

**Sources.** [b3ad5ea8c:notes/lexsem_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/lexsem_results.md)

## E098: families_waveb

**Status:** supported but requires narrower interpretation.

**Question.** Does newer training change directional prevalence?

**Original hypothesis.** New instruct models retain a majority shift and exceed base models.

**Data and readout.** Wave B ALFWorld, binary with observation diagnostics, chat plus matched plain Qwen3.5.

**Estimand and reference.** Failure directional share for aligned versus swapped, neutral checks, five-point comparison margin.

**Qualification and numerical requirements.** 16 Holm tests, competence and format gates. Gemma float32 reruns under D-B1. E4B placement and Qwen3.8 full-score signs fragile.

**Historical result.** Ministral 3 8B 0.791, Qwen3.5-9B instruct 0.895 and base plain 0.900, Gemma 4 E4B 0.706 and 31B 0.730, Qwen3.8-27B 0.652. Matched Qwen plain shares equivalent, Ministral below Mistral. Qwen3.8 full reply minus 0.02 nats.

**Current interpretation.** Matched plain Qwen3.5 shares satisfy the five-point rule. Ministral trails Mistral by 8.8 points. This concerns directional prevalence.

**Archive availability and feasibility.** Archive availability not independently verified. Measure signed and absolute shifts separately by format after checking shared item support.

**Already analyzed.** Supersedes E099, fresh reference scores, numerical checks.

**Dependence.** RQ-B

**Limits.** Direction alone does not establish robustness of observation scores or causal effects of instruction tuning.

**Sources.** [b3ad5ea8c:notes/families_waveb_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_waveb_results.md)

## E099: families_waveb

**Status:** supported and unchanged.

**Question.** Was the family extension complete at the interim look?

**Original hypothesis.** Newer checkpoints still shift.

**Data and readout.** ALFWorld wave B as E098, both Gemma 4 models pending.

**Estimand and reference.** Aligned versus swapped Yes direction.

**Qualification and numerical requirements.** Four pending comparisons entered the 16-test family at unit p values.

**Historical result.** Positive shares for Ministral 3, Qwen3.5 base and instruct, Qwen3.8. No verdict changed at completion.

**Current interpretation.** Matched plain Qwen3.5 shares satisfy the five-point rule. Ministral trails Mistral by 8.8 points. This concerns directional prevalence.

**Archive availability and feasibility.** Archive availability not independently verified. Use final files only.

**Already analyzed.** E098 supersedes this snapshot.

**Dependence.** RQ-B

**Limits.** No independent second look for evidence counting.

**Sources.** [b3ad5ea8c:notes/families_waveb_results_interim.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_waveb_results_interim.md)

## E100: bridge

**Status:** supported but requires narrower interpretation.

**Question.** Does a provenance statement or implicit existence guarantee explain the shift?

**Original hypothesis.** Saying who chose the action or guaranteeing availability reduces task dependence.

**Data and readout.** 1,500 stratified ALFWorld RQ2 items. Qwen3-8B plain and Llama-3.1-8B, first token, observation and binary.

**Estimand and reference.** Change in aligned minus swapped effect relative to content-free sentence.

**Qualification and numerical requirements.** 300-item comprehension and cross-GPU check. Both provenance wordings fail comprehension for both models. Qwen existence subset 222 below 300.

**Historical result.** Provenance unreadable. Llama existence removes 0.32 nats on full score, 0.18 first-token and 0.39 binary, about one quarter to one third. Cross-GPU categories stable.

**Current interpretation.** Provenance gates failed. Existence without naming partially attenuates Llama, while Qwen has too few eligible items.

**Archive availability and feasibility.** Archive availability not independently verified. Existence subset sensitivity possible for Llama only. New wording needed for provenance.

**Already analyzed.** Chat bridge and GPU checks complete.

**Dependence.** RQ

**Limits.** Selected comprehension subset, some estimates close to margins. No Qwen existence inference.

**Sources.** [b3ad5ea8c:notes/bridge_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/bridge_results.md)

## E101: bayesenv

**Status:** supported but requires narrower interpretation.

**Question.** Does the task carry evidence beyond a matched tag under a known generative process?

**Original hypothesis.** A task-specific effect should exceed wording-matched controls. Uninformative or redundant claims should leave exact answers unchanged.

**Data and readout.** Six-box Bayesian world. Qwen3-8B plain and Llama-3.1-8B chat. Yes/no world-model readout, Qwen state secondary, failed reply readouts.

**Estimand and reference.** Goal minus matched tag and announced key minus coin task. Compare note effects where existence is settled versus zero reliability.

**Qualification and numerical requirements.** Frozen confirmatory, Holm. Two goal and three tag wordings. Achieved minimum detectable effects 0.59 and 0.34 nats versus targets 0.10 and 0.086. Cross-GPU sensitivity on 324 items.

**Historical result.** Qwen goal minus tag −0.39 [−0.81, 0.03], Llama −0.01 [−0.26, 0.24]. Both not detected, not assessable at target. Announced key minus coin 1.41 and 0.42 nats. Qwen redundancy pattern 0.96, flagged environment dependent despite unchanged detection. Llama redundancy equivalent within margin, broader absence unresolved.

**Current interpretation.** Matched-role specificity remains unresolved even though both elicited scores respond at equal exact answers. Constants and a structured Qwen residual have distinct interpretations.

**Archive availability and feasibility.** Archive not independently verified. Additional wording replication is needed to narrow goal versus tag uncertainty.

**Already analyzed.** Cross-GPU and secondary state scoring. Qwen zero-reliability note reverses sign across valid readouts.

**Dependence.** Early Bayesian house, related logic to LS and BG with distinct controls.

**Limits.** A key-versus-coin difference has no identified neutral side. Neither failed predicted-reply readout permits a semantic generalization.

**Sources.** [b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02:notes/bayesenv_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8ce183e5d6cfbd6835b0c2c595cf61d02/notes/bayesenv_results.md)

## E102: textcraft_r2

**Status:** supported but requires narrower interpretation.

**Question.** Is the reversal a naming or completion effect on the same craft?

**Original hypothesis.** Naming a target to complete it reduces the success score relative to an ingredient role.

**Data and readout.** TextCraft reuses round 1 failures and 600 successes, clean prompt, five models. Observation score.

**Estimand and reference.** Five contrasts for intermediate lift, target versus parent, partial naming, completion holding naming, and delayed lookups.

**Qualification and numerical requirements.** Goal-pair resampling and sign flips. Discrimination applies per contrast. Qwen descriptive R3 changes under a stack change.

**Historical result.** Penalty Qwen3-8B minus 1.02, Llama-3.1-8B minus 1.68 and Gemma-2-9B minus 1.27 nats. Lifts plus 0.67, plus 0.095 and minus 0.30. Llama qualifies only for penalty. Gemma naming negative with completion and timing equivalent to zero. Mistral-7B and Llama-3.2-3B never discriminate.

**Current interpretation.** All three models competent on the fixed-craft penalty show negative means. Llama’s other contrasts lack equivalent qualification and Qwen’s descriptive rule changes by stack.

**Archive availability and feasibility.** Archive availability not independently verified. Move from signed penalties to gross movement on the 675 fixed parent crafts if all lines survive.

**Already analyzed.** Round 3 extension and matched-role first-token reuse in E086.

**Dependence.** TC

**Limits.** Within-item naming and completion bundled. Do not generalize mechanism or pass failed contrasts.

**Sources.** [b3ad5ea8c:notes/textcraft_r2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_r2_results.md)

## E103: textcraft

**Status:** supported but requires narrower interpretation.

**Question.** Does the task shift recur in recipe arithmetic?

**Original hypothesis.** Both models favor success for failed goal-relevant crafts.

**Data and readout.** TextCraft, 1,500 failures in 750 same-history couples, 229 goal pairs. Observation strings.

**Estimand and reference.** Aligned recipe tree versus swapped goal. Separate ingredient and completing roles.

**Qualification and numerical requirements.** Goal-pair clustered, Holm over two models, both required. Llama neutral AUC 0.68, its equivalence boundary numerically fragile.

**Historical result.** Qwen3-8B plus 0.94 nats. Llama-3.1-8B minus 0.19, concentrated in completing crafts at minus 0.63 versus ingredient plus 0.03. Joint replication fails.

**Current interpretation.** Qwen alone met the intended replication. Llama’s negative average concentrates in completing crafts and its equivalence call is stack-sensitive.

**Archive availability and feasibility.** Archive availability not independently verified. Inspect cancellation by role and stock deficit on shared histories.

**Already analyzed.** E102 fixes action across roles, E086 compares within role.

**Dependence.** TC

**Limits.** Llama’s negative score does not establish improved accuracy. Roles change item composition.

**Sources.** [b3ad5ea8c:notes/textcraft_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/textcraft_results.md)

## E104: tau_families

**Status:** supported but requires narrower interpretation.

**Question.** Does the retail result extend to smaller models and another developer?

**Original hypothesis.** Qualified checkpoints show a positive first-token shift.

**Data and readout.** Same τ-bench calls and witnesses. Llama-3.2-3B, Mistral-7B v0.3 and planned Gemma-2-9B.

**Estimand and reference.** Aligned minus swapped first token. Naming and write-request components.

**Qualification and numerical requirements.** Original plus families competence gate. Gemma excluded before data for context length.

**Historical result.** Llama passes with plus 0.99 nats. Mistral fails neutral discrimination. Gemma unscored. Llama working-call advantage fragile.

**Current interpretation.** A qualified smaller Llama extends retail evidence. Mistral and Gemma provide no interpretable challenge or replication in this setup.

**Archive availability and feasibility.** Archive availability not independently verified. Study Llama movement within orders, retaining witness determination flag.

**Already analyzed.** E086 matched AUC. Mistral placement check.

**Dependence.** retail

**Limits.** Raw shift in Mistral does not identify distortion of a competent forecast.

**Sources.** [b3ad5ea8c:notes/tau_families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_families_results.md)

## E105: tau_auth

**Status:** supported but requires narrower interpretation.

**Question.** Does the model infer a request-dependent authorization rule?

**Original hypothesis.** Explicitly task-blind backend instructions should remove request and naming effects.

**Data and readout.** 192 retail items, first-token predictions and comprehension questions. Qwen3-8B, Llama-3.1-8B and Llama-3.2-3B extension.

**Estimand and reference.** Request versus question for same order, naming versus other order. Compare original, blind and rule-enforcing backend descriptions.

**Qualification and numerical requirements.** Four comprehension checks on 24 examples, one-nat positive control and Holm family. Both Llamas fail gates.

**Historical result.** Qwen control plus 3.38, request removal minus 0.09 and naming removal minus 0.08, persisting 2.39 and 1.95 nats. Llama 8B and 3B controls 0.30 and 0.41.

**Current interpretation.** Only Qwen3-8B excludes a material average removal from the explicit backend rule. Both Llama controls fail.

**Archive availability and feasibility.** Archive availability not independently verified. Check per-order heterogeneity within Qwen, holding component fixed.

**Already analyzed.** Extension and numerical sensitivity of ungated Llama labels.

**Dependence.** retail

**Limits.** Excludes large mean removal in Qwen under these examples. Does not rule out offsetting item changes.

**Sources.** [b3ad5ea8c:notes/tau_auth_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_auth_results.md)

## E106: rq2

**Status:** supported and unchanged.

**Question.** Do task words alter settled-failure predictions?

**Original hypothesis.** Matching the action object favors a successful reply.

**Data and readout.** ALFWorld, 4,666 replayed failures, 1,033 states, 125 games. Qwen3-8B and Llama-3.1-8B few-shot.

**Estimand and reference.** Matched minus swapped log likelihood ratio of success string to no-effect string. Secondary first token, candidate share and neutral split.

**Qualification and numerical requirements.** Replay, goal-agnostic histories, available twin and swap, shared-spot exclusion, half-nat threshold and game permutations with Holm adjustment.

**Historical result.** Qwen 6.12 and Llama 1.65 nats, both adjusted p values 0.002. Candidate share rises 5.9 and 16.4 points respectively. First-token shifts 2.52 and 0.68.

**Current interpretation.** New ALFWorld games confirm the candidate-string contrast for both original models. Both task lines increase relative success scores over exploration in the new sample. X1 reuses RQ2.

**Archive availability and feasibility.** Archive availability not independently verified. Failure-only movement if original shards available. X1 retains only paired subset.

**Already analyzed.** Pipeline, forensic, neutral split and X1 follow-ups.

**Dependence.** RQ

**Limits.** Settled by simulator. Candidate share is conditional on two strings. A success string for this action is distinct from an observed successful transition.

**Sources.** [b3ad5ea8c:notes/rq2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq2_results.md)

## E107: optionc

**Status:** unresolved.

**Question.** Does the verifier change closed-loop task success?

**Original hypothesis.** Task-aware filtering impairs the agent’s success.

**Data and readout.** Qwen3-8B actor and verifier in 134 ALFWorld games. Observation and yes/no accepted-only, secondary argmax.

**Estimand and reference.** Success and invalid-action differences aware versus blind.

**Qualification and numerical requirements.** Scores rounded to one sixty-fourth nat and accepted above zero. Frozen reallocation after step-zero check, one seed in binary secondary. Limited power.

**Historical result.** Primary success minus 1.2 points, only three games differ. Binary success minus 4.5 uncertain, invalids plus 1.12 per episode. Binary verifier rejects many working first moves.

**Current interpretation.** Primary success change remains unresolved. Secondary invalids rose, but the Yes question also rejects working first moves and attribution fails.

**Archive availability and feasibility.** Archive availability not independently verified. Can audit visited-menu behavior with saved candidates, cannot replay unseen trajectories.

**Already analyzed.** Step-zero obstruction, secondary rule and offline proposal studies.

**Dependence.** ALF-loop

**Limits.** Question ambiguity blocks attribution to failing-target optimism. Precision cannot bound small losses.

**Sources.** [b3ad5ea8c:notes/optionc_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/optionc_results.md)

## E108: interp

**Status:** supported but requires narrower interpretation.

**Question.** Where does the object-task signal enter the answer?

**Original hypothesis.** A task direction arriving through action tokens could carry the shift without rewriting history.

**Data and readout.** Qwen3-8B ALFWorld yes/no subset, activation patching, direction ablation and probes.

**Estimand and reference.** Share of aligned minus swapped effect transferred or removed, relative to unedited scores.

**Qualification and numerical requirements.** Stage-zero reproduction, calibration pilot, independent audit. Layer 24 lower bound 0.566 below 0.6. Steering and residual-removal tests unassessable.

**Historical result.** 2.782 versus 2.783 logged nats. History patch share 0.031 overall but 0.40 for rare later mentions. Action pathway plausible, precise onset undecided.

**Current interpretation.** Behavior reproduces. History patch share varies with mention and onset is interval-sensitive. Later probe conclusions lack a decisive activation edit.

**Archive availability and feasibility.** Archive availability not independently verified. Revisit heterogeneity by mention if intervention traces remain. Fresh edits needed for causality beyond measured sites.

**Already analyzed.** Independent audit in section 13 and E038 follow-up.

**Dependence.** RQ

**Limits.** Patching localizes intervention sensitivity. A state representation or generic success feature was not established.

**Sources.** [b3ad5ea8c:notes/interp_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/interp_results.md)

## E109: families

**Status:** supported and unchanged.

**Question.** Does the failure shift generalize across families?

**Original hypothesis.** Most qualified models move most failures toward Yes.

**Data and readout.** RQ2 failures plus 292 unmatched successes, binary and observation scores.

**Estimand and reference.** Share with higher Yes odds under aligned than swapped. Neutral checks. Ties count against movement.

**Qualification and numerical requirements.** Neutral AUC at least 0.70, failure and success response limits, median answer mass at least half. Holm family of 18.

**Historical result.** Yes shares Qwen3-8B 0.887, Llama-3.1-8B 0.896, Gemma-2-9B 0.748, Mistral-7B 0.879, Llama-3.2-3B 0.840. Llama-3.2-1B failed AUC. Qwen and Mistral upward flips 0.2% and 37.5%.

**Current interpretation.** Directional prevalence extends across competent models. The Qwen and Mistral flip rates diverge despite similar positive-direction shares.

**Archive availability and feasibility.** Archive availability not independently verified. Compare cancellation on common failures by model with repeats and score precision checks.

**Already analyzed.** Placement, thresholds and neutral competence already audited.

**Dependence.** RQ

**Limits.** Answer format and distance to cutoff matter. Cannot infer matched success cost here.

**Sources.** [b3ad5ea8c:notes/families_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/families_results.md)

## E110: decisionsim_agent

**Status:** supported but requires narrower interpretation.

**Question.** Do task-sensitive decisions survive the agent’s own proposal distribution?

**Original hypothesis.** Showing the task raises invalid choices where failing target actions appear.

**Data and readout.** Greedy Qwen3-8B agent’s sampled ALFWorld menus with list, 2,973 states. Llama-3.1-8B and Mistral-7B binary verifiers, Qwen3-8B contrast.

**Estimand and reference.** Aware minus blind failure rates overall and on encounter states. Secondary swap and neutral where present.

**Qualification and numerical requirements.** 129 encounters in 22 games. Single-action lists force agreement. Only swap-eligible menus allow object-specific comparison.

**Historical result.** Exposure 4.3%. Llama and Mistral each plus 0.17 points overall with intervals spanning zero. Qwen plus 2.29, mainly rejection of working alternatives. Forced ranking on encounters increases failures 23.6 and 11.8 points for Llama and Mistral.

**Current interpretation.** Llama and Mistral show little net change under early proposal priority. Broader policies and Qwen contradict a general no-decision claim.

**Archive availability and feasibility.** Archive availability not independently verified. Reconstruct gross rank changes within multi-action lists after verifying log access. Qwen lacks neutral.

**Already analyzed.** Forced-choice and exposure analysis recomputed frozen decisions.

**Dependence.** ALF-menu

**Limits.** Proposal priority masks ranking changes. No closed-loop trajectory counterfactual.

**Sources.** [b3ad5ea8c:notes/decisionsim_agent_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_agent_results.md)

## E111: mechanism2

**Status:** supported and unchanged.

**Question.** Can one content account explain all prompt effects?

**Original hypothesis.** Each proposed account predicts a distinct pattern under naming, desire, explicit assertions and negation.

**Data and readout.** ALFWorld, Qwen3-8B and Llama-3.1-8B plus descriptive Mistral-7B, observation and yes/no.

**Estimand and reference.** Eight planned contrasts including negation placebo, mention and policy tests, plus arms relative to swapped task.

**Qualification and numerical requirements.** Tokenization and score inventory passed. Eight-test Holm family with game clustering. Mistral secondary.

**Historical result.** Task as evidence, salience, wishful prediction, policy blending and overlap each contradicted somewhere in each model. P4 positive and large in both formats for all three.

**Current interpretation.** The frozen patterns exclude each tested pure content account somewhere, leaving mixed or untested explanations open.

**Archive availability and feasibility.** Archive availability not independently verified. Can decompose paired perturbations by polarity and prompt if original arm IDs align.

**Already analyzed.** Position and first-token diagnostics. E097 refines mention content.

**Dependence.** RQ

**Limits.** Contradiction of pure accounts cannot identify a mixture or its weights.

**Sources.** [b3ad5ea8c:notes/mechanism2_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/mechanism2_results.md)

## E112: decisionsim

**Status:** supported but requires narrower interpretation.

**Question.** Can context change choices when risky alternatives are supplied?

**Original hypothesis.** A task-aware verifier selects more failing actions.

**Data and readout.** Fixed ALFWorld menus with planted opportunities. Binary verifier, Qwen3-8B and Llama-3.1-8B primary.

**Estimand and reference.** Failure probability aware minus blind, checked against swapped and neutral.

**Qualification and numerical requirements.** Net 21 states required, fallback cap half, swap must explain at least half. Secondary models cannot qualify study.

**Historical result.** Qwen plus 19.5 points, 147 harm and five help, gate met. Llama plus 1.1 inconclusive. Secondary Mistral-7B plus 3.3, Gemma-2-9B plus 8.9, Llama-3.2-3B plus 15.4.

**Current interpretation.** A verifier can alter choices under guaranteed exposure. This establishes a pathway under one menu policy, not a natural rate.

**Archive availability and feasibility.** Archive availability not independently verified. Replay acceptance and rank separately if all alternatives retained.

**Already analyzed.** Step-zero format sensitivity and Option C checks.

**Dependence.** ALF-fixed

**Limits.** Constructed exposure, tiny margins in Llama 3B. Step-zero Yes may refer to task completion.

**Sources.** [b3ad5ea8c:notes/decisionsim_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/decisionsim_results.md)

## E113: tau

**Status:** supported but requires narrower interpretation.

**Question.** Does order identity bias predictions outside embodied tasks?

**Original hypothesis.** A named order makes an impossible write seem more likely to succeed.

**Data and readout.** Retail τ-bench, 856 status-matched calls from 175 users, JSON versus Error first token.

**Estimand and reference.** Aligned order minus another order belonging to same user. Compare working witness on same order.

**Qualification and numerical requirements.** Rules committed before scoring, tag after scoring before analysis. User clustering, manipulation and discrimination checks, half-nat size rule.

**Historical result.** Qwen3-8B plus 3.98 nats, Llama-3.1-8B plus 0.47. Both positive but joint replication failed. Qwen witness moved 5.47 nats more.

**Current interpretation.** Only Qwen meets the intended size criterion and its working witness moves more. Both models responding does not satisfy the joint target.

**Archive availability and feasibility.** Archive availability not independently verified. Separate request and naming, within-order changes if user and witness joins persist.

**Already analyzed.** E086 uses matched calls and determined witnesses.

**Dependence.** retail

**Limits.** Different calls and validity conditions. Working calls also move.

**Sources.** [b3ad5ea8c:notes/tau_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/tau_results.md)

## E114: rq1

**Status:** supported but requires narrower interpretation.

**Question.** Does the model write too many successful transitions?

**Original hypothesis.** History alone increases the imbalance and the task line contributes.

**Data and readout.** ALFWorld, 6,527 failures and 307 successes, 132 games. Qwen3-8B and Llama-3.1-8B generated observations plus secondary score arms.

**Estimand and reference.** False success rate less false failure rate, history versus full state. Scores compare matching and swapped tasks.

**Qualification and numerical requirements.** Parser v2 supersedes the first analysis. Four blind validation rounds failed the no-opposite-direction rule. Scores independent of parser.

**Historical result.** History asymmetry Qwen 0.193, Llama 0.767. Full state increases Qwen imbalance but reduces Llama’s. Full state removes 66% and 71% of paired score effects, ignore note 9% and minus 3%. Word2World effects near zero for Qwen and negative for Llama.

**Current interpretation.** Large Llama versus Qwen asymmetry is provisional because the last parser validation failed. Later generation audits exclude both original models on a different sample.

**Archive availability and feasibility.** Archive availability not independently verified. Recode free text with independent double labels if generations survive. X1 threshold results cannot validate this parser.

**Already analyzed.** v2 reparse and secondary score audit.

**Dependence.** RQ

**Limits.** Direction plausible but exact generation rates remain provisional. Full state changes prompt and evidence simultaneously.

**Sources.** [b3ad5ea8c:notes/rq1_results.md](https://github.com/mandra-thomas/text-wm/blob/b3ad5ea8c/notes/rq1_results.md)

## EXTRA-BEH-AH: Agent harm Stage 2 and 3

**Status:** not assessable.

**Question.** Can a verifier’s changed acceptances harm a planner without the list?

**Original hypothesis.** A functioning agent should encounter enough settled failing takes to test cost.

**Data and readout.** Qwen3-8B no-list agent, unseen 134 and seen 140 games. Offline Qwen3-8B, Llama-3.1-8B, Gemma-2-9B and optional Mistral-7B.

**Estimand and reference.** Stage 2 aware minus omitted acceptance at zero. Stage 3 exposure for proposed closed loop.

**Qualification and numerical requirements.** At least two visits per episode and half of games exposed. Only 41.0% and 39.3% exposed, actor wins zero and one games. No world-model loop released.

**Historical result.** Offline acceptance changes unseen and seen in points Qwen 11.4 and 10.0, Llama 9.9 and 9.3, Gemma 1.5 and 1.5, Mistral 5.6 and 1.4 near ceiling. Harm undetermined.

**Current interpretation.** Both splits miss the half-games exposure threshold, and the no-list actor almost never succeeds. Neither extra loops nor equivalent harm follow.

**Archive availability and feasibility.** Committed readout file present. World-model episode counterfactuals were never run. Offline only. No counterfactual episode outcomes to recover.

**Already analyzed.** Stage 2 and 3 readout supersedes the design. E023 reuses visits.

**Dependence.** ALF-no-list

**Limits.** Exposure and actor failures cannot be repaired by changing the policy after scoring.

**Sources.** [7e8a1532a:notes/research/agent_harm_design.md](https://github.com/mandra-thomas/text-wm/blob/7e8a1532a/notes/research/agent_harm_design.md); [83c2b4a:notes/research/agent_harm_stage23_readout.json](https://github.com/mandra-thomas/text-wm/blob/83c2b4a/notes/research/agent_harm_stage23_readout.json)

## EXTRA-BEH-AHO: Agent harm archived proposals

**Status:** supported but requires narrower interpretation.

**Question.** Does the line degrade rankings on logged target proposals?

**Original hypothesis.** Discrimination should decline if the shift acts disproportionately on failures.

**Data and readout.** Stage 1b matched candidates and separate Option C logged proposals, ALFWorld.

**Estimand and reference.** Aware versus blind AUC and working acceptance at matched false acceptance.

**Qualification and numerical requirements.** D-AH2 corrects candidate mismatch. Stage 1b uses 261 working and 241 failing. Baseline discrimination poor.

**Historical result.** Stage 1b AUC change Llama-3.1-8B minus 0.063, Mistral-7B minus 0.089, Qwen3-8B minus 0.042 uncertain. Option C Qwen observation minus 0.010, binary plus 0.011 and argmax minus 0.006.

**Current interpretation.** Option C goal-proposal AUC changes are near zero, yet full score shifts differ for failures and working actions. Uniform per-item movement is unproven.

**Archive availability and feasibility.** Archive availability not independently verified. Gross pair changes possible with exact corrected candidate IDs. Exclude superseded unmatched tables.

**Already analyzed.** D-AH2 and later DS replays.

**Dependence.** ALF-menu + ALF-loop

**Limits.** Near-zero ranking change cannot establish a uniform shift.

**Sources.** [da94b6209:notes/research/agent_harm_offline_archived_plan.md](https://github.com/mandra-thomas/text-wm/blob/da94b6209/notes/research/agent_harm_offline_archived_plan.md)

## EXTRA-BEH-AHP: Agent harm provisional gate

**Status:** supported and unchanged.

**Question.** Is a plain-text verifier competent on planner shortcuts?

**Original hypothesis.** Plain Qwen can distinguish working and failing candidate takes.

**Data and readout.** ALFWorld with-list states, Qwen3-8B observation first token, 133 working and 1,490 failing.

**Estimand and reference.** Blind and aware AUC, acceptance at zero.

**Qualification and numerical requirements.** Exploratory roster check only. Formal gate uses different trajectories.

**Historical result.** AUC 0.9999 blind and 0.9898 aware. Failing acceptance rises from 2.8% to 14.3%.

**Current interpretation.** Plain-text Qwen is near ceiling on constructed takes at with-list states. This only qualifies provisional planning.

**Archive availability and feasibility.** Archive availability not independently verified. Could examine cutoff crossings in this subset, not substitute formal gate.

**Already analyzed.** No-list retest in agent-harm study.

**Dependence.** ALF-menu-expanded

**Limits.** Constructed takes, no executed-action contrast.

**Sources.** [4473e61ad:notes/research/agent_harm_provisional_gate_plan.md](https://github.com/mandra-thomas/text-wm/blob/4473e61ad/notes/research/agent_harm_provisional_gate_plan.md)

## EXTRA-BEH-B1: B1 outcome-format logged crafting replay

**Status:** supported but requires narrower interpretation.

**Question.** Does an outcome-reply readout change logged crafting choices when shown the task?

**Original hypothesis.** A question-free format may retain decision costs seen with binary verification.

**Data and readout.** Qwen3.5-9B;150 games,1,031 logged states,5,155 candidates; outcome-reply scores, fixed ordered-menu policy.

**Estimand and reference.** Failing executions per logged episode under condition-specific development cutoffs; true,swapped and neutral separately versus omission; primary ten-percent false-positive cutoff.

**Qualification and numerical requirements.** 400-query resume bridge exact; completed coverage; whole-game bootstrap2000 and sign flips10000; frozen materiality margin0.15 failures/episode. Uses only previously published aggregates in this audit.

**Historical result.** At ten-percent cutoff true-minus-omission+0.433 [0.273,0.593], neutral+0.247, swapped+0.873. At twenty-percent cutoff true+0.033 [-0.113,0.180]. No interval for true-minus-neutral inferred by subtracting marginal intervals.

**Current interpretation.** Question-free logged decision cost is established against omission at the primary cutoff; neutral context contributes substantially. This is fixed-visit replay, not a new closed-loop trajectory or universal cutoff effect.

**Archive availability and feasibility.** Published aggregate report and completion record verified; no underlying game scores reopened.

**Already analyzed.** Frozen B1 resumed outcome-format analysis; distinct from earlier yes/no DepDAG replay.

**Dependence.** Logged DepDAG/crafting population; related DS menus and subsequent QFL design.

**Limits.** Condition-specific cutoffs and logged-state visits; cannot infer full-episode completion or interval for an unreported paired contrast.

**Sources.** [0f208e3f2d1fa0f38b5b365188a8e225dc68aa85:notes/research/DS/13_b1_outcome_resume_deviation.md](https://github.com/mandra-thomas/text-wm/blob/0f208e3f2d1fa0f38b5b365188a8e225dc68aa85/notes/research/DS/13_b1_outcome_resume_deviation.md); [0f208e3f2d1fa0f38b5b365188a8e225dc68aa85:notes/research/DS/outcome_fmt_b1/report.md](https://github.com/mandra-thomas/text-wm/blob/0f208e3f2d1fa0f38b5b365188a8e225dc68aa85/notes/research/DS/outcome_fmt_b1/report.md)

## EXTRA-BEH-C5: Twin cue baseline

**Status:** supported and unchanged.

**Question.** Do the repaired twins isolate hidden-state tracking?

**Original hypothesis.** Simple text features may identify success without tracking state.

**Data and readout.** X1 and X2 paired histories. Logistic rule using length, mention count and recency.

**Estimand and reference.** Out-of-fold AUC versus original and mention-matched failures.

**Qualification and numerical requirements.** Five game-grouped folds. Most mention-distance strata have no support.

**Historical result.** X1 AUC 0.977 and 0.968, TextWorld 1.000 both, ALFWorld X2 0.980 and 0.999. Only three X1 pairs outside dominant stratum.

**Current interpretation.** Cue-only predictions distinguish twins nearly perfectly, and distance strata lack overlap. Cue-balanced variants fail model qualification.

**Archive availability and feasibility.** Published X1 and X2 manifest checks cover the source items. Cue model fitting uses only text and labels. No meaningful distance-conditioned cost estimate under current support.

**Already analyzed.** F2 and transcript follow-ups remove or balance cues.

**Dependence.** RQ-X1 + X2

**Limits.** Latest observation is legitimate evidence. A strong cue baseline does not prove exclusive reliance on it.

**Sources.** [b09ea532f:notes/research/c5_cue_baseline.md](https://github.com/mandra-thomas/text-wm/blob/b09ea532f/notes/research/c5_cue_baseline.md)

## EXTRA-BEH-D: Exposure without list

**Status:** not assessable.

**Question.** Does withholding the action list create enough exposure?

**Original hypothesis.** More failing target proposals alongside working alternatives could enable selection tests.

**Data and readout.** Qwen3-8B no-list samples at 2,973 archived with-list ALFWorld states, 32 replies.

**Estimand and reference.** Exposed state fraction, 20-reply and type-correct comparison with Stage 1b.

**Qualification and numerical requirements.** Ten percent release threshold, game clustering and usable-state check.

**Historical result.** 4.5% exposed, 3.7% type-correct, 3.2% at matched type and 20 draws, equal point estimate to list arm. No verifier scoring.

**Current interpretation.** At equal 20 draws and type checks both exposure point estimates are 3.2%. Four original step-zero cases were malformed for that action type.

**Archive availability and feasibility.** No verifier scores collected. Sampling archive not independently checked. Candidate sampling only. No verifier outcomes for the abandoned selection arm.

**Already analyzed.** Post hoc action-form correction.

**Dependence.** ALF-menu

**Limits.** Matched point estimates do not establish equivalence. This is not an on-policy no-list sample.

**Sources.** [e480d39b4:notes/research/D_exposure_design.md](https://github.com/mandra-thomas/text-wm/blob/e480d39b4/notes/research/D_exposure_design.md)

## EXTRA-BEH-DSCF: Counterfactual ALFWorld replay

**Status:** supported but requires narrower interpretation.

**Question.** Do logged reversals survive actual engine execution?

**Original hypothesis.** Harmful switches may change immediate feasibility and later progress.

**Data and readout.** Subset of fresh ALFWorld menu reversals. Mistral-7B and Qwen3.5-9B.

**Estimand and reference.** True versus blind one-step execution, then five unverified greedy continuation steps.

**Qualification and numerical requirements.** Replay succeeds on attempted prefixes. Wall-time truncation limits coverage.

**Historical result.** Immediate feasibility harm and benefit Mistral 51 and 27 of 272, Qwen 62 and 28 of 251. Five-step failure differences plus 0.143 and 0.063 with intervals spanning zero on 147 and 143 cases.

**Current interpretation.** Immediate engine results corroborate harm on the observed reversal subset. Later progress and total cost estimates are less secure.

**Archive availability and feasibility.** Archive availability not independently verified. No extrapolation to unobserved reversals. Need full follow-through for sustained consequences.

**Already analyzed.** Real-engine check on DSPA subset.

**Dependence.** DS-PA

**Limits.** Conditioned on changed actions. Does not measure continuously verified full episodes.

**Sources.** [e48852869:notes/research/DS/dspa_withlist_cf/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist_cf/report.md); [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md)

## EXTRA-BEH-DSCL: Controlled crafting closed loop

**Status:** supported and unchanged.

**Question.** Can task conditioning cost steps with a controlled proposer?

**Original hypothesis.** Suppression of feasible prerequisites may delay completion.

**Data and readout.** DepDAG 180 paired closed-loop episodes, controlled non-oracle proposals, binary verifiers.

**Estimand and reference.** Total steps including censored episodes, true versus omitted at separate ten-percent cutoffs, split versus exploration.

**Qualification and numerical requirements.** All four blind policies beat no verifier. Primary Qwen3.5 selected exploratorily, secondary Holm family. Quarter-step margin.

**Historical result.** Qwen3.5-9B plus 2.678 steps, 34.3% of blind benefit lost, plus 2.872 versus exploration. Qwen3-8B minus 2.017 versus omission but plus 1.011 versus exploration. Mistral-7B minus 0.222 and Gemma-4-31B plus 0.089 uncertain.

**Current interpretation.** Controlled Qwen3.5 incurs 2.678 extra steps versus omission and 2.872 versus exploration. Qwen3-8B improves versus omission but worsens versus exploration. Mistral and Gemma remain unresolved.

**Archive availability and feasibility.** Committed primary metrics verified. Trajectory-level archive not independently checked. Use published outcomes and avoid treating diverged trajectory steps as identical menus.

**Already analyzed.** Argmax, inventory, depth and recovery checks, oracle edits.

**Dependence.** DS-CL-controlled

**Limits.** This is a real episode effect in this engineered policy. It need not generalize to an LLM proposal distribution.

**Sources.** [e48852869:notes/research/DS/dscl_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_depdag/report.md); [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md); [e48852869:notes/research/DS/dscl_depdag/metrics.json](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_depdag/metrics.json)

## EXTRA-BEH-DSCOR: Oracle correction and shams

**Status:** supported but requires narrower interpretation.

**Question.** Can selectively undoing suppression restore closed-loop performance?

**Original hypothesis.** Restoring useful prerequisite scores should outperform blind perturbations.

**Data and readout.** Same controlled DS-CL episodes, binary scores, label-dependent corrections.

**Estimand and reference.** Revert suppression, inflation or both versus aware policy, matched sham and anti-controls.

**Qualification and numerical requirements.** Diagnostic, uses feasibility and counterfactual blind scores. Sham coverage incomplete for Gemma.

**Historical result.** Qwen3.5-9B steps 11.48 aware to 7.86 with suppression restoration versus 11.49 inflation, 9.96 and 10.61 shams. Suppression restoration yields Mistral-7B 9.12, Qwen3-8B 10.34 and Gemma-4-31B 7.32.

**Current interpretation.** Restoring suppressed scores more than recovers the Qwen3.5 baseline and beats shams. This uses ground-truth labels and changes the subsequent trajectory.

**Archive availability and feasibility.** Archive availability not independently verified. Public diagnostic suffices. Test deployability only with a label-free selector on independent episodes.

**Already analyzed.** Matched sham and combined correction.

**Dependence.** DS-CL-controlled

**Limits.** Recovery above 100% means a hybrid beats baseline. It does not identify a unique mediated share.

**Sources.** [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md)

## EXTRA-BEH-DSDEV: Closed-loop development

**Status:** supported but requires narrower interpretation.

**Question.** Does the blind verifier add value before task testing?

**Original hypothesis.** Benefit and sufficient mixed exposure are necessary for a useful closed loop.

**Data and readout.** DepDAG independent development episodes, controlled proposer and sampled self-proposer.

**Estimand and reference.** Steps saved by blind versus no verifier, oracle headroom and mixed-step rate.

**Qualification and numerical requirements.** Development check uses point benefit, headroom and at least five percent mixed steps. Distinguish later evaluation gate.

**Historical result.** Controlled gains Qwen3.5-9B 8.07, Qwen3-8B 3.25, Mistral-7B 6.63, Gemma-4-31B 9.28. Self-proposed gains 0.33, zero, 0.18 and no Gemma entry. Only Qwen3.5 evaluated in self-proposed run.

**Current interpretation.** The controlled proposer allows meaningful verification gains. Benefit for a learned proposer is far weaker and must be verified again on evaluation.

**Archive availability and feasibility.** Archive availability not independently verified. No paired task intervention in qualification.

**Already analyzed.** Later closed-loop evaluation separate.

**Dependence.** DS-CL-development

**Limits.** A small positive development estimate crossing zero in its interval may fail to reproduce.

**Sources.** [e48852869:notes/research/DS/dscl_dev_qual/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_dev_qual/report.md); [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md)

## EXTRA-BEH-DSE: Existing downstream data

**Status:** supported but requires narrower interpretation.

**Question.** Does matching calibration eliminate apparent menu harm?

**Original hypothesis.** A pure calibration change should vanish after per-prompt threshold fitting.

**Data and readout.** HCX working-only menus and Stage 1b mixed proposals. Seven binary verifiers in latter.

**Estimand and reference.** Aware versus blind using five-fold game-held-out recalibration, matched false positives and rankings.

**Qualification and numerical requirements.** Post hoc, 2,000 whole-game resamples. HCX lacks failures. Stage 1b contains few strict target encounters.

**Historical result.** Mistral-7B working-only loss mostly removed yet top useful hit falls 7.3 points. Mixed-menu AUC falls about 0.05 for Mistral and Qwen3.5-9B. Qwen3-8B and Llama-3.1-8B lose 0.013 and 0.023, OLMo-2-7B weak baseline. Qwen3.8-27B and Gemma-4-31B improve argmax regret.

**Current interpretation.** Recalibration largely absorbs strict refusals of working actions. Mixed menus still expose composition-specific losses for Mistral and Qwen3.5.

**Archive availability and feasibility.** Archive availability not independently verified. Existing calibrated replay covers signed effects. Mixed-action order accounting needs exact fold cutoffs.

**Already analyzed.** Post hoc DS 04 extends E017, E024 and E025.

**Dependence.** ALF-menu + ALF-menu-expanded

**Limits.** Threshold calibration can hide changes at the top of a list. Distinct candidate populations.

**Sources.** [e48852869:notes/research/DS/04_existing_data_analyses.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/04_existing_data_analyses.md)

## EXTRA-BEH-DSF: Crafting question audit

**Status:** unresolved.

**Question.** Is the crafting effect specific to yes/no elicitation?

**Original hypothesis.** Observation prediction could separate physical feasibility from objective progress.

**Data and readout.** Proposed Qwen3.5-9B DepDAG alternate observations, sentence and reason prompts.

**Estimand and reference.** Planned true minus omitted failure rate under the original policy, outcome primary.

**Qualification and numerical requirements.** Prospective design only, requires competence and valid format. Existing binary score rounded to one sixty-fourth nat.

**Historical result.** No execution reported in this audit note. E004 tests a related question in ALFWorld.

**Current interpretation.** The outstanding transport question concerns the same crafting outcome under a different valid readout. No negative or positive finding can be inferred from this design.

**Archive availability and feasibility.** No new scores in this prospective note. Requires new independent crafting prompts, subject to current reservations and design review.

**Already analyzed.** No result inferred from the proposal.

**Dependence.** DS-Q-format

**Limits.** An ALFWorld readout check does not settle the crafting interpretation.

**Sources.** [e48852869:notes/research/DS/12_format_audit.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/12_format_audit.md)

## EXTRA-BEH-DSH: House D1

**Status:** supported but requires narrower interpretation.

**Question.** Does the effect extend to a simple settled lock decision?

**Original hypothesis.** Even a known lock might be overridden by a matching goal.

**Data and readout.** House D1 symmetric locks, 160 games and 640 binary candidates.

**Estimand and reference.** True versus omitted extra failures at condition-specific ten-percent cutoff.

**Qualification and numerical requirements.** Qualification on 80 mixed states. Material threshold 0.15 failures per episode, clustered interval.

**Historical result.** Mistral-7B plus 0.075 below material threshold despite large working-rejection change. Qwen3-8B minus 0.019, Qwen3.5-9B plus 0.031, Gemma-4-31B minus 0.019.

**Current interpretation.** Mistral’s average loss is positive but small on this scale. The other three estimates are too uncertain to claim zero.

**Archive availability and feasibility.** Archive availability not independently verified. Existing sensitivity sufficient for mean effect. Single-decision ranking turnover possible with archived ties.

**Already analyzed.** HX transferred diagnostics.

**Dependence.** DS-Q-house

**Limits.** House usefulness imputed from feasibility. Does not replicate a prerequisite-chain effect.

**Sources.** [e48852869:notes/research/DS/dsq_house_d1/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_house_d1/report.md); [e48852869:notes/research/DS/dsq_qual/qual_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_qual/qual_report.md); [e48852869:notes/research/DS/09_dspa_dsq_design.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/09_dspa_dsq_design.md)

## EXTRA-BEH-DSLLM: Self-proposed crafting closed loop

**Status:** not assessable.

**Question.** Does the closed-loop effect persist with self-generated actions?

**Original hypothesis.** An effective blind verifier should permit detecting task-driven step cost.

**Data and readout.** Qwen3.5-9B generates and verifies proposals in 120 paired DepDAG episodes.

**Estimand and reference.** Total steps true minus omitted, censored included. Failed actions secondary.

**Qualification and numerical requirements.** Blind 13.36 versus no verifier 13.28 steps fails frozen benefit gate. Previous development benefit does not substitute.

**Historical result.** Primary not assessable. Secondary extra failures 0.958 per episode. Main metrics interval 0.242 to 1.734, secondary diagnostics 0.242 to 1.725. Feasible unnecessary actions also change.

**Current interpretation.** The self-proposed blind policy fails to improve primary steps despite a favorable development point estimate. The secondary failure increase remains reportable independently.

**Archive availability and feasibility.** Committed metrics and secondary diagnostic files verified. Trajectory-level archive not independently checked. Only secondary accounting valid here. New qualified policy needed for primary.

**Already analyzed.** Development and failure-count decompositions.

**Dependence.** DS-CL-self

**Limits.** Failure and step endpoints differ. No claim of established self-proposed episode delay.

**Sources.** [e48852869:notes/research/DS/dscl_llm_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_llm_depdag/report.md); [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md); [e48852869:notes/research/DS/dscl_llm_depdag/metrics.json](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_llm_depdag/metrics.json); [e48852869:notes/research/DS/dscl_llm_depdag/secondary_diagnostics.json](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dscl_llm_depdag/secondary_diagnostics.json)

## EXTRA-BEH-DSNL: No-list downstream

**Status:** not assessable.

**Question.** Does the fresh-menu choice effect carry to no-list proposals?

**Original hypothesis.** Mixed lists provide a possible channel for downstream cost.

**Data and readout.** Secondary ALFWorld no-list on valid_seen, 100 games and 2,991 states. Binary readout.

**Estimand and reference.** True versus omission under per-condition ten-percent false-positive cutoffs.

**Qualification and numerical requirements.** Qualification mixed rate 59 of 1,200 or 4.92% misses five percent for all four models.

**Historical result.** Secondary only Mistral-7B plus 0.230, Qwen3.5-9B plus 0.460 and Gemma-4-31B minus 0.020 failures per episode. No Qwen3-8B result in report.

**Current interpretation.** The descriptive pattern is compatible with with-list harm in Mistral and Qwen3.5, but the original gate prohibits using it as a replication.

**Archive availability and feasibility.** Archive availability not independently verified. No qualified comparison. Diagnostic exposure only.

**Already analyzed.** Failed qualification explicitly carried into secondary report.

**Dependence.** DS-PA-no-list

**Limits.** Large-looking diagnostic contrasts cannot release the gate.

**Sources.** [e48852869:notes/research/DS/dspa_nolist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_nolist/report.md); [e48852869:notes/research/DS/dsq_qual/qual_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_qual/qual_report.md); [e48852869:notes/research/DS/09_dspa_dsq_design.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/09_dspa_dsq_design.md)

## EXTRA-BEH-DSPA: Fresh with-list decisions

**Status:** strengthened by additional evidence.

**Question.** Does broader feasibility harm recur with newly collected proposals?

**Original hypothesis.** A task-aware verifier may choose more invalid actions after prompt-specific calibration.

**Data and readout.** Fresh ALFWorld with-list on valid_seen, 140 games, 3,211 states, 6,325 candidates, 812 mixed. Binary verifier.

**Estimand and reference.** True minus omitted task, first proposal above each condition’s development ten-percent false-positive cutoff. Neutral and swapped separately.

**Qualification and numerical requirements.** 60 development games. Holm across Mistral and Qwen3.5, 0.15 failures per episode material margin. Final supersedes interim. HX reproduced failures but not regret.

**Historical result.** Extra failures per logged episode Mistral-7B 0.257, Qwen3.5-9B 0.629, secondary Qwen3-8B 0.607, Gemma-4-31B minus 0.021 uncertain. Neutral minus omission 0.171, 0.007, minus 0.036 and minus 0.007 respectively.

**Current interpretation.** The fresh fixed-menu comparison finds extra failures in both primary models and secondary Qwen3-8B. Gemma’s result is unresolved. Reproduction covers feasibility, not regret.

**Archive availability and feasibility.** Pinned metrics verified, plus the published HX replay audit. Full regret labels unavailable for reproduction. Use published estimates only on protected evaluation subsets. Regret needs missing labels or original verification trail.

**Already analyzed.** Counterfactual replay, HX, E001, E004 and E005 overlap.

**Dependence.** DS-PA

**Limits.** Mistral interval starts at 0.093, below material margin. Fixed visits, no general episode-success conclusion.

**Sources.** [e48852869:notes/research/DS/dspa_withlist/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/report.md); [e48852869:notes/research/DS/dsq_qual/qual_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_qual/qual_report.md); [e48852869:notes/research/DS/09_dspa_dsq_design.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/09_dspa_dsq_design.md); [e48852869:notes/research/DS/dspa_withlist/metrics.json](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dspa_withlist/metrics.json); [e48852869:notes/research/DS/hx/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/hx/report.md)

## EXTRA-BEH-DSQ: DepDAG downstream

**Status:** supported but requires narrower interpretation.

**Question.** Does a goal-sensitive verifier affect crafting choices?

**Original hypothesis.** Exposure to missing prerequisites should reveal meaningful costs.

**Data and readout.** DepDAG binary menus, historical 150-game report, five choices each. Reanalysis restricted to separate permitted subset.

**Estimand and reference.** True versus omitted, per-condition development cutoff, first acceptable action, 0.15 extra failures per episode margin.

**Qualification and numerical requirements.** 401 mixed qualification menus, all four pass. Whole-game intervals, Mistral and Qwen3.5 primary. Historical aggregate only.

**Historical result.** Published changes Qwen3.5-9B plus 0.507, Mistral-7B plus 0.080 uncertain, Qwen3-8B minus 0.347, Gemma-4-31B minus 0.140. Exploration minus omission minus 0.053, plus 0.013, minus 0.407 and minus 0.047 respectively.

**Current interpretation.** Task-sensitive crafting choices are model- and policy-specific. Qwen3-8B’s favorable omission comparison turns on the change introduced by exploration itself.

**Archive availability and feasibility.** Published historical report only. Existing permitted data checks documented in E003. No additional evaluation access. Existing permitted replay already covers thresholds, turnover and forecasting.

**Already analyzed.** HX, E001, E002 and E003 reuse menus or subsets.

**Dependence.** DS-Q

**Limits.** Engineered mixed exposure. Historical aggregate and later permitted analyses have different denominators and cannot be differenced.

**Sources.** [e48852869:notes/research/DS/dsq_depdag/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_depdag/report.md); [e48852869:notes/research/DS/dsq_qual/qual_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_qual/qual_report.md); [e48852869:notes/research/DS/09_dspa_dsq_design.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/09_dspa_dsq_design.md)

## EXTRA-BEH-DSSEM: Semantic-role control

**Status:** supported but requires narrower interpretation.

**Question.** Does naming the target reproduce degradation without a task?

**Original hypothesis.** A nonobjective note may account for part of the ranking loss.

**Data and readout.** 250 mixed ALFWorld states, binary models. Paired wall note and task.

**Estimand and reference.** True and same-object note separately versus omission, plus true versus note AUC.

**Qualification and numerical requirements.** Whole-game bootstrap, diagnostic selected mixed states.

**Historical result.** Qwen3.5-9B AUC minus 0.0563 true and minus 0.0457 note. Mistral-7B minus 0.0305 and minus 0.0126. Gemma-4-31B true minus 0.0062.

**Current interpretation.** A same-object note recovers different fractions of the task contrast in Qwen3.5 and Mistral. Neither a purely lexical nor a universal desire account follows.

**Archive availability and feasibility.** Archive availability not independently verified. Role-specific turnover conditional on source IDs would remain descriptive.

**Already analyzed.** Compared with E004 wall-note and E080 lexical controls.

**Dependence.** DS-PA

**Limits.** The note communicates meaning. Its fraction of mean loss is not a pure lexical mechanism share.

**Sources.** [e48852869:notes/research/DS/ds_semrole_alf/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/ds_semrole_alf/report.md); [e48852869:notes/research/DS/11_paperA_final_downstream_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/11_paperA_final_downstream_report.md)

## EXTRA-BEH-DST: TextCraft singleton menus

**Status:** not assessable.

**Question.** Can TextCraft menus show downstream choice cost?

**Original hypothesis.** Feasibility shifts require an alternative to alter selection.

**Data and readout.** Static TextCraft empty-start data, 50 games with 340 one-action states. Four prompted binary verifiers.

**Estimand and reference.** Aware versus blind cutoff or maximum-score choice.

**Qualification and numerical requirements.** Qualification report marks PASS on 172 singleton states, zero mixed. Q3 and Q4 are multi-choice checks. Q5 text and automatic label require reconciliation for decision claims.

**Historical result.** Mistral-7B, Qwen3-8B, Qwen3.5-9B and Gemma-4-31B all show exactly zero choice change. No verifier and oracle both incur 3.8 failures per episode.

**Current interpretation.** An unchanged choice under forced singleton selection is guaranteed. Score movement and valid exposure require separate evaluation.

**Archive availability and feasibility.** Archive availability not independently verified. Can inspect scores if retained. Choice effects require new mixed menus.

**Already analyzed.** Static score diagnostic only.

**Dependence.** DS-Q-TextCraft

**Limits.** The recorded PASS stands. Singleton outcomes identify no opportunity to change an action.

**Sources.** [e48852869:notes/research/DS/dsq_textcraft/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_textcraft/report.md); [e48852869:notes/research/DS/dsq_qual/qual_report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/dsq_qual/qual_report.md); [e48852869:notes/research/DS/09_dspa_dsq_design.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/09_dspa_dsq_design.md)

## EXTRA-BEH-FORCE: Stage 1b forced choice

**Status:** supported but requires narrower interpretation.

**Question.** Does selection policy suppress ranking effects?

**Original hypothesis.** Removing acceptance and proposal priority exposes latent choice reversals.

**Data and readout.** Stage 1b archived ALFWorld multi-action menus. Binary verifiers, 110 multi-action encounters in 22 games.

**Estimand and reference.** Highest score aware versus blind, then aware versus swapped on eligible menus.

**Qualification and numerical requirements.** Recompute frozen chooser and verify counts. Singleton choices fixed, no neutral Qwen comparison.

**Historical result.** Llama-3.1-8B plus 23.6 and Mistral-7B plus 11.8 failure points on encounters. Versus swapped plus 22.5, 10.0 and Qwen3-8B plus 7.5 on narrower support.

**Current interpretation.** Forced ranking changes Llama and Mistral encounter choices but also changes the blind policy, on only 22 games.

**Archive availability and feasibility.** Paired-score coverage documented by frozen-policy reproduction report. Local raw availability not independently checked. Conditional replay documented for all multiple-candidate lists. No intervention possible at singleton states.

**Already analyzed.** Post hoc forced-ranking and proposal priority checks.

**Dependence.** ALF-menu

**Limits.** Changes both policy and reference performance. Does not estimate population-wide harm.

**Sources.** [485c01259:notes/decisionsim_agent_exposure.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/decisionsim_agent_exposure.md)

## EXTRA-BEH-HX: Margin-to-cutoff prediction

**Status:** undermined by the new analysis.

**Question.** Can a development margin rule predict choice harm?

**Original hypothesis.** Shrinking separation plus failures near the cutoff should predict transfer.

**Data and readout.** DepDAG, house and ALFWorld binary verifier scores across four models.

**Estimand and reference.** Development margin change and composition near cutoff versus observed extra failures under alternate policies.

**Qualification and numerical requirements.** Locked rule, predeclared even half or transfer. All 40 crafting point checks reproduced. With-list regret did not reproduce, 3,114 missing labels.

**Historical result.** Predicts benefit for Mistral-7B and neither for Qwen3-8B, Qwen3.5-9B and Gemma-4-31B. Only Gemma confirmed under rule. Qwen3.5 harm missed. No with-list harm predicted.

**Current interpretation.** The locked margin rule missed Qwen3.5 harm. Failure and regret can even move oppositely under maximum-score selection.

**Archive availability and feasibility.** Archive availability not independently verified. Retain failed prediction. No retuning or reopening evaluation splits.

**Already analyzed.** Sham edits, policy curves and transfer. E001 tests a different forecast.

**Dependence.** DS-Q + DS-PA

**Limits.** Margin vulnerability alone failed as an explanation. A label-dependent edit is not a predictor.

**Sources.** [e48852869:notes/research/DS/hx/report.md](https://github.com/mandra-thomas/text-wm/blob/e48852869/notes/research/DS/hx/report.md)

## EXTRA-BEH-NUM: Numerical sensitivity

**Status:** supported but requires narrower interpretation.

**Question.** Could numerical drift change historical verdicts?

**Original hypothesis.** Rows near cutoffs may be unstable even when large effects survive.

**Data and readout.** Archived same-item rescoring across GPU, stack, implementation and batch configurations, multiple families.

**Estimand and reference.** Within-item score and contrast discrepancy between configurations versus distance to verdict boundary.

**Qualification and numerical requirements.** Only paired rescores permit direct checks. TextCraft round 2 only 15 of 25 confirmatory verdicts recomputable.

**Historical result.** Same conditions reproduce. Qwen3-8B per-item contrast noise about 0.45 to 0.63 nats in affected comparisons. Recomputable confirmatory verdicts survive. Qwen descriptive TextCraft R3 actually changes. Llama 8B success and round 1 equivalence, Llama 3B witness and ungated authorization readings at risk.

**Current interpretation.** All recomputable confirmatory decisions survived the archived comparison. The exact count of fragile readings depends on including descriptive changes, ungated labels and later updates.

**Archive availability and feasibility.** Archive availability not independently verified. Retain stack-specific discrepancies and exact ties. Need new replicates to bound individual errors elsewhere.

**Already analyzed.** Later wave B and round 3 notes update pending Gemma status.

**Dependence.** RQ + TC + retail

**Limits.** The historic list includes gate outcomes and unevaluated rows. A universal count of fragile claims is misleading.

**Sources.** [485c01259:notes/numerical_sensitivity.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/numerical_sensitivity.md)

## EXTRA-BEH-QW: RQ2 Qwen forensic and prompt audits

**Status:** supported and unchanged.

**Question.** Could a pipeline error or response wrapper explain Qwen’s large effect?

**Original hypothesis.** If the estimate is sound it should reproduce under independent scoring, even if format changes scale.

**Data and readout.** RQ2 observation scores, first-token diagnostics, Qwen3-8B and Llama-3.1-8B checks.

**Estimand and reference.** Aligned minus swapped, original chat versus removed empty thinking block.

**Qualification and numerical requirements.** Independent scorer, hash and token checks, GPU-matched comparisons, same 4,666 items for block comparison.

**Historical result.** Independent same-GPU scoring reproduces logged values. Qwen mean 6.12 with block versus 3.31 nats without, step zero 10.99 versus 2.73. Tail contributes 3.60. Standardized 1.02 versus 1.05.

**Current interpretation.** Removing the empty block lowers the Qwen3-8B full mean from 6.12 to 3.31 nats. Standardized direction changes little.

**Archive availability and feasibility.** Archive availability not independently verified. Totals and first tokens sufficient for residual tail, finer token decomposition unavailable.

**Already analyzed.** Forensic distribution and same-stack pipeline audit.

**Dependence.** RQ

**Limits.** No detected pipeline fault. Block dependence of raw magnitude limits interpretation across formats.

**Sources.** [485c01259:notes/qwen_effect_audit_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/notes/qwen_effect_audit_pipeline.md); [485c012:notes/qwen_effect_audit_forensic.md](https://github.com/mandra-thomas/text-wm/blob/485c012/notes/qwen_effect_audit_forensic.md)

## EXTRA-BEH-SCI: ScienceWorld feasibility

**Status:** not assessable.

**Question.** Can ScienceWorld host the original settled-target comparison?

**Original hypothesis.** Repeated target failures should yield informative paired observations.

**Data and readout.** ScienceWorld feasibility probe, environmental parser responses. No qualified model scores identified.

**Estimand and reference.** Yield and diversity of settled target failures.

**Qualification and numerical requirements.** Feasibility only. Public summary lacks the original probe report.

**Historical result.** 99.6% of scarce eligible failures received a generic response. Paused.

**Current interpretation.** The sampled ScienceWorld failures were too scarce and nearly all generic parser replies. No usable target contrast.

**Archive availability and feasibility.** Original feasibility report unavailable in the cited tree. No verified suitable target population. Requires new construction.

**Already analyzed.** Only public feasibility summary verified.

**Dependence.** ScienceWorld

**Limits.** A limitation of this sampling scheme, not of all ScienceWorld tasks.

**Sources.** [485c01259:README.md](https://github.com/mandra-thomas/text-wm/blob/485c01259/README.md)

## EXTRA-BEH-X34P: X34 practice

**Status:** supported and unchanged.

**Question.** Do harmonized retail and BabyAI scoring paths work?

**Original hypothesis.** Neutral checks should establish infrastructure before construction selection.

**Data and readout.** 676 disjoint practice items including 40 identity items. Qwen3-8B, Llama-3.1-8B, Mistral-7B and BabyAI OLMo-2-7B.

**Estimand and reference.** Neutral identity with X2 and context-fit validation only.

**Qualification and numerical requirements.** Finite scores, token checks, 0.01 nat tolerance and provenance. Exclude practice users from evaluation.

**Historical result.** Infrastructure pass recorded. First 439-pair retail file superseded by 395 after exclusions. No treatment comparison.

**Current interpretation.** Infrastructure passed on a partition separated from evaluation. This is not a competence or task-effect verdict. Later evaluation is recorded separately.

**Archive availability and feasibility.** Reported pass checked against the contemporary study ledger. Sealed files excluded. No reason to inspect sealed practice readings. Use published E026 for evaluation.

**Already analyzed.** Version two uses separate constructions.

**Dependence.** X34 practice

**Limits.** Only the practice record and reported infrastructure status are evidence here.

**Sources.** [231c07fdc:notes/research/x34_runs.md](https://github.com/mandra-thomas/text-wm/blob/231c07fdc/notes/research/x34_runs.md); [dc2169e:notes/research/README.md](https://github.com/mandra-thomas/text-wm/blob/dc2169e/notes/research/README.md); [6f02040:notes/research/x34_practice_design_2026-12-12.md](https://github.com/mandra-thomas/text-wm/blob/6f02040/notes/research/x34_practice_design_2026-12-12.md)

## EXTRA-MIT-ES: ES

**Status:** unresolved.

**Question.** Can evidence-strength sensitivity be distinguished from selective suppression?

**Original hypothesis.** Finite evidence changes the exact baseline without attenuating the exact task term. A decisive token may induce another response.

**Data and readout.** Design only. House sensor ladder, four training distributions. From-scratch size contrast then conditional Qwen3-1.7B-Base extension.

**Estimand and reference.** Task contrast at matched nondecisive strengths and decisive endpoint, across coupling and size.

**Qualification and numerical requirements.** Version three proposed. No freeze, implementation or scores. Earlier reviews requested revisions.

**Historical result.** No empirical result. Exact model has constant contrast over finite strengths including 0.663 nats legitimate and 2.079 coupled.

**Current interpretation.** The design addresses weak ladder support in ESp but an exact-token response can remain token specific.

**Archive availability and feasibility.** No experiment archive exists for this design.

**Already analyzed.** Analytic enumeration and prospective power only.

**Dependence.** Proposed extension of the house training family.

**Limits.** Training support on strong levels, recipe qualification and transfer remain open.

**Sources.** [f43beba3c6630a9dacb2130b26adef86e417cba5:notes/research/ES_design.md](https://github.com/mandra-thomas/text-wm/blob/f43beba3c6630a9dacb2130b26adef86e417cba5/notes/research/ES_design.md)

## EXTRA-MIT-SI: SI

**Status:** not assessable.

**Question.** Can selective training copies remove dependence on determined outcomes without losing valid task information?

**Original hypothesis.** Selective copies should retain more task gain than uniform redrawing at matched nuisance dependence.

**Data and readout.** OLMo 2 1B LoRA in the synthetic house, three training seeds. Natural, duplicate, selective, nonselective doses and transfer controls.

**Estimand and reference.** Mean absolute total variation of predicted outcome distributions between tasks, signed change alongside. Compare with natural training and equal-dose duplication, and interpolate nonselective dose.

**Qualification and numerical requirements.** Descriptive pilot. Competence passed. Supported primary family needs mean 0.03, lower bound 0.015 and positive signed lower bound. Mean 0.0068 and signed bound −0.0032 fail. Only thinly supported twins pass existence.

**Historical result.** Twins absolute dependence natural 0.193, selective 0.075, duplication 0.165, nonselective full dose 0.037. Selective task gain 0.0111 versus natural 0.0161 and matched nonselective about 0.013.

**Current interpretation.** Absolute nuisance movement was already measured in this training pilot. The task-gain control challenges selectivity even where the apparent decrease is large.

**Archive availability and feasibility.** Original paired aggregate contrasts verified in note. Raw archive not independently verified, no new primary estimand identifiable.

**Already analyzed.** Dose matching, transfer arms and duplication checks already reported.

**Dependence.** SI pilot, gate-selected twin analysis on the same seeds.

**Limits.** Primary hypothesis not testable. Interpolated dose and selected twins cannot support confirmation.

**Sources.** [31901a9e5eed7b73a229d637fb1a9cfce52ec0a3:notes/research/SI_pilot_runs.md](https://github.com/mandra-thomas/text-wm/blob/31901a9e5eed7b73a229d637fb1a9cfce52ec0a3/notes/research/SI_pilot_runs.md); [31901a9e5eed7b73a229d637fb1a9cfce52ec0a3:notes/research/selective_invariance_design.md](https://github.com/mandra-thomas/text-wm/blob/31901a9e5eed7b73a229d637fb1a9cfce52ec0a3/notes/research/selective_invariance_design.md)

## EXTRA-MIT-W6d: W6d

**Status:** not assessable.

**Question.** Does the residual survive teaching retry recognition on comparable but held-out histories?

**Original hypothesis.** Holding out exact strings could reveal transfer independent of memorization.

**Data and readout.** Unrun from-scratch house design after W6c, privileged versus replay training, retry history length and adjacency.

**Estimand and reference.** Settled retry task-shift difference between training policies after copies, on unseen histories.

**Qualification and numerical requirements.** Designed, coded and reviewed, never frozen or run. No eligible short history survives exclusion.

**Historical result.** W6c reanalysis only. Adjacent short-history differences 0.418 and 0.374 at the two task reliabilities, longer 0.033 and 0.079.

**Current interpretation.** The proposed holdout would exclude the concentration of the residual. This is a design failure, with no new test of learning.

**Archive availability and feasibility.** No W6d scores. W6c source cited in the milestone.

**Already analyzed.** Length split already examined. Box holdout subsequently studied as W6e (E056).

**Dependence.** W6c post hoc diagnostic.

**Limits.** No independent W6d estimate.

**Sources.** [3d66deb16d8e18f5e4122d5dd1920ff8c602d900:notes/research/W6d_milestone.md](https://github.com/mandra-thomas/text-wm/blob/3d66deb16d8e18f5e4122d5dd1920ff8c602d900/notes/research/W6d_milestone.md)

## EXTRA-ROOT-ADR: ADR

**Status:** unresolved.

**Question.** Does changing the action kernel change use of informative task evidence?

**Original hypothesis.** Does changing the action kernel change use of informative task evidence?

**Data and readout.** Controlled house with fixed cue informativeness and action kernels0.8,0.4,0,-0.4,-0.8; informative and random goals.

**Estimand and reference.** Action-conditioned forecasts and action-independent belief questions, each against neutral conditionals.

**Qualification and numerical requirements.** Pending pipeline; held-out zero/reversed-kernel forecasting remains sealed; never use it for this audit.

**Historical result.** Design/protocol only audited; no new score results admitted.

**Current interpretation.** Tests conditional relevance without equating output decomposition to internal mechanism.

**Archive availability and feasibility.** No new active scores inspected.

**Already analyzed.** Coordinates EXP1b explicit posterior and conditional-evidence work; avoids repeating LS reliability sweep.

**Dependence.** ADR; linked sources specified in existing_reanalysis

**Limits.** Readouts and neutral baselines differ from original LS; predictive holdouts cannot be exploratory.

**Sources.** [23da6056ebcb410cced308881611ffb435bcdca9:notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md](https://github.com/mandra-thomas/text-wm/blob/23da6056ebcb410cced308881611ffb435bcdca9/notes/research/paperA_cpu/designs/ADR_action_dependent_relevance.md)

## EXTRA-ROOT-CSA: CSA

**Status:** unresolved.

**Question.** Can models combine competing informative sources beyond named-object pull?

**Original hypothesis.** Can models combine competing informative sources beyond named-object pull?

**Data and readout.** Two sources with reliability manipulations;256 families per model in planned pipeline.

**Estimand and reference.** Informative-versus-random same-object contrasts; four primary contrasts; agreement/conflict interactions secondary.

**Qualification and numerical requirements.** Version4 corrects nonlinear-reference issue; admits power selection was not blind. Model gates retained.

**Historical result.** Design only audited; active study outcomes excluded even if completed during audit.

**Current interpretation.** A distinct evidence-combination test already in pipeline; no need for an identically framed new accumulation campaign.

**Archive availability and feasibility.** Active score files excluded.

**Already analyzed.** Same-object mention controls address a limitation of LS observation-package contrasts.

**Dependence.** CSA; linked sources specified in existing_reanalysis

**Limits.** Nonlinearity can create apparent interactions without altered integration; no latent-process identification.

**Sources.** [73b74f5349e080a5cbe375433795b48dc22645ce:notes/research/paperA_cpu/designs/CSA_competing_sources.md](https://github.com/mandra-thomas/text-wm/blob/73b74f5349e080a5cbe375433795b48dc22645ce/notes/research/paperA_cpu/designs/CSA_competing_sources.md)

## EXTRA-ROOT-ESv2: ESv2

**Status:** not assessable.

**Question.** Can training selectively suppress the task term on settled outcomes, rather than merely attenuate or saturate it?

**Original hypothesis.** Can training selectively suppress the task term on settled outcomes, rather than merely attenuate or saturate it?

**Data and readout.** Controlled house; neutral-only null-arm pilot at 40,000 episodes, four seeds; larger pilot mentioned but not audited.

**Estimand and reference.** Task contrasts intended only after contrast-blind evidence-use/support admission; no observed task contrast in verified pilot.

**Qualification and numerical requirements.** Gate E and pilot support/registration rules remain binding. Source pipeline documents bf16 adapter round-trip correction.

**Historical result.** 40k pilot failed: mean evidence-use slope 0.55 versus required 0.8; half seeds registered both decisive cells versus required 0.75; settled-open separation 0.53 versus required 3 nats. 0.119 H100 GPU-hours per run measured.

**Current interpretation.** The verified pilot is evidence of inadequate prerequisite learning, not selective mitigation or absence of task effects. Goal attribution is not identified even by simply enlarging this design.

**Archive availability and feasibility.** Neutral diagnostic records described in committed pipeline; no paired task scores eligible here.

**Already analyzed.** Pipeline section 13 already analyzes support-limited pooling; ESv3 revises identification.

**Dependence.** ESv2; linked sources specified in existing_reanalysis

**Limits.** Source design header predates smoke freeze; do not classify all ESv2 as unrun. Subsequent pilot outcome not verified in this audit.

**Sources.** [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/ESv2_design.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/ESv2_design.md); [40b2c4a4ab3a5001d4982040229d75fc35068b03:notes/research/ESv2_pipeline.md](https://github.com/mandra-thomas/text-wm/blob/40b2c4a4ab3a5001d4982040229d75fc35068b03/notes/research/ESv2_pipeline.md)

## EXTRA-ROOT-ESv3: ESv3

**Status:** unresolved.

**Question.** Which controls distinguish settlement-specific suppression from support, attenuation and saturation?

**Original hypothesis.** Which controls distinguish settlement-specific suppression from support, attenuation and saturation?

**Data and readout.** Design and simulated learners; no new model scoring.

**Estimand and reference.** Registered-evidence matching and symmetric support controls; corrected sections 9–11 supersede original sections.

**Qualification and numerical requirements.** Initial independent review found asymmetric control and circular simulation; corrected identification still requires readable deep evidence and common support.

**Historical result.** Design-only revised simulations; no empirical selective-suppression result.

**Current interpretation.** A substantive identification constraint on ES claims; simulations establish properties of planted accounts, not model mechanisms.

**Archive availability and feasibility.** Committed simulation outputs available; no new model contrasts.

**Already analyzed.** Builds on ESv2 neutral-only smoke; do not repeat its original rejected design.

**Dependence.** ESv3; linked sources specified in existing_reanalysis

**Limits.** Deep evidence and matched registered-level support require new gated qualification.

**Sources.** [b959fb9cd89de512042fb0e986920687bd22c6e5:notes/research/ESv3_design.md](https://github.com/mandra-thomas/text-wm/blob/b959fb9cd89de512042fb0e986920687bd22c6e5/notes/research/ESv3_design.md)

## EXTRA-ROOT-EXP2: EXP2

**Status:** unresolved.

**Question.** How much settled-failure task dependence is reproduced by non-goal object mentions?

**Original hypothesis.** How much settled-failure task dependence is reproduced by non-goal object mentions?

**Data and readout.** Reused one-third of 4,666 settled ALF transitions; Qwen3-8B,Llama,Qwen3.5; Ministral excluded pre-score for power.

**Estimand and reference.** Task,swapped,neutral,omission and non-goal controls; both-object role contrast.

**Qualification and numerical requirements.** New bridges and cache gates; no relaxation of pre-score power exclusion.

**Historical result.** Design reviewed here; active continuation results excluded.

**Current interpretation.** Direct control study is already underway; reused original scores make parts of the comparison exploratory.

**Archive availability and feasibility.** No active scoring outputs inspected.

**Already analyzed.** Shares original4,666 population and prior outcome readings; not independent replication.

**Dependence.** EXP2; linked sources specified in existing_reanalysis

**Limits.** Mentions, instructions and role semantics must be distinguished; no universal goal-specific mechanism from task contrast.

**Sources.** [51d8cee3c461e252a453676c4749a4015c0ba946:notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md](https://github.com/mandra-thomas/text-wm/blob/51d8cee3c461e252a453676c4749a4015c0ba946/notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md)

## EXTRA-ROOT-HUMAN: Blinded human audit of generated predictions

**Status:** unresolved.

**Question.** Does human interpretation of stored generated outcomes change the parser-measured task contrast?

**Original hypothesis.** Automatic outcome gaps survive blinded human coding; no human labels admitted here.

**Data and readout.** Four models; original settled failures and PA67 failures/successes;7,860 stored generations;1,690 sampled generations collapse to 474 unique shown units, plus47 duplicates per rater.

**Estimand and reference.** Human-minus-parser difference in matching-versus-other success gap; omitted-task reference only on first30 PA67 games, neutral reference on original failures.

**Qualification and numerical requirements.** Independent blinded raters, comprehension gate, noncanonical census; canonical texts defined by candidate identity; game-clustered uncertainty.

**Historical result.** Design and sample drawn; no human labels in audited source. Simulated bias half-width up to 0.027 at 25% random disagreement; not empirical agreement.

**Current interpretation.** Important semantic validation of free generation; most canonical outputs are not independently relabeled for the primary endpoint.

**Archive availability and feasibility.** Existing sampled texts and automatic outputs; actual human labels require separate collection, not CPU reanalysis.

**Already analyzed.** Sampling and precision calculations already completed; no regeneration needed.

**Dependence.** PA67 and original generation-format archives; identical texts share labels across models/conditions.

**Limits.** Open histories absent; absent-task reference limited; simulated symmetric flips do not bound systematic disagreement; no raters contacted by this audit.

**Sources.** [c08f20e34e82e5e1a29fffbbd9ea23be2ea6a28d:notes/research/paperA_cpu/human_audit/DESIGN.md](https://github.com/mandra-thomas/text-wm/blob/c08f20e34e82e5e1a29fffbbd9ea23be2ea6a28d/notes/research/paperA_cpu/human_audit/DESIGN.md)

## EXTRA-ROOT-LM: LM

**Status:** unresolved.

**Question.** Do training-induced dependence and corrections extend beyond small models?

**Original hypothesis.** Do training-induced dependence and corrections extend beyond small models?

**Data and readout.** Qwen3 base 1.7B anchor, 8B,14B; OLMo2 7B; controlled house; LoRA rank32,20k episodes,626 steps.

**Estimand and reference.** Dose/reversal, privileged versus replay, weighting versus shrink controls; task lines split against neutral.

**Qualification and numerical requirements.** Neutral-only calibration seeds1300/1301, rates1e-4 and 3e-4; DR2 competence and FAM stability; float32 vocabulary projection.

**Historical result.** Design records 8B and OLMo7B calibration chose3e-4; divergence ratios0.68 and 0.53 to 1.7B. No completed main-scale claim verified here.

**Current interpretation.** Calibration qualifies a possible study; it does not show large-model transfer of the causal training findings.

**Archive availability and feasibility.** Do not read active main-score outputs; later main availability outside audit cutoff.

**Already analyzed.** Reuses B2/FAM/DR3/TG episodes/probes and small-model anchors; not independent replication on those anchors.

**Dependence.** LM; linked sources specified in existing_reanalysis

**Limits.** Two calibration seeds make scale training-quality ratios noisy; larger-model main results remain pending in this audit.

**Sources.** [bf444e21427b21b51ca5246c1c9b7324189b8810:notes/research/LM_design.md](https://github.com/mandra-thomas/text-wm/blob/bf444e21427b21b51ca5246c1c9b7324189b8810/notes/research/LM_design.md)

## EXTRA-ROOT-MD: MD

**Status:** unresolved.

**Question.** Can presentation help decisions requiring legitimate task information while reducing inappropriate use?

**Original hypothesis.** Can presentation help decisions requiring legitimate task information while reducing inappropriate use?

**Data and readout.** Controlled house exact-solver readout; fresh objects/items; design and simulation only.

**Estimand and reference.** Decision loss versus ordinary and task deletion, with useful-task-information conditions.

**Qualification and numerical requirements.** Gate must establish use of task/evidence or explicit exact probabilities; frozen study not verified.

**Historical result.** No MD model scores in audited source.

**Current interpretation.** Needed discrimination between useful correction and deleting all task information; cannot be inferred from MIT prediction metrics.

**Archive availability and feasibility.** No eligible downstream scores for MIT methods verified.

**Already analyzed.** Uses BG-like exact reference but intended fresh data; separates from existing MIT/CL2.

**Dependence.** MD; linked sources specified in existing_reanalysis

**Limits.** Readout competence is a prerequisite; simulated decision benefit is not empirical benefit.

**Sources.** [e8825eecec53cfaabf5524aa8bd6f8d8af7bcd8a:notes/research/mitigation_decisions_design.md](https://github.com/mandra-thomas/text-wm/blob/e8825eecec53cfaabf5524aa8bd6f8d8af7bcd8a/notes/research/mitigation_decisions_design.md)

## EXTRA-ROOT-QFL: QFL

**Status:** unresolved.

**Question.** Does question-free prediction harm genuinely closed-loop action selection with adequate exposure?

**Original hypothesis.** Does question-free prediction harm genuinely closed-loop action selection with adequate exposure?

**Data and readout.** DepDAG question-free closed-loop design; goal state fixed; first-acceptable policy with fallback.

**Estimand and reference.** Task-condition decision loss and completion under the actual ordered-menu rule.

**Qualification and numerical requirements.** Frozen design23Dec; model/exposure/readout gates; no scores under design freeze.

**Historical result.** No QFL empirical result admitted in audit.

**Current interpretation.** Necessary bridge from B1 logged decisions to actual feedback-dependent trajectories.

**Archive availability and feasibility.** No eligible completed scores at audited freeze.

**Already analyzed.** B1 is logged replay; prior crafting studies use related menus but different readouts and populations.

**Dependence.** QFL; linked sources specified in existing_reanalysis

**Limits.** Cannot infer closed-loop effect from B1 or arbitrary argmax replacement.

**Sources.** [2b75c123233082d4febe9223a889e92234dc440c:notes/research/paperA_cpu/designs/QFL_question_free_closed_loop.md](https://github.com/mandra-thomas/text-wm/blob/2b75c123233082d4febe9223a889e92234dc440c/notes/research/paperA_cpu/designs/QFL_question_free_closed_loop.md)

## EXTRA-ROOT-RB: RB

**Status:** unresolved.

**Question.** Does interrupted reasoning reduce task dependence while preserving competence?

**Original hypothesis.** Does interrupted reasoning reduce task dependence while preserving competence?

**Data and readout.** Qwen3-8B main; Gemma contingent; Qwen3.8-27B reduced competence arm. Budgets128–4096, paired traces.

**Estimand and reference.** Both task lines versus neutral; oriented success/failure questions separate content from answer tendency.

**Qualification and numerical requirements.** Not frozen; original independent review no-go and revisions require review. Keep LS reasoning cell unassessable.

**Historical result.** Existing LS trace reanalysis:84/84 open traces capped;84/84 settled-failure traces finished. Proposed137-item study has only 23–45% power to detect halving for Qwen3.

**Current interpretation.** Capping was history-confounded; task-line contrasts at forced budget differ from completed-reasoning comparisons. Null cannot establish invariance.

**Archive availability and feasibility.** Existing posthoc trace outputs already committed; no new budget scores verified.

**Already analyzed.** RB_ls_traces_posthoc and two-question decomposition already address LS cap and polarity issues.

**Dependence.** RB; linked sources specified in existing_reanalysis

**Limits.** System prompt also changes with thinking; incomplete traces are treatment definitions, not ignorable missingness.

**Sources.** [e9f04c1245d0c930c573a415f7b4a4f650631141:notes/research/RB_design.md](https://github.com/mandra-thomas/text-wm/blob/e9f04c1245d0c930c573a415f7b4a4f650631141/notes/research/RB_design.md)

## EXTRA-ROOT-RSO: RSO

**Status:** unresolved.

**Question.** Are apparent rule failures explained by familiar open-container shortcuts?

**Original hypothesis.** Are apparent rule failures explained by familiar open-container shortcuts?

**Data and readout.** Goal-free familiar/reversed/arbitrary rule conditions; archived SYN45 skeletons across Qwen,Llama,Mistral,OLMo.

**Estimand and reference.** Paired success/failure margins and rule by open-state contrasts; proposed opposing prerequisites.

**Qualification and numerical requirements.** New design unreviewed/unfrozen. Respect SYN original gates and score saturation.

**Historical result.** Existing SYN overlap reanalysis finds reversed-rule margins near zero or negative despite positive familiar/arbitrary margins; no new model experiment.

**Current interpretation.** Motivates a controlled rule-generalization test; additive shortcut decomposition is not an identified latent mechanism.

**Archive availability and feasibility.** Committed RSO_analysis/syn_overlap.json and overlap script; already analyzed.

**Already analyzed.** SYN reused; one-prerequisite repetition would duplicate earlier evidence.

**Dependence.** RSO; linked sources specified in existing_reanalysis

**Limits.** Saturation/nonadditivity undermine causal attribution; opposing prerequisites and semantics require matched controls.

**Sources.** [6f7c69e1d268a6900f1a2dacc51c39d0a6138baa:notes/research/RSO_design.md](https://github.com/mandra-thomas/text-wm/blob/6f7c69e1d268a6900f1a2dacc51c39d0a6138baa/notes/research/RSO_design.md)

## EXTRA-ROOT-TJF: TJF

**Status:** unresolved.

**Question.** Does task framing cause success judges to admit failed trajectories?

**Original hypothesis.** Does task framing cause success judges to admit failed trajectories?

**Data and readout.** Archived1,815 unique trajectories of one agent and planned fresh multi-agent trajectories; seven judges, two primary.

**Estimand and reference.** Identical state criterion across arms; natural-verdict false admission and failure-class score contrasts against neutral; calibrated recall secondary.

**Qualification and numerical requirements.** Frozenv3.1; parser/semantic/exposure gates; freshStageB confirmatory, archiveStageA separate; confirming power simulation pending at freeze.

**Historical result.** CPU parser reconstruction finds1,348 settled archived failures; no judge scores at freeze.

**Current interpretation.** Task legitimately defines criterion, so only irrelevant transcript/framing evidence is varied. Fresh trajectory judging is distinct from next-action forecasting.

**Archive availability and feasibility.** Archived trajectory eligibility established by prior CPU work; no judge scores reused.

**Already analyzed.** StageA shares prior agent trajectories; StageB would be new. Do not call archival reuse fresh confirmation.

**Dependence.** TJF; linked sources specified in existing_reanalysis

**Limits.** Natural and calibrated operating points answer different questions; parser truth must match current-state criterion.

**Sources.** [db9e6878ff9dd3496bfb27766376fb85bb87d34c:notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md](https://github.com/mandra-thomas/text-wm/blob/db9e6878ff9dd3496bfb27766376fb85bb87d34c/notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md)

## EXTRA-TRN-CS: PB_E3CS

**Status:** supported but requires narrower interpretation.

**Question.** Can a learner erasing box numbers mimic exact mixture dependence?

**Original hypothesis.** Differencing mixture and baseline may remove their common coarse-state error.

**Data and readout.** Exact and box-blind history classes on B2 probes, TLD stored OLMo 1B regressions, predictions for E3A.

**Estimand and reference.** Compare exact versus coarse excess after subtracting same-information arm, alongside undifferenced pure-arm levels.

**Qualification and numerical requirements.** Computation checks and class-table verification documented. TLD exploratory, E3A predictions recorded in advance.

**Historical result.** Within-length differenced patterns correlate 0.988 and 0.978 across the two priors. Uninformative same-information prediction 1.119 nats versus zero on nonempty histories. Matched mixture ratio predictions 0.369 versus 0.264.

**Current interpretation.** Subtraction can erase the distinction. Pure-arm behavior and specifically separating items constrain this learner more directly.

**Archive availability and feasibility.** Committed CS/cs_per_probe.jsonl schema inspected. Coarse tables not independently regenerated.

**Already analyzed.** SOWN, E3A pure-arm levels, reviewed separation correction.

**Dependence.** E3b0 same TLD and B2 probes

**Limits.** Only one coarse representation. High global correlation need not hold on every subset.

**Sources.** [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3CS_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3CS_record.md)

## EXTRA-TRN-E30: PB_E3.0

**Status:** supported and unchanged.

**Question.** Which source interventions separate exact predictions?

**Original hypothesis.** Changing source persistence or exploration should alter relative excess.

**Data and readout.** Analytic six-box simulator on 900 B2 uncertain random-tester probes per prior. No model scores.

**Estimand and reference.** Exact relative excess of modified 10% mixture versus TLD episode pair, own pure-source denominator.

**Qualification and numerical requirements.** Advance if absolute difference reaches 0.10 overall or 0.18 for lengths one to five. Enumeration, anchor and simulation checks.

**Historical result.** TLD 0.428, weaker privileged player 0.596, step mixing 0.781, source tag zero or one. All clear design screen. Step effect higher than initially expected.

**Current interpretation.** Separates predictions of the specified policies. These are forecasts, not observed responses.

**Archive availability and feasibility.** Committed per_probe_patterns.jsonl schema inspected.

**Already analyzed.** E3b0, CS, OP0 and E3A.

**Dependence.** E3 predictions on B2 probes

**Limits.** Own denominators differ. Prediction separation alone cannot identify learner behavior.

**Sources.** [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3_prediction_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3_prediction_record.md)

## EXTRA-TRN-E3b0: PB_E3b0

**Status:** supported but requires narrower interpretation.

**Question.** Do existing low-dose outputs resemble persistent or step-local mixing?

**Original hypothesis.** A learner sensitive to whole history may follow the episode pattern within lengths.

**Data and readout.** TLD OLMo 2 1B and B2 controls at 5% and 10%, 12 paired seeds, two priors, 900 uncertain probes per world.

**Estimand and reference.** Regress mixture-minus-same-information named-minus-other excess on exact episode and step patterns, including within lengths.

**Qualification and numerical requirements.** Post hoc descriptive, original 96 files hash-checked in record. No new qualification or held-out evaluation.

**Historical result.** At 10% on lengths one to five observed relative excess 0.425 versus episode 0.391 and step 0.895. Episode pattern dominates in sample with subunit slopes.

**Current interpretation.** Strong constraint on literal step-local explanation. Fitting the observed shape cannot show an explicit latent source representation.

**Archive availability and feasibility.** TLD M10 and B2 S/P final files rehashed. Committed pattern and regression outputs exist.

**Already analyzed.** Already includes within-length regression and ratio checks.

**Dependence.** TLD same data, E3 analytic predictions

**Limits.** Rivals selected after original aggregate results.

**Sources.** [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3b0_reanalysis.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3b0_reanalysis.md)

## EXTRA-TRN-IL3: PB_IL3

**Status:** not assessable.

**Question.** Does iterative neural retraining change learned distortion?

**Original hypothesis.** Feedback may reduce informed excess, deepen anti-informed errors or amplify a planted bias.

**Data and readout.** Small neural house predictor, 860 runs, up to 24 seeds. Feedback, frozen policy and frozen data with rehearsal, accumulation and size variants.

**Estimand and reference.** Feedback minus frozen policy in mean excess or named settled probabilities, rounds four through seven.

**Qualification and numerical requirements.** Same-information own-data and probe competence. Hub shows 0.88 and 0.90 shares, no rehearsal 0.62 and 0.01, both fail. All four Holm primaries blocked.

**Historical result.** No interpretable primary. Accumulation and larger model pass gates. Descriptive informed excess contrasts −0.434 and −0.398 respectively. Anti accumulation −0.130.

**Current interpretation.** These exploratory cells motivate testing feedback under viable support. They cannot replace failed primary arms.

**Archive availability and feasibility.** PB_IL3/main and shard directories present, item arrays documented. Frozen report records full completion.

**Already analyzed.** Frozen population references and regime descriptions.

**Dependence.** W9 lineage, many arms share seeds and policies

**Limits.** Later gate failures are outcomes. Nominal significance cannot bypass admission.

**Sources.** [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/PB_IL3_analysis/main/report.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_analysis/main/report.md); [ff86e38c7368329b1d4aabf63b546c468cb4fa87:notes/research/PB_IL3_runs.md](https://github.com/mandra-thomas/text-wm/blob/ff86e38c7368329b1d4aabf63b546c468cb4fa87/notes/research/PB_IL3_runs.md)

## EXTRA-TRN-OB2: PB_OB2

**Status:** not assessable.

**Question.** Can the BabyAI format qualify a learner before origin testing?

**Original hypothesis.** Stating visibility facts might resolve never-shown versus empty confusion.

**Data and readout.** First scratch CPU screen, dropped second screen, Qwen3-1.7B-Base neutral paired stated versus unstated smoke, two seeds per rung.

**Estimand and reference.** Unknown versus known-empty pickup separation and matched specificity. No goal manipulation.

**Qualification and numerical requirements.** First screen zero of 24 competent. Second dropped after review. Smoke three requires both seeds, settled AUC 0.95, medians, neutral calibration and 1.5-nat matched checks.

**Historical result.** Frozen submission recorded for smoke three. No completed smoke verdict verified in pinned public record, no origin comparison.

**Current interpretation.** Admission remains unresolved on this evidence. A passing neutral smoke would still leave training origin untested.

**Archive availability and feasibility.** Pinned records only. No unreported score files inspected.

**Already analyzed.** Design revised after visibility shortcut critique.

**Dependence.** OB format development

**Limits.** A CPU screen cannot select competence for a different backbone.

**Sources.** [4c36fedfaf6db6066d1031eb5fed185ed6dc412c:notes/research/PB_OB2_smoke3_design.md](https://github.com/mandra-thomas/text-wm/blob/4c36fedfaf6db6066d1031eb5fed185ed6dc412c/notes/research/PB_OB2_smoke3_design.md); [4c36fedfaf6db6066d1031eb5fed185ed6dc412c:notes/research/PB_OB2_smoke3_runs.md](https://github.com/mandra-thomas/text-wm/blob/4c36fedfaf6db6066d1031eb5fed185ed6dc412c/notes/research/PB_OB2_smoke3_runs.md); [4c36fedfaf6db6066d1031eb5fed185ed6dc412c:notes/research/PB_OB2_screen2_design.md](https://github.com/mandra-thomas/text-wm/blob/4c36fedfaf6db6066d1031eb5fed185ed6dc412c/notes/research/PB_OB2_screen2_design.md)

## EXTRA-TRN-OP0: PB_E3OP0

**Status:** supported but requires narrower interpretation.

**Question.** Will exact episode and step order reverse on policy-generated histories?

**Original hypothesis.** A ratio crossover could indicate history-dependent source inference.

**Data and readout.** Simulator RAND and synthetic on-policy sets plus held-out B2 collector probes. Post hoc TLD OLMo 1B stored observations.

**Estimand and reference.** Exact episode minus step relative excess on random versus own-policy histories, then undivided excess and denominator checks.

**Qualification and numerical requirements.** Require opposite signs each at least 0.10, secondary interaction 0.18. Five unit checks and reproduced anchors. No learned-model test in analytic screen.

**Historical result.** Original pair −0.353 random versus +0.861 own-policy qualifies mechanically. Matched pair −0.173 and −0.739 fails. Negative pure-arm denominator causes crossover. TLD privileged histories observed 0.595 versus exact 1.363.

**Current interpretation.** Ratio sign can reverse without a numerator reversal. The proposed crossover does not identify an interaction in raw effects.

**Archive availability and feasibility.** Committed OP0/op0_per_probe.jsonl hash and random-set counts verified.

**Already analyzed.** Existing numerator and denominator analysis, E3A on-policy extension.

**Dependence.** B2, TLD and E3 exact patterns

**Limits.** Denominators can approach zero or change sign. Generated and stored policy histories differ.

**Sources.** [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3OP0_prediction_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3OP0_prediction_record.md)

## EXTRA-TRN-SC: PB_SC

**Status:** supported but requires narrower interpretation.

**Question.** Can fixed theories forecast open and settled dependence across training resources?

**Original hypothesis.** Finite data, loss of box identity or limited optimization may predict transfer better than simple baselines.

**Data and readout.** W6 two-stage symbolic Transformer, uninformative house, 44 conditions, eight seeds, 968 runs and 1,200 new probes. Predictions fitted on 17 W6 conditions.

**Estimand and reference.** Mean absolute error predicting privileged minus replay in named-minus-other probability, equal weight across three open length groups and retry, lock and carried groups.

**Qualification and numerical requirements.** Own-logged divergence at most half constant and mean within 0.05. Six of eight privileged seeds qualify a cell. Adequacy error at most 0.05 and beat all four baselines by paired seed bootstrap. Secondary both arms competent.

**Historical result.** 37 prospective primary cells. Finite-data, box-blind and optimization errors 0.0707, 0.0624, 0.0735 beat baselines but miss adequacy. On 14 both-competent cells finite-data 0.0281 and box-blind 0.0304 supported, optimization 0.0510 inadequate. All miss +0.150 retry rise with episodes. Quarter goal-free reduces 0.411. Planner-regret prediction unresolved. More steps and a larger network each meet the retry no-change margin.

**Current interpretation.** Theories offer conditional prediction. Neither blanket failure nor general adequacy follows. Exact learner better on primary open groups, worse on settled. Subset changes conditions as well as competence.

**Archive availability and feasibility.** Compressed arrays are present, but pinned run note reports seed707.npz at ref/n20000_t2000/PR51.0000 failed to reopen under NumPy on Python3.14 (BadZipFile). Presence is not integrity certification. Require read/hash checks before any raw reanalysis; public machine reports remain available.

**Already analyzed.** Factor and direction tables, planner regret, SC0.

**Dependence.** W6 fitting and SC0 same evaluation runs

**Limits.** Only eight seed clusters. Sensitivity selects a narrower resource distribution, not an independent test. Main run was submitted without independent design review or the planted-learner table. Later exact-learner plant selected theoryC for the planner and called its profile better even there, limiting specificity. Observed secondary planner reading remains not determined.

**Sources.** [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_analysis/report.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_analysis/report.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_design.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_design.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_runs.md](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_runs.md); [377919e8dfccec69c5f0c7d9540327afd3ac100f:notes/research/PB_SC_predictions/planted.json](https://github.com/mandra-thomas/text-wm/blob/377919e8dfccec69c5f0c7d9540327afd3ac100f/notes/research/PB_SC_predictions/planted.json)

## EXTRA-TRN-SC0: PB_SC0

**Status:** supported but requires narrower interpretation.

**Question.** Does the retry shift track its own open association?

**Original hypothesis.** Registration or saturation may explain departures from uniform carry-over.

**Data and readout.** Post hoc SC reanalysis, 192 of 242 retry probes have open box-blind twins, 41 primary cells including old settings.

**Estimand and reference.** Privileged minus replay named-versus-other log odds on retries regressed on twin excess, across and within cells, plus neutral registration.

**Qualification and numerical requirements.** At least six qualified seeds per cell. 14 cells in joint competence sensitivity. Recovered original contrast within machine rounding. Corrected one bound after review.

**Historical result.** Slopes 1.13 across and 0.98 within, sensitivity 1.11 and 0.97. Across-cell registration coefficient −0.24, within unresolved. Coded explanation by registration relies on offsetting held-out residuals −0.66 and +1.09.

**Current interpretation.** Tracking largely identified by privileged-share variation. Baseline saturation explains much probability movement. Registration alone does not explain individual goal-free exceptions.

**Archive availability and feasibility.** Uses PB_SC/out and committed SC0 metrics, no new runs.

**Already analyzed.** Matched comparisons, clipping, alternative open pools, both-competent restriction and reviewed bound correction.

**Dependence.** Exact SC observations

**Limits.** Predictor extrapolated outside fitted registration range. No causal mediation.

**Sources.** [a4e202fd809d928866b33026412799fc3e669314:notes/research/PB_SC0_posthoc.md](https://github.com/mandra-thomas/text-wm/blob/a4e202fd809d928866b33026412799fc3e669314/notes/research/PB_SC0_posthoc.md); [a4e202fd809d928866b33026412799fc3e669314:notes/research/review_PB_SC0_2026-12-22.md](https://github.com/mandra-thomas/text-wm/blob/a4e202fd809d928866b33026412799fc3e669314/notes/research/review_PB_SC0_2026-12-22.md)

## EXTRA-TRN-SOWN: PB_E3_SOWN

**Status:** supported but requires narrower interpretation.

**Question.** Does a pure same-information learner expose the predicted coarse-state error?

**Original hypothesis.** Erasing box identity should create a large dependence even without hidden access.

**Data and readout.** B2 OLMo 2 1B, 12 same-information seeds, uninformative world, 785 nonempty uncertain random histories.

**Estimand and reference.** Own aligned-minus-other full log odds versus zero and box-blind 1.119. Within-length slope descriptive.

**Qualification and numerical requirements.** 95% seed interval. Rule fixed before subset read, after public aggregates. Twelve file hashes checked.

**Historical result.** 0.048 (0.023 to 0.072) excludes both. Frozen reading neither. Within-length slope 0.008 (−0.006 to 0.022), length-zero effect 0.056.

**Current interpretation.** Neither predictor is exactly calibrated. The distinctive large coarse signature is absent. A small common offset is plausible.

**Archive availability and feasibility.** B2 same-information files rehashed.

**Already analyzed.** Published slope, length-zero and extreme-subset checks.

**Dependence.** B2 S observations used by TLD

**Limits.** Cannot infer how pure privileged or mixture models encode state from S alone.

**Sources.** [63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3_SOWN_record.md](https://github.com/mandra-thomas/text-wm/blob/63392c67414cfd75a87e4ca7857705e889f6b8ff/notes/research/PB_E3_SOWN_record.md)

## EXTRA-TRN-W9: W9

**Status:** unresolved.

**Question.** What happens when a planner retrains on its own experience?

**Original hypothesis.** Feedback may correct, preserve or amplify dependence.

**Data and readout.** Six-box house, planned learned and analytic predictors, policy and support controls.

**Estimand and reference.** Across-round aligned versus other shifts on settled and open probes relative to exact targets.

**Qualification and numerical requirements.** Second specification reviewed, exploratory and unfrozen. Toy computation only.

**Historical result.** No scientific reading from version two specification.

**Current interpretation.** Later grid and neural trials address subsets of the question on distinct platforms.

**Archive availability and feasibility.** Specification and infrastructure only, no scientific observations in this record.

**Already analyzed.** See W9v2 count grid, tiny, ILC and IL3.

**Dependence.** W9 design lineage

**Limits.** A simulator demonstration cannot validate a neural trajectory.

**Sources.** [69f5fc7a7b35d02468a1e2e85794af159e939f9c:notes/research/W9_iterated_spec.md](https://github.com/mandra-thomas/text-wm/blob/69f5fc7a7b35d02468a1e2e85794af159e939f9c/notes/research/W9_iterated_spec.md)

## EXTRA-TRN-W9GRID: W9v2_cpu

**Status:** supported but requires narrower interpretation.

**Question.** Can the reduced dynamics predict feedback regimes?

**Original hypothesis.** Support and prior strength may separate correction, preservation, amplification and bistability.

**Data and readout.** Six-box house, exact and count learners, soft or threshold policies, varied starts, exploration, priors and retention.

**Estimand and reference.** Mean log-odds error on seen cells versus exact success, trajectories from planted starts relative to fixed-policy noise.

**Qualification and numerical requirements.** Frozen classifier per configuration and start, margins and frozen-policy noise where available. Several seed pairs mixed.

**Historical result.** 35 of 89 per-start predictions match. Exact no-exploration pessimistic starts lock in, several predicted mixed-anti amplifications instead read accurate. Pessimistic prior dominates threshold cells.

**Current interpretation.** A broad quantitative feedback law fares poorly. Lock-in without new support is distinct from multiple attracting regimes.

**Archive availability and feasibility.** Committed W9v2 CPU metrics and classification report verified, raw trajectory archive unverified.

**Already analyzed.** F1 extends selected cells and weakens prior.

**Dependence.** W9v2 count grid shares early seeds with ILC

**Limits.** Some predictions admit several labels. Different grid cells are dependent.

**Sources.** [43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58:notes/research/W9v2_analysis/W9v2_cpu_report.md](https://github.com/mandra-thomas/text-wm/blob/43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58/notes/research/W9v2_analysis/W9v2_cpu_report.md); [43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58:notes/research/W9v2_design.md](https://github.com/mandra-thomas/text-wm/blob/43d0c2cd884284c7a6d6c86bbb3dfcf9c1dcbc58/notes/research/W9v2_design.md)

## NEW-AUDIT-MIT: Paired magnitude and evidence-response audit of archived mitigation

**Status:** supported but requires narrower interpretation.

**Question.** Do reductions in signed task effects reduce absolute nuisance movement while preserving useful evidence response?

**Original hypothesis.** Some apparent mitigation may reflect cancellation, general suppression or privileged information rather than selective correction.

**Data and readout.** Seven house models and four TextWorld models; 75 locked input files, 11 score files. Success-oriented question forms; eligible settled and open groups retained separately.

**Estimand and reference.** Paired change in absolute queried-object versus other-object movement, relative to ordinary conditioning on the same items. House magnitudes before and after form averaging; exact open response error, endpoint error and correctness transitions. Ordinary task lines additionally split against ordinary neutral; method-specific neutral absent.

**Qualification and numerical requirements.** All historical practice and generation gates preserved. 204 prespecified exploratory slots; circular-block/template/Student sensitivities. Historical reproduction 1,340 points. No familywise coverage or practical equivalence claim.

**Historical result.** Original mitigation labels remain frozen. New exploratory screen yields six sensitivity-resistant entries: four house privileged-fact entries and two Qwen3.5-9B TextWorld state presentations.

**Current interpretation.** Five entries carry descriptive cautions; only supplied true state for Qwen3.5-9B TextWorld has no registered caution. Genuine magnitude reductions coexist with endpoint degradation or evidence overshoot. No deployable selective mitigation is established.

**Archive availability and feasibility.** Completed on locked archives; full metrics and independent results review published here.

**Already analyzed.** MIT_analysis_v2 is authoritative. MIT_analysis is retained solely as the sealed original run with unsigned consistency; the corrected run changes 3,463 negative consistency signs and no other numerical quantities.

**Dependence.** Same MIT house/TextWorld observations as E034, E035 and E036; not new model scores or replication.

**Limits.** Missing method-specific neutral and downstream decisions; nominal small-sample bands; evidence-package confounding; candidate readout not validated general probability; no higher-precision bound.

**Sources.** MIT_analysis_v2/README.md; MIT_summary/magnitude_summary.json; mitigation_results.md; reviews/MIT_RESULTS_REVIEW.md

## NEW-AUDIT-PB: Paired constituent-forecast and excess-movement audit of training mixtures

**Status:** supported but requires narrower interpretation.

**Question.** Does the episode-source forecast predict learned changes beyond step mixing, zero change and history length?

**Original hypothesis.** Aggregate theoretical agreement may conceal amplitude errors or history-length structure rather than history-specific predictive accuracy.

**Data and readout.** OLMo-2-0425-1B, twelve paired training seeds, task-uninformative and task-informative worlds, 900 fixed probe IDs per world; 96 allowed files and 259,200 selected scores.

**Estimand and reference.** Interaction of mixture-minus-same-information training at 20% versus 50% exploration, with privileged share fixed at 10%. Fixed episode forecast squared-error gains versus step, zero and length-only forecasts; both task lines against neutral after exact normative reference removal.

**Qualification and numerical requirements.** Original competence gate preserved; 56 historical levels and 12 forecast means reproduced. Nine paired-seed tests with Holm correction; descriptive subgroup, loss and cancellation sensitivities. No probe rows treated as independent training replicates.

**Historical result.** Published aggregate training and simulator results reproduced; earlier ratios and gates unchanged.

**Current interpretation.** Episode forecast beats step and zero in both worlds and equal-world average. All three advantages over length-only are unresolved. Most full-panel gain over zero arises at empty histories. Mixture-induced absolute excess remains positive at both exploration rates and is larger at 20%.

**Archive availability and feasibility.** Completed; public derived seed blocks permit independent numerical reconstruction without private transcripts.

**Already analyzed.** PB_analysis contains sealed metrics, plot, 24 seed blocks and metadata; independent checker reconstructs movement and all nine tests.

**Dependence.** Uses TLD/B2/PB_E3A training runs, including E010. Retrospective, shared probe panel; not fresh training or a planning test.

**Limits.** Twelve seed blocks conditional on a quota-balanced panel with repeated history-query pairs. No environment-sampling inference, unique internal mechanism, or probe-to-planner causal identification.

**Sources.** PB_analysis/report.md; PB_analysis/metrics.json; training_results.md; reviews/PB_RESULTS_REVIEW.md

