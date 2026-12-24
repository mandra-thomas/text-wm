# Supplementary EPROC protocol, 24 December 2026

Frozen before access to any EPROC scores. This supplement is descriptive. It spends no inferential slots, supplies no alternate route to admission and makes no change to the original design, sample sizes or release sequence. The native source is `research/eproc-extension-execution-2026-12-24` at `2165a7a3e4bbc18591b03fb06cfee9a9448853be`. The design under `notes/research/evidence_processing_2026-12-23` governs. Use the original scoring, tensor, gate, oracle, generator and mapping implementations. Development is descriptive. Predictive evaluation here requires disjoint fresh families, an authorized release and the original confirmation checks. All four models, frequency and percentage panels, success, oriented failure and their within-cell mean stay separate. Smoke contributes no observations. For failed checks report not assessable. Never open an unreleased or failed panel for these supplementary analyses.

## What a common readout implies

Consider one family, sensor mapping and readout. Within the half-prior grid allow any latent score for each report, any task offset, and any nondecreasing readout. These parameters can change across items. Denote the scores by

$$
L_{gk}=F(x_k+b_g).
$$

For each strictly higher score require its additive latent value to exceed the lower one by at least one. All variables are free and a common rescaling makes the unit gap immaterial on finite support. Tied observed outputs impose no order. Feasibility is necessary and sufficient for this noiseless class because sorting the latent values permits a nondecreasing staircase through all observations. Also check a sensitivity version imposing only observed gaps greater than the original materiality margin. Infeasibility there rules out explaining the whole item with score perturbations of at most half that margin each. Feasibility there proves only consistency of these separated comparisons. The margin is a sensitivity choice, not an error bound. Record violation frequencies over mappings within families. Separately report strict same-item opposite responses against the genuinely uninformative report for every task pair, report and orientation. Show the fraction with the same direction on both questions within mapping, and on every mapping in a family. Use both zero and the materiality margin as strict response thresholds. Preserve frozen simultaneous mean decisions separately. Opposing marginal means do not imply a single item reverses. These tests constrain a scalar additive shift with context-independent report representation. They do not localize a hidden mechanism, exclude arbitrary inference, or establish a specific weighting model.

## Equivalent posterior paths

Group all 25 prior and report cells by exact reduced oracle probability. Use every unordered within-group pair, earlier path defined by the lower prior. Omit singleton classes. For each named task separately and within mapping, compute

$$
C_g=L_g(p_1,k_1)-L_g(p_2,k_2),\qquad
\Delta C_g=C_g-C_N.
$$

Here the neutral task is exploration. Save each path contrast, its neutral reference, the signed and absolute paired differences and the fraction with opposite path orders. Keep individual family and mapping differences. A posterior-only representation predicts identical levels across paths even after any fixed task shift and common readout. Unequal internal encoding of prior and evidence followed by a common nonlinear readout can instead give a nonzero paired difference. An actual within-item path order reversal further constrains even arbitrary common path encoding with a fixed task offset. Fit on development, then predict the held-out paired difference from the two forecast task shifts described below. Report absolute and squared errors and paired differences in loss. Use both full and shared nonlinear support.

## Ranking two separately queried opportunities

Use the admitted half-prior frequency base even when prior extensions are unavailable. Pair families in increasing index order, greedily taking the first unused partner with interchanged target and other objects and the same Find or Locate wording. No family may occur twice. This deterministic matching is maximum cardinality within each reciprocal object and wording stratum. Both menus contain the same tasks, though display order, rooms and sensor codes can vary. With the left object named, use the matching score on the left and the other-object score on the right. Swap these assignments for the right object. The selected objective sentence is literally identical across both prompts of a decision. Neutral always uses exploration on both. Enumerate all 25 ordered report pairs, paired mapping indices and both named directions. Preserve each strength pair and direction and show their equally weighted average. No natural frequency claim. These separate box judgments do not measure a planner seeing both options, an informative task, or a settled state. Those require fresh prompts.

Compare left-minus-right score margins to zero. Strict switches require opposite nonzero signs. Count neutral and named ties separately. Use a fair coin in expected regret when tied. With oracle probabilities from independent box experiments and equal payoff for success,

$$
R=\max(p_L,p_R)-[q p_L+(1-q)p_R],
$$

where the left choice probability is one, one half or zero. Report both regrets, named minus neutral regret, harmful and helpful changes, neutral and named margins, each opportunity's shift relative to exploration, and the switch rate. Include equal true probabilities. A tie transition may change regret without counting as a strict switch.

## Held-out comparison

Use only observed neutral scores and design fields on evaluation families for forecasting. Never use a held-out named intercept. Fix these forecasts separately by orientation using all development families, with equal mapping weights. Predict the named minus neutral shift for each opportunity.

1. Constant naming bias uses each task's mean shift at the half-prior zero report.
2. Confidence and margin fits ordinary least squares to half-prior shifts separately by task using an intercept, neutral score and absolute neutral score across reports. The pair prediction differences these scores and adds the neutral margin. This restricts confidence dependence to piecewise linear slopes and uses no report labels at evaluation.
3. Common nonlinear mapping uses the original neutral knot fit over the prior grid. Learn a constant latent shift per task by averaging inverse-score differences from the half-prior zero report on jointly supported mappings within qualifying families, then equally over families. Translate each held-out neutral inverse by this shift. Never clip or extrapolate. This supplementary predictor differs from the native observed-intercept analysis.
4. Task-dependent response uses each development mean shift by task, prior and report. It can absorb arbitrary task-dependent patterns on the grid. An advantage need not be evidence weighting.

Use deterministic predicted switch error, false positives and negatives, absolute and squared error in incremental regret and error in named margin. Report task-dependent loss minus each comparator loss. Errors are descriptive. No model selection. For the common mapping require the original monotonicity gate and support on both training and evaluation for each cell needed by a comparison. Jointly require at least three of five mappings in at least half the units and at least 24 units in each split. For ranking the training check uses individual families supporting both component predictions and the evaluation check uses disjoint dyads. Treat these dyad checks as additional restrictions, never as replacing the original stage gates. Show denominators and report unsupported cells separately. Retain all simpler predictors on full support. Never pool incomplete nonlinear cells into a grid-wide comparison.

For scalar summaries use descriptive paired Student intervals at 95 percent over independent family or dyad means conditional on the fixed trained predictor. Suppress intervals at zero variance or fewer than two units. They do not propagate training uncertainty, account for multiple testing or replace the original refit bootstrap. No new confirmation decisions or inferential guarantees. Keep development and evaluation strictly separate. Do not use development fit errors as forecasts. No native joint-prompt launch follows automatically.
