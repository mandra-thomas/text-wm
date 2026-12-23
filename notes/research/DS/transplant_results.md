# Distortion transplantation: environment-dependent transfer and limited harm forecasting

23 December 2026. Retrospective CPU analysis; protocol and code frozen at `d2bcf9366341bfc6713495a274af7d3281936556`, annotated tag `research-TRANSPLANT-frozen-2026-12-23`. Independent design and code review preceded execution; 16 planted tests passed. Forecast and evaluation stages completed in 6.21 and 15.25 seconds. New GPU cost: zero.

The experiment asks whether a model makes different decisions because its predictions change more with a task line, because its existing decision margins are more vulnerable to a change, or because these two features interact. We crossed the archived predictions of Qwen3.5-9B and Gemma-4-31B-it on identical states and candidate actions. The main result is environment dependence: ALFWorld shows a positive interaction between the donor of the change and the recipient decision rule; crafting shows much stronger transfer of the donor effect. Development-based forecasts improve prediction of switches in several comparisons but do not establish a general explanation of episode-level harm. In particular, the forecast gets Gemma’s crafting benefit wrong.

## What was crossed, fitted and held out

The reference is either the prompt with its task line omitted (blind) or the prompt with a neutral task line. The two named task conditions are the true task (aware) and a different task (swapped). Each recipient supplies its reference score minus its own reference cutoff, called its decision margin. The donor supplies its measured task-induced score change and its reference-minus-target cutoff change. Adding those quantities constructs a diagnostic hybrid decision rule. A self-donor reproduces the original target decision exactly. Each recipient’s margin is divided by its own blind-development standard deviation, and each donor’s score and cutoff changes by the donor’s; a separate development-only logistic transformation and raw log odds provide sensitivity analyses. Hybrid scores are not calibrated beliefs.

The primary policy selects the earliest candidate above a cutoff fitted to allow at most ten percent false positives among failing development candidates, with the original rank-one fallback. Its cutoffs are fitted separately by model and prompt condition. We also separate score-only and cutoff-only contributions, test a twenty-percent policy and a maximum-score policy, equalize absolute margins while preserving acceptance signs, match development perturbation amplitudes, and shuffle changes within menus or whole same-size vectors within games.

ALFWorld uses 60 development games (1,423 states, 2,857 candidates) and 71 evaluation games (1,647 states, 3,231 candidates). Crafting, recorded as DepDAG, uses 60 qualification games (401 states, 2,005 candidates) and 81 evaluation games (552 states, 2,760 candidates). CED’s reserved games are excluded before candidate values are exposed. These evaluation games were already inspected in earlier research: they are held out from fitting here, not a fresh confirmatory population.

The outcome is the sum of failing selections over fixed logged states, averaged equally across games. A positive difference means more failing selections. This does not rerun trajectories after an action changes. Intervals use 2,000 paired game bootstrap samples conditional on the fitted transformations. Only the four primary ALFWorld factorial summaries receive simultaneous 95% bands; cell intervals, other contrasts, controls and crafting comparisons are descriptive percentile intervals. Development-fit uncertainty is not included.

## Primary cross-model matrices

Each entry is a change from the recipient’s own task-omitted decisions, in failing selections per logged game. The donor contributes the true-task score and cutoff changes. The diagonal entries are the original models; off-diagonal entries are the hybrids.

### ALFWorld

| Reference decision margins | Qwen change | Gemma change |
|---|---|---|
| Qwen3.5-9B | +0.831 [+0.366, +1.366] | +0.014 [-0.211, +0.211] |
| Gemma-4-31B-it | +0.014 [-0.155, +0.212] | -0.085 [-0.226, +0.028] |

### Crafting (DepDAG)

| Reference decision margins | Qwen change | Gemma change |
|---|---|---|
| Qwen3.5-9B | +0.469 [+0.222, +0.716] | -0.136 [-0.235, -0.037] |
| Gemma-4-31B-it | +0.753 [+0.531, +1.000] | -0.185 [-0.333, -0.049] |

In ALFWorld, neither hybrid carries the large native Qwen effect as its point estimate. Their intervals are too wide to establish equivalence to a small effect. The interaction is +0.718, with simultaneous interval [+0.169, +1.268]. The average recipient and donor contributions are both +0.458, each with simultaneous interval [−0.092, +1.007]; their difference is 0.000 [−0.549, +0.549]. Thus this does not resolve a general “baseline competence versus distortion” ordering. The interaction is a property of these constructed rules, not identification of an internal mechanism.

Crafting gives a different result. Qwen’s changes cause more failing selections on both recipients; Gemma’s changes reduce failures on both. The donor contribution is +0.772 [+0.580, +0.988] and the recipient contribution is −0.117 [−0.309, +0.080]. The recipient-minus-donor difference is −0.889 [−1.148, −0.642]. The logistic-scale difference remains negative, −0.420 [−0.630, −0.210]; the raw-scale interval includes zero. This supports a donor contribution under the two development-derived scales for this policy and environment. It does not establish a model-wide ordering independent of scale, policy or environment. Crafting’s interaction itself reverses from −0.333 [−0.654, −0.025] under standardization to +0.309 [+0.037, +0.593] under logistic scaling; the native gap at the twenty-percent policy is −0.099 [−0.383, +0.173]. Thus the interaction’s sign and even the native ordering cannot be generalized across these choices.

## Named task lines against the neutral reference

The neutral line can itself differ from omission. The following native comparisons keep those distinctions visible rather than combining the two named lines. All values use the ten-percent policy.

| Environment / model | Neutral minus omitted | True task minus neutral | Different task minus neutral |
|---|---|---|---|
| ALFWorld / Qwen3.5-9B | +0.070 [-0.225, +0.338] | +0.761 [+0.239, +1.352] | +0.225 [-0.141, +0.606] |
| ALFWorld / Gemma-4-31B-it | -0.085 [-0.225, +0.014] | +0.000 [-0.085, +0.085] | +0.056 [-0.056, +0.183] |
| Crafting / Qwen3.5-9B | -0.074 [-0.235, +0.086] | +0.543 [+0.321, +0.778] | +0.901 [+0.605, +1.185] |
| Crafting / Gemma-4-31B-it | -0.062 [-0.148, +0.025] | -0.123 [-0.259, +0.000] | +0.111 [-0.012, +0.247] |

ALFWorld’s true-task Qwen effect persists against neutral; the different-task comparison’s interval includes zero. Transferring Qwen’s true-task change onto Gemma’s neutral margins gives +0.296 [+0.099, +0.549], unlike the +0.014 point estimate against omission. Therefore “Gemma is immune to Qwen distortions” is not supported. Crafting preserves the stronger donor pattern against neutral, while Gemma’s native true-task benefit has an interval ending at zero.

## Harm, rescue and unchanged outcome

A switch can replace a working action with a failing one (harm), replace a failing action with a working one (rescue), or preserve the binary outcome. The net failure change subtracts rescues from harms. These native true-task versus omission counts receive equal reporting space.

| Environment / model | Harm per game | Rescue per game | Same-outcome switches per game |
|---|---|---|---|
| ALFWorld / Qwen3.5-9B | +1.099 [+0.676, +1.634] | +0.268 [+0.127, +0.423] | +2.310 [+1.690, +3.000] |
| ALFWorld / Gemma-4-31B-it | +0.042 [+0.000, +0.099] | +0.127 [+0.028, +0.268] | +0.268 [+0.155, +0.380] |
| Crafting / Qwen3.5-9B | +0.864 [+0.667, +1.074] | +0.395 [+0.259, +0.543] | +1.346 [+1.111, +1.580] |
| Crafting / Gemma-4-31B-it | +0.062 [+0.012, +0.111] | +0.247 [+0.135, +0.383] | +0.037 [+0.000, +0.086] |

Gemma’s crafting improvement is observable here: rescues exceed harms. Its estimated chosen-action one-step regret change is −0.049 [−0.136, +0.025], so fewer failing selections do not establish lower decision regret. Qwen’s crafting regret change is +0.148 [−0.136, +0.432]. ALFWorld regret uses the archived oracle proxy, not an exact expected utility reference; its corresponding Qwen and Gemma intervals also cross zero.

## What the controls distinguish

Equalizing absolute recipient margins reduces the ALFWorld recipient contrast by +0.415 [+0.176, +0.669]. Matching donor perturbation amplitude reduces its donor contrast by +0.190 [+0.028, +0.359]. Thus both margin geometry and perturbation size contribute to this diagnostic. Neither intervention isolates baseline competence as an internal cause. Matching amplitude in crafting reduces the donor contrast by +0.451 [+0.290, +0.605], while equalizing margins does not clearly reduce the recipient contrast.

Permuting score changes among candidate positions within each menu reduces native Qwen ALFWorld harm by +0.450 [+0.209, +0.754]; moving whole vectors among same-size states within a game changes it by +0.059 [−0.178, +0.282]. These controls distinguish alignment within a menu from the assignment of whole vectors to states. They do not establish that one mechanism is absent. In crafting, both shuffles remove much of Gemma’s benefit: actual minus shuffled failure changes are −0.185 [−0.301, −0.079] and −0.245 [−0.367, −0.136]. The benefit therefore depends on alignment that a global amplitude alone does not preserve.

No threshold-only explanation meets the registered joint criterion. In ALFWorld, the native Qwen score-only effect is +1.254 [+0.746, +1.860] and its cutoff-only effect is −0.141 [−0.380, +0.042]; their nonlinear combination gives +0.831. In crafting, a cutoff contribution is substantial, but the score-only gap is not below the predeclared half-gap criterion. The policy sensitivities and all five contrasts are retained in the numerical supplement.

## Predictions sealed before evaluation

For every reference menu, the forecast draws uniformly from same-size development donor vectors and predicts the probability of selecting each candidate rank. Blind-reference forecasts were sealed before loading evaluation neutral scores; neutral-reference forecasts were sealed before target scores and labels. The saved predictions are then scored without refitting. Two ALFWorld menus require the prespecified size fallback, and 779 of 1,647 menus are singletons; crafting has neither limitation. Supported-only and multi-action-only diagnostics are retained.

The first endpoint scores the predicted probability of any switch. Its comparator is the development switch rate for the same menu size and recipient/donor pair. The second predicts a signed failure increment by combining the sealed rank probabilities with supplied evaluation labels. This is a prediction conditional on known candidate feasibility, not a forecast of feasibility. The comparator predicts zero change in every game. Negative loss differences favor the transplant forecast.

| Environment / native model | Switch Brier loss minus size-only | Predicted net failures per game | Observed net failures per game | Absolute error minus zero-change forecast |
|---|---|---|---|---|
| ALFWorld / Qwen3.5-9B | -0.028 [-0.040, -0.016] | +0.779 [+0.453, +1.152] | +0.831 [+0.366, +1.366] | -0.210 [-0.585, +0.192] |
| ALFWorld / Gemma-4-31B-it | -0.0042 [-0.0103, -0.0002] | -0.004 [-0.048, +0.036] | -0.085 [-0.226, +0.028] | +0.008 [-0.037, +0.048] |
| Crafting / Qwen3.5-9B | -0.040 [-0.052, -0.028] | +0.275 [+0.119, +0.438] | +0.469 [+0.222, +0.716] | -0.130 [-0.276, +0.016] |
| Crafting / Gemma-4-31B-it | -0.002 [-0.010, +0.004] | +0.113 [+0.069, +0.161] | -0.185 [-0.333, -0.049] | +0.102 [+0.050, +0.154] |

ALFWorld switch forecasts improve on the size-only baseline for both models, but neither signed-error comparison clearly improves on zero. Crafting’s Qwen switch prediction improves, but its episode-level absolute-error comparison again includes zero. The Gemma crafting forecast predicts harm rather than the observed benefit and is worse than zero by +0.102 [+0.050, +0.154]. This is an explanatory forecast failure, not a result to repair by refitting on these episodes. The original failed HX prediction also remains failed. There are descriptive forecast successes elsewhere: for Qwen’s different-task crafting contrast, absolute error improves over zero by −0.244 [−0.405, −0.075] against omission and −0.281 [−0.426, −0.132] against neutral. The negative true-task findings therefore do not justify saying that every harm forecast fails.

## Probability losses and implications

A single blind-development logistic map per model was applied to every native condition. Its slopes are interior to the specified bounds. Qwen’s true-task Brier loss rises versus omission by +0.0151 [+0.0099, +0.0203] in ALFWorld and +0.0494 [+0.0403, +0.0581] in crafting. Against neutral, the true-task increases are +0.0156 [+0.0113, +0.0206] and +0.0543 [+0.0449, +0.0636]; the different-task increases are +0.0134 [+0.0081, +0.0192] and +0.0799 [+0.0693, +0.0911]. Gemma’s Brier differences include zero in all those comparisons. The full metrics retain log loss and absolute error as well. These are losses against archived binary labels, not proper-score regret against a known conditional probability. Calibration on blind development does not guarantee calibration in a new condition. Gemma’s crafting mean absolute probability error increases by +0.0026 [+0.0005, +0.0049] even as failing selections decrease; the decision benefit is not evidence of improved probability accuracy. Conversely, Qwen’s crafting one-step regret increases against neutral for the true task by +0.333 [+0.025, +0.642] and the different task by +0.802 [+0.444, +1.148]. Different references and decision losses must remain separate.

The manuscript can use this result to reject a universal account in which model identity alone determines robustness. The association between donor changes, recipient margins and decisions depends on environment, reference and policy. It cannot claim an identified state-inference mechanism, causal mediation, or closed-loop benefit or harm from these fixed menus.

The next high-value step is the reviewed ADR forecasting extension: fit positive-dynamics responses on separate target families, then predict zero and reversed dynamics, with strict forecasts separated from reconstruction using held-out probes. The present failure also motivates a targeted future test of which candidate receives a change—its correctness and position relative to the decision boundary—rather than another broad context-effect sweep. Any such test needs a fresh, reviewed held-out design; these evaluation games must not become a tuning set disguised as a new confirmation.

## Artifacts

- [Frozen protocol](transplant/design.md) and [analysis code](../../../wf/research/ds_pa/transplant.py).
- [Sealed forecasts and input hashes](transplant/forecast/inputs.json), [forecast checksums](transplant/forecast/SHA256SUMS).
- [Complete metrics](transplant/evaluate/metrics.json), [paired per-game quantities](transplant/evaluate/per_game.json), [numerical report](transplant/evaluate/report.md), [evaluation checksums](transplant/evaluate/SHA256SUMS).

All original studies, gates and verdicts remain unchanged. No new GPU jobs were submitted for this analysis.
