# Can cross-action residual covariance forecast decision harm?

## Paper A verdict

Learning the cross-action covariance yielded no useful improvement in predicting the chosen action, a switch, or a harmful switch on these CED-Craft menus. The Gaussian choice forecasts share rank-specific score shift means and variances. Adding covariance slightly worsened choice loss for both models. It slightly improved switch loss for Qwen3.5-9B, with an interval spanning zero. For harmful switches the gain was negative for Qwen and near zero for Gemma-4-31B-it. Covariance did not help explain the observed difference in harm, benefit or signed regret between the models.

The new direct Qwen forecaster did beat the parent comparator chosen on learner games, which used the estimated mean shift. The matched independence forecast beat that comparator too. A previously frozen predictor that models switch, a change in regret given a switch, and the direction of a change had lower harm loss than either new direct Gaussian forecast. This difference between predictors is substantially larger than the covariance effect.

## What the test isolates

We used the archived yes/no crafting scores on fixed menus of five ordered proposals. Separate sets supplied thresholds (18 games), fits (42 games) and evaluation (552 menus across 81 previously opened games). The original projector excluded 69 reserved games before decoding scores and labels. All five directed task-line contrasts use the original line-specific conservative false-positive thresholds. The primary contrast shows the actual crafting goal compared with omitting the task line. The workshop's feasibility rule depends on the inventory, bins and recipes. The goal informs the proposer and determines terminal success and local regret. Its irrelevance is specific to the feasibility label given the fixed input.

The forecasts share a training-only estimate of the expected score change at each proposal rank. A residual is the score change left unexplained by that estimate. The matched Gaussian forecasts use the same means, rank-specific variances and reference input. The covariance arm changes how the simulated errors at different ranks move together. Both arms select the first raw simulated score strictly above the target's cutoff, with rank one on all rejections. We lock each forecast before the evaluator joins its target scores and outcome. A residual common to all scores can affect first acceptance despite preserving their ordering.

The primary measure is Brier loss for any increase in local regret, averaged within game and then equally across games. Brier loss is the squared error of an event probability. Multiclass choice loss sums squared errors across the five rank probabilities. A positive reported gain means lower loss under covariance. The simultaneous primary intervals use 4,000 paired whole-game draws and Bonferroni adjustment for the two model comparisons. Diagnostic intervals are pointwise and conditional on the fitted models. Four reduced learner refits check sensitivity to the training games.

The variance diagnostic tests whether modeling a shared error helps predict the size of the error in a score difference. For two ranks, its target follows from

$$
\operatorname{Var}(e_j-e_k)=\operatorname{Var}(e_j)+\operatorname{Var}(e_k)-2\operatorname{Cov}(e_j,e_k).
$$

We use squared centered residual differences on the evaluation menus to score the predicted second moment. This is upstream of the threshold policy. It cannot by itself show predictive improvement for switch probabilities or for the cost of a switch.

## Main results on actual task versus omission

Showing the actual task changed 189 of 552 Qwen choices in 75 games. Of those choices, 72 became worse in 48 games, 63 improved in 43 games, and 54 changed at equal cost in 43 games. Gemma changed 27 choices in 22 games. Six became worse, five improved, and sixteen changed at equal cost, in six, five and thirteen games respectively. The respective game-balanced observed increases in local regret were 0.02201 and 0.00386 interactions per menu.

| Model | Harmful menus / games | Independent harm Brier | Covariance harm Brier | Gain, simultaneous 97.5% interval | Learner-selected existing comparator |
|---|---:|---:|---:|---|---|
| Gemma-4-31B-it | 6 / 6 | 0.012466 | 0.012463 | +0.000003 [-0.000004, +0.000011] | reference margins and structure 0.012966 |
| Qwen3.5-9B | 72 / 48 | 0.114811 | 0.114991 | -0.000180 [-0.000439, +0.000067] | mean shift 0.124689 |

The simultaneous intervals rule out a gain as large as 0.002 Brier for these fitted models on this open population. Gemma's six positive games still give limited information about recognition of harm events under other exposure conditions. Four reduced-learner refits yielded harm gains from −0.000683 to −0.000081 for Qwen and −0.000008 to +0.000006 for Gemma. These ranges describe fit sensitivity, separate from the fixed-fit intervals. Resampling the held-out learner differences to 81 games gave projected ranges of [−0.000489, +0.000119] and [−0.000001, +0.000016] respectively.

For Qwen, the reduction against the learner-selected parent mean-shift model was 0.009697 Brier [0.003734, 0.015660]. The learner prevalence and parent intact donor forecasts had losses of 0.115481 and 0.124731. The earlier factorization using predicted switch likelihood scored 0.110519. With the factorization held comparable across the new Gaussian arms, independence scored 0.107635 and covariance scored 0.107752. The model form improved the point loss while off-diagonal covariance added no lift. For Gemma, the reduction against the learner-selected structure fit was 0.000502 [−0.000644, 0.001930]. Its previous intact donor forecast scored 0.012333, its prevalence control 0.012599 and its earlier switch-based factorization 0.013150. These latter comparisons report absolute losses of prespecified controls without choosing a winner from evaluation data.

Qwen's covariance forecasts put an average harm probability of 0.1607 on a population with rate 0.1324. In its 0.6 to 0.8 probability bin, the fitted mean was 0.703 and the observed rate was 0.322. Gemma's average was 0.00544 against 0.01276 observed, with 550 of 552 menus in the lowest bin. The independence calibration curves were nearly identical. Restricting the diagnostic to reference decisions with zero regret leaves 365 Qwen menus and 392 Gemma menus. A benefit is mechanically impossible there. The harm gains in that stratum were −0.000088 and +0.000010 respectively, with both intervals spanning zero. Giving the evaluator true costs and aggregating predicted rank probabilities improved harm Brier substantially for both models, to 0.06684 for Qwen and 0.00933 for Gemma in the covariance arm. The matched oracle losses with independence were 0.06704 and 0.00932. This diagnostic uses true costs only when the evaluator maps rank probabilities to harm.

### Choice, benefit and signed regret

The Qwen choice gain was −0.000325 [−0.001515, +0.000803] and its switch gain was +0.000123 [−0.000332, +0.000596]. Gemma's choice gain was −0.000018 [−0.000071, +0.000030] and its switch gain was −0.000023 [−0.000064, +0.000011]. Benefit forecasts and signed-cost errors moved little under the covariance edit. The two factorized forecasts scored 0.23342 and 0.23344 signed-cost MSE for Qwen, below zero's 0.24277. The earlier factorized forecast scored 0.02130 for Gemma, below either matched direct Gaussian model and close to zero's 0.02165. Those are point-loss comparisons.

| Model | Choice Brier, independent / covariance | Switch Brier, independent / covariance | Benefit Brier, independent / covariance | Signed cost MSE, independent / covariance | Signed cost MAE, independent / covariance |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B-it | 0.084657 / 0.084676 | 0.042452 / 0.042475 | 0.009439 / 0.009438 | 0.027248 / 0.027234 | 0.096861 / 0.096853 |
| Qwen3.5-9B | 0.370803 / 0.371127 | 0.144941 / 0.144817 | 0.091935 / 0.091932 | 0.268186 / 0.268455 | 0.374419 / 0.374903 |

### Residual and simulation diagnostics

Rank-specific covariance reduced squared loss for the second moment of pairwise residual differences by 0.00264 for Qwen [−0.01251, +0.01829] and 0.32490 for Gemma [−0.46416, +1.16235]. The raw loss scales were 3.27885 and 913.37539 under independence, so the gains are small even within model. The individual rank-pair gains went both ways. A single equicorrelation had lower second-moment loss than rank-specific covariance in Qwen and near-independent loss in Gemma. Its gain on primary harm was −0.000170 for Qwen and +0.000003 for Gemma. Keeping whole empirical instead of independently sampled rank residuals changed harm Brier by −0.000128 and −0.000033 respectively, expressed as gains. In the shared logistic fit, the Qwen point gain changed sign to +0.000183 and the Gemma gain remained +0.000002. None of these estimates support a useful harm increment.

The weighted residual sample had about 246 effective menus per model. All five marginal scales were positive, and the fitted shrinkage covariance had eigenvalues from 0.406 to 0.805 for Qwen and 2.933 to 7.590 for Gemma, on their respective raw score scales. Absolute rank bias was at most 0.063 for Qwen and 0.173 for Gemma. Residual second moments differed by visible context. Across Qwen ranks the craft-to-gather ratio ranged from 6.73 to 17.68, and the high-to-low reference-margin ratio ranged from 0.19 to 0.57. For Gemma the respective ratios were 0.60 to 7.18 and 0.52 to 11.20. Task-mention cells were too sparse across games to interpret by rank. These are learner diagnostics under a pooled covariance model.

The maximum discrepancy between the independent simulation and the analytic rank probabilities was 0.00110 for Qwen and 0.00041 for Gemma at 8,192 draws, falling to 0.00026 and 0.00007 at 32,768 draws. The independent empirical samples matched the exact weighted rank means within 0.00069 raw-score units and standard deviations within 0.00345 across the primary fits. Increasing Gaussian evaluation draws changed the Qwen primary harm gain from −0.000180 to −0.000196 and the Gemma gain from +0.00000298 to +0.00000287. The numerical sensitivity leaves the practical conclusion unchanged. An individual rank probability could change by as much as 0.00302 in Qwen or 0.00198 in Gemma, so the tiny observed differences should be interpreted at the reported aggregate precision.

## Does covariance explain the model gap?

| Target, Qwen minus Gemma | Observed | Independent | Covariance | Swapped correlations | Absolute gap error reduction with covariance, 95% interval |
|---|---:|---:|---:|---:|---|
| Harm probability | +0.119636 | +0.155203 | +0.155275 | +0.155864 | -0.000072 [-0.000351, +0.000196] |
| Benefit probability | +0.101484 | +0.069443 | +0.069281 | +0.068739 | -0.000162 [-0.000312, +0.000011] |
| Signed regret | +0.018151 | +0.088172 | +0.088375 | +0.089528 | -0.000203 [-0.000609, +0.000199] |

The models differed more in gross harm and benefit than in the signed balance between them. Both Gaussian forecasts overpredicted the observed harm gap by about 3.6 percentage points, underpredicted the benefit gap by about 3.2 points, and overpredicted the signed gap by about 0.070 interactions per menu. Changing covariance slightly enlarged all three absolute errors. The paired difference in harm Brier gains, Qwen minus Gemma, was −0.000183 [−0.000407, +0.000031]. This loss interaction and the gap in aggregate event rates answer different questions. Exchanging only the fitted correlations, keeping recipient scales and its mapping fixed, left the gaps close to the native-covariance values. The swap had full five-rank support for both models. These comparisons are diagnostics for two selected models on the same menus.

## Other displayed task lines

| Model and displayed line versus reference | Harm menus / games | Matched harm Brier gain, pointwise 95% interval |
|---|---:|---|
| Gemma-4-31B-it, actual task versus neutral exploration | 5 / 5 | -0.000001 [-0.000003, +0.000001] |
| Gemma-4-31B-it, neutral exploration versus omission | 9 / 9 | +0.000014 [-0.000004, +0.000042] |
| Gemma-4-31B-it, different task versus omission | 10 / 9 | -0.000003 [-0.000011, +0.000004] |
| Gemma-4-31B-it, different task versus neutral exploration | 10 / 9 | +0.000001 [-0.000000, +0.000001] |
| Qwen3.5-9B, actual task versus neutral exploration | 84 / 54 | -0.000535 [-0.001116, +0.000039] |
| Qwen3.5-9B, neutral exploration versus omission | 14 / 13 | +0.000017 [-0.000144, +0.000192] |
| Qwen3.5-9B, different task versus omission | 108 / 63 | -0.000152 [-0.000430, +0.000126] |
| Qwen3.5-9B, different task versus neutral exploration | 122 / 68 | -0.000111 [-0.000461, +0.000228] |

## Scope, custody and paired two-box extension

These are local changes on earlier recorded visits. Regret assumes an optimal continuation after the chosen action. The study does not measure closed-loop episode costs. The original reference and outcome panels were matched by pinned identity, ordered actions and history. There were zero duplicate evaluation history hashes. Each contrast used only its reference scores when constructing forecasts. The forecast process staged both permitted reference panels and enforced this through contrast-specific inputs and schemas.

The forecast SHA-256 is `4aa8349cabc9dd266c8d87912a6b4b17a95af687ddb249893173fa1f7d47a94d`. The frozen file manifest's SHA-256 is `1f81e4b49e8df59f0335d34846eddd16972776829d2a7aae854f7c56dcdf94ee`. The code and [reproduction commands](README.md) use the exact projection pins and parent source. The locked forecast and each game's sufficient statistics are private artifacts. All 23 focused and inherited tests passed. The separate result check reproduced counts and losses from the game statistics. No new model inference was involved.

The existing two-box work supplies the shared tie coin, neutral queries and the published same-marginal dependence sensitivity. No qualified native paired development and disjoint evaluation release was found. The small tested pair-probability hook uses the parent's tie rule. In an admitted paired adaptation it can take the held-game residual covariance estimated on development families, using the candidate margin and residual difference variance. The required missing input is a decision-qualified paired fit release with common nonlinear support and a disjoint sealed evaluation release under the parent roster and family checks. Three reciprocal single-action dyads and a one-family technical fixture cannot supply that comparison.
