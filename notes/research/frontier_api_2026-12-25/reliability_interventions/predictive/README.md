# Which families will use a stronger cue correctly?

A weaker assignment rule can reveal which families a checkpoint will get right even when extrapolating by the known change in log odds predicts the wrong number of successes. On Gemma-4-31B's box labels, that extrapolation predicts correct ordering in **all 96 families** before inspection. The observed count is **71**. Nevertheless, its continuous margin puts a correct family above an incorrect one in 91.7% of the comparisons, counting ties as half. After a noisy empty inspection it predicts 95 correct, observes 56, and achieves 88.5% discrimination.

These are retrospective analyses of fixed historical scores. The strong outcomes and the earlier [weaker-law analysis](../history/) were already known. We withheld each test family, both nouns and the relevant cue wording from model fitting. We also evaluated an extrapolation that uses no strong scores from any family. All decisions in this analysis are induced by a fixed score rule. No independent action responses enter these forecasts.

## Why the forecast can discriminate despite the wrong sign

The two names refer to the attempted object or a different object. The favorable law makes a target name evidence for success. The reversed law makes it evidence against success. Let $D_+$ and $D_-$ denote the target-minus-other gaps in the checkpoint's success score under the two laws. The persistent component, responsive component and margin are

$$
B=(D_++D_-)/2,\qquad R=(D_+-D_-)/2,\qquad M=R-|B|=\min(D_+,-D_-).
$$

A positive margin requires both strict orderings. Moving from 75/25 to 90/10 doubles the exact likelihood contrast. Keeping the persistent component fixed and doubling the responsive component yields a testable forecast. For Gemma labels it extrapolates a mean margin of 10.545 nats before inspection and 5.087 after a noisy empty report. The observed means are 2.835 and 0.906. The sign test misses the families where the response falls short.

A further simplification matters for the interpretation. Across both fully screened checkpoints, both histories, and objectives and labels, the weak persistent component is never negative. In all 768 family-condition cells, the extrapolation therefore equals a linear contrast of the original weak gaps. The strong margin also equals the negative reversed gap in every cell.

$$
\widehat M=2R_{.75}-|B_{.75}|=\tfrac12D_{+, .75}-\tfrac32D_{-, .75},
\qquad M_{.90}=-D_{-, .90}.
$$

The decomposition is useful for stating the hypothesis. These data cannot show that it carries extra information over that raw linear contrast. We checked equality before and after refitting the calibration. Rotating the two standardized raw gaps while keeping the penalty identical also leaves predictions unchanged across the full seven-checkpoint analysis, within numerical precision.

## Forecasting label ordering

For each family the target is whether both strong orders are correct. The Brier score is mean squared error of the predicted probability, so lower is better. Each column uses the weak observations in the indicated history. The same-history regressions learn only from other families in that history. The calibration learns the frequency of correct ordering as an affine function of the weak extrapolated margin, clipping to the unit interval.

| Gemma-4-31B on labels | Before inspection | Noisy empty |
|---|---:|---:|
| Training-fold frequency | 0.1941 | 0.2445 |
| Neutral probes and weak accuracy | 0.1942 | 0.2091 |
| Neutral probes and raw gaps | 0.1454 | 0.1502 |
| Add the extrapolated margin to raw gaps | 0.1425 | 0.1461 |
| Add common score locations to raw gaps | 0.1538 | 0.1712 |
| Quadratic raw gaps with neutral probes | 0.1260 | 0.1381 |
| Eight nearest neighbors on probes and gaps | 0.1605 | 0.1966 |
| Carry weak ordering forward | 0.2292 | 0.2292 |
| Extrapolate and take the sign | 0.2604 | 0.4063 |
| Recalibrate the extrapolated margin | 0.1217 | 0.1490 |

Before inspection, recalibration reduces the sign rule's Brier score by 0.1387, with a paired 95% family-bootstrap interval of 0.0623 to 0.2297. The advantage over the generic quadratic model is uncertain. For calibrated minus quadratic the differences are −0.0044 [−0.0566, 0.0120] before inspection and 0.0109 [−0.0517, 0.0300] after a noisy empty report. These comparisons use 500 full refits and are exploratory. The quadratic and affine fits differ in complexity. The exactly matched raw linear calibration gives the same forecasts as the extrapolated margin.

Transfer is limited. If calibration is learned only on preinspection labels, its Brier score after a noisy empty report is 0.2026, compared with 0.1490 when trained on the latter history. Transferring in the opposite direction gives 0.1346. Learning only from preinspection objectives cannot teach a fitted classifier which labels succeed. All 96 objective families failed joint ordering, so its training outcome is constant and predicting universal failure on labels gives 0.7396. On Qwen3.8-27B all 96 objective and label families fail in both histories. A zero-error constant classifier there says nothing about discrimination.

## Does the gain carry into decisions?

The zero rule attempts when a score is strictly positive. Under reversal the target cue should induce a decline and the alternative should induce an attempt. Let $C_-$ be the average of those two scores. Correct decisions require

$$
D_-/2<C_-\le -D_-/2.
$$

A negative reversed gap alone cannot ensure this. Before inspection Gemma chose optimally on only 21 of the 71 correctly ordered label families. It declined **both** names on all 50 remaining families. After a noisy empty report the corresponding counts were eight optimal and 48 dual declines among 56 correctly ordered families. A gain in payoff relative to the objective and attainment of optimal payoff are distinct events.

We tested whether weak common score locations help **forecast** the cost of the eventual threshold crossing. For Gemma labels before inspection, using the raw gaps and neutral probes reduces reversed-regret squared error from 0.00703 for the training mean to 0.00406. The paired improvement is 0.00297 [0.00071, 0.00461]. Adding weak common locations to those predictors changes error by +0.00012 [−0.00061, 0.00127]. On Qwen3.8 labels the corresponding change is −0.00007 [−0.00131, 0.00108]. Knowledge of the actual strong location is informative by construction. Its weaker counterpart has no clear incremental benefit here.

For the **change** from objective to label we retain the levels of both weak presentations. Gemma's held-out error for new rank recovery is 0.1329 with raw gaps and neutral probes. Adding the extrapolated margins changes error by −0.0021 [−0.0080, 0.0044]. Adding common locations instead changes it by +0.0153 [−0.0069, 0.0490]. For the change in regret, adding weak locations changes squared error by +0.00036 [−0.00098, 0.00249]. The Qwen3.8 regret-change difference is +0.00102 [−0.00147, 0.00450]. The previous study used differenced predictors and a signed rank change. Its published forecasts are reproduced separately, so its estimates and these estimates should not be interchanged.

A final dependency prevents double counting. Both fully screened checkpoints make the ideal favorable-law choices for both presentations in all uninspected families. Thus a disagreement between actions at equal posteriors can only arise from a reversed-law error. With equiprobable cues, each wrong reversed action costs 0.2, and disagreement is the fraction of the two matched routes that differ. On these 384 cells reversed regret is **exactly 0.4 times disagreement**. They cannot independently validate one another. This identity need not hold after inspection or on a separately elicited behavioral task.

## Scope and next test

[Boundaries](boundaries.csv) reports every checkpoint. Only Gemma-4-31B and Qwen3.8-27B passed every executable historical house question check. Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B, Mistral-7B and OLMo-2-7B remain diagnostics where checks failed. No thresholds or gates were changed. The graded study has a different physical transition. Its [separate diagnostic](graded.csv) uses the exact outcome mapping and retains the original restriction on interpreting state-to-outcome agreement.

The hosted [intervention snapshot](https://github.com/mandra-thomas/text-wm/tree/659928bf02becae8fca8977438e6f6eb685e38bd/notes/research/frontier_api_2026-12-25/reliability_interventions/live) includes completed prediction panels for Pro and Astra, without a matched continuous weak-score and independently elicited strong-choice panel. Flash failed the new evidence-use gate. A prediction-only result cannot fill that gap. The most informative extension would freeze both the calibrated raw contrast and the nonlinear competitor before observing new families. Collect independently qualified choices at several costs and test whether weak locations forecast where behavior changes. Reusing the same thresholded scores would leave that question open.

See [methods and reproduction](METHODS.md), [all error comparisons](loss.csv), [refit intervals](refitted.csv), [calibration checks](calibration.csv), [all paired conditional intervals](contrasts.csv.gz) and the [family predictions](predictions.csv.gz).
