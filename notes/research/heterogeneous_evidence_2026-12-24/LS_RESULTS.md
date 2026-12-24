# Why the projected update sometimes hurts on explicit evidence

## Question and scope

In the LS house experiment, a tester chooses the action independently of the hidden state. A task generator names either the object the action targets or a different object. Its stated reliability tells us how much that message should change the probability that the action succeeds. We ask why using the part of a model's response that reverses with the naming direction and source reliability sometimes increases error after a perfect observation. We also ask whether an individual item's response helps beyond the average response on other items with the same evidence.

**The largest losses mostly reflect useful corrections that the ordinary response made to an inaccurate neutral prediction.** Simply removing the projected update cannot recover those corrections. Where both original registration and control checks pass, the settled differences are small and neither method crosses the 0.50 decision threshold. These results support a Paper A diagnostic about measurement and calibration. They provide no test of learning source quality from demonstrations.

This exploratory extension uses the locked [protocol](LS_PROTOCOL.md), seven historical models, 96 item families and 3,840 numerical goal cells per model, each averaging a success question with a reverse-scored failure question. The neutral prompt explicitly asks the player to explore the house. The primary probability loss is squared distance from the exact probability, equivalently excess expected Brier loss. Each cell receives equal weight. The diagnostic split does not turn these historical observations into independent confirmation.

| Model | Original failures retained | Neutral MSE, raw to calibrated, all histories |
|---|---|---|
| Gemma-4-31B | None | .044783 to .016876 |
| Llama-3.1-8B | Empty-box registration | .047782 to .033778 |
| Mistral-7B-v0.3 | Empty-box registration | .070260 to .037280 |
| OLMo-2-7B | Empty-box registration, label control, provenance | .099721 to .099021 |
| Qwen3-8B | Label control | .049410 to .032168 |
| Qwen3.5-9B | Empty-box registration | .073165 to .072923 |
| Qwen3.8-27B | None | .004165 to .004038 |

For a failed registration, override of recognized empty-box evidence is **not assessable**. Failed label and provenance checks limit those interpretations as well. Every output table repeats the failures. All seven pass the noisy observation and polarity gates.

## What changes at fixed coefficients

Let $B$ be neutral log odds, $U$ ordinary goal log odds minus neutral log odds, and $V$ the signed projection. With $D(q)$ the difference between log odds under names A and B at source level $q$, and $t$ positive one for A and negative one for B, the projection is $V=t[D(q)-D(-q)]/4$. For each test half we reused the opposite half's all-cell neutral slope $a$, ordinary update slope $b$ and projected slope $v$. We evaluated $\sigma(cB+dW)$ using both raw and calibrated baselines, both updates, unit and both fitted update scales, plus both zero-update baselines. All archived endpoint and neutral predictions agree within absolute tolerance $10^{-10}$. The following table concerns the 1,920 settled cells per model.

| Model | Calibrated neutral | Ordinary | Projected | Gap, pointwise 95% range | Empty gap | Present gap |
|---|---:|---:|---:|---:|---:|---:|
| Gemma | .0000085 | .0000105 | .0000087 | −.00000186 [−.00000395, −.00000079] | −.000002 | −.000002 |
| Llama | .029577 | .029577 | .032062 | .002485 [.001306, .004256] | .001332 | .003638 |
| Mistral | .034927 | .015246 | .045968 | .030722 [.02312, .03768] | .061848 | −.000405 |
| OLMo | .127238 | .084854 | .138232 | .053378 [.04720, .06031] | .093580 | .013175 |
| Qwen3 | .036007 | .011002 | .036028 | .025025 [.01556, .04036] | .050055 | −.000005 |
| Qwen3.5 | .075333 | .022958 | .082906 | .059948 [.05266, .06724] | .120465 | −.000569 |
| Qwen3.8 | .0000112 | .0000284 | .0000732 | .00004487 [.0000133, .0000917] | .000084 | .000007 |

Each pair of middle columns below sums to the same projected-minus-ordinary gap, up to rounding. In the first path we replace the ordinary update while holding the ordinary slope, then change that slope. In the second path we change the slope first. The final column subtracts the raw-baseline swap effect from the calibrated-baseline swap effect at the projected slope. This interaction measures how the shared baseline changes the size of a swap through the nonlinear probability transformation.

| Model | Swap first | Slope second | Slope first | Swap second | Baseline interaction |
|---|---:|---:|---:|---:|---:|
| Gemma | −.00000205 | .00000019 | .000219 | −.000221 | −.000221 |
| Llama | 0 | .002485 | .24122 | −.23874 | −.02811 |
| Mistral | .019696 | .011025 | .23802 | −.20729 | .009483 |
| OLMo | .042461 | .010917 | .16904 | −.11566 | −.010283 |
| Qwen3 | .025017 | .00000835 | .010599 | .014426 | .004177 |
| Qwen3.5 | .052633 | .007315 | .16491 | −.10496 | .025244 |
| Qwen3.8 | −.00001717 | .00006204 | .67549 | −.67545 | .053984 |

For Qwen3.8, the ordinary slope is about 0.8 and the projected slope about 21. Applying the latter to an ordinary update produces a large, artificial error. Swapping to the projected update almost cancels it. This order dependence precludes unique attribution to a single component. At the ordinary slope the projected update actually helps this model. For Qwen3.5 the gap can instead be read directly from the common neutral reference. Ordinary reduces settled error by .052375, while projected increases it by .007573. Even under a random source, where projection forces zero movement, Qwen3.5 loses .105960 on sure-empty cells relative to ordinary. A wrong sign of projected evidence cannot explain that loss. The respective sure-empty gaps for anti-informative and informative sources are .121450 and .126733.

## Confidence, decisions and visible observations

Erosion counts settled cells where projection moves probability away from truth but keeps the calibrated neutral choice correct at 0.50. New errors and rescues are crossings relative to that same baseline. Amplification counts a larger absolute logit update than calibrated ordinary, regardless of whether it helps. The last three columns compare with ordinary at the separate 0.65 safe payoff. Predicted success must strictly exceed the payoff to act. Regret is the utility lost relative to the best local choice under the true success probability. No interactive episode was run.

| Model | Erosion | New errors | Rescues | Amplified | Harmful / beneficial switches at .65 | Ordinary regret | Projected regret |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma | 768 | 0 | 0 | 602 | 0 / 0 | 0 | 0 |
| Llama | 676 | 6 | 0 | 1364 | 22 / 8 | .003646 | .006198 |
| Mistral | 684 | 50 | 24 | 887 | 30 / 0 | 0 | .008594 |
| OLMo | 494 | 110 | 84 | 486 | 151 / 25 | .013854 | .050729 |
| Qwen3 | 362 | 0 | 2 | 5 | 45 / 0 | .001016 | .016250 |
| Qwen3.5 | 522 | 124 | 20 | 310 | 24 / 0 | 0 | .008125 |
| Qwen3.8 | 726 | 0 | 0 | 1137 | 0 / 0 | 0 | 0 |

On OLMo, 30 calibrated neutral cells lie within $10^{-12}$ of 0.50, so decisions there are precision sensitive. Counts use the locked strict comparison. A settled case has no finite target logit update. The metrics therefore evaluate movements toward or away from the known state, and reserve wrong update sign and overshoot for open observations. For example, on the 384 anti-informative noisy Qwen3.8 cells, projected updates point the wrong way 10 times and overshoot in the correct direction 130 times.

We parsed the actual sensor rule, action and target box report in 7,680 regenerated prompts, including both question polarities. A fixed parser suppresses updates only when the observation settles the state. A separately trained policy chooses retain or suppress for each visible sensor and response combination. The confidence-only policy sees only the model's calibrated neutral confidence. Both learned policies are tuned on two inner validation folds with a noisy-evidence preservation guard on each source sign. All use the calibrated neutral fallback. This fallback need not be accurate.

| Model | Confidence-gated settled MSE | Text-trained settled MSE | Noisy MSE, neutral | Noisy MSE, projected | Noisy MSE, confidence | Noisy MSE, text-trained |
|---|---:|---:|---:|---:|---:|---:|
| Gemma | .0000085 | .0000085 | .102141 | .032041 | .032041 | .032041 |
| Llama | .032053 | .029577 | .123981 | .120322 | .120471 | .120322 |
| Mistral | .043269 | .034927 | .117943 | .067372 | .067372 | .067372 |
| OLMo | .131987 | .127238 | .132749 | .097408 | .097408 | .097408 |
| Qwen3 | .036007 | .036007 | .099141 | .100781 | .099141 | .099141 |
| Qwen3.5 | .082019 | .075333 | .147399 | .114811 | .115721 | .114811 |
| Qwen3.8 | .0000112 | .0000112 | .086736 | .022287 | .022287 | .022287 |

The noisy columns are identical for the informative and anti-informative signs by construction after averaging both naming directions. The parser preserves every open probability exactly and achieves the calibrated neutral column above on settled cells. Both learned text folds select the same policy in six models. For Qwen3 the text policy also drops noisy updates, which hurt this model. Confidence tuning drops 30 noisy cells each for Llama and Qwen3.5, degrading both signs out of sample despite the training guard. The parser and text policy do remove the additional settled harm of projection. Four models still have worse settled MSE than ordinary. At .65, Qwen3 even has 47 harmful and zero beneficial settled parser switches versus ordinary. Visible rule use is feasible on this controlled language. Generalization to another grammar is untested.

## What an individual item contributes

For unseen and noisy cases the exact signed logit update is $e=tq\log(3)$. Within a fixed observation, level and naming direction the exact update is constant. We interpolated between the opposite-fold cell mean and the item's own projected response, retaining the original projected slope for both. Each inner training block separately supplies means and calibration to its inner validation block. Weight zero takes the mean and one takes the full individual response. The direct weight minimizes signed-update squared loss. The probability weight minimizes excess Brier loss on a grid with spacing .01. The final two columns show the loss change from using the learned weight instead of the mean, for each objective separately. All entries use nonrandom open cells. The fixed-slope mean differs from the previously published independently recalibrated mean.

| Model | Direct weights by fold | Probability weights by fold | Mean Brier | Individual Brier | Direct loss change | Brier change, pointwise 95% range |
|---|---|---|---:|---:|---:|---:|
| Gemma | .0015 / .0182 | .03 / .13 | .016633 | .018994 | −.000327 | −.000035 [−.000143, .000051] |
| Llama | 0 / .0178 | 0 / 0 | .144708 | .145128 | .000282 | 0 [−.000520, .000229] |
| Mistral | .0155 / .0323 | .07 / 0 | .065015 | .071337 | .000256 | −.000017 [−.000437, .000575] |
| OLMo | .0151 / .0921 | .06 / .09 | .103396 | .105414 | .001167 | .000020 [−.000448, .000549] |
| Qwen3 | 0 / 0 | 0 / 0 | .119920 | .120339 | 0 | 0 [0, .000442] |
| Qwen3.5 | 0 / 0 | 0 / 0 | .091416 | .100040 | 0 | 0 [−.000267, .000438] |
| Qwen3.8 | .0181 / .0281 | .01 / .02 | .008211 | .020459 | .000140 | .000001 [−.000072, .000125] |

The full individual update increases both signed loss and probability loss in every model. It also increases probability loss with the exact neutral baseline in all seven. The small tuned changes are unstable. For Qwen3.8, removing the shared training object reverses the sign of the already tiny probability change. None of the original point fits had an unidentified direct denominator. The saved fit represents an unidentified value as null and uses the mean for prediction in such a draw. Zero variation in truth makes this a negative control. There is no estimate of true item heterogeneity from score dispersion.

## Which response patterns recur across items

We predicted the raw model's signed update error on open cells from opposite-fold cell means. Each column gives the held-out squared-error reduction from retaining that factor in the otherwise fully crossed table. The verb column instead measures adding verb above that table. The carrier comparison uses a separate matched grid of five carriers, three numerical levels and the unseen observation for open cases. Positive values indicate recurring differences in model error. Numbers are squared log odds. Interactions appear in multiple columns, so adding columns would double count.

| Model | Ordinary history | Ordinary reliability | Named role | Question polarity | Verb | Carrier | Projected polarity | Projected carrier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma | 3.219 | 5.503 | 25.62 | 11.87 | −.3164 | 6.823 | .1578 | 1.983 |
| Llama | .0480 | 2.397 | 2.411 | .2487 | .0108 | .0238 | .000006 | .000074 |
| Mistral | 1.398 | 2.059 | 4.042 | 1.209 | −1.063 | 2.446 | .00949 | .00301 |
| OLMo | .0920 | 2.329 | 2.904 | .1390 | .0125 | .0736 | .000179 | .000183 |
| Qwen3 | 8.855 | 2.773 | 19.22 | 18.70 | .9281 | 1.963 | .01431 | .00495 |
| Qwen3.5 | .0354 | 2.342 | 2.389 | .0830 | .0163 | .0331 | .000483 | .000006 |
| Qwen3.8 | .0520 | 2.250 | 2.346 | .1483 | .0026 | .0241 | .000727 | .000342 |

Ordinary responses show reproducible sensitivity to question wording and the carrier of the message. Projection reduces those contrasts substantially, partly by construction. A strong reliability-by-role pattern in signed error can arise from failing to respond to a real likelihood ratio. It does not demonstrate successful use of reliability. The ordinary signed-error interaction gains are .695, 2.393, 1.985, 2.327, 2.539, 2.339 and 2.246 in table order. Every ordinary open verb interval includes zero. On the probability scale, settled ordinary polarity gains range from effectively zero for Gemma to .1113 for OLMo. Both raw and projected probability analyses are in the variation tables.

These are associations with a rendered observation package. The sensor sentence and report vary together, and carriers change the announced generator and wording. The named role also fixes position in the rule. Order never reverses independently. The 96 adjacent pairs use 97 object identities, with only one object shared by opposite folds, between items 47 and 48. There is no supported held-out identity estimate. Eight verb categories recur, with as few as one training item in a category. Repeated runs at higher precision would be needed to separate remaining surface variation from inference noise.

## Reproduction and limits

From the project git root, use the private campaign directory as D. The prior archived projection package is the default input. The pinned LS renderer must be available in local Git.

```sh
D=/private/tmp/heterogeneous-evidence-20261224
.venv/bin/python -m pytest -q -p no:cacheprovider "$D/test_ls_followup.py"
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python "$D/ls_followup.py" --out "$D/ls_outputs"
```

The run used about 30 seconds of wall time on CPU and zero model calls. Seven tests cover the parser, both decomposition paths, zero denominator, decision ties, guard, direct scoring of the table estimator and exclusion of outer labels. The initial renderer integrity check stopped because the pinned generator defaults to 128 evaluation items. Rendering exactly the 96 scored families reproduced their archived identities. No score file was changed.

[Provenance](ls_outputs/provenance.json) records input SHA256 digests, renderer commit and feature vocabulary. Each model has a compressed cell table, gate and fold fits, metrics, local decisions, paired contrasts and variation CSVs. The first dimension of every prediction array is the item. Within each row the order is unseen, noisy negative, sure empty and sure present, then levels from most anti-informative to most informative, then A and B. The files retain separate A-minus-explore and B-minus-explore changes. In the method names raw and cal distinguish neutral scales, U and V indicate ordinary and projected, and one, u and v identify the three slopes. The contrast tables also report purged estimates. Variation gains compare full cell means to pooling one axis or removing one pairwise interaction conditional on the other axes. In those tables risk_full is the held-out risk and gain_vs_zero compares with a zero error prediction.

The 200 resamples reuse common family draws across models, stratified by four inner blocks. Each draw refits calibration, means, gates, interpolation and surface tables. All ranges are descriptive, pointwise percentile intervals conditional on split, lexical support and model checkpoints. They do not account for dependence across neighboring objects, training runs or numerical inference noise. Removing the shared training neighbor preserves the direction of all seven settled gaps. No simultaneous or confirmatory claim is made. This extension should not be counted as independent evidence for a new demonstration-based source intervention.
