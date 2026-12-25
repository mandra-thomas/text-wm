# Reproducing the forecasts

From a checkout containing commit `7af705d7ba7f600f716dca8fb54eeb5e73b318be`, run these commands in this analysis directory. Python 3.14, NumPy 2.4.6 and SciPy 1.18.1 were used. No network access or private files are needed. Read-only Git access to the pinned source objects is required for the two analysis scripts. The tests can run separately on the distributed outputs.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B predict.py
python -B boundaries.py
python -B test_predict.py
shasum -a 256 -c SHA256SUMS
```

The codes read four compressed or plain public data files in [the original historical release](../../selective_reasoning/history/) and the [earlier family forecasts](../history/predictions.csv.gz). [Checks](checks.json) lists their hashes and the model-specific all-controls flags. The forecasts are fitted on the recorded scale of each checkpoint separately. A different numeric library can change the low-order digits, compressed data and resulting hashes. The internal numerical checks use tolerances.

## Source audit

The deterministic house has 96 evaluation families per checkpoint. Each observation averages the success question's Yes-versus-No log odds with the negative of the corresponding failure question's log odds. The public integers are in half-millionths of a nat. We preserve integer arithmetic for sign, boundary and tie decisions. The known family metadata are needed to form splits and never enter the predictor vector. The historical files cover both cue names, the three presentations and the four histories. Objectives and labels have 25/75, 50/50 and 75/25 assignment in addition to the two extreme laws. Cards lack both weak laws, so they cannot support the requested comparison. We require the full grid and all four neutral probes. Missing measurements would halt the replay rather than convert them to decisions.

We reproduced all 6,048 prior model, family, target and presentation rows. The earlier regression was reconstructed with augmented least squares and an unpenalized intercept. All 24,192 forecasts across its four model specifications agreed within one ten-billionth. The old model used separate, differenced presentation features to predict signed differences of ranking success, regret and reversed score gaps. In this extension we retain both weak feature vectors and test newly correct ordering as a binary endpoint. A checkpoint can lose a correct ordering, so this distinction matters. We do not use the earlier fitted values for the extension.

## Endpoints and common locations

Let $L_A$ and $L_B$ be the two scores for a given law. The gap and common location are $D=L_A-L_B$ and $C=(L_A+L_B)/2$. The joint rank indicator is one if $D_+>0$ and $D_-<0$ on the two strong laws. Ties fail. The margin is $\min(D_+,-D_-)$. Decision endpoints use attempts for scores strictly above zero and declines on ties. Equal-posterior action disagreement counts different decisions when both law and name are switched, averaged over the two cross-law pairs.

The prior presence probability is $1/2$ before inspection and $3/13$ after a noisy empty report. Let $u$ and $v$ be the prior masses of presence and absence, up to a common factor. Under strong reversal the two cue-weighted gains from attempting rather than declining are

$$
(g_A,g_B)=\frac{(u-9v,\,9u-v)}{20(u+v)}.
$$

For decisions $a_A,a_B$ the regret is $\sum_j[\max(0,g_j)-a_jg_j]$. This averages over cue probabilities after each history. In particular a noisy empty inspection does not leave the two cue probabilities equal. The strong posterior is recomputed for the oracle baseline. The weak accuracy controls use the corresponding weak posterior for each history. Their logistic transformation of model scores is a defined proxy, with no assumption of calibration to a physical probability.

In `loss.csv`, a target named `recovery` is a correct label ranking after an incorrect objective ranking, counting ties as failures. Each `delta_` target is label minus objective. Negative regret change means improved payoff. `reverse_A` and `reverse_B` are attempts and `reverse_C` is the common location on the reversed strong law. Every score column is mean squared error. For binary endpoints this is the Brier score. The family ledger records continuous predictions, clipped to legal ranges for bounded outcomes. Avoid interpreting constant targets as evidence of generalization.

## Splits, transport and models

Objective predictions hold out all families sharing one of eight test verbs. Label predictions hold out one of six label terms. Paired predictions and transfers between presentations use 37 verb and label-term intersections and exclude every training family matching either test wording. For every split we also remove any training family sharing either noun with any test family, regardless of noun position. The smallest training sets contain 48, 42 and 50 families respectively. Every family appears in exactly one test fold for each task. These purges cannot remove the common prompt template or make adjacent families independent.

`H0` means uninspected and `Hn` means noisy empty. When training and evaluation labels differ, the learned mapping uses only source-condition strong outcomes of training families. It receives weak observations for the destination condition on held-out families. The fixed rules never use strong observations for training. A transfer therefore tests a mapping across conditions given weak measurements in that destination. It does not forecast an entirely unobserved prompt from scratch. Paired recovery presupposes both weak presentations.

The features and model names in the tables have the following meanings.

- `mean` uses the training frequency or mean. `zero` predicts zero. `oracle` gives the ideal model's endpoints using the known posterior. These are reference forecasts of model responses.
- `neutral` uses four omission scores for uninspected, noisy empty, sure empty and seen histories, the first minus the second, and two correct-sign flags for the settled cases. `accuracy` adds weak cue-averaged sign accuracy on each nonrandom law and squared probability deviations on all three weak or random laws.
- `gaps_only` uses just three raw weak gaps. `gaps` adds neutral probes. `locations` adds the three common locations to that design. `gap_accuracy` and `locations_accuracy` include weak accuracy as well. Accuracy partially reflects location, so comparing with and without these features separates two questions about incremental value.
- `matched_rotation` first standardizes as in `gaps`, then applies an orthogonal rotation to the two signed gaps. Its ridge penalty is unchanged. `rotation_rescaled` rotates first, then standardizes the resulting axes separately. This changes the penalty in raw coordinates. `margin_feature` adds the extrapolated margin to the original standardized regression design, allowing a redundant column to change shrinkage. `legacy_components` includes the components, random gap, extrapolated margin and accuracy controls.
- `raw_quadratic` adds all within-vector gap products, including squares, to probes and raw gaps. `raw_full_quadratic` adds locations, their squares and the same-law gap by location products. `neighbors` averages outcomes for the eight nearest training families, including ties, by standardized Euclidean distance on probes and gaps.
- `carry` uses the weak endpoint unchanged. `affine` extrapolates each name's scores independently along the assignment log odds. The reversed extrapolation uses one and a half times the reversed weak score minus half the favorable weak score. The favorable extrapolation swaps the two. This transports both gap and common location. `no_location` centers each pair at zero. `fixed_location` instead holds the mean of both weak common locations fixed. `invariant` averages the extrapolated scores across the two routes to each identical posterior.
- `calibrated` fits an unpenalized affine mapping from each extrapolated endpoint to its observed strong counterpart on training families only. For individual rank probabilities the input is the extrapolated continuous margin. For paired recovery the input is the extrapolated recovery indicator. A constant predictor reverts to the training mean. The calibration is a reference method for forecasting behavior, separate from fitting a payoff-maximizing threshold.

Regressions standardize with training means and population standard deviations, centering near-constant columns without dividing if below one ten-billionth. Intercepts are unpenalized. The fixed ridge penalty is 0.2 on squared coefficient norm added to mean squared error. `raw_light` and `raw_heavy` change it to 0.02 and 2 only for the raw gaps with probes. There is no outcome-based tuning. Separate outcome columns share the matrix solve, with no multitask penalty or pooling.

## Uncertainty and secondary checks

The sign of a comparison is always the first method's squared error minus the reference method's. The conditional file uses 2,000 paired resamples of whole families with fixed held-out predictions. These intervals omit fitting uncertainty. The [refit table](refitted.csv) instead uses 500 paired family draws and refits the principal linear methods, standardization and training means on each draw for the two fully screened checkpoints before inspection. Fold assignments and purges remain fixed, including for test families absent from a draw. The [calibration check](calibration.csv) adds full refits for each nonconstant single-presentation rank outcome of those checkpoints, including the quadratic alternative. All intervals are pointwise percentile intervals. They rely on treating family clusters as exchangeable. Shared wording and selection of comparisons after prior results weaken population inference. These intervals supply neither multiplicity control nor equivalence tests.

[Boundary checks](boundaries.csv) are a post hoc follow-up to the initial [extension plan](design.md). They test the signs of the components, the location condition for optimal reversal, the simple raw linear alternative and the relationship between regret and matched-posterior disagreement. AUROC compares the continuous extrapolation between families with correct and incorrect strong ordering, using midranks for ties. It is omitted for constant targets.

The separate [graded diagnostic](graded.csv) uses the 64 families at prior one half where both 70/30 and 90/10 conditions exist. For a state posterior $p$, physical success is $0.8p$. Thus the state reference gap is $2\operatorname{logit}(q)$ and the outcome reference gap is $\operatorname{logit}(0.8q)-\operatorname{logit}(0.8(1-q))$. Their strong-to-weak ratios are 2.5932 and 2.4298. We multiply only the weak responsive term by the respective ratio. This fixed extrapolation is a diagnostic of existing scores. It cannot clear missing graded controls or establish a decomposition of state inference and outcome reporting.
