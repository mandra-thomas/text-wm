# Cross-model downstream harm: decision policy or calibration?

Explanatory. Models are separate. The margin-to-tau rule was locked in `notes/research/DS/11_hx_spec.md` before these slices. A mechanism is supported only where that section predicted it and the even confirmatory half, or the predeclared transfer check, agrees. Other patterns are post hoc. After `notes/research/DS/hx/review.md`, mechanism sentences that the claim rule does not allow were relabelled as post hoc, the Qwen3-8B benefit count was corrected to 123, Gemma's full-sample interval was added, neutral-minus-blind was reported, and the Stage 1b pv and veto figures were named as two state sets. The numbers were not recomputed.

## 1. Reproduction

DepDAG aware−blind fail and regret per episode were recomputed from `data/ds_pa/depdag_v1.jsonl.gz` and `qual_depdag` plus `conf_depdag` for pv10, pv20, pv0, argmax, and vg10, four models. Where both directories contain a qual key, the confirmatory directory is kept; that is the copy that matches the frozen `tau_fpr10`. All 40 point estimates match `dsq_depdag/metrics.json` to 1e-4. Bootstrap intervals were allowed to differ and were not the gate.

The same decision code matches frozen pv10 and argmax fail and regret on house D1. On withlist it matches frozen pv10 and argmax **fail** for all four models, using taus copied from `dspa_withlist/metrics.json` (the packet path `dspa_withlist_interim` is not in the tree; that file's dev block is 60 games and 2857 candidates). Withlist **regret** does not match. Of 6325 confirmatory candidates, 3114 have no `regret` field, and imputing 0/1 does not recover the frozen regret. Withlist regret is not used below. Gemma's withlist score files cover the same state ids and the same number of finite aware scores as Mistral, so Gemma is included; the fail estimates are the check that the file is usable.

Curve anchors at FPR 0.10, FPR 0.20, `L>0`, and argmax match the frozen DepDAG fail and regret estimates to 1e-4.

## 2. Predictions from dev

Quoted unchanged from `11_hx_spec.md`:

> Rule name: **margin-to-tau**. It is not a regression. It reads only four DepDAG-qual numbers: the within-state mean margin (mean score on working candidates minus mean score on failing candidates, unweighted across mixed states) under blind and under aware, and the fraction of failing candidates and of useful candidates whose aware score lies within 0.5 nat of aware `tau_fpr10` (`|L - tau| <= 0.5`, tau from `threshold_for_rate` at FPR 0.10, conservative, on that condition's qual failing scores).
>
> - **Harm** if the blind margin exceeds the aware margin by at least 0.5 nat and the aware near-tau fraction is strictly higher for failing candidates than for useful candidates.
> - **Benefit** if the aware margin exceeds the blind margin by at least 0.5 nat and the aware near-tau fraction is strictly higher for useful candidates than for failing candidates.
> - **Neither** otherwise.
>
> Shifts, rank-1 fail rate, and blind AUROC are recorded in `notes/research/DS/hx/dev_features.json` and are not inputs to the rule.
>
> | model | margin blind | margin aware | aware − blind | near-tau fail | near-tau useful | class |
> |---|---:|---:|---:|---:|---:|---|
> | mistral-7b-v0.3 | 3.275 | 3.961 | +0.686 | 0.024 | 0.062 | benefit |
> | qwen3-8b | 12.733 | 12.005 | −0.728 | 0.016 | 0.019 | neither |
> | qwen3.5-9b | 3.018 | 2.417 | −0.601 | 0.102 | 0.411 | neither |
> | gemma4-31b-it | 45.206 | 45.718 | +0.512 | 0.019 | 0.000 | neither |
>
> `qwen3-8b` and `qwen3.5-9b` compress the margin by at least 0.5 nat, but the aware 0.5-nat band is not failure-enriched, so the harm clause does not fire. `gemma4-31b-it` widens the margin by at least 0.5 nat, but the band is not useful-enriched, so the benefit clause does not fire. No model is predicted to show DepDAG pv10 harm.
>
> The same features do not predict a house harm effect or an ALFWorld withlist harm effect: the harm clause fired for nobody. House is predicted **neither** for all four models. The Mistral benefit clause uses DepDAG margins, not house or withlist margins, so it is not copied onto those domains. Withlist has no qual score directory here; the prediction is still **neither** for withlist harm, for every model with complete scores.

## 3. Paired-state between-model differences

Same 150 DepDAG confirmatory games. Each number is Qwen3.5-9B minus the named model. Intervals are game-cluster 95% intervals.

| contrast | vs Mistral | vs Qwen3-8B | vs Gemma |
|---|---|---|---|
| blind within-state margin | −0.302 [−0.617, +0.002] | −7.619 [−8.630, −6.629] | −41.561 [−41.941, −41.159] |
| aware−blind change in that margin | −1.790 [−2.130, −1.478] | −1.318 [−2.004, −0.658] | −1.049 [−1.215, −0.874] |
| aware pv10 distance of the pivotal candidate to tau | −0.170 [−0.590, +0.254] | −6.086 [−6.929, −5.245] | −38.097 [−39.031, −37.078] |
| up-crossing rate, failing minus useful | +0.132 [+0.102, +0.160] | +0.189 [+0.154, +0.224] | −0.005 [−0.025, +0.013] |

Qwen3.5's task line compresses the within-state margin by about 1.0 to 1.8 nats more than each other model, and those three intervals exclude 0. Its aware pivotal candidate is not distinguishable from Mistral's in distance to tau. It sits much closer to tau than Qwen3-8B or Gemma, whose blind margins are already 8 and 42 nats larger. The excess of failure up-crossings over useful up-crossings is larger than Mistral's and Qwen3-8B's. It is not larger than Gemma's. Up-crossings of useful actions are lower than Mistral (−0.118) and Qwen3-8B (−0.164) and slightly higher than Gemma (+0.038); all three of those useful-action intervals exclude 0.

There is no slope across the four models. The paired contrasts do not by themselves identify a single operating-point distance that separates Qwen3.5 from every other model: Mistral is close on pivotal distance and does not share the fail harm.

## 4. Reversal classes, harmful and beneficial

Classes use the priority locked in the spec: fallback, then inflation, then suppression, then other. Counts are changed states. Fail-harm means aware fails and blind works. The four class counts sum to the frozen changed-state and harm/benefit totals.

Qwen3.5-9B, pv10, 386 changed states. Frozen fail reversals 129 harmful / 53 beneficial; regret 145 / 118.

| class | n | fail harm | fail benefit | regret harm | regret benefit |
|---|---:|---:|---:|---:|---:|
| fallback | 86 | 68 | 0 | 50 | 16 |
| inflation | 39 | 33 | 0 | 26 | 0 |
| suppression | 183 | 28 | 0 | 68 | 52 |
| other | 78 | 0 | 53 | 1 | 50 |

The modal pv10 change is suppression: blind's working choice is rejected. Most fail harm is fallback (68) plus inflation (33), not suppression (28). Every fail benefit sits in "other" (53): aware's new choice works and the change is not a rejection of a working action, an accepted failure jumping the queue, or an empty acceptance set.

Qwen3.5-9B, argmax, 381 changed states. Frozen fail reversals 109 / 24; regret 110 / 148. Argmax has no fallback.

| class | n | fail harm | fail benefit | regret harm | regret benefit |
|---|---:|---:|---:|---:|---:|
| inflation | 114 | 109 | 0 | 81 | 0 |
| suppression | 239 | 0 | 0 | 29 | 122 |
| other | 28 | 0 | 24 | 0 | 26 |

Argmax fail harm is inflation: a failing action outscores blind's choice. Suppression at argmax is a working-to-working swap (0 fail harm, 122 regret benefits).

The other models, pv10 fail harm / fail benefit by class (fallback, inflation, suppression, other):

| model | changed | fallback | inflation | suppression | other |
|---|---:|---|---|---|---|
| Mistral | 439 | 137 (69/8) | 52 (39/0) | 91 (19/0) | 159 (0/107) |
| Qwen3-8B | 331 | 58 (30/1) | 31 (26/0) | 67 (15/0) | 175 (0/122) |
| Gemma | 51 | 0 | 13 (13/0) | 0 | 38 (0/34) |

Mistral and Qwen3-8B put their fail benefits in "other", as Qwen3.5 does, and their fail benefits outnumber fail harms (frozen totals 115 and 123 benefits against 127 and 71 harms). Gemma's 51 changes are 13 inflations, all fail-harm, and 38 others, 34 of them fail-benefit. Gemma has no pv10 fallback and no pv10 suppression.

Argmax fail harm is inflation for Mistral (144) and Qwen3-8B (38) and is 0 for Gemma. Gemma's 173 argmax changes are all suppression, with 0 fail harm and 117 regret benefits: working actions swapped for other working actions.

## 5. Diagnostic and sham interventions, including non-additivity

Diagnostics replace aware scores with blind scores on a label-defined set and re-decide pv10 at the **aware** tau. They use the true label and are not deployable. Shams do not choose the restored set from the label. The matched sham restores the same per-state count at random. State-mean and dev-global-mean shifts are then decided at the **blind** tau. The within-state shuffle and the Gaussian noise (20 replicates, σ = 0.917 nat, the qual within failing-vs-working shift SD) stay at the aware tau.

Qwen3.5-9B pv10 regret per episode is 2.560 aware and 2.380 blind (difference +0.180). Restoring blind scores on **failing** candidates lowers regret to 2.153 (CI 1.927 to 2.400). The count-matched sham leaves it at 2.933 (CI 2.673 to 3.207). Extra regret removed versus that sham is 0.780 per episode, the largest extra among the seven restores. The same arm is also below the other nulls: state-mean 2.613, global-mean 2.580, shuffle 2.840, Gaussian mean 2.902 (replicate band 2.780 to 3.098). Failing selections fall from 1.573 aware to 1.100. Feasibility AUROC of the spliced scores is 0.945. Useful retention at the aware tau is 0.597. Fail reversals versus blind are 93 harmful and 88 beneficial.

The ratio `(R_aware − R_hybrid) / (R_aware − R_blind)` is 2.26 because 2.153 is below the blind level, so the arm removes more than the aware−blind gap. Its cluster interval is −6.8 to 13.3. The denominator is 0.180, and resamples that shrink it make the ratio unstable. The regret levels and their intervals are the summary; the ratio is not a stable share.

Restoring **working** candidates raises regret to 3.640 and does not beat the sham (sham 2.860). Useful-intermediate, goal-chain, failing-or-useful, and failing-or-goal-chain also raise regret (3.660, 3.460, 3.340, 3.340) and do not beat their shams. Restoring **non-goal-chain** candidates lowers regret to 2.360 (CI 2.133 to 2.593), extra 0.507 versus its sham, and also beats the four global nulls. It removes less than the failing restore.

The unions are not the sum of the parts. Failing alone ends at 2.153, useful alone at 3.800, and failing-or-useful at 3.340. The interaction is +0.053 regret per episode: slightly more removal than adding the two changes. Failing-or-goal-chain ends at 3.340 against 2.153 and 3.460 for the parts, interaction −0.287: the union removes less than the sum. Overlap plus the first-crossing rule is enough to produce that; additivity was not assumed.

For the other three models, aware pv10 regret is already below blind (Mistral 3.173 vs 3.727, Qwen3-8B 2.200 vs 2.993, Gemma 1.980 vs 2.047). The predeclared "beats the sham" test applies when aware regret is higher, so it is not met. Their failing-restore extras versus the count-matched sham are +0.113, +0.047, and −0.060.

## 6. Policy curve and the four Qwen3.5 policy facts

Target FPR is fit on qual failing scores, separately for blind and aware. Points other than 0.10, 0.20, `L>0`, and argmax are exploratory. Qwen3.5-9B aware−blind:

| policy | Δ fail | Δ regret |
|---|---|---|
| FPR 0.02 | +0.733 [0.527, 0.947] | −0.140 [−0.367, 0.087] |
| FPR 0.05 | +1.087 [0.873, 1.313] | +0.233 [−0.007, 0.487] |
| FPR 0.10 (pv10) | +0.507 [0.333, 0.680] | +0.180 [−0.020, 0.367] |
| FPR 0.15 | +0.127 [−0.047, 0.287] | +0.227 [0.060, 0.407] |
| FPR 0.20 (pv20) | −0.080 [−0.267, 0.087] | +0.007 [−0.173, 0.180] |
| FPR 0.30 | −0.200 [−0.353, −0.060] | −0.093 [−0.240, 0.047] |
| FPR 0.50 | −0.193 [−0.340, −0.060] | −0.093 [−0.207, 0.007] |
| L>0 | +0.420 [0.267, 0.573] | +0.293 [0.147, 0.453] |
| argmax | +0.567 [0.413, 0.713] | −0.253 [−0.467, −0.040] |

Frozen vg10, whose point estimate was in the reproduction gate: Δ fail +0.467 [0.353, 0.587], Δ regret +0.700 [0.527, 0.880], regret reversals 145 harmful / 40 beneficial.

The same curve for the other models does not show Qwen3.5's sign change. Mistral's fail delta stays positive from FPR 0.02 (+0.673) through FPR 0.50 (+0.200), while its regret delta is negative until FPR 0.50 (0.000). Qwen3-8B's fail and regret deltas are negative at every listed FPR and at argmax. Gemma's fail deltas are small and negative at every FPR (−0.140 at 0.10, −0.047 at 0.20) and argmax fail is 0.000 with regret −0.653.

**pv20's fail effect is gone** because the fail curve crosses zero between FPR 0.15 and 0.20. At 0.10 the fail interval is above 0; at 0.20 it is −0.080 and contains 0. Frozen pv20 fail reversals are 61 harmful and 73 beneficial, the reverse of pv10's 129 / 53. The pv10 class table puts 101 of 129 fail harms in fallback and inflation. Reversal classes were not computed at pv20, so that table does not identify which class produces the sign change. Regret at pv20 is +0.007 and the interval contains 0 (frozen regret reversals 78 / 77).

**Argmax raises fails and lowers regret.** Inflation accounts for all 109 argmax fail harms and for 81 regret harms, with no regret benefits in that class. Suppression accounts for 122 of the regret benefits and for no fail change: both actions work. Net regret reversals are 110 harmful / 148 beneficial. `L>0`, which also has no tuned false-positive threshold, has regret +0.293 and the interval is above 0. The sign difference between that point and argmax is a description of the curve. The dev rule did not predict reordering as the mechanism.

**pv10 regret's interval contains 0** because regret harms and benefits nearly offset (145 / 118) while fail harms and benefits do not (129 / 53). Fallback and inflation add regret (50+26 harms, 16 benefits). Suppression is mixed (68 / 52). The 53 fail benefits, all in "other", contribute 50 regret benefits. The fail increase is real; the regret increase is the remainder after that offset. The point estimate is still positive (+0.180).

**vg10 regret is larger** (+0.700, interval above 0) at the same FPR10 tau whose first-crossing regret delta is only +0.180. Frozen vg10 regret reversals do not offset (145 / 40), and fail reversals are 76 / 6. Loosening the first-crossing curve to FPR 0.30–0.50 brings that regret delta to about −0.093. Calling the vg10 gap a property of the FPR10 accepted set is post hoc; the dev rule did not state it.

## 7. Transfer to house and ALFWorld

The 0.5-nat rule was not refit. Applying it to house qual, with `useful` imputed as `works` because house candidates have no `useful` field and no `in_goal_chain`, labels Qwen3-8B and Qwen3.5-9B as harm and Mistral and Gemma as neither. That application is not a rewrite of section 2. House confirmatory pv10 fail deltas are Mistral +0.075 [0.025, 0.131], Qwen3-8B −0.019 [−0.050, 0.006], Qwen3.5-9B +0.031 [−0.006, 0.069], Gemma −0.019 [−0.050, 0.006]. The locked "neither" prediction is confirmed for the last three, whose intervals contain 0. It is not confirmed for Mistral: the interval is above 0, and the estimate is below the published SESOI of 0.15. The house-qual harm labels are not confirmed either: both of those models' confirmatory intervals contain 0. Goal-chain restores are undefined on house. Qwen3.5's failing restore cuts the aware fail rate from 0.075 to 0.019 per episode on 160 games; the uncorrected contrast still has an interval that contains 0.

Withlist dev, scored from `conf_withlist` and judged at the frozen taus, labels all four models neither: margins compress, and the near-tau band is still richer in useful candidates than in failing ones (Qwen3.5 0.181 vs 0.398). Confirmatory pv10 fail deltas are Mistral +0.257 [0.093, 0.443], Qwen3-8B +0.607 [0.371, 0.857], Qwen3.5-9B +0.629 [0.336, 0.957], Gemma −0.021 [−0.121, 0.064]. The locked "no withlist harm" prediction is confirmed only for Gemma. It fails for the other three. Restoring blind scores on failing candidates does not remove that harm: Qwen3.5's aware fail rate is 4.121 and the failing-restore rate is 4.486, and the restore's regret is worse than its count-matched sham (extra −0.729; this regret comparison is direction-only, because withlist regret levels do not match the frozen file). Putting failing actions back on the blind logit does not remove withlist fail harm. On DepDAG that arm is not the only one that beats the nulls: restoring non-goal-chain scores also does (regret 2.360), and restoring failing and useful scores together raises regret to 3.340.

nolist failed Q5 and is not assessable. The frozen pv10 fail deltas are Mistral +0.230, Qwen3.5-9B +0.460, Gemma −0.020; Qwen3-8B has no confirmatory nolist scores. TextCraft's frozen pv10 fail and regret deltas are 0 for all four models. Qualification none-fail equals oracle-fail (0.546), so there is no decision change to explain.

Stage 1b is a different population and is not pooled with DS-Q (`04_existing_data_analyses.md`, `ds_existing_data_metrics.json`). The pv fail figures below are full-information regret on 2,973 states. The veto-gain figures are belief regret on 2,948 states. They are not one state set. Qwen3.5-9B's matched-FPR10 `pv` net fail change is +0.575 per episode (CI 0.291 to 0.866) and `veto_gain` belief-regret change is +0.555 (CI 0.311 to 0.838). Mistral's matched-FPR10 `pv` fail change is +0.134 (CI −0.007 to 0.276) and `veto_gain` belief regret is +0.550 (CI 0.364 to 0.739).

## 8. Mistral

The dev rule predicted a pv10 **benefit**: the aware margin is 0.686 nat larger than the blind margin, and the aware 0.5-nat band contains a higher fraction of useful candidates (0.062) than of failing candidates (0.024). The even half does not confirm it. The even-half fail delta is +0.244 [−0.064, +0.564], 78 games. The odd half is −0.097 [−0.403, +0.194], 72 games. Both intervals contain 0, and the even-half point estimate has the other sign. The full-sample fail delta is the frozen +0.080, whose interval also contains 0. Full-sample regret is −0.553. The benefit the rule named is not in the fail endpoint.

Mistral's pv10 changes are mostly "other" (159 of 439), and that class holds 107 fail benefits. Fallback still contributes 69 fail harms. The net fail change is small because those harms and the "other" benefits offset, which is a description of the frozen +0.080, not a confirmed benefit. The failing-score restore does not pass the sham test, because aware regret is already lower than blind regret. Nothing in the Mistral confirmatory fail result supports a distortion large enough to move the fail rate by the SESOI.

## 9. Exact sentences that the JSON supports for Paper A

1. The predeclared margin-to-tau rule, fit only on DepDAG qual, predicts pv10 benefit for Mistral-7B and neither harm nor benefit for Qwen3-8B, Qwen3.5-9B, and Gemma-4-31B. It predicts no house harm and no withlist harm.
2. On the even DepDAG half that rule is confirmed only for Gemma. Qwen3.5-9B's even-half pv10 fail change is +0.423 per episode (CI 0.192 to 0.667). The DepDAG harm was not predicted, so the margin-to-tau rule does not explain it.
3. Qwen3.5-9B's full DepDAG pv10 fail change is +0.507 per episode (CI 0.333 to 0.680). The regret change is +0.180 (CI −0.020 to 0.367). Argmax fail is +0.567 (CI 0.413 to 0.713) and argmax regret is −0.253 (CI −0.467 to −0.040). pv20 fail is −0.080 (CI −0.267 to 0.087). vg10 regret is +0.700 (CI 0.527 to 0.880).
4. Of Qwen3.5-9B's 129 pv10 fail harms, 68 are fallback and 33 are inflation. Of 53 fail benefits, all 53 are in the residual class. Argmax's 109 fail harms are all inflation. Among those argmax changes, 122 are suppression swaps in which both actions work. That count is not a predicted mechanism for the regret drop.
5. Replacing aware scores with blind scores on failing candidates lowers Qwen3.5-9B pv10 regret from 2.560 to 2.153 per episode (CI 1.927 to 2.400). A count-matched sham stays at 2.933 (CI 2.673 to 3.207). State-mean, global-mean, within-state shuffle, and Gaussian nulls stay between 2.580 and 2.902. Replacing working candidates raises regret to 3.640. Restoring non-goal-chain candidates also beats those nulls (regret 2.360). Restoring failing and useful candidates together raises regret to 3.340. This restore was not predicted by the dev rule, and the failing arm is not the only arm that beats the sham.
6. Qwen3.5-9B's aware−blind margin change on the same confirmatory states is more negative than Mistral's by 1.790 nat, Qwen3-8B's by 1.318, and Gemma's by 1.049; each interval excludes 0. Its aware pivotal distance to tau is not distinguishable from Mistral's.
7. Withlist pv10 fail changes at the frozen taus are +0.257, +0.607, and +0.629 for Mistral, Qwen3-8B, and Qwen3.5-9B, each with an interval above 0, and −0.021 for Gemma, whose interval contains 0. House intervals contain 0 for Qwen3-8B, Qwen3.5-9B, and Gemma. Mistral's house change is +0.075 (CI 0.025 to 0.131).

## 10. Alternative explanations and limits

The supported claim is narrow. Gemma's DepDAG even half agrees with "neither". Gemma's full-sample pv10 fail change is −0.140 (CI −0.247 to −0.040), which excludes 0, so the full sample does not confirm "neither"; the predeclared confirmation half is the even half. Gemma's withlist and house fail intervals contain 0. Qwen3.5's DepDAG harm, the withlist harm in three models, and Mistral's missing benefit are failed predictions of the locked rule. The failing-logit restore is a post hoc description of Qwen3.5 on DepDAG. It beats the calibration and noise nulls there, and so does the non-goal-chain restore. The failing-or-useful union raises regret. The failing splice does not remove withlist fail harm. A state-mean or global-mean shift leaves Qwen3.5 DepDAG regret at 2.58–2.61, above the failing-restore's 2.15 and above blind's 2.38. Reading that gap as evidence against a pure location shift is post hoc; the dev rule did not state it. Withlist harm remains after the same failing-score splice.

Neutral minus blind, which this note had omitted, is not the same contrast as aware minus blind. On DepDAG, Qwen3.5-9B's pv10 fail change for neutral minus blind is −0.053 (CI −0.167 to +0.060). On withlist, Mistral's neutral minus blind pv10 fail change is +0.171 (CI +0.014 to +0.343).

Qwen3-8B's even half is a fail benefit (−0.449, CI −0.705 to −0.205) that the rule called neither. The odd half's interval contains 0. Calling Qwen3-8B a benefit model would be a retune. Gemma's odd half is a small fail benefit whose interval excludes 0 (−0.139, CI −0.264 to −0.028); the even half was the confirmation half and contains 0.

House `useful` was imputed as `works`, and house has no goal-chain field, so the house-qual harm labels use a different feature than DepDAG `useful`. Withlist regret in this item file does not reproduce the frozen regret; fail does. nolist is not assessable. TextCraft has no decision change. Stage 1b is another population and another candidate generator. Interventions that read `works` or `useful` are diagnostics. No model slope was fit, and models were not pooled.
