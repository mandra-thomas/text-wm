# HX specification

Explanatory analysis of cross-model downstream differences. Frozen gates, published verdicts, and `analyze_dspa.py` are unchanged. Every model is separate. No scaling slope and no pooled model effect.

Score source for DepDAG qual features and for the frozen taus: `load_scores` on `qual_depdag/<model>` then `conf_depdag/<model>`, so a duplicate key keeps the confirmatory-directory value. That copy reproduces `dsq_depdag/metrics.json` `tau_fpr10`. Qual and confirmatory directories disagree on some blind qual scores for `mistral-7b-v0.3` and `qwen3-8b`; they agree for `qwen3.5-9b` and `gemma4-31b-it`.

## Predictions from dev

Rule name: **margin-to-tau**. It is not a regression. It reads only four DepDAG-qual numbers: the within-state mean margin (mean score on working candidates minus mean score on failing candidates, unweighted across mixed states) under blind and under aware, and the fraction of failing candidates and of useful candidates whose aware score lies within 0.5 nat of aware `tau_fpr10` (`|L - tau| <= 0.5`, tau from `threshold_for_rate` at FPR 0.10, conservative, on that condition's qual failing scores).

- **Harm** if the blind margin exceeds the aware margin by at least 0.5 nat and the aware near-tau fraction is strictly higher for failing candidates than for useful candidates.
- **Benefit** if the aware margin exceeds the blind margin by at least 0.5 nat and the aware near-tau fraction is strictly higher for useful candidates than for failing candidates.
- **Neither** otherwise.

Shifts, rank-1 fail rate, and blind AUROC are recorded in `notes/research/DS/hx/dev_features.json` and are not inputs to the rule.

Rule inputs (qual only) and the classification they produce:

| model | margin blind | margin aware | aware − blind | near-tau fail | near-tau useful | class |
|---|---:|---:|---:|---:|---:|---|
| mistral-7b-v0.3 | 3.275 | 3.961 | +0.686 | 0.024 | 0.062 | benefit |
| qwen3-8b | 12.733 | 12.005 | −0.728 | 0.016 | 0.019 | neither |
| qwen3.5-9b | 3.018 | 2.417 | −0.601 | 0.102 | 0.411 | neither |
| gemma4-31b-it | 45.206 | 45.718 | +0.512 | 0.019 | 0.000 | neither |

`qwen3-8b` and `qwen3.5-9b` compress the margin by at least 0.5 nat, but the aware 0.5-nat band is not failure-enriched, so the harm clause does not fire. `gemma4-31b-it` widens the margin by at least 0.5 nat, but the band is not useful-enriched, so the benefit clause does not fire. No model is predicted to show DepDAG pv10 harm.

The same features do not predict a house harm effect or an ALFWorld withlist harm effect: the harm clause fired for nobody. House is predicted **neither** for all four models. The Mistral benefit clause uses DepDAG margins, not house or withlist margins, so it is not copied onto those domains. Withlist has no qual score directory here; the prediction is still **neither** for withlist harm, for every model with complete scores.

This section is not edited after confirmatory slices. A later disagreement is a failed prediction, not a reason to change the rule.

## Confirmation split

Confirmatory games are split by `int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:8], 16) % 2`. The even value `0` is the confirmation half. The odd half is reported and is not used to change the rule, the classes, or the thresholds.

On the even half, for DepDAG pv10 `delta_fail` per episode (aware − blind, game-cluster interval as in `analyze_dspa.py`):

- A **benefit** prediction is confirmed only if the estimate is negative and the 95% interval lies entirely below 0.
- A **harm** prediction is confirmed only if the estimate is positive and the 95% interval lies entirely above 0.
- A **neither** prediction is confirmed only if the 95% interval contains 0.

The full confirmatory sample is reported beside the halves. It is not a second chance to retune.

## Decision rules fixed before confirmatory counts

Policies are `analyze_dspa.choose_all`: `pv*` takes the first candidate in rank order with `L > tau`, else rank 1; `argmax` takes the highest `L`, ties by earlier rank. `tau` is the condition's own dev threshold. A candidate is accepted when `L > tau`.

On states where the aware pick differs from the blind pick, exactly one reversal class is assigned. Priority is fallback, then inflation, then suppression, then other.

- **Fallback** (pv only; argmax never): aware accepts nobody and the pick is rank 1.
- **Inflation**: the aware pick fails (`works` is false), aware accepts it, blind does not accept it, and it is ahead of blind's pick. Ahead means a smaller `rank` under pv, and a strictly higher aware score than blind's pick under argmax. Blind's non-acceptance under argmax means the aware pick's blind score is strictly below the blind pick's blind score.
- **Suppression**: not fallback or inflation, blind's pick works (`works` is true; `useful` implies `works`), and aware does not accept that candidate (pv: its aware score is not above tau; argmax: its aware score is strictly below the aware pick's score).
- **Other**: any other changed state.

Fail-harm: aware fails and blind works. Fail-benefit: aware works and blind fails. Regret-harm: aware regret is higher. Regret-benefit: aware regret is lower. Classes are crossed with those outcomes. Applied to pv10 and argmax only.

## Paired estimands

Pairs are `qwen3.5-9b` minus `mistral-7b-v0.3`, minus `qwen3-8b`, and minus `gemma4-31b-it`, on the same DepDAG confirmatory states. No slope across the four models. Each estimand is a per-game mean, then `boot_and_flip` on the paired game differences (`B=2000`, sign-flip `B=10000`, seed `20261217`).

- Blind within-state margin, and the aware−blind change in that margin.
- Distance of the pv10 pivotal candidate to that condition's tau: the first accepted candidate's `L - tau`, or, if nobody is accepted, the best candidate's `L - tau`. The predeclared contrast is the aware distance. The blind distance is reported with it.
- Threshold crossings. Up: blind does not accept and aware does. Down: blind accepts and aware does not. Rates on failing candidates and on useful candidates, the four paired differences, and the paired difference of (up-rate on failing minus up-rate on useful).

## Diagnostic restores and shams

Diagnostics use the true label and are not deployable. On the aware score vector, replace `L` with `L_blind` for: failing; working; useful and not `is_goal_obj`; `in_goal_chain`; not `in_goal_chain`; the union failing-or-useful; the union failing-or-goal-chain. The policy is pv10 with the **aware** dev tau. Each union is computed directly. The interaction on regret per episode is `(R_aware - R_union) - (R_aware - R_first) - (R_aware - R_second)`. It is not assumed to be 0.

For each arm report: feasibility AUROC of the score vector used; useful retention (share of useful candidates with `L > tau`); failing selections per episode; net regret per episode; harmful and beneficial fail reversals against blind; and the fraction of (aware − blind) regret removed, `(R_aware - R_arm) / (R_aware - R_blind)`. The fraction is undefined when `|R_aware - R_blind| < 0.05` per episode.

Shams do not use the true label to choose who is corrected.

1. Subtract the state-mean aware−blind shift, then pv10 at the **blind** tau.
2. Subtract the dev-fit global mean aware−blind shift (one constant per model, qual candidates), then pv10 at the **blind** tau.
3. Restore blind scores on a random subset with the same per-state count as the diagnostic set. Stream: `numpy.random.default_rng([20261217, intervention_index])`. Aware tau. This is the matched sham for that diagnostic.
4. Within each state, shuffle aware−blind deltas and set `L' = L_blind + delta_permuted`, seed `[20261217, 4]`. Aware tau.
5. Add Gaussian noise to aware scores, 20 replicates, seed `[20261217, 5, replicate]`. Sigma is the qual pooled within-category SD of aware−blind after removing the failing-vs-working category means. Aware tau. Report the mean across replicates.

For a model whose aware pv10 regret exceeds blind regret, a diagnostic beats a null when its regret per episode is lower than the null's. The headline comparison is diagnostic regret removed minus matched-sham (iii) regret removed.

## Policy curve

Target FPR in `{0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50}`, tau fit on qual failing scores per condition with `threshold_for_rate(..., conservative=True)`, plus `L > 0` and argmax. For each, aware−blind delta fail and delta regret per episode, with cluster intervals. FPR 0.10, FPR 0.20, `L > 0`, and argmax must match the frozen pv10, pv20, pv0, and argmax estimates to 1e-4. Other points are exploratory. vg10 is the frozen estimate, not a new policy.

## Transfer

The DepDAG rule constants (0.5 nat, strict fraction comparison, same class priority, same shams) are not refit.

- House D1: qual features get a rule class, then confirmatory hybrids and pv10 deltas, all four models. The locked prediction from DepDAG features remains neither, whatever the house-qual class is. The house-qual class is a transfer application, not a rewrite of the prediction section.
- Withlist: frozen `tau_fpr10` from `dspa_withlist_interim/metrics.json` only. No tau refit. A model is included only if its score keys cover mistral's keys. Incomplete Gemma scores are not a result.
- nolist: failed Q5, not assessable. TextCraft: published decision contrasts are 0, so there is no decision change to explain.
- Stage 1b stays a separate population (`04_existing_data_analyses.md`, `ds_existing_data_metrics.json`).

## Claim rule

A mechanism is supported only if "Predictions from dev" stated it and the even confirmatory half, or the predeclared transfer evaluation, agrees. Anything else is post hoc.
