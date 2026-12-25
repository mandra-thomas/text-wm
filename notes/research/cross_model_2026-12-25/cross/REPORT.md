# How much of the crafting difference can be attributed to the cutoff?

There are 180 matched games, 30 in each combination of depth and observation mode. The proposer always pursues the actual objective. A means that the verifier sees it, B means omission, N means neutral exploration. In a two-letter cell the first letter indexes the score prompt and the second the source of the cutoff. The first score strictly above threshold wins. If nothing passes, the first candidate is used. A singleton bypasses scoring.

## The first decision

The opening menu is shared and fully scored. Each cell here counts failures. The last three columns are differences in percentage points. Score and cutoff average the two orders of changing the factors. The interaction subtracts the score effect at the omission cutoff from the score effect at the display cutoff.

| Model | BB | AB | BA | AA | Score | Cutoff | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5 | 18 | 125 | 166 | 140 | 22.50 | 45.28 | −73.89 |
| Qwen3 | 120 | 92 | 119 | 84 | −17.50 | −2.50 | −3.89 |
| Mistral | 141 | 97 | 132 | 81 | −26.39 | −6.94 | −3.89 |
| Gemma | 49 | 65 | 63 | 75 | 7.78 | 6.67 | −2.22 |

For Qwen3.5, showing the goal raises failures by 107 at one cutoff and reduces them by 26 at the other. This sign reversal concerns a single decision. For Qwen3 the score effect helps at both cutoffs. The opening cutoff effect alone on omitted scores saves only one failure.

## Episodes

Each reconstructed policy starts from the original state and follows its own choices. After a cache miss, we bound all subsequent costs by the shortest and longest paths allowed by the simulator and candidate generator. Original arms were checked separately in craft/. The table reports conservative outer bounds on mean interactions in these 180 games. Bounds incorporate missing outcomes, without a sampling interpretation. Completes count exact paths for AB then BA. Changing the cutoff moves from the omission cutoff to the display cutoff.

| Model | Completes | AB | BA | Cutoff effect on B scores | Score effect at A cutoff | Interaction |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5 | 30, 58 | 7.36 to 14.33 | 9.25 to 14.92 | 0.45 to 6.12 | −3.44 to 2.23 | −8.98 to 3.67 |
| Qwen3 | 61, 79 | 7.86 to 13.82 | 8.60 to 12.67 | −4.47 to −0.40 | −1.62 to 2.45 | −2.37 to 7.66 |
| Mistral | 87, 93 | 8.04 to 11.14 | 8.26 to 11.74 | −1.57 to 1.91 | −2.13 to 1.35 | −3.44 to 3.14 |
| Gemma | 150, 135 | 6.90 to 7.74 | 7.43 to 8.82 | 0.20 to 1.59 | −1.50 to −0.11 | −2.02 to 0.22 |

**The two Qwens’ cutoff changes alone have opposite signs when applied to omission scores.** The difference between those effects is bounded by 0.85 to 10.59 interactions. Across 10,000 paired game draws within strata, the lower endpoint’s 2.5th percentile is 0.256. For Qwen3 alone the upper endpoint’s 97.5th percentile is +0.044. The direction for these recorded games is firmer than the population interpretation. These interventions implement different numerical cutoff changes in each checkpoint.

Gemma gives a different example of offsetting effects. First changing the cutoff with omission scores necessarily adds at least 0.20, then showing the objective at the display cutoff necessarily removes at least 0.11, leaving +0.089. The latter upper endpoint reaches +0.033 under resampling. This decomposition depends on the order. Changing scores first has an unresolved sign in all four. Neither symmetric component nor the full interaction is sign-identified for any model. Endpoints of separately reported intervals cannot in general be combined as if simultaneous. At every corner the two symmetric contributions sum exactly to the observed difference, checked numerically.

effects.csv contains every arm, both conditional effects in each direction, symmetric averages, interaction and diagonal. The bootstrap columns give the low percentile of the lower endpoint and high percentile of the upper endpoint. They are descriptive sampling sensitivity conditional on existing thresholds, without a simultaneous coverage guarantee. No reserved calibration inputs were reopened. A separate proposal-order study finds the fixed-threshold interaction 0.0447 [0.0016, 0.0889] on 552 menus but its refit interval crosses zero. That result motivates caution and supplies no refit interval for this episode panel.

## Attempted recovery from diagnostic controls

Canonical complete messages were reconstructed within game, preserving the original simulator and score grid. Across the later random control runs, 2,708 of 11,672 repeated Qwen3.5 inputs and 8,417 of 12,762 repeated Qwen3 inputs disagree with their main scores. The largest opening discrepancies are 0.219 and 2.922 nats. Substituting the control opening scores into the original policy changes one shown choice and two omitted choices for Qwen3.5, five and six for Qwen3. No cause for the drift has been established. Keep the random controls as separate executions. Do not merge the Qwen caches. The augmented Qwen rows retained by the code illustrate what a within-game agreement screen would do and are excluded from the conclusions and compute budget.

Mistral agrees on 10,934 of 10,934 shared scores. Its 6,912 additional keys recover 11 and seven more complete paths, respectively. Under a cross-run stability assumption the resulting interaction lies between −2.77 and 2.91. This sensitivity still leaves direction unresolved. There is no Gemma control run. The primary table keeps the same provenance for all four.

## Can the explanation travel to a different family?

The retrospective test fits on the first 15 games in each stratum from other model families and evaluates on the last 15 in the target model. Both Qwens are excluded together when either is the target. All 90 evaluation games had previously been analyzed. Predictions were written and hashed before evaluation in this script. No prospective claim follows.

At the opening we take contextual score changes from training donors with the same depth and ordered feasibility pattern. We rescale them by the ratio of target to donor standard deviations of training reference scores and apply them to the target’s reference vector. The actual policy and historical cutoff then give a distribution of initial costs. This requires menu feasibility and both historical cutoff constants. No target display score enters this prediction. The competing methods include zero change, a depth mean, matching the menu structure, conditioning on the reference error, moving the threshold alone, applying a mean rank-wise shift, and estimating rank-wise acceptance independently. Some donor baselines use outcomes at the tested policy. The depth-only comparator was added after the initial analysis.

For episodes we fit a linear relation within depth on donor first-passing episodes, using reference excess over shortest cost and the opening difference. For the target we substitute the predicted opening difference. This is a conditional prediction given a complete reference rollout, simulator costs and the historical operating points. A separate comparator observes both opening scores. For highest-score transfer the episode fit still uses first-passing donors.

| Target | Opening change predicted / observed | Episode change predicted / observed | Episode against neutral predicted / observed | Episode squared loss minus reference-only |
|---|---:|---:|---:|---:|
| Qwen3.5 | .396 / .722 | .19 / 2.64 | .43 / 2.79 | −1.75 [−2.06, −1.44] |
| Qwen3 | −.092 / −.222 | −.92 / −1.90 | −.19 / 1.14 | 1.07 [.37, 1.79] |
| Mistral | −.036 / −.411 | −.44 / −.28 | .86 / −.21 | .34 [−.17, .93] |
| Gemma | .358 / .156 | 2.29 / .09 | 2.29 / .02 | 1.40 [.82, 2.00] |

The first two comparisons and loss difference use omission. Opening cost is failure probability. Episode cost is interactions. The 90-game split explains differences from full-sample averages. The transfer gets both Qwen signs versus omission, but substantially misses magnitudes and misses Qwen3’s dependence on the reference. At the more permissive opening cutoff it predicts −.106 for Qwen3.5 against +.467. For highest-score episode selection it predicts +2.74 for Gemma against zero. No reliable general forecast emerged.

Calibration also fails at the opening. For Gemma versus omission the forecast assigns 44.8% harm and 9.0% benefit against 15.6% and zero observed. The central donor interval covers all outcomes but averages a full unit in width. For Mistral the forecast assigns 10.0% benefit against 46.7% observed. A simple cutoff-only rule has lower squared error than transport for Qwen3.5, .100 versus .212, with paired difference .112 [.052, .167]. For Qwen3 the difference favors transfer by .103 [.057, .151]. These intervals resample evaluation games 10,000 times, keeping donors and cutoffs fixed. They do not quantify extrapolation across model families.

For analysis use opening_comparison.csv, episode_forecasts.csv and observed_opening_comparator.csv. Running the scripts also produces intermediate forecast files. In those raw opening files “depth” also matches feasibility and all harm, help and coverage forecast fields belong only to transport. report.py corrects these presentation issues and adds the separate depth control without modifying the hashed predictions. Episode outputs include counts for harmful and beneficial signs separately. No calibrated episode prediction intervals are asserted.
