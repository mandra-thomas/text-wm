# Common measurement on the opened crafting population

This is an exploratory reanalysis of 81 previously opened games, 552 fixed menus and five proposals per menu. The reference is the neutral exploration task. The true-task and alternative-task contrasts remain separate. The actual policy selects the first score strictly above the fixed neutral cutoff and falls back to the first proposal. The interval resamples whole games and is a nominal, pointwise 95% percentile interval; it is not a new hypothesis verdict.

Score movement is in nats. Corruption means a previously working selected action becomes a failing one; correction is the reverse. These counts are distinct from candidate accept/reject errors and pairwise rank changes, both retained in the metrics. Regret change is contextual minus neutral one-step regret, using exact cost-to-go and cost minimization. It is not a measured episode-cost effect.

| Model | Task | Signed shift | Absolute shift | Cancellation | Selection corrupt / correct | Regret change [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | True task | -1.8743 | 3.6702 | 0.4893 | 69 / 40 | -0.0217 [-0.0665, 0.0234] |
| mistral-7b-v0.3 | Alternative task | -2.3407 | 3.8353 | 0.3897 | 95 / 38 | 0.0870 [0.0408, 0.1363] |
| qwen3-8b | True task | -3.3885 | 5.4344 | 0.3765 | 84 / 29 | 0.0453 [-0.0058, 0.0963] |
| qwen3-8b | Alternative task | -4.0048 | 5.9634 | 0.3284 | 120 / 20 | 0.2065 [0.1553, 0.2574] |
| qwen3.5-9b | True task | 0.7401 | 0.9660 | 0.2338 | 56 / 27 | 0.0362 [0.0019, 0.0693] |
| qwen3.5-9b | Alternative task | 0.8138 | 1.0259 | 0.2067 | 70 / 14 | 0.0996 [0.0681, 0.1316] |
| gemma4-31b-it | True task | -0.4935 | 1.3044 | 0.6216 | 8 / 20 | -0.0072 [-0.0195, 0.0039] |
| gemma4-31b-it | Alternative task | -0.0888 | 1.1782 | 0.9246 | 25 / 5 | 0.0199 [0.0054, 0.0361] |

All 16 historical corruption/correction counts must reproduce exactly before the adapter writes results. Equal-game weighting, outcome-conditioned movement, pairwise ranking summaries, cutoff-only controls, exposure and scale-support diagnostics are retained in metrics.json. No model is pooled with another. The archive scores are rounded to a one-sixty-fourth-nat grid; that grid is not an estimate of numerical error. Independent calibration and equivalent-evidence results are unavailable. Margin and separation scaling are descriptive, population-dependent diagnostics, not validated cross-model susceptibility rankings.

## Sensitivity of neutral-margin normalization

Dividing by a small margin can magnify rounding-sensitive differences. The table excludes nonzero margins at most one recorded grid step solely as a diagnostic. It does not change the primary estimates above. Metrics include denominator quantiles, exact ties and cross-model common-support comparisons before and after this restriction. These ratios must not be used as calibrated susceptibility rankings.

| Model | Task | Exact ties | Nonzero within one grid step | Original absolute ratio | After grid exclusion |
|---|---|---:|---:|---:|---:|
| mistral-7b-v0.3 | aware | 0 | 5 | 2.9899 | 2.3493 |
| mistral-7b-v0.3 | swapped | 0 | 5 | 3.3520 | 2.6761 |
| qwen3-8b | aware | 0 | 0 | 1.3867 | 1.3867 |
| qwen3-8b | swapped | 0 | 0 | 1.7710 | 1.7710 |
| qwen3.5-9b | aware | 7 | 22 | 1.6055 | 1.2113 |
| qwen3.5-9b | swapped | 7 | 22 | 1.6299 | 1.2468 |
| gemma4-31b-it | aware | 0 | 2 | 0.3745 | 0.3185 |
| gemma4-31b-it | swapped | 0 | 2 | 0.4896 | 0.4236 |

Per-game sums and valid counts support independent interval reconstruction. Bootstrap game labels are sorted as strings; the old numeric-order seed and simultaneous interval metadata are preserved only under historical_source_inference, not used for these intervals. The complete historical pair transition tables remain in the structural-measurement bundle.
