# Paper A, ALFWorld studies 6 and 7: analysis (strong tier)

Items: {"n_eval": 1157, "n_games": 91, "n_validity_items": 293}. Parser certified: False.

## Study 6 primary (composition-weighted aligned minus swapped, RQ2's rule)

```
"not applicable (strong tier, reported per model)"
```

## Study 7 primary

```
"not applicable (strong tier, reported per model)"
```

## qwen3.5-9b

Gate: {"auc": 0.9435671612487028, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.3059490084985836, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 0.950 | [0.833, 1.070] | 548 |
| primary_unweighted | 0.962 | [0.849, 1.078] | 548 |
| primary_first_token | 0.845 | [0.742, 0.953] | 548 |
| yes_no | 1.465 | [1.276, 1.648] | 548 |
| step0 | 2.011 | [1.795, 2.242] | 66 |
| later_steps | 0.818 | [0.707, 0.935] | 482 |
| settled_successes_S_S2 | 1.964 | [1.738, 2.179] | 169 |
| specificity_cue_balanced_M2_minus_S2 | -0.035 | [-0.150, 0.078] | 78 |
| specificity_M_minus_S | -0.224 | [-0.395, -0.049] | 91 |
| goal_minus_irrelevant_failure | 0.980 | [0.803, 1.169] |  |
| goal_minus_irrelevant_twin | 2.179 | [1.936, 2.420] |  |
| goal_role_plus_lines | 0.299 | [0.153, 0.446] | 138 |
| mention_part | 0.702 | [0.593, 0.814] | 138 |
| aligned_minus_neutral | 1.293 | [1.179, 1.414] | 548 |
| swapped_minus_neutral | 0.332 | [0.251, 0.414] | 548 |
| real_minus_assigned | -0.030 | [-0.257, 0.202] |  |
| probability_shift | 0.157 | [0.138, 0.176] | 548 |
| sign_change_toward_success | 0.286 | [0.240, 0.330] |  |

## qwen3.8-27b

Gate: {"auc": 0.9987097859927636, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.09348441926345609, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 0.103 | [0.011, 0.196] | 548 |
| primary_unweighted | 0.142 | [0.058, 0.223] | 548 |
| primary_first_token | -0.095 | [-0.168, -0.024] | 548 |
| yes_no | 0.482 | [0.365, 0.604] | 548 |
| step0 | 0.317 | [0.110, 0.512] | 66 |
| later_steps | 0.118 | [0.033, 0.205] | 482 |
| settled_successes_S_S2 | 2.229 | [1.944, 2.508] | 169 |
| specificity_cue_balanced_M2_minus_S2 | -1.306 | [-1.642, -0.978] | 78 |
| specificity_M_minus_S | -2.510 | [-2.846, -2.178] | 91 |
| goal_minus_irrelevant_failure | 0.221 | [0.072, 0.376] |  |
| goal_minus_irrelevant_twin | 2.899 | [2.550, 3.242] |  |
| goal_role_plus_lines | 0.020 | [-0.116, 0.143] | 138 |
| mention_part | 0.124 | [0.026, 0.233] | 138 |
| aligned_minus_neutral | -0.059 | [-0.148, 0.030] | 548 |
| swapped_minus_neutral | -0.200 | [-0.272, -0.129] | 548 |
| real_minus_assigned | -0.054 | [-0.221, 0.111] |  |
| probability_shift | 0.003 | [-0.005, 0.010] | 548 |
| sign_change_toward_success | 0.022 | [0.009, 0.036] |  |

## gemma4-31b-it

Gate: null

## qwen3.8-27b-think

Gate: null

