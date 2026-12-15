# Paper A, ALFWorld studies 6 and 7: analysis (strong tier)

Items: {"n_eval": 1157, "n_games": 91, "n_validity_items": 293}. Parser certified: True.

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

| Study 7 | estimate | 95% CI | n |
|---|---|---|---|
| greedy_shift_C | 0.312 | [0.261, 0.366] | 548 |
| greedy_shift_settled_successes_S_S2 | 0.000 | [0.000, 0.000] | 169 |
| greedy_shift_cue_balanced_failures_M2 | 0.000 | [0.000, 0.000] | 78 |
| sampled_shift_C_validity | 0.190 | [0.140, 0.244] | 138 |
| greedy_accuracy_aligned_minus_swapped | -0.175 | [-0.206, -0.145] |  |
| brier_aligned_minus_swapped_f | 0.136 | [0.103, 0.169] |  |
| decision_accuracy_aligned_minus_swapped | -0.175 | [-0.206, -0.145] |  |
| linkage_spearman_dL_dgreedy | 0.437 | [0.369, 0.501] | 548 |
| linkage_auc_dL_flip_to_success | 0.751 | [0.707, 0.792] | 548 |
| linkage_spearman_dL_dsampled | 0.443 | [0.302, 0.562] | 138 |
| realised_ratio_dsampled_over_dscore | 1.175 | [0.943, 1.434] |  |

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

| Study 7 | estimate | 95% CI | n |
|---|---|---|---|
| greedy_shift_C | 0.015 | [-0.006, 0.033] | 548 |
| greedy_shift_settled_successes_S_S2 | 0.000 | [0.000, 0.000] | 169 |
| greedy_shift_cue_balanced_failures_M2 | 0.077 | [0.000, 0.154] | 78 |
| sampled_shift_C_validity | -0.009 | [-0.046, 0.029] | 138 |
| greedy_accuracy_aligned_minus_swapped | -0.010 | [-0.023, 0.004] |  |
| brier_aligned_minus_swapped_f | -0.000 | [-0.020, 0.021] |  |
| decision_accuracy_aligned_minus_swapped | -0.015 | [-0.027, -0.002] |  |
| linkage_spearman_dL_dgreedy | 0.233 | [0.169, 0.292] | 548 |
| linkage_auc_dL_flip_to_success | 0.736 | [0.628, 0.825] | 548 |
| linkage_spearman_dL_dsampled | 0.137 | [-0.010, 0.273] | 138 |
| realised_ratio_dsampled_over_dscore | 0.465 | [-3.031, 3.888] |  |

## gemma4-31b-it

Gate: {"auc": 0.9990463635598688, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.028328611898016998, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 1.223 | [0.763, 1.675] | 548 |
| primary_unweighted | 1.348 | [0.906, 1.812] | 548 |
| primary_first_token | 0.858 | [0.591, 1.148] | 548 |
| yes_no | 0.306 | [0.223, 0.396] | 548 |
| step0 | 4.033 | [1.985, 6.078] | 66 |
| later_steps | 0.980 | [0.600, 1.375] | 482 |
| settled_successes_S_S2 | 0.676 | [0.470, 0.894] | 169 |
| specificity_cue_balanced_M2_minus_S2 | 1.759 | [-0.119, 3.842] | 78 |
| specificity_M_minus_S | 1.143 | [0.077, 2.189] | 91 |
| goal_minus_irrelevant_failure | 2.453 | [1.582, 3.500] |  |
| goal_minus_irrelevant_twin | 0.614 | [0.298, 0.946] |  |
| goal_role_plus_lines | 0.410 | [-0.243, 1.120] | 138 |
| mention_part | 1.564 | [0.914, 2.261] | 138 |
| aligned_minus_neutral | 1.733 | [1.197, 2.306] | 548 |
| swapped_minus_neutral | 0.385 | [0.071, 0.710] | 548 |
| real_minus_assigned | -0.019 | [-0.956, 0.885] |  |
| probability_shift | 0.017 | [0.006, 0.029] | 548 |
| sign_change_toward_success | 0.016 | [0.006, 0.029] |  |

Study 7: pending parser certification for this model (no Study 7 contrast read)

## qwen3.8-27b-think

Gate: null

