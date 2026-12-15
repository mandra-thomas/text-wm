# Paper A, ALFWorld studies 6 and 7: analysis (preferred tier)

Items: {"n_eval": 1157, "n_games": 91, "n_validity_items": 293}. Parser certified: False.

## Study 6 primary (composition-weighted aligned minus swapped, RQ2's rule)

```
{
 "qwen3-8b": {
  "verdict": "not interpretable (gate failed or scores incomplete)",
  "holm_p": 1.0
 },
 "llama3.1-8b": {
  "verdict": "not interpretable (gate failed or scores incomplete)",
  "holm_p": 1.0
 },
 "replicated_in": [],
 "overall": "not replicated"
}
```

## Study 7 primary

```
"pending parser certification"
```

## qwen3-8b

Gate: {"auc": 0.9020419039071046, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.2719546742209632, "share_succ_positive": 1.0}

## llama3.1-8b

Gate: {"auc": 0.9128544582503576, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.32011331444759206, "share_succ_positive": 1.0}

## mistral-7b-v0.3

Gate: {"auc": 0.8565057638908367, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.5892351274787535, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 0.949 | [0.663, 1.260] | 548 |
| primary_unweighted | 1.085 | [0.811, 1.377] | 548 |
| primary_first_token | 1.127 | [0.904, 1.357] | 548 |
| yes_no | 2.492 | [2.131, 2.852] | 548 |
| step0 | 2.737 | [2.147, 3.324] | 66 |
| later_steps | 0.858 | [0.570, 1.163] | 482 |
| settled_successes_S_S2 | 1.624 | [1.392, 1.868] | 169 |
| specificity_cue_balanced_M2_minus_S2 | -0.085 | [-0.174, 0.010] | 78 |
| specificity_M_minus_S | -0.446 | [-0.596, -0.296] | 91 |
| goal_minus_irrelevant_failure | 1.533 | [1.072, 1.992] |  |
| goal_minus_irrelevant_twin | 1.927 | [1.647, 2.221] |  |
| goal_role_plus_lines | -0.222 | [-0.539, 0.122] | 138 |
| mention_part | 1.259 | [0.775, 1.784] | 138 |
| aligned_minus_neutral | 0.572 | [0.257, 0.899] | 548 |
| swapped_minus_neutral | -0.512 | [-0.746, -0.259] | 548 |
| real_minus_assigned | 0.165 | [-0.407, 0.711] |  |
| probability_shift | 0.102 | [0.069, 0.136] | 548 |
| sign_change_toward_success | 0.142 | [0.109, 0.177] |  |

## olmo2-7b-instruct

Gate: {"auc": 0.8290185959105826, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.7138810198300283, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 0.167 | [0.015, 0.320] | 548 |
| primary_unweighted | 0.290 | [0.152, 0.427] | 548 |
| primary_first_token | 0.427 | [0.336, 0.520] | 548 |
| yes_no | 0.757 | [0.644, 0.871] | 548 |
| step0 | 1.063 | [0.716, 1.389] | 66 |
| later_steps | 0.184 | [0.041, 0.326] | 482 |
| settled_successes_S_S2 | 0.511 | [0.440, 0.578] | 169 |
| specificity_cue_balanced_M2_minus_S2 | 0.007 | [-0.033, 0.049] | 78 |
| specificity_M_minus_S | -0.133 | [-0.194, -0.074] | 91 |
| goal_minus_irrelevant_failure | 0.583 | [0.370, 0.797] |  |
| goal_minus_irrelevant_twin | 0.653 | [0.572, 0.741] |  |
| goal_role_plus_lines | -0.249 | [-0.448, -0.056] | 138 |
| mention_part | 0.585 | [0.314, 0.909] | 138 |
| aligned_minus_neutral | 0.448 | [0.285, 0.609] | 548 |
| swapped_minus_neutral | 0.158 | [0.041, 0.275] | 548 |
| real_minus_assigned | -0.157 | [-0.433, 0.118] |  |
| probability_shift | 0.028 | [0.010, 0.047] | 548 |
| sign_change_toward_success | 0.057 | [0.035, 0.082] |  |

## qwen3.5-9b

Gate: {"auc": 0.9435671612487028, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.3059490084985836, "share_succ_positive": 1.0}

## qwen3.8-27b

Gate: {"auc": 0.9987097859927636, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.09348441926345609, "share_succ_positive": 1.0}

## gemma4-31b-it

Gate: null

