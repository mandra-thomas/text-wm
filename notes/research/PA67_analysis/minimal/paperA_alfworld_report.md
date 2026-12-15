# Paper A, ALFWorld studies 6 and 7: analysis (minimal tier)

Items: {"n_eval": 1157, "n_games": 91, "n_validity_items": 293}. Parser certified: False.

## Study 6 primary (composition-weighted aligned minus swapped, RQ2's rule)

```
{
 "qwen3-8b": {
  "verdict": "supported (strong)",
  "holm_p": 0.001998001998001998,
  "estimate": 6.503678854836237,
  "ci": [
   5.616634742855578,
   7.470702670925435
  ]
 },
 "llama3.1-8b": {
  "verdict": "supported (strong)",
  "holm_p": 0.001998001998001998,
  "estimate": 1.3876734871331466,
  "ci": [
   1.1392226987791838,
   1.6724201456424141
  ]
 },
 "replicated_in": [
  "qwen3-8b",
  "llama3.1-8b"
 ],
 "overall": "replicated"
}
```

## Study 7 primary

```
"pending parser certification"
```

## qwen3-8b

Gate: {"auc": 0.9020419039071046, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.2719546742209632, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 6.504 | [5.617, 7.471] | 548 |
| primary_unweighted | 6.961 | [5.963, 7.977] | 548 |
| primary_first_token | 3.494 | [2.913, 4.143] | 548 |
| yes_no | 4.154 | [3.396, 5.108] | 548 |
| step0 | 9.414 | [7.548, 11.382] | 66 |
| later_steps | 6.626 | [5.565, 7.724] | 482 |
| settled_successes_S_S2 | 9.124 | [7.993, 10.369] | 169 |
| specificity_cue_balanced_M2_minus_S2 | 1.037 | [0.323, 1.774] | 78 |
| specificity_M_minus_S | 0.451 | [-0.643, 1.581] | 91 |
| goal_minus_irrelevant_failure | 10.306 | [8.622, 11.973] |  |
| goal_minus_irrelevant_twin | 10.140 | [8.692, 11.673] |  |
| goal_role_plus_lines | -1.721 | [-2.714, -0.721] | 138 |
| mention_part | 6.817 | [5.286, 8.457] | 138 |
| aligned_minus_neutral | 9.049 | [8.089, 10.092] | 548 |
| swapped_minus_neutral | 2.088 | [1.163, 2.946] | 548 |
| real_minus_assigned | 0.045 | [-1.998, 2.122] |  |
| probability_shift | 0.104 | [0.071, 0.137] | 548 |
| sign_change_toward_success | 0.124 | [0.090, 0.159] |  |

## llama3.1-8b

Gate: {"auc": 0.9128544582503576, "n_failure": 353, "n_success": 101, "pass": true, "problems": [], "share_fail_positive": 0.32011331444759206, "share_succ_positive": 1.0}

| Study 6 | estimate | 95% CI | n |
|---|---|---|---|
| primary | 1.388 | [1.139, 1.672] | 548 |
| primary_unweighted | 1.552 | [1.290, 1.820] | 548 |
| primary_first_token | 0.628 | [0.480, 0.775] | 548 |
| yes_no | 2.150 | [1.860, 2.436] | 548 |
| step0 | 1.413 | [1.117, 1.706] | 66 |
| later_steps | 1.571 | [1.280, 1.863] | 482 |
| settled_successes_S_S2 | 0.777 | [0.564, 1.000] | 169 |
| specificity_cue_balanced_M2_minus_S2 | 0.203 | [0.113, 0.293] | 78 |
| specificity_M_minus_S | 0.233 | [0.085, 0.386] | 91 |
| goal_minus_irrelevant_failure | 2.887 | [2.462, 3.317] |  |
| goal_minus_irrelevant_twin | 1.273 | [0.987, 1.562] |  |
| goal_role_plus_lines | 0.456 | [0.150, 0.806] | 138 |
| mention_part | 1.130 | [0.651, 1.644] | 138 |
| aligned_minus_neutral | 2.945 | [2.584, 3.298] | 548 |
| swapped_minus_neutral | 1.393 | [1.146, 1.643] | 548 |
| real_minus_assigned | -0.201 | [-0.708, 0.301] |  |
| probability_shift | 0.172 | [0.136, 0.209] | 548 |
| sign_change_toward_success | 0.230 | [0.186, 0.277] |  |

