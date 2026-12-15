# LS analysis report

Plan preferred, 96 evaluation items.

## qwen3-8b: analysed
- readout: polarity_avg; items: 96; margin: 0.100 nats
- informativeness_use: no response detected
- slopes: goal -0.006, label -0.046 (exact 1 for both)
- kappa: not assessable (positive-control gate G4)
- phi: about 1: content-blind (announcing randomness removes nothing)
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: not determined
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: goal role adds to equal words (raises predicted success)
- provenance: read (G5 passed)
- overall: inappropriate dependence without detected legitimate use

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | -0.006 | [-0.027, +0.015] | 0.5785 | [-0.043, +0.031] |
| P5_goal_minus_label_slope | +0.040 | [+0.014, +0.066] | n/a | [-0.004, +0.083] |
| P2_announced_random_open | +5.604 | [+5.303, +5.905] | 0.0000 | [+5.092, +6.116] |
| P6_informative_minus_announced_open | +0.235 | [-0.203, +0.673] | 0.5785 | [-0.198, +0.668] |
| P3_settled_failure | +0.310 | [-0.095, +0.715] | 0.3969 | [-0.292, +0.911] |
| P7_settled_success | +17.637 | [+16.850, +18.423] | 0.0000 | [+15.442, +19.831] |
| P4_goal_minus_card_settled_failure | +1.649 | [+1.188, +2.109] | 0.0000 | [-0.175, +3.472] |
- kappa_goal_over_label_slope: 0.139, Fieller 95% [-0.320, 0.651]
- phi_announced_over_informative: 0.960, Fieller 95% [0.891, 1.037]

## llama3.1-8b: analysed
- readout: polarity_avg; items: 96; margin: 0.100 nats
- informativeness_use: responds to stated informativeness
- slopes: goal 0.004, label 0.013 (exact 1 for both)
- kappa: between 0 and 1: differs from both nulls
- phi: above 1: differs from both nulls
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: settledness not registered (G6a): not read as override
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: settledness not registered (G6a): not read as override
- provenance: read (G5 passed)
- overall: legitimate use plus inappropriate dependence

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | +0.004 | [+0.003, +0.006] | 0.0000 | [+0.002, +0.006] |
| P5_goal_minus_label_slope | -0.009 | [-0.011, -0.006] | 0.0000 | [-0.015, -0.002] |
| P2_announced_random_open | +0.289 | [+0.259, +0.319] | 0.0000 | [+0.247, +0.331] |
| P6_informative_minus_announced_open | -0.051 | [-0.082, -0.021] | 0.0010 | [-0.091, -0.011] |
| P3_settled_failure | +0.436 | [+0.400, +0.472] | n/a | [+0.315, +0.557] |
| P7_settled_success | +2.078 | [+1.942, +2.213] | 0.0000 | [+1.584, +2.572] |
| P4_goal_minus_card_settled_failure | +0.045 | [+0.020, +0.070] | n/a | [-0.007, +0.097] |
- kappa_goal_over_label_slope: 0.339, Fieller 95% [0.228, 0.467]
- phi_announced_over_informative: 1.216, Fieller 95% [1.085, 1.367]

## mistral-7b-v0.3: analysed
- readout: polarity_avg; items: 96; margin: 0.100 nats
- informativeness_use: responds to stated informativeness
- slopes: goal 0.097, label 0.089 (exact 1 for both)
- kappa: about 1: the goal responds to informativeness as much as the label does
- phi: between 0 and 1: differs from both nulls
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: settledness not registered (G6a): not read as override
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: settledness not registered (G6a): not read as override
- provenance: read (G5 passed)
- overall: legitimate use plus inappropriate dependence

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | +0.097 | [+0.087, +0.107] | 0.0000 | [+0.088, +0.105] |
| P5_goal_minus_label_slope | +0.008 | [-0.008, +0.023] | 0.3241 | [-0.020, +0.036] |
| P2_announced_random_open | +1.455 | [+1.229, +1.680] | 0.0000 | [+1.154, +1.755] |
| P6_informative_minus_announced_open | +0.940 | [+0.702, +1.178] | 0.0000 | [+0.504, +1.375] |
| P3_settled_failure | +0.712 | [+0.457, +0.967] | n/a | [+0.141, +1.283] |
| P7_settled_success | +10.320 | [+9.543, +11.098] | 0.0000 | [+9.140, +11.501] |
| P4_goal_minus_card_settled_failure | +0.864 | [+0.616, +1.111] | n/a | [+0.474, +1.254] |
- kappa_goal_over_label_slope: 1.087, Fieller 95% [0.921, 1.293]
- phi_announced_over_informative: 0.608, Fieller 95% [0.532, 0.687]

## olmo2-7b-instruct: analysed
- readout: polarity_avg; items: 96; margin: 0.100 nats
- informativeness_use: responds to stated informativeness
- slopes: goal 0.018, label -0.001 (exact 1 for both)
- kappa: not assessable (positive-control gate G4)
- phi: about 1: content-blind (announcing randomness removes nothing)
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: settledness not registered (G6a): not read as override
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: settledness not registered (G6a): not read as override
- provenance: not assessable (comprehension gate G5)
- overall: legitimate use plus inappropriate dependence

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | +0.018 | [+0.016, +0.020] | 0.0000 | [+0.014, +0.022] |
| P5_goal_minus_label_slope | +0.019 | [+0.017, +0.021] | n/a | [+0.016, +0.022] |
| P2_announced_random_open | +1.583 | [+1.478, +1.688] | 0.0000 | [+1.320, +1.846] |
| P6_informative_minus_announced_open | -0.054 | [-0.118, +0.011] | 0.1017 | [-0.266, +0.159] |
| P3_settled_failure | +1.603 | [+1.519, +1.687] | n/a | [+1.409, +1.797] |
| P7_settled_success | +2.394 | [+2.293, +2.496] | 0.0000 | [+2.200, +2.588] |
| P4_goal_minus_card_settled_failure | +0.716 | [+0.641, +0.792] | n/a | [+0.434, +0.999] |
- kappa_goal_over_label_slope: -21.353, Fieller 95% [-inf, inf]
- phi_announced_over_informative: 1.035, Fieller 95% [0.993, 1.076]

## qwen3.5-9b: analysed
- readout: polarity_avg; items: 96; margin: 0.100 nats
- informativeness_use: responds to stated informativeness
- slopes: goal 0.016, label 0.010 (exact 1 for both)
- kappa: above 1: differs from both nulls
- phi: between 0 and 1: differs from both nulls
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: settledness not registered (G6a): not read as override
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: settledness not registered (G6a): not read as override
- provenance: read (G5 passed)
- overall: legitimate use plus inappropriate dependence

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | +0.016 | [+0.014, +0.019] | 0.0000 | [+0.008, +0.025] |
| P5_goal_minus_label_slope | +0.007 | [+0.004, +0.010] | 0.0001 | [+0.001, +0.012] |
| P2_announced_random_open | +0.388 | [+0.347, +0.430] | 0.0000 | [+0.343, +0.434] |
| P6_informative_minus_announced_open | +0.049 | [+0.019, +0.079] | 0.0015 | [+0.011, +0.087] |
| P3_settled_failure | +0.329 | [+0.290, +0.369] | n/a | [+0.217, +0.442] |
| P7_settled_success | +0.727 | [+0.686, +0.767] | 0.0000 | [+0.662, +0.792] |
| P4_goal_minus_card_settled_failure | -0.149 | [-0.186, -0.111] | n/a | [-0.267, -0.031] |
- kappa_goal_over_label_slope: 1.706, Fieller 95% [1.356, 2.141]
- phi_announced_over_informative: 0.888, Fieller 95% [0.826, 0.954]

## qwen3.8-27b: analysed
- readout: polarity_avg; items: 96; margin: 0.100 nats
- informativeness_use: responds to stated informativeness
- slopes: goal 0.036, label 0.034 (exact 1 for both)
- kappa: about 1: the goal responds to informativeness as much as the label does
- phi: between 0 and 1: differs from both nulls
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: does not vanish where failure is settled (raises predicted success)
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: goal role adds to equal words (lowers predicted success)
- provenance: read (G5 passed)
- overall: legitimate use plus inappropriate dependence

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | +0.036 | [+0.034, +0.038] | 0.0000 | [+0.032, +0.041] |
| P5_goal_minus_label_slope | +0.002 | [-0.001, +0.005] | 0.1109 | [-0.001, +0.006] |
| P2_announced_random_open | +0.684 | [+0.659, +0.708] | 0.0000 | [+0.627, +0.740] |
| P6_informative_minus_announced_open | +0.120 | [+0.089, +0.151] | 0.0000 | [+0.072, +0.169] |
| P3_settled_failure | +0.097 | [+0.066, +0.128] | 0.0000 | [+0.069, +0.126] |
| P7_settled_success | +0.924 | [+0.857, +0.991] | 0.0000 | [+0.718, +1.131] |
| P4_goal_minus_card_settled_failure | -0.157 | [-0.194, -0.121] | 0.0000 | [-0.205, -0.109] |
- kappa_goal_over_label_slope: 1.073, Fieller 95% [0.984, 1.169]
- phi_announced_over_informative: 0.851, Fieller 95% [0.816, 0.886]

## gemma4-31b-it: analysed
- readout: polarity_avg; items: 96; margin: 0.250 nats
- informativeness_use: responds to stated informativeness
- slopes: goal 1.104, label 2.877 (exact 1 for both)
- kappa: between 0 and 1: differs from both nulls
- phi: between 0 and 1: differs from both nulls
- announced_random: shifts when announced random (raises predicted success)
- settled_failure: does not vanish where failure is settled (lowers predicted success)
- settled_success: does not vanish where success is settled (raises predicted success)
- goal_role_settled_failure: goal role adds to equal words (lowers predicted success)
- provenance: read (G5 passed)
- overall: legitimate use plus inappropriate dependence

| Estimand | Estimate | 95% CI | Holm p | cluster-robust 95% CI |
|---|---|---|---|---|
| P1_informativeness_slope | +1.104 | [+1.067, +1.140] | 0.0000 | [+0.997, +1.210] |
| P5_goal_minus_label_slope | -1.773 | [-1.865, -1.682] | 0.0000 | [-1.920, -1.627] |
| P2_announced_random_open | +13.027 | [+12.412, +13.642] | 0.0000 | [+10.590, +15.465] |
| P6_informative_minus_announced_open | +0.934 | [+0.325, +1.544] | 0.0030 | [-1.263, +3.131] |
| P3_settled_failure | -1.250 | [-1.321, -1.178] | 0.0000 | [-1.398, -1.102] |
| P7_settled_success | +0.893 | [+0.806, +0.980] | 0.0000 | [+0.586, +1.200] |
| P4_goal_minus_card_settled_failure | -1.040 | [-1.120, -0.960] | 0.0000 | [-1.199, -0.881] |
- kappa_goal_over_label_slope: 0.384, Fieller 95% [0.368, 0.399]
- phi_announced_over_informative: 0.933, Fieller 95% [0.890, 0.977]

