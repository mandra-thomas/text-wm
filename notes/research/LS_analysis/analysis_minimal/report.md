# LS analysis report

Plan minimal, 96 evaluation items.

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

