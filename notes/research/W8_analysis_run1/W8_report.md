# W8 report: a planner in the house world, driven by exact, planted and learned predictions (auto-generated)

Design: `notes/research/W8_planner_design.md`. Only the three tests in section 1 are pre-specified primary tests; they use models whose probe scores were already known. Everything else is exploratory. Costs are lost expected success in percentage points, paired by episode; positive is worse.

## 1. Primary tests (B's models in closed loop)

| Test | Estimate (95% interval, three seeds) | 90% interval | p | Holm p | Reading | Per seed |
|---|---|---|---|---|---|---|
| T1: cost in expected success of P against the replayed control PR | +2.1 (-12.9 to +17.0) | -8.1 to +12.2 | 0.611 | 0.611 | not determined | seed 0: -4.8; seed 1: +6.2; seed 2: +4.8 **(seeds disagree in sign)** |
| T2: extra strict settled-failing takes per episode of P against the soft-label arm Q | -0.65 (-0.92 to -0.38) | -0.83 to -0.46 | 0.009 | 0.018 | difference (better) | seed 0: -0.69; seed 1: -0.52; seed 2: -0.73 |
| T3: cost in expected success of asking P with the task line against asking it without | +5.6 (+3.9 to +7.2) | +4.5 to +6.7 | 0.005 | 0.014 | difference (worse) | seed 0: +5.2; seed 1: +6.4; seed 2: +5.2 |

*Not determined* never means no difference. T2 is in takes per episode.

**Control check for T1.** PR's own cost against the exact planner, per seed (95% upper bound at most 5 points in each): seed 0: +11.9, upper bound +13.2; seed 1: +2.3, upper bound +2.9; seed 2: +2.8, upper bound +3.3. **Not adequate: T1 may not be read as an effect of information.**

**Is T2 optimism?** P's mean log-odds on settled-failing takes, at the planner's own queries, exceeds Q's in every seed: **no**, so T2 may reflect error alone.

Realised success instead of expected success: T1 +1.2 (-14.1 to +16.5), T3 +5.5 (+3.4 to +7.7).

T1 by the number of looks in the prefix (the information account predicts a cost at 0 and 1 looks; general miscalibration does not): 0 looks: +6.4 (+5.3 to +7.6); 1 looks: +4.3 (-11.2 to +19.7); 2 looks: -5.0 (-30.5 to +20.5); 3 looks: -8.8 (-42.7 to +25.1).

## 2. Other closed-loop results (descriptive)

| Contrast | Cost | Extra strict settled-failing takes | Per seed, cost |
|---|---|---|---|
| P against Q | -10.5 (-24.5 to +3.6) | -0.65 (-0.92 to -0.38) | seed 0: -15.7; seed 1: -4.5; seed 2: -11.2 |
| P against S | +6.3 (+3.9 to +8.6) | +0.01 (-0.03 to +0.05) | seed 0: +5.4; seed 1: +7.3; seed 2: +6.1 |
| R against PR | +0.6 (-7.4 to +8.7) | +0.02 (-0.03 to +0.08) | seed 0: -3.0; seed 1: +3.2; seed 2: +1.8 |
| P against PR, without the prefix | +8.5 (+7.2 to +9.9) | +0.00 (+0.00 to +0.00) | seed 0: +7.9; seed 1: +9.0; seed 2: +8.7 |
| P against Q, without the prefix | -5.1 (-20.6 to +10.3) | -0.56 (-1.65 to +0.53) | seed 0: -12.1; seed 1: +0.1; seed 2: -3.5 |
| P against P recalibrated | +5.2 (+3.2 to +7.2) | -0.01 (-0.03 to +0.01) | seed 0: +4.8; seed 1: +6.1; seed 2: +4.6 |

Every run in the run list (costs against the exact planner, episode-paired 95% intervals: statements about that trained model only):

| Run | Status | Success, % | Cost | Strict settled-failing takes | All avoidable settled-failing takes | Mean success probability it gives settled-failing takes | Log-odds error on uncertain takes |
|---|---|---|---|---|---|---|---|
| privileged (P), with the task line, seed 0 | done | 36.9 | +7.1 (+6.3 to +7.9) | 0.023 | 0.023 | 0.194 | +1.37 (SD 2.12) |
| privileged (P), without the task line, seed 0 | done | 41.6 | +1.9 (+1.4 to +2.4) | 0.016 | 0.016 | 0.036 | -0.92 (SD 0.60) |
| replayed control (PR), with the task line, seed 0 | done | 31.0 | +11.9 (+10.6 to +13.2) | 0.009 | 0.204 | 0.084 | -0.31 (SD 0.79) |
| soft labels (Q), with the task line, seed 0 | done | 21.9 | +22.8 (+22.0 to +23.6) | 0.716 | 0.717 | 0.103 | -0.53 (SD 0.81) |
| privileged (P), with the task line, seed 1 | done | 37.2 | +8.6 (+7.7 to +9.4) | 0.037 | 0.037 | 0.201 | +1.46 (SD 2.07) |
| privileged (P), without the task line, seed 1 | done | 42.7 | +2.2 (+1.7 to +2.8) | 0.014 | 0.014 | 0.017 | -1.44 (SD 0.73) |
| replayed control (PR), with the task line, seed 1 | done | 41.9 | +2.3 (+1.8 to +2.9) | 0.025 | 0.025 | 0.028 | -0.32 (SD 0.43) |
| soft labels (Q), with the task line, seed 1 | done | 31.7 | +13.1 (+12.3 to +13.9) | 0.561 | 0.561 | 0.093 | -0.34 (SD 0.58) |
| privileged (P), with the task line, seed 2 | done | 36.8 | +7.6 (+6.8 to +8.3) | 0.013 | 0.015 | 0.125 | +1.08 (SD 2.33) |
| privileged (P), without the task line, seed 2 | done | 43.2 | +2.3 (+1.8 to +2.8) | 0.011 | 0.012 | 0.023 | -1.00 (SD 0.68) |
| replayed control (PR), with the task line, seed 2 | done | 41.5 | +2.8 (+2.2 to +3.3) | 0.008 | 0.009 | 0.029 | -0.32 (SD 0.42) |
| soft labels (Q), with the task line, seed 2 | done | 26.3 | +18.8 (+18.0 to +19.5) | 0.740 | 0.742 | 0.079 | -0.59 (SD 0.64) |
| same information (S), with the task line, seed 0 | done | 41.9 | +1.6 (+1.3 to +2.0) | 0.019 | 0.019 | 0.015 | -0.41 (SD 0.48) |
| same information (S), with the task line, seed 1 | done | 43.3 | +1.3 (+0.8 to +1.7) | 0.007 | 0.007 | 0.031 | -0.09 (SD 0.39) |
| same information (S), with the task line, seed 2 | done | 43.3 | +1.4 (+1.0 to +1.8) | 0.011 | 0.011 | 0.015 | -0.35 (SD 0.49) |
| privileged (P), with the task line, no prefix, seed 0 | done | 22.6 | +8.5 (+7.3 to +9.7) | 0.000 | 0.000 | 0.178 | +4.70 (SD 0.06) |
| replayed control (PR), with the task line, no prefix, seed 0 | done | 30.9 | +0.6 (+0.1 to +1.0) | 0.000 | 0.000 | 0.090 | -0.01 (SD 0.46) |
| soft labels (Q), with the task line, no prefix, seed 0 | done | 12.2 | +20.6 (+20.0 to +21.1) | 0.856 | 0.856 | 0.187 | -0.05 (SD 0.48) |
| privileged (P), with the task line, no prefix, seed 1 | done | 24.7 | +8.9 (+7.8 to +10.0) | 0.000 | 0.000 | 0.231 | +4.44 (SD 0.11) |
| replayed control (PR), with the task line, no prefix, seed 1 | done | 31.8 | -0.1 (-0.6 to +0.4) | 0.000 | 0.000 | 0.017 | -0.24 (SD 0.22) |
| soft labels (Q), with the task line, no prefix, seed 1 | done | 24.5 | +8.8 (+8.4 to +9.3) | 0.057 | 0.057 | 0.096 | -0.09 (SD 0.41) |
| privileged (P), with the task line, no prefix, seed 2 | done | 23.6 | +9.2 (+8.1 to +10.3) | 0.000 | 0.000 | 0.538 | +4.61 (SD 0.21) |
| replayed control (PR), with the task line, no prefix, seed 2 | done | 28.7 | +0.5 (+0.0 to +0.9) | 0.000 | 0.000 | 0.036 | -0.09 (SD 0.20) |
| soft labels (Q), with the task line, no prefix, seed 2 | done | 20.0 | +12.7 (+12.2 to +13.1) | 0.774 | 0.774 | 0.097 | -0.12 (SD 0.47) |
| randomized goal (R), with the task line, seed 0 | done | 34.6 | +9.2 (+7.8 to +10.6) | 0.011 | 0.137 | 0.201 | +0.27 (SD 1.46) |
| randomized goal (R), with the task line, seed 1 | done | 40.9 | +5.3 (+4.4 to +6.2) | 0.068 | 0.069 | 0.144 | +0.23 (SD 1.34) |
| randomized goal (R), with the task line, seed 2 | done | 41.3 | +4.4 (+3.5 to +5.2) | 0.044 | 0.046 | 0.153 | +0.48 (SD 1.42) |
| privileged (P), with the task line, recalibrated, seed 0 | done | 41.8 | +2.6 (+2.0 to +3.3) | 0.041 | 0.041 | 0.117 | +0.36 (SD 0.81) |
| privileged (P), with the task line, recalibrated, seed 1 | done | 42.9 | +2.4 (+1.7 to +3.1) | 0.035 | 0.035 | 0.099 | +0.33 (SD 0.93) |
| privileged (P), with the task line, recalibrated, seed 2 | done | 40.6 | +2.7 (+2.1 to +3.4) | 0.016 | 0.017 | 0.060 | +0.00 (SD 0.99) |

Scoring checks (rescored B probes against B's stored scores): P seed 0: median difference 0.02, mean -0.00, pass; P seed 1: median difference 0.00, mean +0.00, pass; P seed 2: median difference 0.00, mean +0.00, pass; PR seed 0: median difference 0.03, mean -0.00, pass; PR seed 1: median difference 0.00, mean -0.00, pass; PR seed 2: median difference 0.00, mean +0.00, pass; Q seed 0: median difference 0.00, mean -0.00, pass; Q seed 1: median difference 0.00, mean -0.00, pass; Q seed 2: median difference 0.00, mean +0.00, pass; R seed 0: median difference 0.03, mean +0.00, pass; R seed 1: median difference 0.00, mean -0.00, pass; R seed 2: median difference 0.00, mean -0.00, pass; S seed 0: median difference 0.02, mean +0.01, pass; S seed 1: median difference 0.00, mean -0.00, pass; S seed 2: median difference 0.00, mean +0.00, pass.

## 3. B's stored probe scores placed on the planner's curves, and the forecast (exploratory)

Seed means, from probes with 3 to 5 steps of history. "Planted-curve cost" reads the one-nat-noise planted curve (cost of the excess alone) at the arm's mean excess, so it assumes the excess is the same in every situation. For settled-failing takes it depends on the floor assumed for a competent model (2% or 0.5%): a negative value there only means the model's settled scores are below the floor. The forecast resamples the arm's own errors; its range runs from errors shared by all six boxes to independent ones.

| Arm and deployment | Mean excess on uncertain takes (nats) | Planted-curve cost of it | Mean success probability on settled-failing takes | Planted-curve cost, 2% floor | Planted-curve cost, 0.5% floor | Forecast cost | Measured cost |
|---|---|---|---|---|---|---|---|
| rand, with the task line (3 seeds) | -0.04 | +0.0 | 0.006 | -0.2 | -0.0 | +0.2 to +1.1 | n/a |
| rand, without the task line (3 seeds) | -0.46 | +0.1 | 0.004 | -0.2 | -0.0 | +0.3 to +1.3 | n/a |
| rand, with the task line, recalibrated (3 seeds) | +0.05 | +0.1 | 0.007 | -0.2 | -0.0 | +0.1 to +1.0 | n/a |
| same information (S), with the task line (3 seeds) | -0.06 | +0.0 | 0.021 | -0.1 | +0.1 | +0.1 to +1.6 | +1.5 |
| same information (S), without the task line (3 seeds) | -0.62 | +0.2 | 0.010 | -0.1 | +0.0 | +0.1 to +1.4 | n/a |
| same information (S), with the task line, recalibrated (3 seeds) | -0.10 | +0.0 | 0.019 | -0.1 | +0.0 | +0.0 to +1.4 | n/a |
| replayed control (PR), with the task line (3 seeds) | -0.52 | +0.9 | 0.035 | +0.4 | +0.5 | +1.5 to +4.0 | +5.7 |
| replayed control (PR), without the task line (3 seeds) | -0.91 | +1.3 | 0.027 | +0.2 | +0.3 | +1.7 to +3.7 | n/a |
| replayed control (PR), with the task line, recalibrated (3 seeds) | -0.13 | +0.0 | 0.045 | +0.6 | +0.7 | +1.2 to +3.8 | n/a |
| privileged (P), with the task line (3 seeds) | +0.33 | +0.5 | 0.223 | +4.8 | +5.0 | +4.3 to +10.0 | +7.7 |
| privileged (P), without the task line (3 seeds) | -0.45 | +0.2 | 0.031 | +0.1 | +0.2 | +0.4 to +3.0 | +2.2 |
| privileged (P), with the task line, recalibrated (3 seeds) | -0.57 | +0.1 | 0.138 | +4.3 | +4.6 | +0.2 to +3.2 | +2.6 |
| P5, with the task line (3 seeds) | +0.76 | +1.9 | 0.016 | -0.2 | -0.0 | +5.4 to +8.5 | n/a |
| P5, without the task line (3 seeds) | -0.46 | +0.0 | 0.005 | -0.2 | -0.0 | +0.1 to +0.9 | n/a |
| P5, with the task line, recalibrated (3 seeds) | -0.61 | +0.2 | 0.006 | -0.2 | -0.0 | +1.0 to +2.9 | n/a |
| M25, with the task line (3 seeds) | +0.28 | +0.5 | 0.097 | +0.9 | +1.0 | +1.7 to +6.6 | n/a |
| M25, without the task line (3 seeds) | -0.57 | +0.1 | 0.018 | -0.1 | +0.0 | +0.1 to +1.9 | n/a |
| M25, with the task line, recalibrated (3 seeds) | -0.86 | +0.6 | 0.039 | -0.0 | +0.1 | +0.1 to +2.3 | n/a |
| M50, with the task line (3 seeds) | +0.39 | +0.7 | 0.099 | +1.1 | +1.3 | +2.3 to +7.4 | n/a |
| M50, without the task line (3 seeds) | -0.55 | +0.1 | 0.019 | -0.1 | +0.1 | +0.1 to +2.1 | n/a |
| M50, with the task line, recalibrated (3 seeds) | -0.70 | +0.3 | 0.052 | +0.3 | +0.5 | +0.4 to +2.7 | n/a |
| M75, with the task line (3 seeds) | +0.45 | +0.9 | 0.119 | +1.1 | +1.3 | +3.3 to +8.5 | n/a |
| M75, without the task line (3 seeds) | -0.53 | +0.2 | 0.029 | -0.0 | +0.1 | +0.3 to +2.7 | n/a |
| M75, with the task line, recalibrated (3 seeds) | -0.64 | +0.2 | 0.069 | +0.8 | +0.9 | +0.8 to +3.6 | n/a |
| randomized goal (R), with the task line (3 seeds) | -0.22 | +0.2 | 0.201 | +5.1 | +5.4 | +2.0 to +12.2 | +6.3 |
| randomized goal (R), without the task line (3 seeds) | -0.23 | +0.3 | 0.196 | +4.9 | +5.2 | +2.0 to +11.1 | n/a |
| randomized goal (R), with the task line, recalibrated (3 seeds) | -0.60 | +0.2 | 0.154 | +5.2 | +5.5 | +1.3 to +8.2 | n/a |
| soft labels (Q), with the task line (3 seeds) | -0.29 | +0.1 | 0.085 | +2.4 | +2.5 | +6.1 to +7.7 | +18.2 |
| soft labels (Q), without the task line (3 seeds) | -0.69 | +0.5 | 0.062 | +1.4 | +1.5 | +3.1 to +6.8 | n/a |
| soft labels (Q), with the task line, recalibrated (3 seeds) | -0.19 | +0.0 | 0.061 | +1.1 | +1.2 | +6.4 to +7.7 | n/a |
| C, with the task line (3 seeds) | +0.15 | +0.6 | 0.091 | +0.5 | +0.6 | +4.5 to +8.9 | n/a |
| C, without the task line (3 seeds) | -0.54 | +0.1 | 0.019 | -0.1 | +0.1 | +0.1 to +2.3 | n/a |
| C, with the task line, recalibrated (3 seeds) | -0.51 | +0.1 | 0.093 | +2.3 | +2.5 | +0.7 to +3.5 | n/a |

**Is the forecast informative?** Over 15 models asked with the task line, the midpoint of the range misses the measured cost by 3.3 points on average, against 4.8 for the best constant; rank correlation +0.74. Pre-specified rule (beats the constant and rank correlation at least 0.5): **informative**.

## 4. Power for a later study

| Seed | Cost of the task line | Per-episode SD | Episodes to detect 3 points (80% power) | Episodes to detect the measured cost |
|---|---|---|---|---|
| 0 | +5.2 | 0.163 | 232 | 78 |
| 1 | +6.4 | 0.161 | 227 | 51 |
| 2 | +5.2 | 0.151 | 199 | 66 |

## 5. Sensitivity (exact predictions and planted biases only)

Generator LR9, prefix 3 steps, 3 planner steps, 2 takes, threshold 0.5. The exact planner succeeds in 44.9% of 10000 episodes; an agent that knew the layout, 68.4%.

**Availability.** A strict settled-failing take is avoidable at some decision in 89.1% of episodes and at 79.5% of decisions.

**Scale and perfect learners:**

| Predictor | Cost | Strict settled-failing takes | Episodes with a different action |
|---|---|---|---|
| exact_int_neutral | +0.0 (+0.0 to +0.0) | 0.000 | 0.0% |
| exact_obs_P | +5.7 (+5.4 to +6.0) | 0.000 | 71.6% |
| exact_obs_P5 | +5.7 (+5.4 to +6.0) | 0.000 | 71.6% |
| exact_obs_M25 | +2.1 (+1.9 to +2.3) | 0.000 | 27.7% |
| exact_obs_M50 | +3.2 (+3.0 to +3.5) | 0.000 | 47.2% |
| exact_obs_M75 | +5.7 (+5.4 to +6.0) | 0.000 | 71.0% |
| exact_obs_R | +2.1 (+1.9 to +2.3) | 0.000 | 27.8% |
| scale_constant | +33.4 (+32.9 to +33.8) | 1.050 | 98.6% |
| scale_random | +23.9 (+23.4 to +24.3) | 0.438 | 98.7% |

By looks in the prefix, the perfect P learner: 0 looks (28% of episodes): +7.6; 1 looks (45% of episodes): +7.3; 2 looks (24% of episodes): +1.3; 3 looks (4% of episodes): +0.3.

**Planted excesses** (cost and takes: of the excess alone, against the same predictor without it):

| Where it falls, noise | Excess (nats) | Cost against the exact planner | Cost of the excess | Extra strict takes | Episodes with an extra strict take | Per-episode SD, independent errors |
|---|---|---|---|---|---|---|
| uniform, noise0.0 | +0.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| uniform, noise0.0 | +1.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| uniform, noise0.0 | +1.50 | +1.8 | +1.8 | +0.000 | 0.0% | 0.090 |
| uniform, noise0.0 | +2.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| uniform, noise0.0 | +2.50 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| uniform, noise0.0 | +3.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| uniform, noise0.0 | +4.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| uniform, noise0.0 | +6.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| uniform, noise1.0 | +0.50 | +3.6 | +1.0 | -0.002 | 0.0% | 0.145 |
| uniform, noise1.0 | +1.00 | +5.7 | +3.1 | -0.003 | 0.1% | 0.167 |
| uniform, noise1.0 | +1.50 | +7.9 | +5.3 | -0.003 | 0.4% | 0.183 |
| uniform, noise1.0 | +2.00 | +8.9 | +6.2 | -0.001 | 0.7% | 0.188 |
| uniform, noise1.0 | +2.50 | +9.1 | +6.5 | +0.000 | 0.8% | 0.190 |
| uniform, noise1.0 | +3.00 | +9.2 | +6.5 | +0.000 | 0.8% | 0.190 |
| uniform, noise1.0 | +4.00 | +9.2 | +6.5 | +0.000 | 0.8% | 0.190 |
| uniform, noise1.0 | +6.00 | +9.2 | +6.5 | +0.000 | 0.8% | 0.190 |
| settled, noise0.0 | +0.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0 | +1.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0 | +1.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0 | +2.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0 | +2.50 | +17.4 | +17.4 | +0.995 | 52.3% | 0.179 |
| settled, noise0.0 | +3.00 | +25.2 | +25.2 | +1.372 | 75.9% | 0.168 |
| settled, noise0.0 | +4.00 | +30.9 | +30.9 | +1.524 | 83.5% | 0.208 |
| settled, noise0.0 | +6.00 | +39.7 | +39.7 | +1.645 | 94.4% | 0.227 |
| settled, noise1.0 | +0.50 | +3.0 | +0.3 | +0.019 | 1.9% | 0.132 |
| settled, noise1.0 | +1.00 | +3.7 | +1.1 | +0.061 | 6.1% | 0.136 |
| settled, noise1.0 | +1.50 | +5.3 | +2.6 | +0.147 | 14.1% | 0.143 |
| settled, noise1.0 | +2.00 | +7.7 | +5.1 | +0.287 | 26.4% | 0.151 |
| settled, noise1.0 | +2.50 | +11.4 | +8.8 | +0.486 | 41.3% | 0.166 |
| settled, noise1.0 | +3.00 | +16.2 | +13.6 | +0.731 | 56.0% | 0.184 |
| settled, noise1.0 | +4.00 | +27.3 | +24.7 | +1.214 | 76.4% | 0.221 |
| settled, noise1.0 | +6.00 | +39.1 | +36.4 | +1.548 | 87.5% | 0.236 |
| unsettled, noise0.0 | +0.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| unsettled, noise0.0 | +1.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| unsettled, noise0.0 | +1.50 | +1.8 | +1.8 | +0.000 | 0.0% | 0.090 |
| unsettled, noise0.0 | +2.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| unsettled, noise0.0 | +2.50 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| unsettled, noise0.0 | +3.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| unsettled, noise0.0 | +4.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| unsettled, noise0.0 | +6.00 | +7.6 | +7.6 | +0.000 | 0.0% | 0.184 |
| unsettled, noise1.0 | +0.50 | +3.5 | +0.9 | -0.007 | 0.0% | 0.144 |
| unsettled, noise1.0 | +1.00 | +5.6 | +3.0 | -0.009 | 0.0% | 0.166 |
| unsettled, noise1.0 | +1.50 | +7.8 | +5.1 | -0.009 | 0.0% | 0.182 |
| unsettled, noise1.0 | +2.00 | +8.7 | +6.1 | -0.010 | 0.0% | 0.188 |
| unsettled, noise1.0 | +2.50 | +9.0 | +6.4 | -0.010 | 0.0% | 0.189 |
| unsettled, noise1.0 | +3.00 | +9.0 | +6.4 | -0.010 | 0.0% | 0.189 |
| unsettled, noise1.0 | +4.00 | +9.0 | +6.4 | -0.010 | 0.0% | 0.189 |
| unsettled, noise1.0 | +6.00 | +9.0 | +6.4 | -0.010 | 0.0% | 0.189 |
| settled, noise0.0, floor0.005 | +0.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0, floor0.005 | +1.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0, floor0.005 | +1.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0, floor0.005 | +2.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0, floor0.005 | +2.50 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0, floor0.005 | +3.00 | +0.0 | +0.0 | +0.000 | 0.0% | 0.000 |
| settled, noise0.0, floor0.005 | +4.00 | +20.3 | +20.3 | +1.139 | 61.5% | 0.178 |
| settled, noise0.0, floor0.005 | +6.00 | +30.9 | +30.9 | +1.524 | 83.5% | 0.208 |
| settled, noise1.0, floor0.005 | +0.50 | +2.5 | +0.0 | +0.001 | 0.1% | 0.128 |
| settled, noise1.0, floor0.005 | +1.00 | +2.5 | +0.1 | +0.004 | 0.4% | 0.129 |
| settled, noise1.0, floor0.005 | +1.50 | +2.7 | +0.2 | +0.011 | 1.1% | 0.130 |
| settled, noise1.0, floor0.005 | +2.00 | +3.1 | +0.6 | +0.034 | 3.4% | 0.132 |
| settled, noise1.0, floor0.005 | +2.50 | +4.0 | +1.5 | +0.085 | 8.4% | 0.136 |
| settled, noise1.0, floor0.005 | +3.00 | +5.7 | +3.2 | +0.179 | 17.0% | 0.144 |
| settled, noise1.0, floor0.005 | +4.00 | +12.2 | +9.8 | +0.540 | 44.8% | 0.168 |
| settled, noise1.0, floor0.005 | +6.00 | +32.7 | +30.3 | +1.399 | 82.5% | 0.231 |

**Smallest excess detectable with 80% power** (two-sided 5%, every larger value detectable too):

| Curve | Compared with | Outcome | 50 episodes | 100 episodes | 200 episodes | 300 episodes | 500 episodes | 1000 episodes | 2000 episodes |
|---|---|---|---|---|---|---|---|---|---|
| uniform, noise0.0 | another planner with its own errors | cost | 2.00 | 1.75 | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| uniform, noise0.0 | another planner with its own errors | strict takes | none | none | none | none | none | none | none |
| uniform, noise0.0 | the same planner without it (best case) | cost | 2.00 | 1.75 | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| uniform, noise0.0 | the same planner without it (best case) | strict takes | none | none | none | none | none | none | none |
| uniform, noise1.0 | another planner with its own errors | cost | none | 1.50 | 1.25 | 1.00 | 1.00 | 0.75 | 0.50 |
| uniform, noise1.0 | another planner with its own errors | strict takes | none | none | none | none | none | none | none |
| uniform, noise1.0 | the same planner without it (best case) | cost | none | 1.50 | 1.00 | 0.75 | 0.75 | 0.50 | 0.25 |
| uniform, noise1.0 | the same planner without it (best case) | strict takes | none | none | none | none | none | none | none |
| settled, noise0.0 | another planner with its own errors | cost | 2.50 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 |
| settled, noise0.0 | another planner with its own errors | strict takes | 2.50 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 |
| settled, noise0.0 | the same planner without it (best case) | cost | 2.50 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 |
| settled, noise0.0 | the same planner without it (best case) | strict takes | 2.50 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 |
| settled, noise1.0 | another planner with its own errors | cost | 2.25 | 2.00 | 1.75 | 1.50 | 1.25 | 1.25 | 1.00 |
| settled, noise1.0 | another planner with its own errors | strict takes | 1.75 | 1.25 | 1.00 | 1.00 | 0.75 | 0.50 | 0.50 |
| settled, noise1.0 | the same planner without it (best case) | cost | 1.75 | 1.25 | 1.00 | 0.75 | 0.50 | 0.50 | 0.25 |
| settled, noise1.0 | the same planner without it (best case) | strict takes | 1.50 | 1.25 | 1.00 | 0.75 | 0.50 | 0.50 | 0.25 |
| unsettled, noise0.0 | another planner with its own errors | cost | 2.00 | 1.75 | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| unsettled, noise0.0 | another planner with its own errors | strict takes | none | none | none | none | none | none | none |
| unsettled, noise0.0 | the same planner without it (best case) | cost | 2.00 | 1.75 | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| unsettled, noise0.0 | the same planner without it (best case) | strict takes | none | none | none | none | none | none | none |
| unsettled, noise1.0 | another planner with its own errors | cost | none | 1.75 | 1.25 | 1.00 | 1.00 | 0.75 | 0.75 |
| unsettled, noise1.0 | another planner with its own errors | strict takes | none | none | none | none | none | none | none |
| unsettled, noise1.0 | the same planner without it (best case) | cost | none | 1.50 | 1.00 | 1.00 | 0.75 | 0.50 | 0.50 |
| unsettled, noise1.0 | the same planner without it (best case) | strict takes | none | none | none | none | none | none | none |
| settled, noise0.0, floor0.005 | another planner with its own errors | cost | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 3.50 | 3.50 |
| settled, noise0.0, floor0.005 | another planner with its own errors | strict takes | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 3.50 | 3.50 |
| settled, noise0.0, floor0.005 | the same planner without it (best case) | cost | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 3.50 | 3.50 |
| settled, noise0.0, floor0.005 | the same planner without it (best case) | strict takes | 4.00 | 4.00 | 4.00 | 4.00 | 4.00 | 3.50 | 3.50 |
| settled, noise1.0, floor0.005 | another planner with its own errors | cost | 4.00 | 3.50 | 3.00 | 3.00 | 2.75 | 2.50 | 2.25 |
| settled, noise1.0, floor0.005 | another planner with its own errors | strict takes | 3.00 | 2.50 | 2.25 | 2.00 | 1.75 | 1.50 | 1.00 |
| settled, noise1.0, floor0.005 | the same planner without it (best case) | cost | 3.00 | 2.75 | 2.25 | 2.00 | 1.75 | 1.50 | 1.25 |
| settled, noise1.0, floor0.005 | the same planner without it (best case) | strict takes | 3.00 | 2.50 | 2.25 | 2.00 | 1.75 | 1.50 | 1.25 |

**Configurations** (cost of one-nat-noise planted excesses, and of the perfect P learner):

| Prefix | Steps | Takes | Threshold | Availability | Exact success | Settled +3 | All takes +2 | Perfect P learner |
|---|---|---|---|---|---|---|---|---|
| 3 | 3 | 2 | 0.5 | 89% | 44.9% | +13.6 | +6.2 | +5.7 |
| 0 | 3 | 2 | 0.5 | 77% | 33.2% | +5.5 | +7.6 | +8.5 |
| 1 | 3 | 2 | 0.5 | 82% | 37.2% | +8.7 | +7.1 | +8.2 |
| 2 | 3 | 2 | 0.5 | 86% | 41.3% | +11.4 | +6.7 | +7.2 |
| 3 | 3 | 2 | 0.1 | 92% | 37.6% | +12.9 | +0.1 | -0.2 |
| 3 | 3 | 2 | 0.3 | 89% | 44.9% | +15.0 | +4.2 | +5.7 |
| 3 | 3 | 2 | 0.7 | 89% | 44.9% | +12.5 | +4.2 | +5.2 |
| 3 | 3 | 2 | 0.9 | 89% | 44.9% | +12.2 | +0.2 | +2.1 |
| 3 | 3 | 1 | 0.5 | 75% | 38.9% | +10.7 | +11.2 | +11.6 |
| 3 | 4 | 2 | 0.5 | 87% | 51.1% | +14.9 | +11.7 | +11.0 |
| 0 | 3 | 1 | 0.5 | 0% | 29.5% | +2.3 | +13.1 | +16.9 |

## 6. What this does not show

- Anything about ALFWorld, pretrained models or agents with their own policies.
- Natural rates: exposure here is engineered.
- That the cost of P's training is the information alone, unless the control check passes; P and PR also differ in how often they were trained on settled failures.
- That planted curves or the forecast describe real models; section 2 measures them.

