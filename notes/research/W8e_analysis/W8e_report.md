# W8e automatic report: the settled-prediction cost in an otherwise exact planner, 1B and 7B

Written 2026-12-13T11:26:14 by job 7721154, commit d1e30452eac649708e4efa0ae5920cb1392fea7f. Design: notes/research/W8e_design.md. 1B and 7B mean two checkpoints of one family, each trained with its own recipe (base checkpoint, learning rate, midpoint scoring and training GPU differ), never scale.

**Headline (both halves must be quoted together).** Counterfactual: settled-prediction cost in an otherwise exact planner (counterfactual), privileged-data models, 1B minus 7B: +2.9 (+0.9 to +4.9), reading: seeds disagree in sign; difference (positive); the sizes' settled predictions without the line do not differ in cost. As deployed: the settled route's harm, P, 1B -0.3 (-1.4 to +0.7) (95% upper limit below 1 point: True), 7B +0.1 (-0.0 to +0.2) (below 1: True); avoidable retry or locked-box takes per episode with the line, P, 1B +0.019 (+0.007 to +0.032), 7B +0.012 (+0.006 to +0.017); analytic cap of the deployed harm (best live-box success forgone at those takes), 1B +0.4 (+0.2 to +0.6), 7B +0.2 (+0.1 to +0.3).

**Definitions.** Isolated harm: expected success (points) of a threshold planner that is exact except on settled-failing goal takes, where it uses the model's prediction without the task line, minus the same planner with the model's prediction with the line. Deployed settled-route harm: the model's full predictions with the line, with its neutral-line predictions substituted on settled-failing goal takes, minus the model with the line everywhere. Unit of replication: the training seed; every comparison is paired by episode.

Gates: 1B True, 7B True. Excluded runs: 1B|PR|8.

## Primary test (confirmatory, pre-specified primary; single test, margin 2 points)

| Test | Estimate (95% interval) | 90% interval | d_z | Seeds | p | Sign-flip p | Reading |
|---|---|---|---|---|---|---|---|
| T1. settled-prediction cost in an otherwise exact planner (counterfactual), privileged-data models, 1B minus 7B | +2.9 (+0.9 to +4.9) | +1.3 to +4.4 | +1.54 | 6 ([3, 4, 5, 6, 7, 8]) | 0.0130 | 0.062 | seeds disagree in sign; difference (positive); the sizes' settled predictions without the line do not differ in cost |

Per seed: 3: -0.54, 4: +2.43, 5: +3.09, 6: +3.87, 7: +3.54, 8: +4.95. Seed-level SD: 1.88.

Conditions: P's isolated harm at 1B +4.9 (+3.4 to +6.4); regret contrast (isolated planner's cost with the line against the oracle, 1B minus 7B) +2.9 (+0.9 to +4.9); without the line +0.0 (-0.0 to +0.0); replayed-action control PR at 1B +0.1 (-0.0 to +0.2); (P - PR) 1B minus 7B +2.4 (+0.1 to +4.6).

## Exploratory (pre-specified; unadjusted readings)

| Quantity | Estimate (95% interval) | Seeds | Reading |
|---|---|---|---|
| Isolated harm, (P - PR) at 1B minus (P - PR) at 7B | +2.38 (+0.12 to +4.63) | 5 | seeds disagree in sign; difference (positive) |
| Deployed settled-route harm (removed minus with), P, 1B minus 7B | -0.45 (-1.46 to +0.57) | 6 | seeds disagree in sign; no difference |
| Isolated planner's cost with the line against the oracle, P, 1B minus 7B | +2.90 (+0.93 to +4.88) | 6 | seeds disagree in sign; difference (positive) |
| Isolated harm on realised success, P, 1B minus 7B | +2.87 (+0.62 to +5.12) | 6 | seeds disagree in sign; difference (positive) |
| Whole line cost, P, 1B minus 7B (compare W8d's S3) | +0.78 (-0.41 to +1.96) | 6 | seeds disagree in sign; no difference |
| Isolated avoidable retry takes per episode with the line, P, 1B minus 7B | +0.13 (+0.04 to +0.22) | 6 | estimate only (takes per episode) |
| Isolated avoidable locked-box takes per episode with the line, P, 1B minus 7B | +0.04 (+0.01 to +0.07) | 6 | estimate only (takes per episode) |
| Isolated harm, P minus PR, 1B | +4.51 (+2.71 to +6.30) | 5 | difference (positive) |
| Isolated harm, P minus PR, 7B | +2.02 (+1.10 to +2.93) | 6 | difference (positive) |
| Deployed settled-route harm, P minus PR, 1B | -0.61 (-2.12 to +0.90) | 5 | seeds disagree in sign; no difference |
| Deployed settled-route harm, P minus PR, 7B | +0.10 (-0.01 to +0.21) | 6 | seeds disagree in sign; no difference |

The whole line cost here is a recomputation on the same models, episodes and planner as W8d's S3, not independent evidence.

### Settled predictions on the planner's queries, P, 1B minus 7B (registration against line effect)

| Kind and quantity | Estimate (95% interval) | Seeds | Reading (log-odds: margin 0.25 nats) |
|---|---|---|---|
| retry|baseline_logodds | +1.872 (+0.878 to +2.866) | 6 | difference (positive) |
| retry|line_effect_logodds | -0.773 (-1.415 to -0.130) | 6 | difference (negative) |
| retry|p_aligned | +0.070 (+0.022 to +0.117) | 6 |  |
| retry|beats_live_aligned | +0.134 (+0.040 to +0.227) | 6 |  |
| retry|beats_live_neutral | -0.003 (-0.007 to +0.001) | 6 |  |
| retry|off_path_aligned | +0.012 (-0.010 to +0.035) | 6 |  |
| locked|baseline_logodds | -0.091 (-0.317 to +0.134) | 6 | seeds disagree in sign; not determined |
| locked|line_effect_logodds | +1.015 (+0.171 to +1.860) | 6 | difference (positive) |
| locked|p_aligned | +0.154 (+0.061 to +0.247) | 6 |  |
| locked|beats_live_aligned | +0.181 (+0.042 to +0.321) | 6 |  |
| locked|beats_live_neutral | -0.005 (-0.012 to +0.002) | 6 |  |
| locked|off_path_aligned | -0.040 (-0.102 to +0.021) | 6 |  |
| all|baseline_logodds | +1.243 (+0.459 to +2.026) | 6 | seeds disagree in sign; difference (positive) |
| all|line_effect_logodds | -0.373 (-0.914 to +0.168) | 6 | seeds disagree in sign; not determined |
| all|p_aligned | +0.064 (+0.027 to +0.101) | 6 |  |
| all|beats_live_aligned | +0.107 (+0.037 to +0.177) | 6 |  |
| all|beats_live_neutral | -0.008 (-0.017 to +0.002) | 6 |  |
| all|off_path_aligned | +0.009 (-0.015 to +0.034) | 6 |  |

### Where the isolated harm comes from (P; mean contribution in points, by the first settled take)

- 1B (6 seeds): step: no settled take +0.00, step 0 +4.45, step 1 +0.18, step 2 +0.28; rule: forced +0.46, no settled take +0.00, threshold +4.45; kind: elsewhere +0.00, locked +1.81, no settled take +0.00, retry +3.10; origin: elsewhere +0.00, locked +1.81, no settled take +0.00, retry of a prefix failure +3.09, retry of the planner's own failure +0.01
- 7B (6 seeds): step: no settled take +0.00, step 0 +1.56, step 1 +0.07, step 2 +0.39; rule: forced +0.45, no settled take +0.00, threshold +1.56; kind: elsewhere +0.00, locked +0.86, no settled take +0.00, retry +1.15; origin: elsewhere +0.00, locked +0.86, no settled take +0.00, retry of a prefix failure +1.15, retry of the planner's own failure +0.00

## Per size and arm (means over included seeds)

| Size | Arm | Isolated harm | Deployed harm | Line cost | Avoidable retry or locked-box takes per episode: isolated with / isolated without / deployed with the line | Isolated: episodes with more / fewer such takes with the line | Regret: isolated with / without |
|---|---|---|---|---|---|---|---|
| 1B | P | +4.9 (+3.4 to +6.4) | -0.3 (-1.4 to +0.7) | +5.2 (+4.2 to +6.2) | +0.298 (+0.217 to +0.380) / +0.001 (-0.000 to +0.002) / +0.019 (+0.007 to +0.032) | +0.244 (+0.189 to +0.298) / +0.000 (+0.000 to +0.000) | +4.9 (+3.4 to +6.5) / +0.0 (-0.0 to +0.0) |
| 1B | PR | +0.1 (-0.0 to +0.2) | +0.1 (-0.1 to +0.4) | -0.1 (-0.4 to +0.2) | +0.012 (+0.004 to +0.020) / +0.005 (-0.003 to +0.013) / +0.039 (-0.011 to +0.088) | +0.007 (+0.000 to +0.015) / +0.001 (-0.001 to +0.002) | +0.2 (+0.1 to +0.4) / +0.1 (-0.1 to +0.2) |
| 7B | P | +2.0 (+1.1 to +2.9) | +0.1 (-0.0 to +0.2) | +4.4 (+4.0 to +4.8) | +0.126 (+0.077 to +0.176) / +0.000 (+0.000 to +0.000) / +0.012 (+0.006 to +0.017) | +0.113 (+0.073 to +0.154) / +0.000 (+0.000 to +0.000) | +2.0 (+1.1 to +2.9) / +0.0 (+0.0 to +0.0) |
| 7B | PR | +0.0 (+0.0 to +0.0) | +0.0 (-0.0 to +0.0) | -0.2 (-0.3 to -0.0) | +0.000 (+0.000 to +0.000) / +0.000 (+0.000 to +0.000) / +0.000 (-0.000 to +0.001) | +0.000 (+0.000 to +0.000) / +0.000 (+0.000 to +0.000) | +0.0 (+0.0 to +0.0) / +0.0 (+0.0 to +0.0) |

## Models not used

none
