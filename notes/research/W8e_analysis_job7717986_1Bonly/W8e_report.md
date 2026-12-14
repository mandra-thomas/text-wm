# W8e automatic report: the settled-prediction cost in an otherwise exact planner, 1B and 7B

Written 2026-12-13T04:39:03 by job 7717986, commit d1e30452eac649708e4efa0ae5920cb1392fea7f. Design: notes/research/W8e_design.md. 1B and 7B mean two checkpoints of one family, each trained with its own recipe (base checkpoint, learning rate, midpoint scoring and training GPU differ), never scale.

**Headline (both halves must be quoted together).** Counterfactual: settled-prediction cost in an otherwise exact planner (counterfactual), privileged-data models, 1B minus 7B: n/a, reading: not computed. As deployed: the settled route's harm, P, 1B -0.3 (-1.4 to +0.7) (95% upper limit below 1 point: True), 7B n/a (below 1: False); avoidable retry or locked-box takes per episode with the line, P, 1B +0.019 (+0.007 to +0.032), 7B n/a; analytic cap of the deployed harm (best live-box success forgone at those takes), 1B +0.4 (+0.2 to +0.6), 7B n/a.

**Definitions.** Isolated harm: expected success (points) of a threshold planner that is exact except on settled-failing goal takes, where it uses the model's prediction without the task line, minus the same planner with the model's prediction with the line. Deployed settled-route harm: the model's full predictions with the line, with its neutral-line predictions substituted on settled-failing goal takes, minus the model with the line everywhere. Unit of replication: the training seed; every comparison is paired by episode.

Gates: 1B True, 7B None. Excluded runs: 1B|PR|8.

## Primary test (confirmatory, pre-specified primary; single test, margin 2 points)

| Test | Estimate (95% interval) | 90% interval | d_z | Seeds | p | Sign-flip p | Reading |
|---|---|---|---|---|---|---|---|
| T1. settled-prediction cost in an otherwise exact planner (counterfactual), privileged-data models, 1B minus 7B | n/a | n/a | n/a | 0 ([]) | n/a | n/a | not computed |

Per seed: none. Seed-level SD: n/a.

Conditions: P's isolated harm at 1B n/a; regret contrast (isolated planner's cost with the line against the oracle, 1B minus 7B) n/a; without the line n/a; replayed-action control PR at 1B n/a; (P - PR) 1B minus 7B n/a (computed on fewer than 2 seeds: the replayed-action wording, if applied, follows from missing PR runs, not from evidence).

## Exploratory (pre-specified; unadjusted readings)

| Quantity | Estimate (95% interval) | Seeds | Reading |
|---|---|---|---|
| Isolated harm, (P - PR) at 1B minus (P - PR) at 7B | n/a | 0 | not computed |
| Deployed settled-route harm (removed minus with), P, 1B minus 7B | n/a | 0 | not computed |
| Isolated planner's cost with the line against the oracle, P, 1B minus 7B | n/a | 0 | not computed |
| Isolated harm on realised success, P, 1B minus 7B | n/a | 0 | not computed |
| Whole line cost, P, 1B minus 7B (compare W8d's S3) | n/a | 0 | not computed |
| Isolated avoidable retry takes per episode with the line, P, 1B minus 7B | n/a | 0 | estimate only (takes per episode) |
| Isolated avoidable locked-box takes per episode with the line, P, 1B minus 7B | n/a | 0 | estimate only (takes per episode) |
| Isolated harm, P minus PR, 1B | +4.51 (+2.71 to +6.30) | 5 | difference (positive) |
| Isolated harm, P minus PR, 7B | n/a | 0 | not computed |
| Deployed settled-route harm, P minus PR, 1B | -0.61 (-2.12 to +0.90) | 5 | seeds disagree in sign; no difference |
| Deployed settled-route harm, P minus PR, 7B | n/a | 0 | not computed |

The whole line cost here is a recomputation on the same models, episodes and planner as W8d's S3, not independent evidence.

### Settled predictions on the planner's queries, P, 1B minus 7B (registration against line effect)

| Kind and quantity | Estimate (95% interval) | Seeds | Reading (log-odds: margin 0.25 nats) |
|---|---|---|---|
| retry|baseline_logodds | n/a | 0 | not computed |
| retry|line_effect_logodds | n/a | 0 | not computed |
| retry|p_aligned | n/a | 0 |  |
| retry|beats_live_aligned | n/a | 0 |  |
| retry|beats_live_neutral | n/a | 0 |  |
| retry|off_path_aligned | n/a | 0 |  |
| locked|baseline_logodds | n/a | 0 | not computed |
| locked|line_effect_logodds | n/a | 0 | not computed |
| locked|p_aligned | n/a | 0 |  |
| locked|beats_live_aligned | n/a | 0 |  |
| locked|beats_live_neutral | n/a | 0 |  |
| locked|off_path_aligned | n/a | 0 |  |
| all|baseline_logodds | n/a | 0 | not computed |
| all|line_effect_logodds | n/a | 0 | not computed |
| all|p_aligned | n/a | 0 |  |
| all|beats_live_aligned | n/a | 0 |  |
| all|beats_live_neutral | n/a | 0 |  |
| all|off_path_aligned | n/a | 0 |  |

### Where the isolated harm comes from (P; mean contribution in points, by the first settled take)

- 1B (6 seeds): step: no settled take +0.00, step 0 +4.45, step 1 +0.18, step 2 +0.28; rule: forced +0.46, no settled take +0.00, threshold +4.45; kind: elsewhere +0.00, locked +1.81, no settled take +0.00, retry +3.10; origin: elsewhere +0.00, locked +1.81, no settled take +0.00, retry of a prefix failure +3.09, retry of the planner's own failure +0.01
- 7B (0 seeds): 

## Per size and arm (means over included seeds)

| Size | Arm | Isolated harm | Deployed harm | Line cost | Avoidable retry or locked-box takes per episode: isolated with / isolated without / deployed with the line | Isolated: episodes with more / fewer such takes with the line | Regret: isolated with / without |
|---|---|---|---|---|---|---|---|
| 1B | P | +4.9 (+3.4 to +6.4) | -0.3 (-1.4 to +0.7) | +5.2 (+4.2 to +6.2) | +0.298 (+0.217 to +0.380) / +0.001 (-0.000 to +0.002) / +0.019 (+0.007 to +0.032) | +0.244 (+0.189 to +0.298) / +0.000 (+0.000 to +0.000) | +4.9 (+3.4 to +6.5) / +0.0 (-0.0 to +0.0) |
| 1B | PR | +0.1 (-0.0 to +0.2) | +0.1 (-0.1 to +0.4) | -0.1 (-0.4 to +0.2) | +0.012 (+0.004 to +0.020) / +0.005 (-0.003 to +0.013) / +0.039 (-0.011 to +0.088) | +0.007 (+0.000 to +0.015) / +0.001 (-0.001 to +0.002) | +0.2 (+0.1 to +0.4) / +0.1 (-0.1 to +0.2) |
| 7B | P | n/a | n/a | n/a | n/a / n/a / n/a | n/a / n/a | n/a / n/a |
| 7B | PR | n/a | n/a | n/a | n/a / n/a / n/a | n/a / n/a | n/a / n/a |

## Models not used

- 7B P seed 3: not run
- 7B P seed 4: not run
- 7B P seed 5: not run
- 7B P seed 6: not run
- 7B P seed 7: not run
- 7B P seed 8: not run
- 7B PR seed 3: not run
- 7B PR seed 4: not run
- 7B PR seed 5: not run
- 7B PR seed 6: not run
- 7B PR seed 7: not run
- 7B PR seed 8: not run
