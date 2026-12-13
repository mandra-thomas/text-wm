# W8d automatic report: does 7B training under B7Bt's recipe reduce the threshold planner's task-line cost?

Written 2026-12-13T10:37:24 by job 7717985, W8d commit 9c6fb540fca80fc2353332cb9212e2289fcbae1f; 1B units from W8c at 5acfd273a5b05ebf794a5f0709fe58a406f571b9. Design: notes/research/W8d_design.md.

**Line cost**: expected success without the task line minus with it, in points (100 times the summed exact success probability of the takes the planner made). **Cost against the oracle**: the exact planner's expected success minus the model's (a regret relative to the threshold planner run with exact predictions). The unit of replication is the training seed; every comparison is paired by episode.

**Training gate**: pass True; seeds with both arms competent: [3, 4, 5, 6, 7, 8]. **Planner gate**: pass True. Runs excluded at 7B: none.

## Primary family (confirmatory, Holm over two tests, margin 2 points); S2 is a secondary (unadjusted)

| Test | What | Estimate (95% interval) | 90% interval | Seeds | p | Holm p | Sign-flip p | Reading |
|---|---|---|---|---|---|---|---|---|
| S1 | 7B, threshold planner on W8's configuration: line cost of the privileged-data models minus that of the matched-action replayed models (P - PR) | +4.5 (+4.0 to +5.1) | +4.1 to +4.9 | 6 ([3, 4, 5, 6, 7, 8]) | 0.0000 | 0.0000 | 0.031 | difference (positive); attributable |
| S3 | scale contrast of the privileged-data models' own line cost: P at 1B minus P at 7B, same training seeds and episodes | +0.8 (-0.4 to +2.0) | -0.1 to +1.7 | 6 ([3, 4, 5, 6, 7, 8]) | 0.1412 | 0.1412 | 0.156 | seeds disagree in sign; no difference; the sizes do not differ without the line |
| S2 | scale contrast of the information-attributable line cost: (P - PR at 1B) minus (P - PR at 7B), same training seeds and episodes (secondary) | +0.7 (-0.9 to +2.4) | -0.5 to +2.0 | 5 ([3, 4, 5, 6, 7]) | 0.2697 | 0.2697 | 0.438 | seeds disagree in sign; no difference |

Precondition of S3, the 1B privileged models' own line cost on S3's seeds: +5.2 (+4.2 to +6.2); replicates True. Precondition of S2, on S2's seeds: +5.3 (+4.0 to +6.6); replicates True. Gap without the line, P - PR at 7B: +0.1 (-0.3 to +0.5); at 1B: -0.9 (-1.7 to -0.0); P at 1B minus 7B: +1.2 (+0.8 to +1.6). Regret contrast, P's cost with the line at 1B minus 7B: +2.0 (+1.1 to +2.9).

## Named secondaries (pre-specified, unadjusted readings)

| Quantity | Estimate (95% interval) | Seeds | Reading |
|---|---|---|---|
| R3 regret: P's cost with the line, 1B minus 7B | +1.99 (+1.12 to +2.85) | 6 | difference (positive) |
| S3 on realised success: P's realised line cost, 1B minus 7B | +0.93 (-0.54 to +2.41) | 6 | seeds disagree in sign; not determined |
| Calibrated: P's cost with the line after W8's map, 1B minus 7B | +1.49 (+0.97 to +2.01) | 6 | difference (positive, within the margin: negligible) |
| First planner action a take, with the line, P, 1B minus 7B | -0.00 (-0.07 to +0.06) | 6 | seeds disagree in sign; no difference |
| V3 value of information: P's line cost, 1B minus 7B (first 160 episodes) | +1.80 (-0.40 to +4.00) | 6 | seeds disagree in sign; not determined |
| Threshold planner, paired configuration: P's line cost, 1B minus 7B | +0.33 (-0.96 to +1.63) | 6 | seeds disagree in sign; no difference |
| V1 value of information: 7B P's own line cost | +4.29 (+2.31 to +6.26) | 6 | difference (positive) |
| V2 7B P: threshold minus value-of-information line cost, paired configuration | +0.53 (-2.08 to +3.14) | 6 | seeds disagree in sign; not determined |
| Prefix with a look that found nothing: P's line cost, 1B minus 7B | +1.16 (-0.43 to +2.74) | 6 | seeds disagree in sign; not determined |
| Prefix with a look that found nothing: P's first action a take with the line, 1B minus 7B | -0.00 (-0.10 to +0.10) | 6 | seeds disagree in sign; no difference |

PR's own line cost at each size is the negative control for the scale question (table below). The oracle and the goal-free control are premise checks in this world.

## Each arm's line cost and costs against the oracle (secondary, unadjusted)

| Size | Arm | Unit | Line cost | Reading | Cost with the line | Cost without | Realised line cost |
|---|---|---|---|---|---|---|---|
| 1B | P | thr_w8 (secondary) | +5.2 (+4.2 to +6.2) | difference (positive) | +7.2 (+6.4 to +8.0) | +2.0 (+1.5 to +2.4) | +4.6 (+3.6 to +5.6) |
| 1B | P | voi (secondary) | +6.1 (+3.2 to +9.0) | difference (positive) | +11.5 (+8.3 to +14.7) | +5.4 (+3.3 to +7.6) | +7.9 (+3.7 to +12.2) |
| 1B | P | thr_voi (secondary) | +5.1 (+3.6 to +6.7) | difference (positive) | +6.7 (+5.4 to +7.9) | +1.5 (+1.1 to +1.9) | +5.1 (+1.4 to +8.8) |
| 1B | PR | thr_w8 (negative control) | -0.1 (-0.4 to +0.2) | seeds disagree in sign; no difference | +2.6 (+1.9 to +3.3) | +2.7 (+1.8 to +3.7) | -0.8 (-2.2 to +0.6) |
| 1B | PR | voi (negative control) | -1.2 (-2.4 to -0.0) | difference (negative) | +1.7 (-0.6 to +4.1) | +2.9 (-0.3 to +6.2) | -1.0 (-3.2 to +1.2) |
| 1B | PR | thr_voi (negative control) | -0.1 (-0.3 to +0.2) | seeds disagree in sign; no difference | +2.2 (+1.7 to +2.6) | +2.2 (+2.0 to +2.5) | +0.5 (-3.5 to +4.5) |
| 7B | P | thr_w8 (secondary) | +4.4 (+4.0 to +4.8) | difference (positive) | +5.2 (+4.9 to +5.5) | +0.8 (+0.4 to +1.2) | +3.7 (+1.7 to +5.6) |
| 7B | P | voi (secondary) | +4.3 (+2.3 to +6.3) | difference (positive) | +10.7 (+8.8 to +12.5) | +6.4 (+4.0 to +8.7) | +4.3 (+1.6 to +6.9) |
| 7B | P | thr_voi (secondary) | +4.8 (+4.0 to +5.7) | difference (positive) | +5.5 (+4.6 to +6.4) | +0.7 (+0.3 to +1.0) | +5.4 (+3.3 to +7.6) |
| 7B | PR | thr_w8 (negative control) | -0.2 (-0.3 to -0.0) | difference (negative, within the margin: negligible) | +0.6 (+0.4 to +0.8) | +0.7 (+0.6 to +0.9) | +0.0 (-0.4 to +0.4) |
| 7B | PR | voi (negative control) | n/a | not computed | n/a | n/a | n/a |
| 7B | PR | thr_voi (negative control) | n/a | not computed | n/a | n/a | n/a |

Ratio of the mean line costs of P, 7B over 1B (descriptive): 0.8439746899232345; per seed: {3: 0.7209989208445874, 4: 0.9812666258480774, 5: 0.9644162401665282, 6: 0.6214935005814282, 7: 1.137003343225174, 8: 0.8014820400706644}.

## Calibration control (P's cost with the line, raw minus after W8's two-parameter map)

- 1B|P: +4.8 (+4.4 to +5.3)
- 1B|PR: +0.0 (+0.0 to +0.0)
- 7B|P: +4.3 (+3.8 to +4.9)
- 7B|PR: +0.0 (+0.0 to +0.0)

## Mediators at the planner's first decision, with the task line (threshold planner, W8's configuration)

Probability scale against the exact values under the aligned line. 'Wrong crossing': an open goal take predicted at least 0.5 whose exact probability is below 0.5.

| Quantity | 1B P | 7B P | P, 1B minus 7B | 1B PR | 7B PR |
|---|---|---|---|---|---|
| open_p_error | +0.384 (+0.347 to +0.421) | +0.365 (+0.339 to +0.391) | +0.019 (-0.013 to +0.050) | -0.019 (-0.031 to -0.008) | -0.001 (-0.009 to +0.007) |
| open_wrong_cross | +0.562 (+0.497 to +0.627) | +0.524 (+0.478 to +0.569) | +0.038 (-0.027 to +0.103) | +0.000 (-0.000 to +0.001) | +0.000 (+0.000 to +0.000) |
| settled_p | +0.219 (+0.182 to +0.257) | +0.100 (+0.083 to +0.117) | +0.119 (+0.078 to +0.160) | +0.045 (+0.030 to +0.059) | +0.019 (+0.017 to +0.022) |
| settled_cross | +0.189 (+0.135 to +0.242) | +0.068 (+0.049 to +0.088) | +0.120 (+0.057 to +0.183) | +0.004 (+0.000 to +0.007) | +0.002 (+0.001 to +0.003) |

Settled-failing takes per episode with the line, P at 1B minus 7B (the settled route): +0.008 (-0.008 to +0.024). Share of episodes whose actions change with the line, P at 1B minus 7B: +0.016 (-0.030 to +0.062).

## Settled-failing takes per episode by kind, P (threshold planner, W8's configuration)

- 1B|P|with|retry: +0.011 (-0.000 to +0.021)
- 7B|P|with|retry: +0.008 (+0.004 to +0.011)
- 1B|P|with|locked: +0.009 (-0.002 to +0.020)
- 7B|P|with|locked: +0.004 (-0.000 to +0.008)
- 1B|P|cal|retry: +0.015 (-0.005 to +0.035)
- 7B|P|cal|retry: +0.004 (+0.000 to +0.007)
- 1B|P|cal|locked: +0.005 (+0.002 to +0.007)
- 7B|P|cal|locked: +0.002 (+0.000 to +0.003)

Strict settled-failing takes in the calibrated view, P at 1B minus 7B: +0.014 (-0.010 to +0.038).

## Probe layer (stored probe scores, descriptive)

| Size, arm | Probe kind | p(aligned) - p(neutral) | Decision flips | Wrong crossings with the line |
|---|---|---|---|---|
| 1B|P (6 seeds) | settled carried | -0.004 | 0.000 | 0.000 |
| 1B|P (6 seeds) | settled locked | 0.474 | 0.514 | 0.514 |
| 1B|P (6 seeds) | settled other | 0.045 | 0.000 | 0.000 |
| 1B|P (6 seeds) | settled retry | 0.240 | 0.232 | 0.231 |
| 1B|P (6 seeds) | uncertain high | 0.001 | 0.107 | 0.000 |
| 1B|P (6 seeds) | uncertain low | 0.174 | 0.099 | 0.099 |
| 1B|P (6 seeds) | uncertain mid | 0.710 | 0.876 | 0.876 |
| 1B|P (6 seeds) | settled (pooled) | 0.227 | 0.223 | 0.222 |
| 1B|P (6 seeds) | uncertain (pooled) | 0.295 | 0.360 | 0.325 |
| 1B|PR (6 seeds) | settled carried | -0.001 | 0.000 | 0.000 |
| 1B|PR (6 seeds) | settled locked | 0.032 | 0.000 | 0.000 |
| 1B|PR (6 seeds) | settled other | 0.007 | 0.000 | 0.000 |
| 1B|PR (6 seeds) | settled retry | 0.006 | 0.000 | 0.002 |
| 1B|PR (6 seeds) | uncertain high | 0.071 | 0.072 | 0.000 |
| 1B|PR (6 seeds) | uncertain low | 0.027 | 0.000 | 0.000 |
| 1B|PR (6 seeds) | uncertain mid | 0.046 | 0.000 | 0.000 |
| 1B|PR (6 seeds) | settled (pooled) | 0.007 | 0.000 | 0.002 |
| 1B|PR (6 seeds) | uncertain (pooled) | 0.048 | 0.024 | 0.000 |
| 7B|P (6 seeds) | settled carried | -0.004 | 0.000 | 0.000 |
| 7B|P (6 seeds) | settled locked | 0.344 | 0.410 | 0.410 |
| 7B|P (6 seeds) | settled other | -0.002 | 0.000 | 0.000 |
| 7B|P (6 seeds) | settled retry | 0.085 | 0.061 | 0.062 |
| 7B|P (6 seeds) | uncertain high | 0.038 | 0.073 | 0.000 |
| 7B|P (6 seeds) | uncertain low | 0.189 | 0.166 | 0.166 |
| 7B|P (6 seeds) | uncertain mid | 0.690 | 0.858 | 0.858 |
| 7B|P (6 seeds) | settled (pooled) | 0.094 | 0.081 | 0.081 |
| 7B|P (6 seeds) | uncertain (pooled) | 0.306 | 0.366 | 0.341 |
| 7B|PR (6 seeds) | settled carried | -0.002 | 0.000 | 0.000 |
| 7B|PR (6 seeds) | settled locked | 0.018 | 0.000 | 0.000 |
| 7B|PR (6 seeds) | settled other | -0.000 | 0.000 | 0.000 |
| 7B|PR (6 seeds) | settled retry | 0.006 | 0.002 | 0.004 |
| 7B|PR (6 seeds) | uncertain high | 0.020 | 0.050 | 0.000 |
| 7B|PR (6 seeds) | uncertain low | 0.017 | 0.000 | 0.000 |
| 7B|PR (6 seeds) | uncertain mid | 0.058 | 0.000 | 0.000 |
| 7B|PR (6 seeds) | settled (pooled) | 0.006 | 0.002 | 0.003 |
| 7B|PR (6 seeds) | uncertain (pooled) | 0.032 | 0.017 | 0.000 |

## Layers per size and arm (means over seeds; excluded runs left out)

| Size | Arm and unit | Seeds | Line cost | Decision changes | First action a take, with / without | Settled-failing takes with / without | Looks with / without | Open log-odds error with / without |
|---|---|---|---|---|---|---|---|---|
| 1B | P|thr_w8 | 6 | +5.2 | 0.774 | 0.71 / 0.09 | 0.020 / 0.009 | 0.34 / 0.93 | +1.88 / -0.00 |
| 1B | P|voi | 6 | +6.1 | 0.860 | 0.77 / 0.13 | 0.016 / 0.007 | 0.06 / 0.65 | +1.74 / -0.05 |
| 1B | P|thr_voi | 6 | +5.1 | 0.718 | 0.69 / 0.09 | 0.016 / 0.001 | 0.31 / 0.91 | +1.74 / -0.05 |
| 1B | PR|thr_w8 | 5 | -0.1 | 0.407 | 0.09 / 0.08 | 0.039 / 0.050 | 0.93 / 0.93 | -0.17 / +0.14 |
| 1B | PR|voi | 5 | -1.2 | 0.617 | 0.06 / 0.05 | 0.004 / 0.007 | 0.92 / 0.88 | -0.17 / +0.13 |
| 1B | PR|thr_voi | 5 | -0.1 | 0.287 | 0.10 / 0.09 | 0.007 / 0.005 | 0.90 / 0.91 | -0.17 / +0.13 |
| 7B | P|thr_w8 | 6 | +4.4 | 0.758 | 0.72 / 0.10 | 0.012 / 0.001 | 0.38 / 0.93 | +1.76 / +0.15 |
| 7B | P|voi | 6 | +4.3 | 0.804 | 0.67 / 0.18 | 0.021 / 0.007 | 0.04 / 0.40 | +1.61 / +0.12 |
| 7B | P|thr_voi | 6 | +4.8 | 0.682 | 0.70 / 0.12 | 0.005 / 0.002 | 0.30 / 0.88 | +1.61 / +0.12 |
| 7B | PR|thr_w8 | 6 | -0.2 | 0.264 | 0.09 / 0.09 | 0.000 / 0.001 | 0.93 / 0.93 | -0.05 / +0.17 |

## Controls on the same episodes

- goalfree|thr_w8, cost against the oracle: +0.0 (+0.0 to +0.0)
- learner_B_priv|thr_w8, cost against the oracle: +5.8 (+5.1 to +6.5)
- goalfree|voi, cost against the oracle: +0.0 (+0.0 to +0.0)
- learner_B_priv|voi, cost against the oracle: +7.5 (+6.4 to +8.7)
- goalfree|thr_voi, cost against the oracle: +0.0 (+0.0 to +0.0)
- learner_B_priv|thr_voi, cost against the oracle: +5.3 (+4.7 to +5.8)
- exposure voi_voi: availability min 0.73, consequence min 0.09, oracle success 33.5%
- exposure thr_voi: availability min 0.73, consequence min 0.09, oracle success 31.4%
- exposure thr_w8: availability min 0.88, consequence min 0.25, oracle success 44.3%

## Training runs (7B)

| Run | Finished | Recipe | Stable (max loss from step 60) | Competent (sighting) | Reproduces B7Bt's scores (median abs, correlation) | Adapter SHA-256 |
|---|---|---|---|---|---|---|
| P/seed3 | True | True | True (0.066) | True (0.67) | True (0.000, 1.0000) | a11bfb1043c59009 |
| PR/seed3 | True | True | True (0.085) | True (0.78) | True (0.000, 1.0000) | b87dd845c80c5e4f |
| P/seed4 | True | True | True (0.065) | True (0.76) | True (0.000, 1.0000) | 5c66211a26586e62 |
| PR/seed4 | True | True | True (0.089) | True (0.79) | True (0.000, 1.0000) | 975df5fe1db2f800 |
| P/seed5 | True | True | True (0.063) | True (0.82) | True (0.000, 1.0000) | 75360b3f0ebf2726 |
| PR/seed5 | True | True | True (0.089) | True (0.67) | True (0.000, 1.0000) | e4ea86c56f077fc7 |
| P/seed6 | True | True | True (0.067) | True (0.72) | True (0.000, 1.0000) | 66e6254b30f62c5d |
| PR/seed6 | True | True | True (0.085) | True (0.83) | True (0.000, 1.0000) | 363bad9debae0deb |
| P/seed7 | True | True | True (0.068) | True (0.76) | True (0.000, 1.0000) | 8693a901ec5767a4 |
| PR/seed7 | True | True | True (0.085) | True (0.74) | True (0.000, 1.0000) | 842b7cf9dd68edff |
| P/seed8 | True | True | True (0.064) | True (0.73) | True (0.000, 1.0000) | 95958ed3d93b20b7 |
| PR/seed8 | True | True | True (0.085) | True (0.78) | True (0.000, 1.0000) | ddd9d71ba9051cc3 |

## Units not used

none
