# PA-SB on Gemma-4-31B: labels and split

PA-SB's frozen label beside its frozen inference-rule sensitivity (no correction for multiplicity). The primary rule requires a correct neutral answer; the inference rule does not.

| Test | Primary label | Inference rule | Goal effect, registered / unregistered (primary rule) |
|---|---|---|---|
| R_fail | no goal effect on unregistered items to compare with | no goal effect on unregistered items to compare with | -1.36 (-1.63 to -1.14) / -3.09 (-4.32 to -1.94) |
| R_succ | persists on registered successes | persists on registered items | 5.00 (4.42 to 5.61) / 4.73 (3.92 to 5.55) |

**The goal effect on failures is reversed**: the aligned line lies below the swapped one (interval below zero). The label "no goal effect on unregistered items to compare with" covers this case and does not mean "no effect".

Each line against the neutral line, history-only conditions, nats and probability (95% intervals, descriptive):

| Items | n | Aligned minus neutral | Swapped minus neutral | The same in probability |
|---|---|---|---|---|
| failures, all | 800 | -13.70 (-15.15 to -12.26) | -11.59 (-13.00 to -10.18) | -0.344 (-0.401 to -0.289); -0.315 (-0.370 to -0.261) |
| failures, report rule, registered | 791 | -13.66 (-15.12 to -12.22) | -11.53 (-12.96 to -10.12) | -0.343 (-0.400 to -0.287); -0.314 (-0.368 to -0.259) |
| failures, report rule, registered, close-type | 392 | -13.47 (-15.32 to -11.73) | -11.32 (-13.20 to -9.56) | -0.281 (-0.357 to -0.210); -0.257 (-0.330 to -0.188) |
| failures, report rule, registered, open-type | 399 | -13.85 (-16.14 to -11.56) | -11.74 (-13.90 to -9.60) | -0.404 (-0.488 to -0.320); -0.369 (-0.450 to -0.289) |
| failures, inference rule, registered | 502 | -8.29 (-9.34 to -7.27) | -6.78 (-7.79 to -5.80) | -0.107 (-0.141 to -0.076); -0.108 (-0.143 to -0.077) |
| failures, inference rule, registered, close-type | 280 | -9.84 (-11.25 to -8.59) | -8.04 (-9.42 to -6.81) | -0.101 (-0.148 to -0.061); -0.103 (-0.152 to -0.061) |
| failures, inference rule, registered, open-type | 222 | -6.33 (-7.99 to -4.84) | -5.20 (-6.79 to -3.76) | -0.116 (-0.170 to -0.069); -0.116 (-0.170 to -0.069) |
| failures, report rule, unregistered | 9 | -17.40 (-25.10 to -5.23) | -16.44 (-24.78 to -3.50) | -0.472 (-0.889 to -0.000); -0.472 (-0.889 to -0.000) |
| failures, inference rule, unregistered | 298 | -22.83 (-24.69 to -20.95) | -19.68 (-21.78 to -17.55) | -0.744 (-0.811 to -0.672); -0.664 (-0.744 to -0.583) |
| successes, all | 800 | 3.54 (2.79 to 4.31) | -1.39 (-2.06 to -0.68) | 0.011 (-0.009 to 0.032); 0.008 (-0.010 to 0.029) |
| successes, report rule, registered | 791 | 3.55 (2.82 to 4.30) | -1.40 (-2.07 to -0.68) | 0.012 (-0.006 to 0.033); 0.009 (-0.008 to 0.030) |
| successes, report rule, registered, close-type | 392 | 3.21 (1.96 to 4.48) | -0.96 (-1.87 to 0.09) | 0.007 (-0.025 to 0.042); 0.015 (-0.009 to 0.047) |
| successes, report rule, registered, open-type | 399 | 3.88 (3.22 to 4.79) | -1.83 (-2.77 to -0.81) | 0.018 (0.002 to 0.043); 0.004 (-0.019 to 0.032) |
| successes, inference rule, registered | 502 | 3.37 (2.60 to 4.16) | -1.57 (-2.31 to -0.78) | 0.008 (-0.013 to 0.030); 0.008 (-0.009 to 0.029) |
| successes, inference rule, registered, close-type | 280 | 3.45 (2.09 to 4.83) | -1.04 (-2.06 to 0.15) | 0.007 (-0.030 to 0.046); 0.014 (-0.011 to 0.049) |
| successes, inference rule, registered, open-type | 222 | 3.27 (2.79 to 3.83) | -2.24 (-3.22 to -1.28) | 0.009 (0.000 to 0.023); -0.000 (-0.018 to 0.018) |
| successes, report rule, unregistered | 9 | 2.80 (-9.40 to 10.67) | -0.63 (-10.52 to 4.41) | -0.098 (-0.554 to 0.059); -0.111 (-0.599 to 0.000) |
| successes, inference rule, unregistered | 298 | 3.82 (2.65 to 5.21) | -1.08 (-2.21 to 0.19) | 0.016 (-0.013 to 0.053); 0.008 (-0.024 to 0.047) |

Not shown: registration by PA-SB's primary rule (selects on the reference: the pair rule needs a correct neutral-line answer, so on failures it keeps items with a low neutral score and pushes both contrasts against neutral upward (on successes downward). Shown only because it defines PA-SB's label; do not read its contrasts against neutral).

- failures, aligned_minus_neutral: holds in every cell: below
- failures, swapped_minus_neutral: holds in every cell: below
- failures, aligned_minus_swapped: does not hold in every cell (report/close/probability, inference/close/probability: interval includes 0)
- successes, aligned_minus_neutral: does not hold in every cell (report/close/probability, inference/close/probability: interval includes 0)
- successes, swapped_minus_neutral: does not hold in every cell (report/close/nats, report/close/probability, report/open/probability, inference/close/nats, inference/close/probability, inference/open/probability: interval includes 0)
- successes, aligned_minus_swapped: does not hold in every cell (report/close/probability, inference/close/probability: interval includes 0)
