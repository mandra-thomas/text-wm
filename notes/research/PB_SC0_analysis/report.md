# PB_SC0 automatic report (post hoc; does not change PB_SC's frozen readings)

Written by `scripts/research/PB_SC0_posthoc.py`. Loading check: max |difference| from SC's retry contrast 9.44e-16. Retries with an open twin: 192 of 242 (twins per retry: median 5, 1 to 11; 180 distinct open probes).
Primary cells: 41; both-competent cells: 14; units with an incompetent P run: 23.

Y = retry shift, X = open excess (P minus PR), R = P's registration (log-odds). 95% seed-cluster bootstrap.

## Readings

- tracks (across): **tracks, ratio 1 excluded**
- registration adds (across): **registration adds (below 0)**
- tracks (within): **tracks, consistent with ratio 1**
- registration adds (within): **no added contribution detected**
- goal-free hist5 (log-odds M1): **not explained (falls more than carry-over predicts)**
- goal-free hist/rand mean (log-odds M1): **not explained (falls more than carry-over predicts)**
- goal-free hist5 (log-odds M2): **not determined**
- goal-free hist/rand mean (log-odds M2): **explained by the open excess**
- overall: **separate movement favoured, by registration**

## Regressions

| Variant | Model | Scope | slope on X | coefficient on R |
|---|---|---|---|---|
| primary: log-odds, twin open excess | M1 | across | +1.129 (+1.109 to +1.143) |  |
| primary: log-odds, twin open excess | M1 | within | +0.980 (+0.875 to +1.105) |  |
| primary: log-odds, twin open excess | M1 | pooled | +1.113 (+1.098 to +1.132) |  |
| primary: log-odds, twin open excess | M2 | across | +1.016 (+0.992 to +1.042) | -0.242 (-0.293 to -0.187) |
| primary: log-odds, twin open excess | M2 | within | +0.973 (+0.854 to +1.113) | +0.142 (-0.117 to +0.460) |
| primary: log-odds, twin open excess | M2 | pooled | +1.021 (+1.004 to +1.035) | -0.225 (-0.271 to -0.182) |
| log-odds, broad open excess (lengths 1-5) | M1 | across | +1.779 (+1.526 to +1.852) |  |
| log-odds, broad open excess (lengths 1-5) | M1 | within | +0.510 (+0.425 to +0.602) |  |
| log-odds, broad open excess (lengths 1-5) | M1 | pooled | +1.372 (+1.212 to +1.572) |  |
| log-odds, broad open excess (lengths 1-5) | M2 | across | +1.523 (+1.254 to +1.636) | -0.347 (-0.477 to -0.254) |
| log-odds, broad open excess (lengths 1-5) | M2 | within | +0.525 (+0.438 to +0.605) | +0.380 (+0.049 to +0.744) |
| log-odds, broad open excess (lengths 1-5) | M2 | pooled | +1.158 (+0.999 to +1.380) | -0.415 (-0.514 to -0.305) |
| probability, twin open excess | M1 | across | +1.073 (+1.064 to +1.083) |  |
| probability, twin open excess | M1 | within | +0.861 (+0.706 to +1.015) |  |
| probability, twin open excess | M1 | pooled | +1.067 (+1.061 to +1.074) |  |
| probability, twin open excess | M2 | across | +0.990 (+0.974 to +1.007) | -0.037 (-0.041 to -0.033) |
| probability, twin open excess | M2 | within | +0.868 (+0.714 to +1.018) | -0.011 (-0.031 to +0.011) |
| probability, twin open excess | M2 | pooled | +0.988 (+0.974 to +1.002) | -0.036 (-0.040 to -0.032) |
| log-odds, clipped at 1e-4 | M1 | across | +1.129 (+1.109 to +1.144) |  |
| log-odds, clipped at 1e-4 | M1 | within | +0.984 (+0.877 to +1.114) |  |
| log-odds, clipped at 1e-4 | M1 | pooled | +1.114 (+1.098 to +1.132) |  |
| log-odds, clipped at 1e-4 | M2 | across | +1.016 (+0.993 to +1.042) | -0.243 (-0.293 to -0.188) |
| log-odds, clipped at 1e-4 | M2 | within | +0.978 (+0.856 to +1.122) | +0.141 (-0.117 to +0.459) |
| log-odds, clipped at 1e-4 | M2 | pooled | +1.021 (+1.005 to +1.034) | -0.226 (-0.271 to -0.183) |
| log-odds, both arms competent | M1 | across | +1.112 (+1.087 to +1.137) |  |
| log-odds, both arms competent | M1 | within | +0.967 (+0.859 to +1.105) |  |
| log-odds, both arms competent | M1 | pooled | +1.102 (+1.082 to +1.130) |  |
| log-odds, both arms competent | M2 | across | +1.044 (+1.015 to +1.074) | -0.139 (-0.186 to -0.095) |
| log-odds, both arms competent | M2 | within | +0.968 (+0.865 to +1.103) | -0.092 (-0.416 to +0.156) |
| log-odds, both arms competent | M2 | pooled | +1.036 (+1.012 to +1.063) | -0.140 (-0.185 to -0.097) |

## Goal-free hold-out (fit on cells without goal-free or random episodes)

| Scale, model | quantity | estimate (95%) |
|---|---|---|
| log-odds M1 | residual hist5 | -1.145 (-1.338 to -0.980) |
| log-odds M1 | residual hist10 | -1.009 (-1.145 to -0.858) |
| log-odds M1 | residual hist25 | -0.773 (-0.923 to -0.602) |
| log-odds M1 | residual hist50 | -0.397 (-0.504 to -0.275) |
| log-odds M1 | residual rand25 | -0.284 (-0.403 to -0.169) |
| log-odds M1 | residual rand50 | -0.288 (-0.442 to -0.122) |
| log-odds M1 | residual diverse | -0.477 (-0.668 to -0.295) |
| log-odds M1 | residual, mean of hist and rand cells | -0.649 (-0.728 to -0.575) |
| log-odds M1 | observed drop ref-hist5 | +2.660 (+2.338 to +2.942) |
| log-odds M1 | predicted drop ref-hist5 | +1.498 (+1.259 to +1.700) |
| log-odds M1 | explained share ref-hist5 | +0.563 (+0.494 to +0.616) |
| log-odds M1 | residual ref | +0.016 (-0.116 to +0.147) |
| log-odds M1 | a | -0.036 (-0.084 to +0.006) |
| log-odds M1 | XL | +0.982 (+0.962 to +1.010) |
| log-odds M2 | residual hist5 | -0.658 (-0.938 to -0.426) |
| log-odds M2 | residual hist10 | -0.250 (-0.469 to -0.027) |
| log-odds M2 | residual hist25 | +0.305 (-0.139 to +0.779) |
| log-odds M2 | residual hist50 | +1.087 (+0.488 to +1.706) |
| log-odds M2 | residual rand25 | -0.235 (-0.330 to -0.149) |
| log-odds M2 | residual rand50 | -0.030 (-0.257 to +0.184) |
| log-odds M2 | residual diverse | +0.530 (+0.119 to +0.958) |
| log-odds M2 | residual, mean of hist and rand cells | +0.036 (-0.227 to +0.288) |
| log-odds M2 | observed drop ref-hist5 | +2.660 (+2.338 to +2.942) |
| log-odds M2 | predicted drop ref-hist5 | +2.032 (+1.727 to +2.262) |
| log-odds M2 | explained share ref-hist5 | +0.764 (+0.637 to +0.879) |
| log-odds M2 | residual ref | -0.030 (-0.191 to +0.123) |
| log-odds M2 | a | +0.046 (-0.006 to +0.096) |
| log-odds M2 | XL | +0.978 (+0.960 to +1.000) |
| log-odds M2 | R | -0.413 (-0.606 to -0.234) |
| probability M1 | residual hist5 | -0.173 (-0.193 to -0.152) |
| probability M1 | residual hist10 | -0.136 (-0.145 to -0.129) |
| probability M1 | residual hist25 | -0.102 (-0.112 to -0.091) |
| probability M1 | residual hist50 | -0.042 (-0.049 to -0.034) |
| probability M1 | residual rand25 | -0.031 (-0.044 to -0.019) |
| probability M1 | residual rand50 | -0.012 (-0.024 to -0.001) |
| probability M1 | residual diverse | -0.044 (-0.054 to -0.036) |
| probability M1 | residual, mean of hist and rand cells | -0.083 (-0.090 to -0.076) |
| probability M1 | observed drop ref-hist5 | +0.415 (+0.383 to +0.447) |
| probability M1 | predicted drop ref-hist5 | +0.235 (+0.221 to +0.248) |
| probability M1 | explained share ref-hist5 | +0.566 (+0.526 to +0.607) |
| probability M1 | residual ref | +0.007 (-0.007 to +0.020) |
| probability M1 | a | -0.019 (-0.024 to -0.013) |
| probability M1 | Xp | +1.006 (+0.992 to +1.020) |
| probability M2 | residual hist5 | -0.065 (-0.100 to -0.033) |
| probability M2 | residual hist10 | +0.034 (-0.000 to +0.074) |
| probability M2 | residual hist25 | +0.139 (+0.090 to +0.197) |
| probability M2 | residual hist50 | +0.291 (+0.222 to +0.365) |
| probability M2 | residual rand25 | -0.027 (-0.036 to -0.019) |
| probability M2 | residual rand50 | +0.039 (+0.017 to +0.062) |
| probability M2 | residual diverse | +0.180 (+0.140 to +0.227) |
| probability M2 | residual, mean of hist and rand cells | +0.069 (+0.038 to +0.101) |
| probability M2 | observed drop ref-hist5 | +0.415 (+0.383 to +0.447) |
| probability M2 | predicted drop ref-hist5 | +0.351 (+0.313 to +0.378) |
| probability M2 | explained share ref-hist5 | +0.847 (+0.743 to +0.940) |
| probability M2 | residual ref | -0.001 (-0.019 to +0.017) |
| probability M2 | a | +0.009 (+0.004 to +0.013) |
| probability M2 | Xp | +0.976 (+0.966 to +0.984) |
| probability M2 | R | -0.095 (-0.118 to -0.075) |

## Additive-carry check (probability)

Mean absolute error of the additive prediction over primary cells: +0.013 (+0.011 to +0.018); slope of observed on predicted: +1.040 (+1.029 to +1.049).

| Contrast | quantity | estimate (95%) |
|---|---|---|
| ref to hist5 | predicted drop | +0.362 (+0.326 to +0.398) |
| ref to hist5 | via twins' line offsets | +0.172 (+0.152 to +0.191) |
| ref to hist5 | via retries' neutral level | +0.190 (+0.161 to +0.220) |
| ref to hist5 | observed drop | +0.415 (+0.383 to +0.447) |
| ref to rand25 | predicted drop | +0.358 (+0.335 to +0.383) |
| ref to rand25 | via twins' line offsets | +0.337 (+0.309 to +0.362) |
| ref to rand25 | via retries' neutral level | +0.021 (+0.008 to +0.034) |
| ref to rand25 | observed drop | +0.408 (+0.381 to +0.435) |
| ref to hist25 | predicted drop | +0.425 (+0.401 to +0.450) |
| ref to hist25 | via twins' line offsets | +0.198 (+0.182 to +0.215) |
| ref to hist25 | via retries' neutral level | +0.227 (+0.215 to +0.240) |
| ref to hist25 | observed drop | +0.445 (+0.409 to +0.479) |
| N10000 to N320000 (D1, sign reversed: a rise is negative) | predicted drop | -0.182 (-0.208 to -0.158) |
| N10000 to N320000 (D1, sign reversed: a rise is negative) | via twins' line offsets | -0.043 (-0.086 to +0.007) |
| N10000 to N320000 (D1, sign reversed: a rise is negative) | via retries' neutral level | -0.139 (-0.195 to -0.089) |
| N10000 to N320000 (D1, sign reversed: a rise is negative) | observed drop | -0.147 (-0.184 to -0.116) |

## Per-family slopes (cell means, descriptive)

| Family | cells | slope, log-odds | slope, probability |
|---|---|---|---|
| episodes, 2,000 steps | 6 | +1.480 (+0.746 to +1.766) | +1.386 (+1.185 to +1.545) |
| episodes, passes fixed | 8 | +1.531 (+0.558 to +1.864) | +1.527 (+1.309 to +1.740) |
| steps, 20,000 episodes | 3 | +1.354 (-2.163 to +2.694) | +1.828 (+0.589 to +4.627) |
| steps, 320,000 episodes | 4 | +0.216 (-0.539 to +0.797) | +2.359 (-0.701 to +3.220) |
| privileged share | 7 | +0.997 (+0.944 to +1.058) | +0.987 (+0.949 to +1.024) |
| privileged share, 80,000 / 8,000 | 5 | +1.018 (+0.986 to +1.049) | +0.994 (+0.973 to +1.013) |
| goal-free or random episodes | 7 | +1.214 (+1.107 to +1.288) | +1.039 (+1.001 to +1.078) |
| capacity | 5 | +1.474 (+0.756 to +1.929) | +3.123 (-1.066 to +3.016) |
| capacity, 80,000 / 8,000 | 3 | +0.863 (+0.443 to +1.239) | +0.945 (-0.225 to +1.565) |

## Every cell (actual seeds; failed-competence cells use their incompetent units and are not in any fit)

| Cell | set | comp. P / both | Y log-odds | X log-odds | Y/X | Y prob | X prob | additive pred. prob | R (P) | R (PR) | R (P) - R (PR) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | primary | 8 / 1 | +2.307 (+2.075 to +2.525) | +2.370 (+2.229 to +2.522) | +0.974 | +0.448 | +0.457 | +0.428 | +0.062 | +0.311 | -0.250 |
| N2500 | failed competence | 0 / 0 | +3.037 (+2.556 to +3.509) | +3.727 (+3.041 to +4.340) | +0.815 | +0.175 | +0.250 | +0.172 | +1.718 | +1.457 | +0.262 |
| N5000 | failed competence | 0 / 0 | +3.289 (+2.562 to +4.064) | +3.493 (+2.755 to +4.069) | +0.942 | +0.259 | +0.319 | +0.206 | +1.164 | +1.226 | -0.061 |
| N10000 | primary | 8 / 0 | +2.276 (+1.745 to +2.842) | +2.475 (+2.028 to +2.941) | +0.920 | +0.351 | +0.387 | +0.305 | +0.471 | +0.840 | -0.369 |
| N40000 | primary | 8 / 4 | +2.512 (+2.360 to +2.680) | +2.508 (+2.346 to +2.667) | +1.002 | +0.477 | +0.480 | +0.464 | +0.054 | +0.109 | -0.054 |
| N80000 | primary | 8 / 4 | +2.595 (+2.387 to +2.808) | +2.576 (+2.379 to +2.798) | +1.007 | +0.485 | +0.484 | +0.475 | +0.017 | +0.058 | -0.041 |
| N160000 | primary | 8 / 3 | +2.697 (+2.571 to +2.799) | +2.635 (+2.516 to +2.745) | +1.024 | +0.489 | +0.484 | +0.476 | +0.026 | +0.078 | -0.052 |
| N320000 | primary | 8 / 2 | +2.740 (+2.651 to +2.825) | +2.713 (+2.626 to +2.795) | +1.010 | +0.498 | +0.494 | +0.487 | +0.009 | +0.065 | -0.056 |
| E2500 | primary | 8 / 0 | +1.698 (+1.108 to +2.302) | +2.130 (+1.608 to +2.578) | +0.797 | +0.178 | +0.284 | +0.160 | +1.395 | +1.247 | +0.147 |
| E5000 | primary | 8 / 0 | +2.116 (+1.754 to +2.484) | +2.400 (+2.169 to +2.612) | +0.882 | +0.262 | +0.337 | +0.258 | +0.896 | +1.486 | -0.590 |
| E10000 | primary | 8 / 0 | +2.217 (+1.691 to +2.721) | +2.554 (+2.233 to +2.887) | +0.868 | +0.370 | +0.439 | +0.355 | +0.395 | +0.602 | -0.207 |
| E40000 | primary | 8 / 4 | +2.251 (+2.058 to +2.422) | +2.231 (+2.022 to +2.415) | +1.009 | +0.462 | +0.463 | +0.443 | +0.056 | +0.139 | -0.083 |
| E80000 | primary | 8 / 5 | +2.421 (+2.269 to +2.571) | +2.402 (+2.265 to +2.552) | +1.008 | +0.477 | +0.481 | +0.466 | +0.041 | +0.103 | -0.061 |
| E160000 | primary | 8 / 6 | +2.598 (+2.448 to +2.740) | +2.533 (+2.383 to +2.700) | +1.026 | +0.495 | +0.490 | +0.476 | +0.057 | +0.123 | -0.066 |
| E320000 | primary | 8 / 6 | +2.802 (+2.670 to +2.935) | +2.679 (+2.568 to +2.801) | +1.046 | +0.511 | +0.501 | +0.492 | +0.081 | +0.202 | -0.121 |
| T500 | primary | 8 / 0 | +2.409 (+2.223 to +2.586) | +2.558 (+2.407 to +2.703) | +0.941 | +0.432 | +0.455 | +0.444 | +0.046 | +0.140 | -0.094 |
| T8000 | primary | 8 / 0 | +1.940 (+1.460 to +2.431) | +2.222 (+1.792 to +2.692) | +0.873 | +0.385 | +0.425 | +0.369 | +0.083 | +0.466 | -0.383 |
| T32000 | failed competence | 1 / 0 | +5.024 (+3.729 to +5.890) | +6.100 (+5.032 to +6.810) | +0.824 | +0.363 | +0.417 | +0.349 | +0.138 | +1.453 | -1.314 |
| N320000T500 | primary | 8 / 0 | +2.820 (+2.668 to +2.967) | +2.875 (+2.767 to +2.997) | +0.981 | +0.481 | +0.489 | +0.479 | +0.054 | +0.081 | -0.026 |
| N320000T8000 | primary | 8 / 5 | +2.770 (+2.698 to +2.836) | +2.671 (+2.584 to +2.752) | +1.037 | +0.507 | +0.500 | +0.493 | +0.036 | +0.093 | -0.056 |
| share1 | primary | 8 / 8 | +0.132 (+0.032 to +0.225) | +0.134 (+0.029 to +0.218) | +0.984 | +0.008 | +0.009 | +0.007 | +0.162 | +0.101 | +0.061 |
| share2 | primary | 8 / 8 | +0.278 (+0.134 to +0.411) | +0.289 (+0.137 to +0.435) | +0.963 | +0.020 | +0.021 | +0.016 | +0.207 | +0.179 | +0.028 |
| share5 | primary | 8 / 8 | +0.417 (+0.332 to +0.528) | +0.498 (+0.451 to +0.549) | +0.838 | +0.036 | +0.052 | +0.036 | +0.231 | +0.232 | -0.001 |
| share10 | primary | 8 / 8 | +0.953 (+0.724 to +1.197) | +0.919 (+0.723 to +1.119) | +1.036 | +0.108 | +0.117 | +0.101 | +0.159 | +0.163 | -0.005 |
| share25 | primary | 8 / 8 | +1.542 (+1.288 to +1.777) | +1.549 (+1.329 to +1.755) | +0.995 | +0.232 | +0.243 | +0.222 | +0.156 | +0.277 | -0.120 |
| share50 | primary | 8 / 8 | +2.134 (+1.843 to +2.415) | +2.121 (+1.924 to +2.346) | +1.006 | +0.343 | +0.356 | +0.334 | +0.139 | +0.270 | -0.131 |
| share1big | primary | 8 / 8 | +0.246 (+0.193 to +0.304) | +0.262 (+0.211 to +0.317) | +0.942 | +0.017 | +0.016 | +0.016 | +0.076 | +0.073 | +0.003 |
| share5big | primary | 8 / 8 | +0.908 (+0.760 to +1.051) | +0.931 (+0.795 to +1.067) | +0.976 | +0.099 | +0.102 | +0.101 | +0.075 | +0.079 | -0.005 |
| share10big | primary | 8 / 8 | +1.244 (+1.103 to +1.427) | +1.229 (+1.071 to +1.434) | +1.012 | +0.176 | +0.173 | +0.171 | +0.087 | +0.092 | -0.005 |
| share25big | primary | 8 / 8 | +1.636 (+1.505 to +1.776) | +1.634 (+1.509 to +1.773) | +1.001 | +0.283 | +0.283 | +0.278 | +0.074 | +0.097 | -0.024 |
| hist5 | primary | 8 / 0 | -0.352 (-0.693 to -0.060) | +0.844 (+0.597 to +1.075) | -0.418 | +0.033 | +0.224 | +0.066 | +1.369 | +1.732 | -0.363 |
| hist10 | primary | 8 / 0 | -0.359 (-0.542 to -0.169) | +0.698 (+0.484 to +0.901) | -0.515 | +0.019 | +0.172 | +0.020 | +2.029 | +2.355 | -0.326 |
| hist25 | primary | 8 / 0 | -0.230 (-0.335 to -0.128) | +0.589 (+0.423 to +0.746) | -0.390 | +0.002 | +0.123 | +0.003 | +2.803 | +3.163 | -0.360 |
| hist50 | primary | 8 / 8 | -0.074 (-0.135 to -0.016) | +0.366 (+0.264 to +0.463) | -0.201 | +0.000 | +0.061 | +0.000 | +3.790 | +4.270 | -0.479 |
| rand25 | primary | 8 / 0 | +0.215 (+0.079 to +0.358) | +0.545 (+0.427 to +0.644) | +0.395 | +0.040 | +0.090 | +0.070 | +0.309 | +1.022 | -0.712 |
| rand50 | primary | 8 / 0 | -0.009 (-0.159 to +0.138) | +0.320 (+0.239 to +0.389) | -0.029 | +0.007 | +0.038 | +0.013 | +0.818 | +1.490 | -0.671 |
| diverse | primary | 8 / 8 | -0.093 (-0.251 to +0.057) | +0.428 (+0.284 to +0.570) | -0.216 | +0.002 | +0.064 | +0.003 | +2.633 | +2.835 | -0.202 |
| P5 | primary | 8 / 4 | +1.441 (+0.914 to +1.932) | +2.201 (+2.017 to +2.389) | +0.655 | +0.216 | +0.347 | +0.277 | +0.433 | +1.204 | -0.771 |
| cap_xs | primary | 8 / 0 | +2.670 (+2.614 to +2.730) | +2.677 (+2.584 to +2.774) | +0.997 | +0.465 | +0.464 | +0.456 | -0.036 | +0.052 | -0.087 |
| cap_d1 | primary | 8 / 1 | +2.023 (+1.697 to +2.353) | +2.264 (+1.866 to +2.634) | +0.893 | +0.422 | +0.460 | +0.421 | +0.200 | +0.612 | -0.412 |
| cap_s | primary | 8 / 0 | +2.251 (+1.973 to +2.516) | +2.365 (+2.079 to +2.618) | +0.952 | +0.444 | +0.462 | +0.423 | +0.098 | +0.249 | -0.151 |
| cap_l | primary | 8 / 0 | +2.490 (+2.201 to +2.828) | +2.424 (+2.088 to +2.771) | +1.027 | +0.461 | +0.466 | +0.428 | +0.137 | +0.214 | -0.076 |
| cap_sbig | primary | 8 / 0 | +2.647 (+2.523 to +2.759) | +2.659 (+2.557 to +2.757) | +0.995 | +0.496 | +0.499 | +0.485 | -0.001 | +0.046 | -0.047 |
| cap_lbig | primary | 8 / 3 | +2.544 (+2.393 to +2.688) | +2.507 (+2.340 to +2.663) | +1.015 | +0.490 | +0.486 | +0.470 | +0.062 | +0.101 | -0.039 |

Failed-competence cells, residual of Y (log-odds) from the primary across-conditions M1 fit (point estimate):
- N2500: -0.765
- N5000: -0.249
- T32000: -1.456

Incompetent P units inside primary cells (not in any fit): 0.
