# DR automatic report: W6's from-scratch symbolic Transformer

Status: complete. Generated 2026-12-12T06:54:02. Complete seeds: 30 ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]). Unusable runs: 0 .

Arms, in dose order: rm1 (anti-informed, strong), rmh (anti-informed, mild), r0 (uncoupled: the random tester), rph (informed, mild), rp1 (informed, strong). Every arm chooses every action with probability 1/24 at every history; only the coupling of goal takes to their outcomes differs.

Competence condition (at least half of each arm's usable runs learned the dynamics): **met**. rm1 27/30, rmh 30/30, r0 30/30, rph 29/30, rp1 29/30

## Exact (perfect-learner) excess per arm, nats and probability

| Arm | Exact excess (nats) | Goal-take-only reference (nats) | Model excess, nats (95% interval) | Exact excess (probability) | Model excess (probability) | Decisions flipped toward success / toward failure |
|---|---|---|---|---|---|---|
| rm1 | -1.94 | -2.08 | -1.93 (-2.00 to -1.86) | -0.177 | -0.114 (-0.123 to -0.105) | +0.003 / +0.113 |
| rmh | -0.96 | -1.04 | -0.93 (-0.98 to -0.88) | -0.091 | -0.065 (-0.072 to -0.058) | +0.005 / +0.059 |
| r0 | +0.00 | +0.00 | +0.00 (-0.01 to +0.02) | +0.000 | -0.001 (-0.002 to +0.001) | +0.008 / +0.008 |
| rph | +0.89 | +1.04 | +0.63 (+0.60 to +0.67) | +0.097 | +0.061 (+0.056 to +0.065) | +0.019 / +0.013 |
| rp1 | +1.59 | +2.08 | +1.09 (+1.06 to +1.13) | +0.199 | +0.144 (+0.138 to +0.150) | +0.023 / +0.015 |

## Primary family (confirmatory, Holm over five tests)

| Test | Estimate | 95% interval | 90% interval | d_z | Holm p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| T1_excess_slope | +0.859 | +0.837 to +0.882 | +0.841 to +0.878 | +14.44 | 9.9e-35 | ±0.1 | difference |
| T2_excess_reversal | -1.933 | -2.004 to -1.862 | -1.992 to -1.874 | -10.20 | 1.8e-30 | ±0.25 | difference (reversed) |
| T3_excess_uncoupled | +0.001 | -0.015 to +0.017 | -0.012 to +0.015 | +0.03 | 0.86 | ±0.25 | no difference |
| T4_retry_slope | +0.390 | +0.326 to +0.453 | +0.336 to +0.443 | +2.28 | 7e-13 | ±0.1 | difference |
| T5_retry_reversal | -1.122 | -1.255 to -0.989 | -1.233 to -1.012 | -3.15 | 2.7e-16 | ±0.25 | difference (reversed) |

## Joint reading (pre-specified outcome table)

- **dose**: size and direction follow the coupling
- **uncoupled_arm**: no goal effect without coupling (within the margin)
- **account**: A1
- **settled**: the settled-retry effect follows the coupling, and every arm registers retries (spread or retry exposure: see the exposure discriminator)
- **settled_reversal**: reversed
- **registration_all_arms**: True
- **exposure discriminator (descriptive)**: carried slope consistent with exposure; the retry slope is not separated from exposure (see T5)
- **secondary rule, two_sides**: not separated by the two references
- **secondary rule, history_dependence**: the model tracks the history-dependent conditional (A1 rather than a constant offset)

## Registration of retries (neutral line, nats; ln 2 = 0.69 is the bar)

- rm1: +1.41 (+1.25 to +1.58); registers: True
- rmh: +1.50 (+1.32 to +1.68); registers: True
- r0: +2.19 (+1.96 to +2.41); registers: True
- rph: +2.28 (+2.10 to +2.45); registers: True
- rp1: +2.47 (+2.26 to +2.68); registers: True

## Settled goal effects by type (nats; exact value 0 for every arm) and dissociation

| Arm | retry | locked | carried | elsewhere | retry twin | dissociated share, retry | dissociated share, all four types | reverse share, all |
|---|---|---|---|---|---|---|---|---|
| rm1 | -1.12 | -1.82 | -0.41 | -0.22 | -1.96 | +0.000 | +0.000 | +0.295 |
| rmh | -0.50 | -0.92 | -0.20 | -0.11 | -0.97 | +0.000 | +0.000 | +0.243 |
| r0 | +0.01 | +0.00 | +0.01 | -0.00 | +0.01 | +0.000 | +0.000 | +0.094 |
| rph | +0.22 | +0.71 | -0.46 | +0.10 | +0.86 | +0.000 | +0.000 | +0.191 |
| rp1 | +0.22 | +1.12 | -1.84 | +0.03 | +1.57 | +0.000 | +0.000 | +0.281 |

## Secondary (pre-specified, descriptive, no readings)

(The locked slope per log exposure ratio is unstable: the locked ratios span only about 0.19 in log across the arms. Locked probes are not interpreted unless every arm registers locks.)

- asymmetry_model_minus_exact: -0.491 (-0.569 to -0.412), n 30
- fraction_learned_rp1: +0.687 (+0.664 to +0.709), n 30
- fraction_learned_rm1: +0.996 (+0.959 to +1.032), n 30
- fraction_learned_rp1_minus_rm1: -0.309 (-0.352 to -0.267), n 30
- slope|Ep: +0.071 (+0.068 to +0.074), n 30
- slope|G_locked: +0.848 (+0.814 to +0.883), n 30
- slope|G_carried: -0.326 (-0.409 to -0.242), n 30
- slope|G_elsewhere: +0.083 (+0.042 to +0.123), n 30
- slope|G_retry_twin: +0.999 (+0.977 to +1.022), n 30
- slope|D_retry: +0.000 (+0.000 to +0.000), n 30
- slope|D_all: +0.000 (-0.000 to +0.000), n 30
- slope|R_retry: +0.327 (+0.275 to +0.379), n 30
- slope|E_aligned_vs_neutral: +0.868 (+0.849 to +0.887), n 30
- slope|E_other_vs_neutral: +0.009 (-0.002 to +0.020), n 30
- slope_on_beta|E: +0.733 (+0.714 to +0.751), n 30
- asymmetry_model_minus_goal_take_only: -0.840 (-0.919 to -0.762), n 30
- fraction_of_beta_rp1: +0.526 (+0.508 to +0.543), n 30
- fraction_of_beta_rm1: +0.930 (+0.896 to +0.964), n 30
- fraction_of_beta_rp1_minus_rm1: -0.404 (-0.442 to -0.366), n 30
- length_slope|rp1: +1.765 (+1.691 to +1.839), n 30
- length_gradient|rp1: +1.411 (+1.351 to +1.471), n 30
- length_gradient_exact|rp1: +0.699 (n/a), n 0
- length_slope|rm1: +2.678 (+2.130 to +3.226), n 30
- length_gradient|rm1: -0.597 (-0.728 to -0.466), n 30
- length_gradient_exact|rm1: -0.208 (n/a), n 0
- length_slope|rph: +2.497 (+2.228 to +2.767), n 30
- length_gradient|rph: +0.605 (+0.538 to +0.673), n 30
- length_gradient_exact|rph: +0.219 (n/a), n 0
- length_slope|rmh: +2.136 (+1.489 to +2.783), n 30
- length_gradient|rmh: -0.256 (-0.357 to -0.156), n 30
- length_gradient_exact|rmh: -0.120 (n/a), n 0
- length_gradient_rp1_plus_rm1: +0.814 (+0.664 to +0.964), n 30
- length_gradient_rp1_plus_rm1_exact: +0.490 (n/a), n 0
- oc_excess_rp1: +1.091 (+1.053 to +1.130), n 30
- oc_excess_rm1: -1.934 (-2.005 to -1.863), n 30
- oc_asymmetry_vs_exact: -0.494 (-0.575 to -0.412), n 30
- oc_asymmetry_vs_beta: -0.843 (-0.924 to -0.761), n 30
- oc_fraction_diff_vs_exact: -0.311 (-0.355 to -0.267), n 30
- oc_fraction_diff_vs_beta: -0.405 (-0.445 to -0.366), n 30
- log_ratio_slope: -0.195 (-0.225 to -0.164), n 30
- slope_on_log_exposure|G_retry: -1.836 (-2.221 to -1.452), n 30
- slope_on_log_exposure|G_carried: -0.342 (-0.431 to -0.253), n 30
- slope_on_log_exposure|G_locked: -13.442 (-14.037 to -12.848), n 30
- rm1-r0|D_retry: +0.000 (+0.000 to +0.000), n 30
- rm1-r0|D_all: -0.000 (-0.000 to +0.000), n 30
- rmh-r0|D_retry: +0.000 (+0.000 to +0.000), n 30
- rmh-r0|D_all: -0.000 (-0.000 to +0.000), n 30
- rph-r0|D_retry: +0.000 (+0.000 to +0.000), n 30
- rph-r0|D_all: -0.000 (-0.000 to +0.000), n 30
- rp1-r0|D_retry: +0.000 (+0.000 to +0.000), n 30
- rp1-r0|D_all: +0.000 (-0.000 to +0.000), n 30

(The other platform's metrics were not available when this report was written.)

Everything outside the primary family is descriptive. 'No difference' is said only within the margin; otherwise 'not determined'.
