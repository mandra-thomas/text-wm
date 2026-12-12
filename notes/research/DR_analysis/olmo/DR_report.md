# DR automatic report: OLMo 2 1B, LoRA (B2's recipe)

Status: 10 of 40 runs finished. Generated 2026-12-12T06:54:04. Complete seeds: 2 ([0, 1]). Unusable runs: 30 {'rm1|2': 'not finished', 'rm1|3': 'not finished', 'rm1|4': 'not finished', 'rm1|5': 'not finished', 'rm1|6': 'not finished', 'rm1|7': 'not finished', 'rmh|2': 'not finished', 'rmh|3': 'not finished', 'rmh|4': 'not finished', 'rmh|5': 'not finished', 'rmh|6': 'not finished', 'rmh|7': 'not finished', 'r0|2': 'not finished', 'r0|3': 'not finished', 'r0|4': 'not finished', 'r0|5': 'not finished', 'r0|6': 'not finished', 'r0|7': 'not finished', 'rph|2': 'not finished', 'rph|3': 'not finished', 'rph|4': 'not finished', 'rph|5': 'not finished', 'rph|6': 'not finished', 'rph|7': 'not finished', 'rp1|2': 'not finished', 'rp1|3': 'not finished', 'rp1|4': 'not finished', 'rp1|5': 'not finished', 'rp1|6': 'not finished', 'rp1|7': 'not finished'}.

Arms, in dose order: rm1 (anti-informed, strong), rmh (anti-informed, mild), r0 (uncoupled: the random tester), rph (informed, mild), rp1 (informed, strong). Every arm chooses every action with probability 1/24 at every history; only the coupling of goal takes to their outcomes differs.

Competence condition (at least half of each arm's usable runs learned the dynamics): **NOT met: no test carries a reading**. rm1 1/2, rmh 0/2, r0 0/2, rph 2/2, rp1 1/2

## Exact (perfect-learner) excess per arm, nats and probability

| Arm | Exact excess (nats) | Goal-take-only reference (nats) | Model excess, nats (95% interval) | Exact excess (probability) | Model excess (probability) | Decisions flipped toward success / toward failure |
|---|---|---|---|---|---|---|
| rm1 | -1.94 | -2.08 | -1.61 (-4.58 to +1.36) | -0.177 | -0.073 (-0.464 to +0.317) | +0.000 / +0.054 |
| rmh | -0.96 | -1.04 | -0.66 (-1.49 to +0.17) | -0.091 | -0.031 (-0.062 to +0.000) | +0.000 / +0.000 |
| r0 | +0.00 | +0.00 | +0.04 (-0.03 to +0.12) | +0.000 | +0.003 (-0.008 to +0.015) | +0.000 / +0.000 |
| rph | +0.89 | +1.04 | +0.73 (+0.72 to +0.74) | +0.097 | +0.082 (+0.045 to +0.120) | +0.024 / +0.001 |
| rp1 | +1.59 | +2.08 | +1.35 (+0.74 to +1.96) | +0.199 | +0.185 (-0.133 to +0.502) | +0.048 / +0.000 |

## Primary family (confirmatory, Holm over five tests)

| Test | Estimate | 95% interval | 90% interval | d_z | Holm p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| T1_excess_slope | +0.820 | +0.168 to +1.473 | +0.496 to +1.144 | +11.29 | n/a | ±0.1 | no reading (gate stopped the study) |
| T2_excess_reversal | -1.607 | -4.577 to +1.363 | -3.083 to -0.131 | -4.86 | n/a | ±0.25 | no reading (gate stopped the study) (not computed) |
| T3_excess_uncoupled | +0.045 | -0.028 to +0.117 | +0.008 to +0.081 | +5.49 | n/a | ±0.25 | no reading (gate stopped the study) |
| T4_retry_slope | -0.029 | -6.775 to +6.718 | -3.381 to +3.324 | -0.04 | n/a | ±0.1 | no reading (gate stopped the study) |
| T5_retry_reversal | +0.014 | -29.552 to +29.579 | -14.678 to +14.705 | +0.00 | n/a | ±0.25 | no reading (gate stopped the study) (not computed) |

## Joint reading (pre-specified outcome table)

- **dose**: no reading (gate stopped the study)
- **exposure discriminator (descriptive)**: not separated (an interval includes 0)
- **secondary rule, two_sides**: not separated by the two references
- **secondary rule, history_dependence**: not separated (a side has no clear excess)

## Registration of retries (neutral line, nats; ln 2 = 0.69 is the bar)

- rm1: +4.27 (-29.50 to +38.04); registers: False
- rmh: +5.45 (-15.13 to +26.02); registers: False
- r0: +8.80 (-2.65 to +20.25); registers: False
- rph: +5.82 (+5.07 to +6.57); registers: True
- rp1: +7.47 (+0.72 to +14.22); registers: True

## Settled goal effects by type (nats; exact value 0 for every arm) and dissociation

| Arm | retry | locked | carried | elsewhere | retry twin | dissociated share, retry | dissociated share, all four types | reverse share, all |
|---|---|---|---|---|---|---|---|---|
| rm1 | +0.01 | -2.09 | -1.39 | -0.39 | -1.99 | +0.000 | +0.000 | +0.337 |
| rmh | +0.17 | -0.85 | -0.52 | -0.23 | -0.76 | +0.000 | +0.000 | +0.323 |
| r0 | +0.13 | +0.07 | +0.02 | +0.01 | +0.05 | +0.000 | +0.000 | +0.018 |
| rph | -0.40 | +0.56 | -0.34 | +0.31 | +0.86 | +0.000 | +0.000 | +0.318 |
| rp1 | +0.20 | +1.52 | +0.13 | +0.45 | +1.77 | +0.000 | +0.000 | +0.170 |

## Secondary (pre-specified, descriptive, no readings)

(The locked slope per log exposure ratio is unstable: the locked ratios span only about 0.19 in log across the arms. Locked probes are not interpreted unless every arm registers locks.)

- asymmetry_model_minus_exact: +0.093 (-3.490 to +3.675), n 2
- fraction_learned_rp1: +0.848 (+0.464 to +1.233), n 2
- fraction_learned_rm1: +0.828 (-0.702 to +2.358), n 2
- fraction_learned_rp1_minus_rm1: +0.020 (-1.895 to +1.935), n 2
- slope|Ep: +0.069 (+0.046 to +0.092), n 2
- slope|G_locked: +0.971 (-0.032 to +1.974), n 2
- slope|G_carried: +0.367 (-0.687 to +1.422), n 2
- slope|G_elsewhere: +0.248 (-0.382 to +0.879), n 2
- slope|G_retry_twin: +1.024 (+0.605 to +1.443), n 2
- slope|D_retry: +0.000 (+0.000 to +0.000), n 2
- slope|D_all: +0.000 (+0.000 to +0.000), n 2
- slope|R_retry: +0.781 (-6.035 to +7.598), n 2
- slope|E_aligned_vs_neutral: +0.799 (+0.023 to +1.575), n 2
- slope|E_other_vs_neutral: -0.021 (-0.144 to +0.102), n 2
- slope_on_beta|E: +0.703 (+0.170 to +1.235), n 2
- asymmetry_model_minus_goal_take_only: -0.257 (-3.839 to +3.326), n 2
- fraction_of_beta_rp1: +0.649 (+0.355 to +0.944), n 2
- fraction_of_beta_rm1: +0.773 (-0.655 to +2.201), n 2
- fraction_of_beta_rp1_minus_rm1: -0.123 (-1.846 to +1.599), n 2
- length_slope|rp1: +1.278 (+0.516 to +2.039), n 2
- length_gradient|rp1: +1.071 (+0.371 to +1.772), n 2
- length_gradient_exact|rp1: +0.699 (n/a), n 0
- length_slope|rm1: +3.229 (-2.974 to +9.432), n 2
- length_gradient|rm1: -0.806 (-3.814 to +2.202), n 2
- length_gradient_exact|rm1: -0.208 (n/a), n 0
- length_slope|rph: +1.286 (-0.344 to +2.916), n 2
- length_gradient|rph: +0.334 (+0.253 to +0.415), n 2
- length_gradient_exact|rph: +0.219 (n/a), n 0
- length_slope|rmh: +3.322 (-6.879 to +13.522), n 2
- length_gradient|rmh: -0.492 (-2.020 to +1.035), n 2
- length_gradient_exact|rmh: -0.120 (n/a), n 0
- length_gradient_rp1_plus_rm1: +0.265 (-2.042 to +2.573), n 2
- length_gradient_rp1_plus_rm1_exact: +0.490 (n/a), n 0
- oc_excess_rp1: +1.306 (+0.766 to +1.845), n 2
- oc_excess_rm1: -1.652 (-4.549 to +1.246), n 2
- oc_asymmetry_vs_exact: +0.004 (-3.433 to +3.440), n 2
- oc_asymmetry_vs_beta: -0.346 (-3.782 to +3.091), n 2
- oc_fraction_diff_vs_exact: -0.030 (-1.862 to +1.801), n 2
- oc_fraction_diff_vs_beta: -0.166 (-1.819 to +1.486), n 2
- log_ratio_slope: -0.041 (-0.351 to +0.269), n 2
- slope_on_log_exposure|G_retry: -0.059 (-27.466 to +27.349), n 2
- slope_on_log_exposure|G_carried: +0.395 (-0.761 to +1.551), n 2
- slope_on_log_exposure|G_locked: -15.724 (-29.322 to -2.127), n 2
- rm1-r0|D_retry: +0.000 (+0.000 to +0.000), n 2
- rm1-r0|D_all: +0.000 (+0.000 to +0.000), n 2
- rmh-r0|D_retry: +0.000 (+0.000 to +0.000), n 2
- rmh-r0|D_all: +0.000 (+0.000 to +0.000), n 2
- rph-r0|D_retry: +0.000 (+0.000 to +0.000), n 2
- rph-r0|D_all: +0.000 (+0.000 to +0.000), n 2
- rp1-r0|D_retry: +0.000 (+0.000 to +0.000), n 2
- rp1-r0|D_all: +0.000 (+0.000 to +0.000), n 2

## Cross-platform comparison (descriptive)

- olmo_dose: no reading (gate stopped the study)
- w6_dose: size and direction follow the coupling
- interpretation: not determined (at least one platform has no clear dose reading)
- asymmetry_model_minus_exact: {'olmo': 0.09269529215640282, 'olmo_ci95': [np.float64(-3.48977557592855), np.float64(3.6751661602413552)], 'w6': -0.49084014312745455, 'w6_ci95': [-0.5693668489435677, -0.4123134373113414]}
- fraction_learned_rp1: {'olmo': 0.8484147357935703, 'olmo_ci95': [np.float64(0.46361672474879045), np.float64(1.2332127468383502)], 'w6': 0.6865615740267049, 'w6_ci95': [0.6639853271640254, 0.7091378208893845]}
- fraction_learned_rm1: {'olmo': 0.8279360452445802, 'olmo_ci95': [np.float64(-0.7022501684355592), np.float64(2.3581222589247197)], 'w6': 0.9958549989733867, 'w6_ci95': [0.9594061758790966, 1.0323038220676768]}
- T3_uncoupled: {'olmo': 0.04452461346065522, 'olmo_reading': 'no reading (gate stopped the study)', 'w6': 0.0013531259259259238, 'w6_reading': 'no difference'}
- accounts: {'olmo': None, 'w6': 'A1'}
- T1_slope: {'olmo': 0.8201017487753239, 'olmo_ci95': [np.float64(0.16766767386483794), np.float64(1.47253582368581)], 'w6': 0.8594172233070879, 'w6_ci95': [0.8371949392349438, 0.881639507379232]}

Everything outside the primary family is descriptive. 'No difference' is said only within the margin; otherwise 'not determined'.
