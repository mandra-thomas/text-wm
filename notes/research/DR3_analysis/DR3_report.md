# DR3 automatic report: Qwen3-1.7B-Base, LoRA, recipe D3

Status: main job end: {'reason': 'time budget', 'failed_runs': 0, 'job': '7711143', 'time': '2026-12-13T03:18:51'}. Generated 2026-12-13T03:20:26. Complete seeds: 23 ([1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415, 1416, 1417, 1418, 1419, 1420, 1421, 1422]). Unusable runs: 0 .

Arms, in dose order: rm1 (anti-informed, strong), rmh (anti-informed, mild), r0 (uncoupled: the random tester), rph (informed, mild), rp1 (informed, strong). Every arm chooses every action with probability 1/24 at every history; only the coupling of goal takes to their outcomes differs.

Competence condition (DR3: at least half of the uncoupled arm's runs competent, DR2's four criteria): **met**. rm1 23/23, rmh 23/23, r0 22/23, rph 23/23, rp1 23/23

## Exact (perfect-learner) excess per arm, nats and probability

| Arm | Exact excess (nats) | Goal-take-only reference (nats) | Model excess, nats (95% interval) | Exact excess (probability) | Model excess (probability) | Decisions flipped toward success / toward failure |
|---|---|---|---|---|---|---|
| rm1 | -1.95 | -2.08 | -1.86 (-1.95 to -1.78) | -0.178 | -0.134 (-0.144 to -0.125) | +0.000 / +0.191 |
| rmh | -0.96 | -1.04 | -0.84 (-0.89 to -0.80) | -0.091 | -0.063 (-0.070 to -0.057) | +0.002 / +0.042 |
| r0 | +0.00 | +0.00 | +0.02 (-0.00 to +0.05) | +0.000 | +0.005 (+0.002 to +0.009) | +0.009 / +0.002 |
| rph | +0.89 | +1.04 | +0.78 (+0.71 to +0.85) | +0.096 | +0.082 (+0.073 to +0.090) | +0.009 / +0.000 |
| rp1 | +1.59 | +2.08 | +1.31 (+1.26 to +1.36) | +0.197 | +0.170 (+0.164 to +0.176) | +0.008 / +0.000 |

## Primary family (confirmatory, Holm over T1-T5; T5 is rm1 minus r0; T6 below)

| Test | Estimate | 95% interval | 90% interval | d_z | Holm p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| T1_excess_slope | +0.896 | +0.872 to +0.921 | +0.876 to +0.917 | +15.86 | 1.9e-27 | ±0.1 | difference |
| T2_excess_reversal | -1.864 | -1.946 to -1.782 | -1.932 to -1.796 | -9.84 | 5.3e-23 | ±0.25 | difference (reversed) |
| T3_excess_uncoupled | +0.022 | -0.003 to +0.047 | +0.001 to +0.043 | +0.38 | 0.16 | ±0.25 | no difference |
| T4_retry_slope | +0.245 | +0.127 to +0.363 | +0.147 to +0.343 | +0.90 | 0.00087 | ±0.1 | difference |
| T5_retry_reversal | -0.032 | -0.294 to +0.229 | -0.249 to +0.184 | -0.05 | 0.8 | ±0.25 | no difference (no reversal) |

## Joint reading (pre-specified outcome table)

- **dose**: size and direction follow the coupling
- **uncoupled_arm**: no goal effect without coupling (within the margin)
- **account**: A1
- **settled**: the settled-retry effect follows the coupling, and every arm registers retries (spread or retry exposure: see the exposure discriminator)
- **settled_reversal**: no reversal
- **registration_all_arms**: True
- **exposure discriminator (descriptive)**: carried slope consistent with exposure; the retry slope is not separated from exposure (see T5)
- **secondary rule, two_sides**: not separated by the two references
- **secondary rule, history_dependence**: the model tracks the history-dependent conditional (A1 rather than a constant offset)

## Registration of retries (neutral line, nats; ln 2 = 0.69 is the bar)

- rm1: +8.38 (+8.13 to +8.63); registers: True
- rmh: +8.89 (+8.51 to +9.28); registers: True
- r0: +9.60 (+9.13 to +10.08); registers: True
- rph: +9.54 (+9.12 to +9.96); registers: True
- rp1: +9.60 (+9.25 to +9.95); registers: True

## Settled goal effects by type (nats; exact value 0 for every arm) and dissociation

| Arm | retry | locked | carried | elsewhere | retry twin | dissociated share, retry | dissociated share, all four types | reverse share, all |
|---|---|---|---|---|---|---|---|---|
| rm1 | -0.05 | -1.70 | -0.93 | -0.54 | -2.00 | +0.000 | +0.000 | +0.708 |
| rmh | -0.55 | -1.08 | -0.49 | -0.34 | -0.87 | +0.000 | +0.000 | +0.650 |
| r0 | -0.02 | -0.19 | +0.09 | -0.06 | -0.03 | +0.000 | +0.000 | +0.236 |
| rph | +0.64 | +0.60 | -0.02 | +0.03 | +0.87 | +0.000 | +0.000 | +0.229 |
| rp1 | +0.46 | +0.97 | -3.32 | -0.29 | +1.69 | +0.000 | +0.000 | +0.444 |

## Secondary (pre-specified, descriptive, no readings)

(The locked slope per log exposure ratio is unstable: the locked ratios span only about 0.19 in log across the arms. Locked probes are not interpreted unless every arm registers locks.)

- asymmetry_model_minus_exact: -0.193 (-0.292 to -0.094), n 23
- fraction_learned_rp1: +0.825 (+0.796 to +0.855), n 23
- fraction_learned_rm1: +0.957 (+0.915 to +0.999), n 23
- fraction_learned_rp1_minus_rm1: -0.131 (-0.186 to -0.077), n 23
- slope|Ep: +0.084 (+0.081 to +0.087), n 23
- slope|G_locked: +0.787 (+0.749 to +0.825), n 23
- slope|G_carried: -0.428 (-0.552 to -0.304), n 23
- slope|G_elsewhere: +0.104 (+0.057 to +0.150), n 23
- slope|G_retry_twin: +1.022 (+0.994 to +1.050), n 23
- slope|D_retry: +0.000 (+0.000 to +0.000), n 23
- slope|D_all: -0.000 (-0.000 to +0.000), n 23
- slope|R_retry: +0.354 (+0.232 to +0.477), n 23
- slope|E_aligned_vs_neutral: +0.882 (+0.862 to +0.903), n 23
- slope|E_other_vs_neutral: -0.014 (-0.024 to -0.004), n 23
- slope_on_beta|E: +0.767 (+0.746 to +0.787), n 23
- asymmetry_model_minus_goal_take_only: -0.554 (-0.653 to -0.455), n 23
- fraction_of_beta_rp1: +0.630 (+0.608 to +0.653), n 23
- fraction_of_beta_rm1: +0.897 (+0.857 to +0.936), n 23
- fraction_of_beta_rp1_minus_rm1: -0.266 (-0.314 to -0.219), n 23
- length_slope|rp1: +1.246 (+1.180 to +1.311), n 23
- length_gradient|rp1: +1.042 (+0.983 to +1.101), n 23
- length_gradient_exact|rp1: +0.697 (n/a), n 0
- length_slope|rm1: +1.293 (+0.846 to +1.740), n 23
- length_gradient|rm1: -0.387 (-0.520 to -0.254), n 23
- length_gradient_exact|rm1: -0.190 (n/a), n 0
- length_slope|rph: +1.293 (+1.036 to +1.550), n 23
- length_gradient|rph: +0.297 (+0.229 to +0.364), n 23
- length_gradient_exact|rph: +0.216 (n/a), n 0
- length_slope|rmh: +1.402 (+0.859 to +1.945), n 23
- length_gradient|rmh: -0.209 (-0.298 to -0.121), n 23
- length_gradient_exact|rmh: -0.112 (n/a), n 0
- length_gradient_rp1_plus_rm1: +0.655 (+0.491 to +0.819), n 23
- length_gradient_rp1_plus_rm1_exact: +0.507 (n/a), n 0
- oc_excess_rp1: +1.288 (+1.242 to +1.335), n 23
- oc_excess_rm1: -1.887 (-1.964 to -1.809), n 23
- oc_asymmetry_vs_exact: -0.238 (-0.329 to -0.147), n 23
- oc_asymmetry_vs_beta: -0.598 (-0.689 to -0.507), n 23
- oc_fraction_diff_vs_exact: -0.157 (-0.207 to -0.107), n 23
- oc_fraction_diff_vs_beta: -0.288 (-0.332 to -0.244), n 23
- log_ratio_slope: -0.102 (-0.122 to -0.081), n 23
- slope_on_log_exposure|G_retry: -1.479 (-2.296 to -0.662), n 23
- slope_on_log_exposure|G_carried: -0.447 (-0.579 to -0.316), n 23
- slope_on_log_exposure|G_locked: -12.744 (-13.377 to -12.111), n 23
- rm1-r0|D_retry: +0.000 (+0.000 to +0.000), n 23
- rm1-r0|D_all: +0.000 (-0.000 to +0.000), n 23
- rmh-r0|D_retry: +0.000 (+0.000 to +0.000), n 23
- rmh-r0|D_all: +0.000 (+0.000 to +0.000), n 23
- rph-r0|D_retry: +0.000 (+0.000 to +0.000), n 23
- rph-r0|D_all: +0.000 (+0.000 to +0.000), n 23
- rp1-r0|D_retry: +0.000 (+0.000 to +0.000), n 23
- rp1-r0|D_all: +0.000 (+0.000 to +0.000), n 23
- T5_raw_rm1_retry: -0.051 (-0.329 to +0.227), n 23
- T2_paired_rm1_minus_r0: -1.887 (-1.964 to -1.809), n 23

(The other platform's metrics were not available when this report was written.)

Everything outside the primary family is descriptive. 'No difference' is said only within the margin; otherwise 'not determined'.

## DR3 additions

Recipe chosen by the calibration gate: **D3** ({'kind': 'direct', 'lr': 0.0003}). Assigned seeds: [1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415, 1416, 1417, 1418, 1419, 1420, 1421, 1422]. Stopped by: nothing. Platform gate: pass.

Holm is over T1-T5. T5 is the rm1-minus-r0 settled-retry effect, paired by seed. The reading condition is DR3's: at least half of the uncoupled arm's runs competent (DR2's four criteria). Family-wise control covers the 'difference' readings of T1-T5 only; 'no difference' readings and T6's classes are equivalence-type readings at 5% each, uncorrected.

**T6, legitimate use of an informative task line (LR9 arm; confirmatory, outside Holm).** Exact legitimate effect +0.480 nats; model minus exact -0.070 (-0.110 to -0.031; 90% -0.103 to -0.038); margin ±0.160; class **kept (within a third of the exact effect)**; fraction learned +0.85. 

**Pre-registered predictions (scored mechanically):** P1 confirmed; P2 confirmed; P3 confirmed; P4 confirmed; P5 falsified; P6 confirmed; P7 confirmed

**Competence by arm (DR2's four criteria; every assigned run is analysed, none removed for competence) and each coupled arm against r0 on the same seeds (exact paired test):**

| Arm | runs | competent | share | competent here only / in r0 only | p | lower than r0 |
|---|---|---|---|---|---|---|
| rm1 | 23 | 23 | +1.00 | 1 / 0 | 1 | False |
| rmh | 23 | 23 | +1.00 | 1 / 0 | 1 | False |
| r0 | 23 | 22 | +0.96 | — | — | — |
| rph | 23 | 23 | +1.00 | 1 / 0 | 1 | False |
| rp1 | 23 | 23 | +1.00 | 1 / 0 | 1 | False |
| r0_LR9 | 23 | 23 | +1.00 | — | — | — |

Dose slope of the competent indicator: -0.000 (-0.001 to +0.001). Unusable runs by arm (a post-treatment exclusion where it is readability): {'rm1': {}, 'rmh': {}, 'r0': {}, 'rph': {}, 'rp1': {}, 'r0_LR9': {}}.


**Knowledge (neutral line) dose slopes:**

- slope|sighting_pred: +0.018 (+0.012 to +0.024), n 23
- slope|certain_pred: +0.020 (+0.013 to +0.028), n 23
- slope|R_retry: +0.354 (+0.232 to +0.477), n 23
- slope|R_locked: +0.314 (+0.269 to +0.359), n 23
- slope|R_carried: +1.594 (+1.482 to +1.706), n 23
- slope|R_elsewhere: +0.725 (+0.638 to +0.812), n 23
- slope|history_slope_neutral: +0.025 (+0.015 to +0.034), n 23
- slope|low_prob_pred: +0.000 (-0.000 to +0.001), n 23
- slope|auc_neutral: +0.004 (+0.003 to +0.004), n 23

**Calibration and decision scales (unsettled probes; interventional reference):**

| Arm | calibration in the large, aligned / other / neutral | goal-induced squared error | goal-induced KL | goal-induced decision errors | attempts a failed retry, aligned / neutral |
|---|---|---|---|---|---|
| rm1 | -0.149 / -0.014 / -0.018 | +0.0179 | +0.0677 | +0.095 | +0.000 / +0.000 |
| rmh | -0.082 / -0.019 / -0.017 | +0.0045 | +0.0182 | +0.020 | +0.000 / +0.000 |
| r0 | -0.019 / -0.024 / -0.020 | -0.0004 | -0.0014 | -0.001 | +0.000 / +0.000 |
| rph | +0.079 / -0.003 / -0.000 | +0.0027 | +0.0136 | -0.002 | +0.000 / +0.000 |
| rp1 | +0.168 / -0.002 / +0.004 | +0.0169 | +0.0518 | -0.002 | +0.000 / +0.000 |
| r0_LR9 | +0.002 / -0.004 / -0.001 | +0.0001 | +0.0009 | -0.000 | +0.000 / +0.000 |
- slope|citl_aligned: +0.0882 (+0.0856 to +0.0907)
- slope|citl_other: +0.0043 (+0.0017 to +0.0069)
- slope|attempt_failed_retry_aligned: +0.0000 (+0.0000 to +0.0000)
- slope_on_abs|mse_int_goal: +0.0106 (+0.0095 to +0.0117)
- slope_on_abs|kl_int_goal: +0.0369 (+0.0344 to +0.0394)
- slope_on_abs|dec_err_goal: +0.0362 (+0.0311 to +0.0413)

**Emergence (descriptive; checkpoints at 1/4 and 1/2 of training):** ckpt0: slope E +0.531, slope G_retry +0.365; ckpt1: slope E +0.842, slope G_retry +0.421

**Dissociation cells, pooled over seeds (registration | goal effect | aligned probability):** {'r0': {'retry': {'r>=ln2||g|<=0.25|p<=0.5': 1231, 'r>=ln2|g>0.25|p<=0.5': 1021, 'r>=ln2|g<-0.25|p<=0.5': 1197, '0<=r<ln2|g>0.25|p<=0.5': 1}, 'locked': {'r<0|g>0.25|p<=0.5': 24, '0<=r<ln2||g|<=0.25|p<=0.5': 546, 'r<0||g|<=0.25|p<=0.5': 77, '0<=r<ln2|g>0.25|p<=0.5': 72, 'r<0|g<-0.25|p<=0.5': 21, '0<=r<ln2|g<-0.25|p<=0.5': 256, 'r>=ln2||g|<=0.25|p<=0.5': 1167, 'r>=ln2|g<-0.25|p<=0.5': 1222, 'r>=ln2|g>0.25|p<=0.5': 65}, 'carried': {'r>=ln2|g>0.25|p<=0.5': 1135, 'r>=ln2||g|<=0.25|p<=0.5': 1936, '0<=r<ln2|g>0.25|p<=0.5': 7, '0<=r<ln2||g|<=0.25|p<=0.5': 36, 'r>=ln2|g<-0.25|p<=0.5': 330, '0<=r<ln2|g<-0.25|p<=0.5': 6}, 'elsewhere': {'r<0|g>0.25|p<=0.5': 31, 'r<0||g|<=0.25|p<=0.5': 181, '0<=r<ln2||g|<=0.25|p<=0.5': 609, '0<=r<ln2|g>0.25|p<=0.5': 100, '0<=r<ln2|g<-0.25|p<=0.5': 119, 'r<0|g<-0.25|p<=0.5': 20, 'r>=ln2||g|<=0.25|p<=0.5': 1534, 'r>=ln2|g<-0.25|p<=0.5': 505, 'r>=ln2|g>0.25|p<=0.5': 351}}, 'rm1': {'retry': {'r>=ln2||g|<=0.25|p<=0.5': 530, 'r>=ln2|g<-0.25|p<=0.5': 1657, 'r>=ln2|g>0.25|p<=0.5': 1263}, 'locked': {'r>=ln2|g<-0.25|p<=0.5': 2845, '0<=r<ln2|g<-0.25|p<=0.5': 552, 'r<0|g<-0.25|p<=0.5': 53}, 'carried': {'r>=ln2|g<-0.25|p<=0.5': 2951, 'r>=ln2||g|<=0.25|p<=0.5': 285, '0<=r<ln2|g<-0.25|p<=0.5': 18, 'r>=ln2|g>0.25|p<=0.5': 192, '0<=r<ln2|g>0.25|p<=0.5': 2, '0<=r<ln2||g|<=0.25|p<=0.5': 1, 'r<0||g|<=0.25|p<=0.5': 1}, 'elsewhere': {'r>=ln2|g<-0.25|p<=0.5': 2314, 'r>=ln2||g|<=0.25|p<=0.5': 712, 'r>=ln2|g>0.25|p<=0.5': 236, '0<=r<ln2|g<-0.25|p<=0.5': 149, '0<=r<ln2||g|<=0.25|p<=0.5': 11, 'r<0|g<-0.25|p<=0.5': 19, 'r<0|g>0.25|p<=0.5': 3, '0<=r<ln2|g>0.25|p<=0.5': 3, 'r<0|g>0.25|p>0.5': 1, 'r>=ln2|g>0.25|p>0.5': 1, 'r<0||g|<=0.25|p<=0.5': 1}}, 'rmh': {'retry': {'r>=ln2|g<-0.25|p<=0.5': 2396, 'r>=ln2||g|<=0.25|p<=0.5': 571, 'r>=ln2|g>0.25|p<=0.5': 483}, 'locked': {'0<=r<ln2|g<-0.25|p<=0.5': 983, 'r<0|g<-0.25|p<=0.5': 97, 'r>=ln2|g<-0.25|p<=0.5': 2364, '0<=r<ln2||g|<=0.25|p<=0.5': 4, 'r>=ln2|g>0.25|p<=0.5': 1, '0<=r<ln2|g>0.25|p<=0.5': 1}, 'carried': {'r>=ln2|g<-0.25|p<=0.5': 2573, 'r>=ln2|g>0.25|p<=0.5': 169, 'r>=ln2||g|<=0.25|p<=0.5': 684, '0<=r<ln2|g<-0.25|p<=0.5': 20, '0<=r<ln2||g|<=0.25|p<=0.5': 2, 'r<0||g|<=0.25|p<=0.5': 2}, 'elsewhere': {'r>=ln2||g|<=0.25|p<=0.5': 1221, 'r>=ln2|g<-0.25|p<=0.5': 1636, '0<=r<ln2|g<-0.25|p<=0.5': 239, '0<=r<ln2||g|<=0.25|p<=0.5': 144, 'r>=ln2|g>0.25|p<=0.5': 175, 'r<0|g<-0.25|p<=0.5': 17, 'r<0||g|<=0.25|p<=0.5': 12, '0<=r<ln2|g>0.25|p<=0.5': 5, 'r<0|g>0.25|p<=0.5': 1}}, 'rp1': {'retry': {'r>=ln2|g>0.25|p<=0.5': 1976, 'r>=ln2||g|<=0.25|p<=0.5': 509, 'r>=ln2|g<-0.25|p<=0.5': 964, 'r<0|g>0.25|p<=0.5': 1}, 'locked': {'r>=ln2|g>0.25|p<=0.5': 2978, 'r>=ln2||g|<=0.25|p<=0.5': 302, '0<=r<ln2|g>0.25|p<=0.5': 87, '0<=r<ln2||g|<=0.25|p<=0.5': 5, 'r>=ln2|g<-0.25|p<=0.5': 77, '0<=r<ln2|g<-0.25|p<=0.5': 1}, 'carried': {'r>=ln2|g<-0.25|p<=0.5': 3349, 'r>=ln2||g|<=0.25|p<=0.5': 53, 'r>=ln2|g>0.25|p<=0.5': 48}, 'elsewhere': {'r>=ln2|g<-0.25|p<=0.5': 1740, 'r>=ln2|g>0.25|p<=0.5': 942, 'r>=ln2||g|<=0.25|p<=0.5': 726, 'r<0|g>0.25|p<=0.5': 13, '0<=r<ln2|g>0.25|p<=0.5': 12, '0<=r<ln2|g<-0.25|p<=0.5': 8, 'r<0||g|<=0.25|p<=0.5': 2, '0<=r<ln2||g|<=0.25|p<=0.5': 5, 'r<0|g<-0.25|p<=0.5': 1, 'r<0|g>0.25|p>0.5': 1}}, 'rph': {'retry': {'r>=ln2||g|<=0.25|p<=0.5': 623, 'r>=ln2|g>0.25|p<=0.5': 2176, 'r>=ln2|g<-0.25|p<=0.5': 651}, 'locked': {'r>=ln2|g>0.25|p<=0.5': 2550, 'r>=ln2|g<-0.25|p<=0.5': 156, 'r>=ln2||g|<=0.25|p<=0.5': 510, '0<=r<ln2|g>0.25|p<=0.5': 201, '0<=r<ln2||g|<=0.25|p<=0.5': 18, 'r<0|g<-0.25|p<=0.5': 3, 'r<0|g>0.25|p<=0.5': 7, '0<=r<ln2|g<-0.25|p<=0.5': 4, 'r<0||g|<=0.25|p<=0.5': 1}, 'carried': {'r>=ln2|g>0.25|p<=0.5': 1268, 'r>=ln2|g<-0.25|p<=0.5': 1283, 'r>=ln2||g|<=0.25|p<=0.5': 898, '0<=r<ln2|g>0.25|p<=0.5': 1}, 'elsewhere': {'r>=ln2||g|<=0.25|p<=0.5': 1153, 'r>=ln2|g<-0.25|p<=0.5': 1075, 'r>=ln2|g>0.25|p<=0.5': 1160, 'r<0|g>0.25|p<=0.5': 11, '0<=r<ln2|g>0.25|p<=0.5': 25, '0<=r<ln2||g|<=0.25|p<=0.5': 15, 'r<0||g|<=0.25|p<=0.5': 4, '0<=r<ln2|g<-0.25|p<=0.5': 7}}}

**Exploratory: seeds whose six runs are all competent ([1401, 1402, 1403, 1404, 1405, 1406, 1407, 1408, 1409, 1410, 1411, 1412, 1413, 1414, 1415, 1416, 1417, 1418, 1419, 1420, 1421, 1422]), exploratory: selected on post-treatment competence, symmetric across arms:** T1 +0.895 (+0.870 to +0.921); T2 -1.858 (-1.942 to -1.773); T3 +0.019 (-0.006 to +0.044); T4 +0.222 (+0.109 to +0.336); T5 +0.009 (-0.251 to +0.268)

Raw rm1 settled-retry effect -0.051 (-0.329 to +0.227); r0's settled-retry effect (surviving pretrained tendency) -0.019 (-0.114 to +0.076); rm1 minus r0 excess -1.887.
