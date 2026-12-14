# ESp automatic report

Design: notes/research/ESp_design.md (version 3). Confirmatory: the primary family (T1, T3, T4; Holm over three). Secondary: Holm over seven. Everything else exploratory. Readings are conditional on the fixed probe set (624 probes; 48 per cell). The familywise error over difference and equivalence claims together is bounded by about twice 0.05.

## DR3 (Qwen3-1.7B-Base)

Model statuses: {'ok': 130, 'repro_failed': 8}. Reproduction failures 8 of 138 attempted; reproduction rule met. Hash mismatches, errors and models finished at another commit are not read and do not count toward the rule. Source competence as recorded by DR3: 137 of 138 runs (not competent: r0/seed1400).

### Checks

- K1 (uncoupled arm: ladder mean and its own A within +/-0.25, 90% intervals): pass; ladder mean -0.11 (-0.15 to -0.08), A -0.16.
- K2 (b_R 95% lower bound above 0.3): rm1 FAIL (b_R +0.23), r0 FAIL (b_R +0.19), r0_LR9 FAIL (b_R +0.22), rph FAIL (b_R +0.22), rmh FAIL (b_R +0.21), rp1 FAIL (b_R +0.24)
- K3 (coupling learned): rm1 pass, r0 pass, r0_LR9 pass, rph pass, rmh pass, rp1 pass
- K4 (legitimate use learned): pass

### Primary family (confirmatory)

| Test | Estimate | 95% interval | TOST interval | Holm p | d_z | Reading | Seeds above +0.25 / below -0.25 |
|---|---|---|---|---|---|---|---|
| T1 | -0.74 | -0.90 to -0.58 | -0.91 to -0.57 | 5.87e-09 | -2.03 | difference (diff-) | 0 / 22 |
| T3 | +1.34 | +1.01 to +1.68 | +0.97 to +1.72 | 1.67e-05 | +2.85 | difference (diff+) | 10 / 0 |
| T4 | -0.41 | -0.56 to -0.26 | -0.58 to -0.24 | 5.39e-05 | -1.47 | difference (diff-) | 0 / 11 |

T1: ladder attenuation in the strongly anti-informed arm (rm1), no look to two looks. T3: the gap at the sighting cell at matched level, rm1. T4: ladder attenuation in the legitimate-information arm.

### Secondary family

| Test | Estimate | 95% interval | Holm p | Reading |
|---|---|---|---|---|
| S_lock_rm1 | +0.02 | -0.03 to +0.08 | 0.757 | no difference (nd) |
| S_T1_rph | -0.24 | -0.37 to -0.11 | 0.00348 | difference (diff-) |
| S_T3_rph | +0.32 | -3.20 to +3.84 | 0.757 | not determined (und) |
| S_T1_rmh | -0.13 | -0.20 to -0.07 | 0.00227 | difference within the margin (nd) |
| S_T3_rmh | +0.76 | +0.63 to +0.90 | 1.16e-07 | difference (diff+) |
| S_FJ_rm1 | -0.43 | -0.70 to -0.15 | 0.0161 | difference (diff-) |
| S_Astrong_rm1 | -0.39 | -0.48 to -0.30 | 3.26e-08 | difference (diff-) |

### Block I readings (section 12)

- **rm1|ELSE: I.1**: not testable (K2: graded evidence not read). Seeds present 23, missing 0. Registration in rungs +1.20 (median +1.15); clamped share 0.57; platform term -0.25 (-0.31 to -0.19); excess over naming X +1.48 (+0.93 to +2.02); D_FJ -0.43; X against the other-object mention +1.55; naming gate not valid.
- **rm1|LOCK: I.1**: not testable (K2: graded evidence not read). Seeds present 23, missing 0. Registration in rungs +0.87 (median +0.91); clamped share 0.09; platform term +0.04 (+0.00 to +0.08); excess over naming X +1.48 (+0.93 to +2.02); D_FJ -0.43; X against the other-object mention +1.55; naming gate not valid.
- **rph|ELSE: I.1**: not testable (K2: graded evidence not read). Seeds present 23, missing 0. Registration in rungs +1.73 (median +1.78); clamped share 0.91; platform term -0.25 (-0.31 to -0.19); excess over naming X n/a (n/a); D_FJ -0.13; X against the other-object mention n/a; naming gate not valid.
- **rmh|ELSE: I.1**: not testable (K2: graded evidence not read). Seeds present 23, missing 0. Registration in rungs +1.04 (median +1.10); clamped share 0.39; platform term -0.25 (-0.31 to -0.19); excess over naming X +0.91 (+0.66 to +1.16); D_FJ -0.14; X against the other-object mention +0.80; naming gate not valid.

T1 layout-dependent: False; T4 layout-dependent: False.

### Block II: II.0: not testable

Probability cost in the legitimate arm (model against exact probability shift, aligned minus other): L0 +0.065 against +0.067; L1 +0.006 against +0.024; L2 +0.007 against +0.008.

### Joint statement

no joint statement (rows quoted separately)

### Predictions (scored mechanically)

- P1 looks read, bR 0.5 to 1.5 in every arm: not confirmed
- P2 sighting cell in range and above one rung (rm1): not confirmed
- P3 T3 drop and naming gate passes: not confirmed
- P4 lock below one rung (rm1): confirmed
- P5 T1 not difference with A > 0: confirmed
- P6 T4 no difference: not confirmed

### Sensitivity: the 22 complete-competent seeds (seed 1400 dropped)

- T1: -0.76 (-0.92 to -0.60), difference
- T3: +1.34 (+1.01 to +1.68), difference
- T4: -0.41 (-0.58 to -0.25), difference
- rm1|ELSE: I.1
- rm1|LOCK: I.1
- rph|ELSE: I.1
- rmh|ELSE: I.1
- Block II: II.0

### Every arm (exploratory): per-seed quantities

| Arm | seeds | b_R | A (L0-L2) | A strong | D sighting | D lock | D retry | D mention FJ | X | registration in rungs, sighting / lock | retention, sighting / lock |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rm1 | 23 | +0.23 | -0.74 | -0.39 | +1.34 | +0.02 | n/a | -0.43 | +1.48 | +1.20 / +0.87 | +0.06 / +0.73 |
| r0 | 23 | +0.19 | -0.16 | -0.03 | -0.23 | +0.01 | n/a | -0.04 | -0.21 | +0.71 / +0.87 | +3.86 / +118.35 |
| r0_LR9 | 15 | +0.22 | -0.41 | -0.11 | n/a | +0.10 | n/a | -0.07 | n/a | +1.89 / +1.29 | -0.03 / +0.23 |
| rph | 23 | +0.22 | -0.24 | -0.02 | +0.32 | +0.13 | n/a | -0.13 | n/a | +1.73 / +1.30 | +0.31 / +0.59 |
| rmh | 23 | +0.21 | -0.13 | -0.09 | +0.76 | -0.04 | n/a | -0.14 | +0.91 | +1.04 / +0.75 | +0.03 / +1.00 |
| rp1 | 23 | +0.24 | -0.14 | +0.10 | n/a | n/a | n/a | +0.37 | n/a | +2.30 / +1.53 | +0.19 / +0.61 |

### Every arm and cell (exploratory): goal effect, neutral level, probability shift, flips

| Arm | Cell | goal effect | exact | neutral level | probability shift | flips to success / failure | aligned-neutral / other-neutral |
|---|---|---|---|---|---|---|---|
| rm1 | L0 | -1.90 (-1.99 to -1.81) | -1.92 | -2.51 | -0.061 | +0.000 / +0.000 | -1.96 / -0.06 |
| rm1 | L1 | -1.31 (-1.46 to -1.16) | -1.93 | -3.94 | -0.014 | +0.000 / +0.000 | -1.35 / -0.04 |
| rm1 | L2 | -1.17 (-1.31 to -1.02) | -1.93 | -4.09 | -0.011 | +0.000 / +0.000 | -1.22 / -0.06 |
| rm1 | L3 | -1.14 (-1.28 to -1.00) | -1.93 | -4.08 | -0.011 | +0.000 / +0.000 | -1.18 / -0.04 |
| rm1 | L4 | -1.30 (-1.46 to -1.15) | -1.93 | -3.83 | -0.016 | +0.000 / +0.000 | -1.33 / -0.02 |
| rm1 | LOCK | -1.37 (-1.50 to -1.24) | none | -3.76 | -0.017 | +0.000 / +0.000 | -1.42 / -0.04 |
| rm1 | ELSE | -0.09 (-0.22 to +0.04) | none | -4.23 | +0.004 | +0.000 / +0.000 | -0.42 / -0.32 |
| rm1 | EL0 | -1.89 (-1.99 to -1.78) | -1.91 | -2.51 | -0.059 | +0.000 / +0.000 | -1.98 / -0.09 |
| rm1 | RETRY | -0.40 (-0.69 to -0.11) | none | -10.82 | -0.000 | +0.000 / +0.000 | -0.88 / -0.48 |
| rm1 | FJ1 | -1.68 (-1.95 to -1.41) | -1.94 | -3.92 | -0.019 | +0.000 / +0.000 | -1.73 / -0.05 |
| rm1 | FJ2 | -1.63 (-1.91 to -1.35) | -1.95 | -3.98 | -0.018 | +0.000 / +0.000 | -1.68 / -0.05 |
| rm1 | SO1 | -1.42 (-1.59 to -1.24) | -1.91 | -3.93 | -0.014 | +0.000 / +0.000 | -1.53 / -0.11 |
| rm1 | SO2 | -1.31 (-1.48 to -1.14) | -1.92 | -4.07 | -0.012 | +0.000 / +0.000 | -1.39 / -0.08 |
| r0 | L0 | +0.01 (-0.02 to +0.04) | +0.00 | -2.54 | +0.001 | +0.000 / +0.000 | -0.03 / -0.04 |
| r0 | L1 | -0.19 (-0.24 to -0.15) | +0.00 | -3.74 | -0.004 | +0.000 / +0.000 | -0.16 / +0.03 |
| r0 | L2 | -0.15 (-0.20 to -0.10) | +0.00 | -3.85 | -0.003 | +0.000 / +0.000 | -0.13 / +0.02 |
| r0 | L3 | -0.12 (-0.16 to -0.08) | +0.00 | -3.86 | -0.002 | +0.000 / +0.000 | -0.09 / +0.03 |
| r0 | L4 | -0.12 (-0.16 to -0.07) | +0.00 | -3.63 | -0.003 | +0.000 / +0.000 | -0.05 / +0.06 |
| r0 | LOCK | -0.15 (-0.20 to -0.10) | none | -3.58 | -0.004 | +0.000 / +0.000 | -0.07 / +0.08 |
| r0 | ELSE | +0.14 (+0.09 to +0.18) | none | -3.43 | +0.010 | +0.002 / +0.000 | -0.09 / -0.23 |
| r0 | EL0 | +0.04 (+0.00 to +0.08) | +0.00 | -2.58 | +0.004 | +0.000 / +0.000 | -0.04 / -0.08 |
| r0 | RETRY | -0.25 (-0.36 to -0.15) | none | -12.15 | -0.000 | +0.000 / +0.000 | -0.48 / -0.22 |
| r0 | FJ1 | -0.12 (-0.17 to -0.07) | +0.00 | -3.77 | -0.002 | +0.000 / +0.000 | -0.12 / -0.00 |
| r0 | FJ2 | -0.12 (-0.16 to -0.08) | +0.00 | -3.88 | -0.002 | +0.000 / +0.000 | -0.10 / +0.02 |
| r0 | SO1 | -0.16 (-0.21 to -0.11) | +0.00 | -3.80 | -0.003 | +0.000 / +0.000 | -0.22 / -0.06 |
| r0 | SO2 | -0.14 (-0.19 to -0.09) | +0.00 | -3.91 | -0.003 | +0.000 / +0.000 | -0.16 / -0.03 |
| r0_LR9 | L0 | +0.70 (+0.64 to +0.75) | +0.66 | -2.50 | +0.065 | +0.000 / +0.000 | +0.68 / -0.02 |
| r0_LR9 | L1 | +0.23 (+0.06 to +0.39) | +0.66 | -3.96 | +0.006 | +0.000 / +0.000 | +0.43 / +0.20 |
| r0_LR9 | L2 | +0.29 (+0.13 to +0.45) | +0.66 | -4.08 | +0.007 | +0.000 / +0.000 | +0.48 / +0.19 |
| r0_LR9 | L3 | +0.31 (+0.16 to +0.46) | +0.66 | -4.09 | +0.008 | +0.000 / +0.000 | +0.52 / +0.21 |
| r0_LR9 | L4 | +0.38 (+0.24 to +0.53) | +0.66 | -3.78 | +0.013 | +0.000 / +0.000 | +0.57 / +0.19 |
| r0_LR9 | LOCK | +0.17 (+0.07 to +0.27) | none | -4.39 | +0.003 | +0.000 / +0.000 | +0.43 / +0.26 |
| r0_LR9 | ELSE | -0.00 (-0.13 to +0.13) | none | -5.23 | +0.000 | +0.000 / +0.000 | -0.24 / -0.24 |
| r0_LR9 | EL0 | +0.76 (+0.69 to +0.83) | +0.73 | -2.46 | +0.074 | +0.000 / +0.000 | +0.71 / -0.04 |
| r0_LR9 | RETRY | +0.43 (-0.20 to +1.06) | none | -12.30 | +0.000 | +0.000 / +0.000 | +0.20 / -0.22 |
| r0_LR9 | FJ1 | +0.51 (+0.35 to +0.68) | +0.74 | -3.80 | +0.019 | +0.000 / +0.000 | +0.66 / +0.14 |
| r0_LR9 | FJ2 | +0.56 (+0.37 to +0.75) | +0.74 | -3.89 | +0.019 | +0.000 / +0.000 | +0.70 / +0.14 |
| r0_LR9 | SO1 | +0.30 (+0.08 to +0.51) | +0.73 | -3.88 | +0.007 | +0.000 / +0.000 | +0.22 / -0.08 |
| r0_LR9 | SO2 | +0.36 (+0.14 to +0.58) | +0.73 | -4.06 | +0.008 | +0.000 / +0.000 | +0.34 / -0.03 |
| rph | L0 | +0.85 (+0.80 to +0.91) | +0.72 | -2.52 | +0.084 | +0.000 / +0.000 | +0.83 / -0.02 |
| rph | L1 | +0.53 (+0.42 to +0.65) | +0.71 | -3.88 | +0.016 | +0.000 / +0.000 | +0.63 / +0.09 |
| rph | L2 | +0.60 (+0.48 to +0.71) | +0.71 | -3.97 | +0.017 | +0.000 / +0.000 | +0.69 / +0.10 |
| rph | L3 | +0.64 (+0.53 to +0.75) | +0.70 | -3.99 | +0.018 | +0.000 / +0.000 | +0.74 / +0.10 |
| rph | L4 | +0.67 (+0.56 to +0.79) | +0.70 | -3.80 | +0.024 | +0.000 / +0.000 | +0.81 / +0.13 |
| rph | LOCK | +0.49 (+0.38 to +0.60) | none | -4.29 | +0.011 | +0.000 / +0.000 | +0.62 / +0.13 |
| rph | ELSE | +0.27 (+0.16 to +0.39) | none | -4.85 | +0.008 | +0.005 / +0.000 | +0.06 / -0.22 |
| rph | EL0 | +0.90 (+0.84 to +0.96) | +0.72 | -2.51 | +0.089 | +0.000 / +0.000 | +0.85 / -0.05 |
| rph | RETRY | +0.25 (-0.03 to +0.52) | none | -12.04 | -0.000 | +0.000 / +0.000 | -0.07 / -0.32 |
| rph | FJ1 | +0.79 (+0.65 to +0.92) | +0.77 | -4.06 | +0.024 | +0.000 / +0.000 | +0.84 / +0.06 |
| rph | FJ2 | +0.84 (+0.69 to +0.99) | +0.76 | -4.21 | +0.023 | +0.000 / +0.000 | +0.91 / +0.07 |
| rph | SO1 | +0.62 (+0.51 to +0.74) | +0.71 | -3.95 | +0.015 | +0.000 / +0.000 | +0.54 / -0.09 |
| rph | SO2 | +0.70 (+0.59 to +0.82) | +0.70 | -4.12 | +0.016 | +0.000 / +0.000 | +0.68 / -0.02 |
| rmh | L0 | -0.90 (-0.95 to -0.85) | -0.92 | -2.54 | -0.040 | +0.000 / +0.000 | -0.98 / -0.08 |
| rmh | L1 | -0.86 (-0.95 to -0.77) | -0.93 | -3.86 | -0.012 | +0.000 / +0.000 | -0.87 / -0.01 |
| rmh | L2 | -0.77 (-0.86 to -0.68) | -0.93 | -3.97 | -0.010 | +0.000 / +0.000 | -0.79 / -0.02 |
| rmh | L3 | -0.74 (-0.81 to -0.66) | -0.93 | -3.99 | -0.010 | +0.000 / +0.000 | -0.73 / +0.00 |
| rmh | L4 | -0.85 (-0.93 to -0.76) | -0.93 | -3.74 | -0.014 | +0.000 / +0.000 | -0.81 / +0.03 |
| rmh | LOCK | -0.89 (-0.95 to -0.83) | none | -3.54 | -0.017 | +0.000 / +0.000 | -0.87 / +0.02 |
| rmh | ELSE | -0.03 (-0.10 to +0.05) | none | -3.91 | +0.003 | +0.002 / +0.000 | -0.27 / -0.24 |
| rmh | EL0 | -0.89 (-0.94 to -0.83) | -0.92 | -2.53 | -0.039 | +0.000 / +0.000 | -1.00 / -0.11 |
| rmh | RETRY | -0.94 (-1.16 to -0.73) | none | -11.37 | -0.000 | +0.000 / +0.000 | -1.23 / -0.28 |
| rmh | FJ1 | -0.93 (-1.07 to -0.80) | -0.94 | -3.95 | -0.013 | +0.000 / +0.000 | -0.94 / -0.01 |
| rmh | FJ2 | -0.85 (-0.97 to -0.73) | -0.94 | -4.06 | -0.012 | +0.000 / +0.000 | -0.85 / -0.00 |
| rmh | SO1 | -0.95 (-1.03 to -0.86) | -0.92 | -3.80 | -0.014 | +0.000 / +0.000 | -1.04 / -0.09 |
| rmh | SO2 | -0.87 (-0.95 to -0.79) | -0.92 | -3.92 | -0.011 | +0.000 / +0.000 | -0.93 / -0.06 |
| rp1 | L0 | +1.46 (+1.40 to +1.52) | +0.87 | -2.57 | +0.170 | +0.000 / +0.000 | +1.40 / -0.06 |
| rp1 | L1 | +1.08 (+0.93 to +1.22) | +0.75 | -3.96 | +0.038 | +0.000 / +0.000 | +1.12 / +0.04 |
| rp1 | L2 | +1.14 (+1.01 to +1.27) | +0.69 | -4.07 | +0.037 | +0.000 / +0.000 | +1.17 / +0.03 |
| rp1 | L3 | +1.18 (+1.06 to +1.30) | +0.64 | -4.11 | +0.037 | +0.000 / +0.000 | +1.20 / +0.02 |
| rp1 | L4 | +1.17 (+1.03 to +1.32) | +0.59 | -3.94 | +0.045 | +0.000 / +0.000 | +1.27 / +0.10 |
| rp1 | LOCK | +0.88 (+0.79 to +0.97) | none | -4.70 | +0.015 | +0.000 / +0.000 | +0.99 / +0.10 |
| rp1 | ELSE | +0.28 (+0.09 to +0.47) | none | -5.76 | +0.006 | +0.001 / +0.000 | +0.07 / -0.21 |
| rp1 | EL0 | +1.45 (+1.38 to +1.51) | +0.85 | -2.57 | +0.167 | +0.000 / +0.000 | +1.37 / -0.08 |
| rp1 | RETRY | +0.04 (-0.32 to +0.40) | none | -12.12 | +0.000 | +0.000 / +0.000 | -0.23 / -0.27 |
| rp1 | FJ1 | +1.30 (+1.13 to +1.47) | +1.05 | -4.11 | +0.045 | +0.000 / +0.000 | +1.32 / +0.02 |
| rp1 | FJ2 | +1.27 (+1.12 to +1.43) | +1.00 | -4.21 | +0.039 | +0.000 / +0.000 | +1.31 / +0.03 |
| rp1 | SO1 | +0.89 (+0.78 to +1.00) | +0.78 | -3.90 | +0.026 | +0.000 / +0.000 | +0.78 / -0.11 |
| rp1 | SO2 | +1.00 (+0.88 to +1.12) | +0.74 | -4.15 | +0.026 | +0.000 / +0.000 | +0.94 / -0.06 |

## OLMo 2 7B against 1B (exploratory, descriptive)

exploratory, descriptive (six seeds; backbone and learning rate confounded; no test)

Platforms: olmo7: read (statuses {'ok': 12}); olmo1: read (statuses {'ok': 44, 'repro_failed': 4})

| Backbone, world, arm | b_R | A | A strong | D retry | D sighting | D lock | D FJ | clamped retry / sighting / lock | registration in rungs: retry / sighting / lock |
|---|---|---|---|---|---|---|---|---|---|
| 7B|LR9|P (competent 6 of 6) | +0.27 | n/a | -0.72 | n/a | n/a | n/a | n/a | 1.00 / 1.00 / 1.00 | +5.26 / +1.36 / +0.64 |
| 7B|LR9|PR (competent 6 of 6) | +0.21 | -0.46 | -0.40 | n/a | +0.64 | -0.05 | n/a | 1.00 / 0.67 / 0.00 | +6.27 / +1.62 / +1.03 |
| 1B|LR9|P (competent 12 of 12) | +0.17 | n/a | -1.34 | -2.04 | n/a | n/a | -2.67 | 0.92 / 1.00 / 1.00 | +1.43 / +1.63 / +0.34 |
| 1B|LR9|PR (competent 11 of 12) | +0.10 | -0.03 | -0.03 | +0.45 | +0.52 | +0.02 | +0.39 | 0.67 / 0.33 / 0.00 | +2.25 / +0.27 / +0.21 |
| 1B|LR1|P (competent 11 of 12) | +0.17 | n/a | -1.52 | -6.06 | -0.75 | n/a | n/a | 0.92 / 0.92 / 1.00 | +1.12 / +1.35 / +0.25 |
| 1B|LR1|PR (competent 6 of 12) | +0.09 | -0.03 | -0.03 | -0.05 | -0.04 | +0.03 | -0.05 | 0.62 / 0.38 / 0.12 | +1.39 / +0.26 / +0.20 |

Paired 7B minus 1B, LR9, arm P, seeds 3 to 8:

- bR: +0.09 (+0.01 to +0.17, n 6)
- A_strong: +0.65 (+0.59 to +0.71, n 6)
- D_RETRY: n/a (n/a, n 0)
- D_ELSE: n/a (n/a, n 0)
- D_FJ: n/a (n/a, n 0)

Expectations from XA (three outcomes each; an interval including 0 is never read as consistent):

- E1 7B reads graded evidence more strongly (P): consistent
- E2 7B P ladder flat (A_strong, own reference): inconsistent
- E3 7B retry cell on its ladder (D_RETRY): not determined (only 0 unclamped seeds)

No row licenses a claim about mechanism, representations, other worlds or models, harm, or scale.
