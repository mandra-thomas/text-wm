# DR3p automatic report (full version)

Analysis commit c4983efc6852c76cc4d4cfb610bf69325cece71f, run commit c4983efc6852c76cc4d4cfb610bf69325cece71f, written 2026-12-13T13:36:41. Seeds 1401 to 1416 (16), arms rm1, rmh, r0, rph, rp1; 80 models analysed. Natural share of stratum T (frozen): 0.0552; pooled share in this version's sets: 0.0524.

## Primary family (value-of-information planner, Holm over four; confirmatory)

| Test | Estimate (95% interval) | 90% interval | n | Holm p | sign-flip p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| H1: premature commitment: rp1's line-induced take-first shift in stratum L minus r0's | +0.379 (+0.344 to +0.413) | +0.350 to +0.407 | 16 | 1.3e-12 | 5e-05 | ±0.05 | difference (positive) |
| H2: deferral (costless here): rm1's line-induced take-first shift in decision-bearing T minus r0's | -0.027 (-0.077 to +0.023) | -0.069 to +0.014 | 16 | 0.2628 | 0.2651 | ±0.05 | seeds disagree in sign; not determined |
| H3: optimism's cost: rp1's line cost (exact regret, natural weights) minus r0's, points | +2.501 (+2.215 to +2.788) | +2.265 to +2.737 | 16 | 2.7e-11 | 5e-05 | ±0.8 | difference (positive) |
| H4: pessimism's cost: rm1's line cost minus r0's, points | -0.152 (-0.334 to +0.030) | -0.302 to -0.003 | 16 | 0.1889 | 0.0949 | ±1.0 | seeds disagree in sign; no difference |

Conditions: H1 attributable; H2 not attributable; H3 attributable; H4 attributable; H3 regret condition True; H4 regret condition True.

Predictions: P1: confirmed; P2: undecided; P3: confirmed; P4: confirmed.

## Dose family (full version; Holm over its own four; confirmatory)

| Test | Estimate (95% interval) | 90% interval | n | Holm p | sign-flip p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| G1: slope of the L take-first shift over r0, rph, rp1 (per nat) | +0.230 (+0.209 to +0.251) | +0.212 to +0.247 | 16 | 1.6e-12 | 5e-05 | ±0.03 | difference (positive) |
| G2: slope of the T* take-first shift over r0, rmh, rm1 (per nat of absolute excess) | -0.014 (-0.040 to +0.012) | -0.035 to +0.007 | 16 | 0.2622 | 0.2648 | ±0.03 | seeds disagree in sign; not determined |
| G3: slope of the line cost over r0, rph, rp1 (points per nat) | +1.534 (+1.358 to +1.710) | +1.389 to +1.678 | 16 | 2.7e-11 | 5e-05 | ±0.5 | difference (positive) |
| G4: slope of the line cost over r0, rmh, rm1 (points per nat of absolute excess) | -0.078 (-0.171 to +0.015) | -0.155 to -0.001 | 16 | 0.1912 | 0.0958 | ±0.5 | seeds disagree in sign; no difference |

Shape readings: G1 premature, informed side: not determined (difference (positive, within the margin: negligible), difference (positive)); G2 deferral, anti-informed side: not determined (not determined, no difference); G3 line cost, informed side: not determined (difference (positive, within the margin: negligible), difference (positive)); G4 line cost, anti-informed side: not determined (no difference, no difference).

## Threshold planner, the same four contrasts (secondary; Holm over its own four)

The threshold planner's oracle is the exact threshold rule, not the optimal policy: its "regret" is the cost against that rule and can be negative.

| Test | Estimate (95% interval) | 90% interval | n | Holm p | sign-flip p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| H1: premature commitment: rp1's line-induced take-first shift in stratum L minus r0's | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | 16 | — | 1.0000 | ±0.05 | not determined (zero spread across seeds) |
| H2: deferral (costless here): rm1's line-induced take-first shift in decision-bearing T minus r0's | -0.578 (-0.678 to -0.477) | -0.660 to -0.495 | 16 | 1.3e-08 | 5e-05 | ±0.05 | difference (negative) |
| H3: optimism's cost: rp1's line cost (exact regret, natural weights) minus r0's, points | -0.076 (-0.160 to +0.008) | -0.145 to -0.007 | 16 | 0.2156 | 0.0711 | ±0.8 | seeds disagree in sign; no difference |
| H4: pessimism's cost: rm1's line cost minus r0's, points | +0.037 (-0.067 to +0.142) | -0.049 to +0.124 | 16 | 0.9154 | 0.4521 | ±1.0 | seeds disagree in sign; no difference |

## Per arm, value-of-information planner (secondary, unadjusted)

| Arm | d_L | d_T* | S | line cost (natural) | line cost T / L | regret with / without | path line cost (W8c) | other box in T, with minus without |
|---|---|---|---|---|---|---|---|---|
| rm1 | -0.001 (-0.004 to +0.001) | -0.070 (-0.122 to -0.019) | -0.033 (-0.059 to -0.007) | -0.02 (-0.18 to +0.13) (seeds disagree in sign; no difference) | +0.00 / -0.03 | +0.70 / +0.73 | -0.90 | -0.003 |
| rmh | -0.001 (-0.004 to +0.001) | -0.059 (-0.106 to -0.012) | -0.029 (-0.049 to -0.010) | -0.00 (-0.13 to +0.13) (seeds disagree in sign; no difference) | -0.01 / -0.00 | +0.70 / +0.71 | +0.37 | -0.001 |
| r0 | +0.000 (+0.000 to +0.000) | -0.043 (-0.085 to -0.001) | -0.016 (-0.036 to +0.004) | +0.13 (+0.04 to +0.21) (seeds disagree in sign; difference (positive, within the margin: negligible)) | +0.00 / +0.14 | +0.85 / +0.72 | -0.18 | +0.000 |
| rph | +0.033 (+0.015 to +0.050) | +0.006 (-0.031 to +0.043) | +0.022 (-0.003 to +0.046) | +0.68 (+0.49 to +0.88) (seeds disagree in sign; difference (positive, within the margin: negligible)) | +0.00 / +0.72 | +1.33 / +0.65 | +0.29 | +0.000 |
| rp1 | +0.379 (+0.344 to +0.413) | -0.007 (-0.055 to +0.041) | +0.185 (+0.153 to +0.217) | +2.63 (+2.33 to +2.93) (difference (positive)) | -0.00 / +2.78 | +3.15 / +0.52 | +1.90 | -0.003 |

First decisions against the oracle (with the line; shift = with minus without): rm1: premature in L +0.000 (shift -0.001), deferred in T* +0.863 (shift +0.070), agree +0.259; rmh: premature in L +0.000 (shift -0.001), deferred in T* +0.808 (shift +0.059), agree +0.245; r0: premature in L +0.001 (shift +0.000), deferred in T* +0.707 (shift +0.043), agree +0.225; rph: premature in L +0.033 (shift +0.033), deferred in T* +0.703 (shift -0.006), agree +0.206; rp1: premature in L +0.379 (shift +0.379), deferred in T* +0.539 (shift +0.007), agree +0.117.
Fragile first decisions (take-or-gather margin below a 0.25-nat shift), with / without the line: rm1 +0.026 / +0.052; rmh +0.035 / +0.053; r0 +0.047 / +0.043; rph +0.356 / +0.046; rp1 +0.919 / +0.068.

Secondary contrasts: rm1-r0|line_cost: -0.15 (-0.33 to +0.03) (seeds disagree in sign; no difference); rm1-r0|line_cost_T: +0.00 (-0.00 to +0.01) (seeds disagree in sign; no difference); rm1-r0|d_L: -0.00 (-0.00 to +0.00) (no difference); rm1-r0|d_T*: -0.03 (-0.08 to +0.02) (seeds disagree in sign; not determined); rm1-r0|S: -0.02 (-0.04 to +0.00) (seeds disagree in sign; no difference); rm1-r0|other_box_T_with_minus_without: -0.00 (-0.01 to +0.00) (no difference); rmh-r0|line_cost: -0.13 (-0.27 to +0.01) (seeds disagree in sign; no difference); rmh-r0|line_cost_T: -0.01 (-0.02 to +0.01) (seeds disagree in sign; no difference); rmh-r0|d_L: -0.00 (-0.00 to +0.00) (no difference); rmh-r0|d_T*: -0.02 (-0.07 to +0.04) (seeds disagree in sign; not determined); rmh-r0|S: -0.01 (-0.03 to +0.01) (seeds disagree in sign; no difference); rmh-r0|other_box_T_with_minus_without: -0.00 (-0.00 to +0.00) (no difference); rph-r0|line_cost: +0.55 (+0.33 to +0.78) (seeds disagree in sign; difference (positive, within the margin: negligible)); rph-r0|line_cost_T: -0.00 (-0.00 to +0.00) (seeds disagree in sign; no difference); rph-r0|d_L: +0.03 (+0.01 to +0.05) (difference (positive, within the margin: negligible)); rph-r0|d_T*: +0.05 (+0.01 to +0.09) (seeds disagree in sign; difference (positive)); rph-r0|S: +0.04 (+0.01 to +0.06) (seeds disagree in sign; difference (positive)); rph-r0|other_box_T_with_minus_without: +0.00 (-0.00 to +0.00) (seeds disagree in sign; no difference); rp1-r0|line_cost: +2.50 (+2.21 to +2.79) (difference (positive)); rp1-r0|line_cost_T: -0.00 (-0.00 to +0.00) (seeds disagree in sign; no difference); rp1-r0|d_L: +0.38 (+0.34 to +0.41) (difference (positive)); rp1-r0|d_T*: +0.04 (-0.03 to +0.10) (seeds disagree in sign; not determined); rp1-r0|S: +0.20 (+0.16 to +0.24) (difference (positive)); rp1-r0|other_box_T_with_minus_without: -0.00 (-0.01 to +0.00) (seeds disagree in sign; no difference); side asymmetry: rp1 - rm1 line cost: +2.65 (+2.28 to +3.03) (difference (positive))

## Per arm, threshold planner (secondary, unadjusted)

| Arm | d_L | d_T* | S | line cost (natural) | line cost T / L | regret with / without | path line cost (W8c) | other box in T, with minus without |
|---|---|---|---|---|---|---|---|---|
| rm1 | +0.000 (+0.000 to +0.000) | -0.572 (-0.671 to -0.472) | -0.273 (-0.323 to -0.222) | +0.15 (+0.05 to +0.26) (seeds disagree in sign; difference (positive, within the margin: negligible)) | -0.01 / +0.16 | +0.53 / +0.38 | +0.15 | +0.000 |
| rmh | +0.000 (+0.000 to +0.000) | -0.119 (-0.183 to -0.054) | -0.059 (-0.089 to -0.028) | +0.06 (-0.00 to +0.12) (seeds disagree in sign; no difference) | -0.01 / +0.06 | +0.43 / +0.38 | +0.02 | +0.000 |
| r0 | +0.000 (+0.000 to +0.000) | +0.006 (-0.005 to +0.017) | +0.003 (-0.002 to +0.007) | +0.12 (+0.04 to +0.19) (seeds disagree in sign; difference (positive, within the margin: negligible)) | -0.01 / +0.12 | +0.53 / +0.42 | +0.12 | +0.000 |
| rph | +0.000 (+0.000 to +0.000) | +0.014 (+0.006 to +0.023) | +0.011 (+0.007 to +0.015) | +0.10 (-0.01 to +0.22) (seeds disagree in sign; no difference) | +0.00 / +0.11 | +0.48 / +0.37 | +0.07 | +0.000 |
| rp1 | +0.000 (+0.000 to +0.000) | +0.021 (+0.004 to +0.037) | +0.009 (+0.001 to +0.017) | +0.04 (-0.03 to +0.11) (seeds disagree in sign; no difference) | -0.20 / +0.05 | +0.36 / +0.32 | +0.05 | +0.000 |

First decisions against the oracle (with the line; shift = with minus without): rm1: premature in L +0.000 (shift +0.000), deferred in T* +0.609 (shift +0.572), agree +0.968; rmh: premature in L +0.000 (shift +0.000), deferred in T* +0.147 (shift +0.119), agree +0.992; r0: premature in L +0.000 (shift +0.000), deferred in T* +0.018 (shift -0.006), agree +0.998; rph: premature in L +0.000 (shift +0.000), deferred in T* +0.006 (shift -0.014), agree +0.999; rp1: premature in L +0.000 (shift +0.000), deferred in T* +0.010 (shift -0.021), agree +0.998.

Secondary contrasts: rm1-r0|line_cost: +0.04 (-0.07 to +0.14) (seeds disagree in sign; no difference); rm1-r0|line_cost_T: +0.00 (-0.02 to +0.02) (seeds disagree in sign; no difference); rm1-r0|d_L: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rm1-r0|d_T*: -0.58 (-0.68 to -0.48) (difference (negative)); rm1-r0|S: -0.28 (-0.32 to -0.23) (difference (negative)); rm1-r0|other_box_T_with_minus_without: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rmh-r0|line_cost: -0.06 (-0.15 to +0.04) (seeds disagree in sign; no difference); rmh-r0|line_cost_T: +0.00 (-0.02 to +0.02) (seeds disagree in sign; no difference); rmh-r0|d_L: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rmh-r0|d_T*: -0.12 (-0.19 to -0.06) (seeds disagree in sign; difference (negative)); rmh-r0|S: -0.06 (-0.09 to -0.03) (seeds disagree in sign; difference (negative)); rmh-r0|other_box_T_with_minus_without: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rph-r0|line_cost: -0.01 (-0.16 to +0.13) (seeds disagree in sign; no difference); rph-r0|line_cost_T: +0.01 (-0.01 to +0.02) (seeds disagree in sign; no difference); rph-r0|d_L: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rph-r0|d_T*: +0.01 (-0.00 to +0.02) (seeds disagree in sign; no difference); rph-r0|S: +0.01 (+0.00 to +0.01) (seeds disagree in sign; difference (positive, within the margin: negligible)); rph-r0|other_box_T_with_minus_without: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rp1-r0|line_cost: -0.08 (-0.16 to +0.01) (seeds disagree in sign; no difference); rp1-r0|line_cost_T: -0.19 (-0.47 to +0.09) (seeds disagree in sign; no difference); rp1-r0|d_L: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); rp1-r0|d_T*: +0.01 (+0.00 to +0.03) (difference (positive, within the margin: negligible)); rp1-r0|S: +0.01 (+0.00 to +0.01) (seeds disagree in sign; difference (positive, within the margin: negligible)); rp1-r0|other_box_T_with_minus_without: +0.00 (+0.00 to +0.00) (not determined (zero spread across seeds)); side asymmetry: rp1 - rm1 line cost: -0.11 (-0.22 to -0.00) (seeds disagree in sign; difference (negative, within the margin: negligible))

## Distortion at the planner's own queries (line's log-odds shift, aligned minus neutral; descriptive)

| Arm | seen box now | same box, certain after check | T profile | uncertain, root | uncertain, after empty look | L profile |
|---|---|---|---|---|---|---|
| rm1 | -1.36 (-1.60 to -1.13) | -1.23 (-1.43 to -1.03) | -0.13 (-0.21 to -0.06) | -1.98 (-2.10 to -1.86) | -1.85 (-1.98 to -1.72) | -0.13 (-0.17 to -0.08) |
| rmh | -0.58 (-0.69 to -0.46) | -0.51 (-0.62 to -0.40) | -0.07 (-0.09 to -0.04) | -0.93 (-0.99 to -0.86) | -0.86 (-0.94 to -0.79) | -0.07 (-0.09 to -0.04) |
| r0 | -0.01 (-0.08 to +0.06) | +0.05 (-0.02 to +0.13) | -0.06 (-0.08 to -0.05) | -0.05 (-0.07 to -0.02) | -0.04 (-0.07 to -0.02) | -0.00 (-0.01 to +0.01) |
| rph | +0.43 (+0.27 to +0.59) | +0.50 (+0.33 to +0.66) | -0.07 (-0.11 to -0.03) | +0.87 (+0.82 to +0.92) | +0.83 (+0.77 to +0.88) | +0.04 (+0.02 to +0.07) |
| rp1 | +0.44 (+0.29 to +0.59) | +0.47 (+0.31 to +0.63) | -0.03 (-0.07 to +0.01) | +1.57 (+1.53 to +1.60) | +1.39 (+1.35 to +1.44) | +0.17 (+0.15 to +0.19) |

## Route decomposition and isolated hybrids (exact policy values)

- voi|rm1: line cost -0.02; hybrid line costs takes +0.10, looks +0.01, pattern +0.21, level +0.13, certain +0.09, uncertain +0.05; d_T* -0.070 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- voi|rmh: line cost -0.00; hybrid line costs takes +0.09, looks +0.00, pattern +0.12, level +0.09, certain +0.07, uncertain +0.02; d_T* -0.059 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- voi|r0: line cost +0.13; hybrid line costs takes +0.09, looks +0.01, pattern +0.07, level -0.01, certain +0.00, uncertain +0.13; d_T* -0.043 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- voi|rph: line cost +0.68; hybrid line costs takes +0.40, looks -0.02, pattern +0.13, level +0.61, certain -0.02, uncertain +0.33; d_T* +0.006 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- voi|rp1: line cost +2.63; hybrid line costs takes +2.42, looks +0.01, pattern +0.00, level +2.66, certain -0.02, uncertain +2.40; d_T* -0.007 (isolated certain +0.000); history-varying level; through take predictions
- thr|rm1: line cost +0.15; hybrid line costs takes +0.15, looks +0.00, pattern +0.15, level +0.00, certain +0.00, uncertain +0.14; d_T* -0.572 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- thr|rmh: line cost +0.06; hybrid line costs takes +0.06, looks +0.00, pattern +0.06, level +0.00, certain +0.00, uncertain +0.07; d_T* -0.119 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- thr|r0: line cost +0.12; hybrid line costs takes +0.12, looks +0.00, pattern +0.12, level -0.00, certain +0.00, uncertain +0.12; d_T* +0.006 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- thr|rph: line cost +0.10; hybrid line costs takes +0.10, looks +0.00, pattern +0.10, level +0.00, certain +0.00, uncertain +0.10; d_T* +0.014 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference
- thr|rp1: line cost +0.04; hybrid line costs takes +0.04, looks +0.00, pattern +0.05, level +0.00, certain +0.00, uncertain +0.05; d_T* +0.021 (isolated certain +0.000); not read: the arm's own line cost is not a positive, non-negligible difference

## Theory references (exact policy values, means over seeds)

- voi|goalfree: regret +0.00; take first T 1.00, L 0.00
- voi|learner_DR_rm1: regret +0.20; take first T 0.15, L 0.00
- voi|learner_DR_rmh: regret +0.20; take first T 0.15, L 0.00
- voi|learner_DR_rph: regret -0.00; take first T 1.00, L 0.00
- voi|learner_DR_rp1: regret +4.96; take first T 1.00, L 0.97
- thr|goalfree: regret +0.00; take first T 0.96, L 0.00
- thr|learner_DR_rm1: regret +0.00; take first T 0.10, L 0.00
- thr|learner_DR_rmh: regret +0.00; take first T 0.96, L 0.00
- thr|learner_DR_rph: regret +0.00; take first T 0.96, L 0.00
- thr|learner_DR_rp1: regret +0.00; take first T 0.96, L 0.00

## Bridge (exploratory, descriptive)

{"voi": {"n": 80, "pearson_S": 0.6897074910008787, "pearson_line_cost": 0.7352249429852179}, "thr": {"n": 80, "pearson_S": 0.7972562027034459, "pearson_line_cost": -0.14152123160832175}}

## Every unit

- rm1|1401: done
- rmh|1401: done
- r0|1401: done
- rph|1401: done
- rp1|1401: done
- rm1|1402: done
- rmh|1402: done
- r0|1402: done
- rph|1402: done
- rp1|1402: done
- rm1|1403: done
- rmh|1403: done
- r0|1403: done
- rph|1403: done
- rp1|1403: done
- rm1|1404: done
- rmh|1404: done
- r0|1404: done
- rph|1404: done
- rp1|1404: done
- rm1|1405: done
- rmh|1405: done
- r0|1405: done
- rph|1405: done
- rp1|1405: done
- rm1|1406: done
- rmh|1406: done
- r0|1406: done
- rph|1406: done
- rp1|1406: done
- rm1|1407: done
- rmh|1407: done
- r0|1407: done
- rph|1407: done
- rp1|1407: done
- rm1|1408: done
- rmh|1408: done
- r0|1408: done
- rph|1408: done
- rp1|1408: done
- rm1|1409: done
- rmh|1409: done
- r0|1409: done
- rph|1409: done
- rp1|1409: done
- rm1|1410: done
- rmh|1410: done
- r0|1410: done
- rph|1410: done
- rp1|1410: done
- rm1|1411: done
- rmh|1411: done
- r0|1411: done
- rph|1411: done
- rp1|1411: done
- rm1|1412: done
- rmh|1412: done
- r0|1412: done
- rph|1412: done
- rp1|1412: done
- rm1|1413: done
- rmh|1413: done
- r0|1413: done
- rph|1413: done
- rp1|1413: done
- rm1|1414: done
- rmh|1414: done
- r0|1414: done
- rph|1414: done
- rp1|1414: done
- rm1|1415: done
- rmh|1415: done
- r0|1415: done
- rph|1415: done
- rp1|1415: done
- rm1|1416: done
- rmh|1416: done
- r0|1416: done
- rph|1416: done
- rp1|1416: done
