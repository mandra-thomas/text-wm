# SIcal results: is the natural world model reliably competent? (generated)

**Post hoc, new question on new data.** SIcal was designed on 2026-12-12, after SI2 and SI2c stopped at SI2's competence rule. Across those studies 4 of 12 natural-arm seeds scored below the AUC threshold of 0.90 (0.898, 0.896, 0.889, 0.848). SIcal does not change that rule or re-read those studies. It trains SI2's natural world model on fresh seeds (41 to 46) under three recipes and measures SI2's competence rule, unchanged, on fresh probe files. It never scores a probe or a line from which a dependence on the task line could be computed.

*Competence* (SI2's rule, per run): on the competence probes, the model's KL divergence from the exact answer is at most half of a history-blind baseline's, and the AUC for telling unsettled probes (outcome still open) from settled failures under the line that names no object, uninformative template, is at least 0.90.

Recipes: R0, SI2's natural arm unchanged (learning rate 0.001, 20,000 episodes, 626 steps); RL, learning rate doubled to 0.002 (20,000 episodes, 626 steps); RT, twice the training (40,000 episodes, 1,250 steps; learning rate 0.001).

## Primary verdict (pre-specified): is the twice-trained recipe reliably competent?

**not certified: 2 of 6 usable fresh seeds fail SI2's competence rule on F1 (seed 41: kl, auc, si2_rule; seed 45: kl, auc, si2_rule).**

The rule, fixed before any data: all six fresh seeds competent by SI2's rule on the primary fresh file (F1), with median readout mass at least 0.90; every AUC at least 0.92 (a margin of 0.02) on F1 and on the second fresh file (F2), and at least 0.90 on SI2's own file (S); and the one-sided 90% prediction bound for a new seed's AUC on F1, from a normal model of log(1 - AUC) with its SD floored at 0.30, at least 0.90. What it is meant to guarantee: a fresh seed passes SI2's threshold with probability at least 0.95. 'Reliable' holds under that normal model; six passes in six alone bound that probability below only at 0.68 (90%). 'Not certified' is not evidence that the recipe is bad.

Candidate AUCs on F1: 0.572, 0.965, 0.963, 0.970, 0.573, 0.934; on F2: 0.542, 0.962, 0.966, 0.973, 0.535, 0.928; on S: 0.563, 0.970, 0.966, 0.977, 0.552, 0.940. Prediction bound for a new seed: 0.349 (log-scale SD observed 1.26, used 1.26).

## Every run

| Recipe | Seed | Usable | AUC F1 | AUC F2 | AUC S (SI2's file) | KL ratio F1 | Readout mass F1 | Validation loss | SI2-competent | Note | Problems |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 41 | yes | 0.909 | 0.923 | 0.927 | 0.050 | 0.9996 | 0.0845 | yes |  |  |
| R0 | 42 | yes | 0.843 | 0.856 | 0.846 | 0.057 | 0.9996 | 0.0863 | no (auc, si2_rule) |  |  |
| R0 | 43 | yes | 0.868 | 0.879 | 0.878 | 0.057 | 0.9996 | 0.0852 | no (auc, si2_rule) |  |  |
| R0 | 44 | yes | 0.940 | 0.938 | 0.945 | 0.058 | 0.9997 | 0.0849 | yes |  |  |
| RL | 41 | yes | 0.439 | 0.408 | 0.430 | 0.995 | 0.9997 | 0.0953 | no (kl, auc, si2_rule) |  |  |
| RL | 42 | yes | 0.530 | 0.490 | 0.496 | 0.961 | 0.9997 | 0.1003 | no (kl, auc, si2_rule) |  |  |
| RL | 43 | yes | 0.512 | 0.487 | 0.493 | 0.743 | 0.9994 | 0.0957 | no (kl, auc, si2_rule) |  |  |
| RT | 41 | yes | 0.572 | 0.542 | 0.563 | 0.801 | 0.9997 | 0.0904 | no (kl, auc, si2_rule) |  |  |
| RT | 42 | yes | 0.965 | 0.962 | 0.970 | 0.029 | 0.9998 | 0.0861 | yes |  |  |
| RT | 43 | yes | 0.963 | 0.966 | 0.966 | 0.035 | 0.9998 | 0.0849 | yes |  |  |
| RT | 44 | yes | 0.970 | 0.973 | 0.977 | 0.031 | 0.9998 | 0.0846 | yes |  |  |
| RT | 45 | yes | 0.573 | 0.535 | 0.552 | 0.803 | 0.9995 | 0.0938 | no (kl, auc, si2_rule) |  |  |
| RT | 46 | yes | 0.934 | 0.928 | 0.940 | 0.043 | 0.9998 | 0.0887 | yes |  |  |

Readout mass here is the median over F1's six scored lines on its 1,800 probes; SI2's was the median over every row it scored (all its probe sets). Adapters are kept for the archive; their SHA-256 are in the metrics file. Under SIcal's rule they are never scored on anything but the three competence files.

## Exploratory diagnosis (pre-specified, not part of the verdict)

Seed means with 90% t intervals over seeds. Paired differences pair recipes at the same seed. With three or four pairs only changes of about 0.05 (E1) or 0.07 (E2) can be shown, and E6's interval is about 0.034 wide on each side; 'not determined' is the likeliest reading of all three. Spreads, correlations, the side that moves, the file comparison and the shortfall table are descriptive only.

| Recipe | Seeds | AUC F1 | lowest | at or above 0.90 | AUC F2 | AUC S | gap: u_low minus failures (nats) | failures' log-odds |
|---|---|---|---|---|---|---|---|---|
| R0 | 4 of 4 | 0.890 (0.839 to 0.940) | 0.843 | 2 | 0.899 (0.854 to 0.943) | 0.899 (0.846 to 0.952) | 0.66 (0.12 to 1.21) | -4.90 (-5.44 to -4.35) |
| RL | 3 of 3 | 0.494 (0.413 to 0.575) | 0.439 | 0 | 0.462 (0.384 to 0.540) | 0.473 (0.411 to 0.536) | -0.51 (-0.96 to -0.07) | -1.69 (-1.78 to -1.59) |
| RT | 6 of 6 | 0.830 (0.665 to 0.994) | 0.572 | 4 | 0.818 (0.639 to 0.996) | 0.828 (0.655 to 1.001) | 1.20 (0.09 to 2.30) | -4.80 (-6.39 to -3.20) |

**E1, training length: twice-trained minus SI2's recipe** (seeds 41, 42, 43, 44): AUC on F1 -0.022 (-0.274 to 0.229); reading: not determined. On F2 -0.038 (-0.309 to 0.233); on S -0.030 (-0.296 to 0.236); gap 0.94 (-0.69 to 2.56) nats; failures' log-odds -0.39 (-2.76 to 1.97) (their 90th percentile 0.71 (-2.01 to 3.44)); u_low log-odds 0.54 (-0.21 to 1.30).

**E2, learning rate: 0.002 minus 0.001** (seeds 41, 42, 43): AUC on F1 -0.379 (-0.516 to -0.243); reading: lowers the AUC. On F2 -0.424 (-0.558 to -0.291); on S -0.410 (-0.539 to -0.281); gap -0.96 (-1.71 to -0.22) nats; failures' log-odds 3.00 (2.56 to 3.44) (their 90th percentile 4.28 (3.89 to 4.68)); u_low log-odds 2.03 (1.59 to 2.48).

**E4, probe files.** F2 minus F1 per run -0.010 (-0.020 to -0.000); SI2's file minus F1 -0.003 (-0.010 to 0.005). Single-file SD 0.014 against pooled between-seed SD 0.145 (ratio 0.10): probe-file variation is small next to seed variation (ratio below 0.5) (descriptive; point estimates). Sampling SE of one AUC from the probe counts alone (Hanley and McNeil): 0.011; stratified bootstrap SD of one run's F1 AUC, mean over runs: 0.007. The files share some histories, so both understate file-to-file variation.

**E5, where the shortfall sits** (share of 1 - AUC on F1, mean over seeds; u_low is expected to hold most of it for any model). Shares are seed means; seed intervals for u_low and retry are listed below the table. Consistency: mean correlation over seed pairs of the failures' log-odds, probe by probe, within failure kind.

| Recipe | u_low | from u_low probes with exact p below 0.01 (share of the total) | u_mid | u_high | retry | carried | elsewhere | failures' 90th percentile log-odds | consistency | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 0.89 | 0.07 | 0.10 | 0.01 | 0.47 | 0.26 | 0.27 | -3.81 (-4.09 to -3.52) | 0.67 | u_low holds 89% of the shortfall (7% from u_low probes whose exact probability is below 0.01); retry failures hold less than half; where the shortfall sits, cause not identified |
| RL | 0.41 | 0.04 | 0.41 | 0.18 | 0.26 | 0.25 | 0.50 | 0.57 (0.50 to 0.64) | 0.74 | u_low holds 41% of the shortfall (4% from u_low probes whose exact probability is below 0.01); retry failures hold less than half; where the shortfall sits, cause not identified |
| RT | 0.73 | 0.06 | 0.21 | 0.06 | 0.62 | 0.12 | 0.26 | -2.66 (-4.52 to -0.79) | 0.23 | u_low holds 73% of the shortfall (6% from u_low probes whose exact probability is below 0.01); retry failures hold at least half (out of proportion to their third of the failures); where the shortfall sits, cause not identified |

- R0: u_low share 0.89 (0.85 to 0.92); retry share 0.47 (0.28 to 0.66); seeds without any shortfall 0
- RL: u_low share 0.41 (0.35 to 0.47); retry share 0.26 (0.24 to 0.28); seeds without any shortfall 0
- RT: u_low share 0.73 (0.52 to 0.94); retry share 0.62 (0.39 to 0.84); seeds without any shortfall 0

**E6, linkage to the six published AUCs of SI2's own recipe** (SI2's file; SI2's three seeds and SI2c's level L2): R0 mean 0.899 against 0.922; difference -0.023 (-0.076 to 0.029); not determined.

**E7, correlations over runs** (n = 13): AUC against gap 0.88; against failures' log-odds -0.98; the same seed under SI2's recipe and the twice-trained one -0.29; under SI2's recipe and the doubled learning rate -0.98. Odd seeds (prompt letter A) 0.691 (0.533 to 0.848) against even seeds (letter B) 0.864 (0.724 to 1.003). All descriptive; the AUC-gap correlation is largely mechanical.

## What this cannot show

- Nothing about dependence on the task line, selectivity or any intervention: no such quantity is computed.
- One backbone (OLMo-2 1B), one house, one logging mixture (SI2's). Reliability at another mixture is not shown.
- The twice-trained recipe also sees twice the episodes, and twice the episodes under the neutral U line; training length, data amount and support for the scored line are not separated.
- SI2's template-code check and the existence of dependence are not certified (neither is computed here).
- The diagnostic arms have three or four seeds; their intervals are wide.

Probe-file check at report time: pass: probe files match the frozen expectation.
