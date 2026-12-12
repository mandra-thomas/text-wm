# DK automatic report: within-example dissociation and timing (post hoc, exploratory)

Generated 2026-12-12T07:20:09 at commit f0271ba56d9b49dda2e491c573c51abc338d92f2. Plan: notes/research/DK_plan.md. **Every number is exploratory; no test here is confirmatory.** Seed is the unit; intervals are 95% t intervals over seeds unless marked (bootstrap intervals printed beside). Shares are of settled probes as built unless marked distinct. No multiplicity correction is made across arms, types, worlds or sources.

## Inputs

- B2 probes: 39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847
- B2 runs read: 108
- B2 backbone scores LR1: 8551be74aa78fc875e081e99a30e1c90891468b58b0ef815c1d60884900f7a7f
- B2 backbone scores LR9: 2d5bd54a3b69fa9b7d967125aefc7d195751425870847d0e9baa5bcffdde6246
- W6 items: 8f2c3d18e8ae1c8b6c5996aeac0abebb3d3a821312033c0a64b93628c6131e88
- W6 curves: 32525a959c4a9d094d4b54d90dca544d60fe361e1a9643355fcde0c4e861c1cd
- W6 provenance: {'w6src_commit': '73a6288e01ffcd948cad937e39fd29d6207acd7f', 'probes_sha': 'b8f77caca5898b9a073e47949fd9cac9bd0fc80cfe149b0118908e132209ea1d', 'probes_sha_matches_W6': True, 'config_probes_sha_matches': True, 'total_steps': 2000, 'start_LR1_max_abs_diff': 0.025500000000000078, 'start_LR1_rows_compared': 216000}
- W2 curves: 4f0edeeffb88442a5cc43ca322c7e8ca142e52d73e0fef8557c7ffec02c791e7
- T0 metrics: 1c8da0d0ea02b2436edd34be35aa9861dcd905d89d5d419be9b37e8e310a5b48
- B2 score files hashed: 216 (SHA-256 per file in DK_metrics.json)

Nothing missing.

## Part 1, B2: share of dissociated settled probes (exploratory)

Mean of the two worlds over seeds (95% t interval).

| Type | P | PR | S | Q | PRm |
|---|---|---|---|---|---|
| retry | +0.237 (+0.153 to +0.322) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.001 (-0.001 to +0.002) |
| locked | +0.046 (+0.020 to +0.071) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| carried | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| elsewhere | +0.000 (-0.000 to +0.001) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

Per world (LR1 / LR9 means):

| Type | P | PR | S | Q | PRm |
|---|---|---|---|---|---|
| retry | +0.230 / +0.244 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.001 |
| locked | +0.059 / +0.032 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| carried | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| elsewhere | +0.000 / +0.001 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |

### Arm differences in the share (B2)

| Type | Contrast | Mean of worlds (95% t) | bootstrap 95% | LR1 | LR9 | distinct items | competent seeds (n) |
|---|---|---|---|---|---|---|---|
| retry | P-PR | +0.237 (+0.153 to +0.322) | +0.164 to +0.309 | +0.230 | +0.244 | +0.226 | +0.258 (6) |
| retry | P-S | +0.237 (+0.153 to +0.322) | +0.164 to +0.309 | +0.230 | +0.244 | +0.226 | +0.235 (11) |
| retry | P-Q | +0.237 (+0.153 to +0.322) | +0.164 to +0.309 | +0.230 | +0.244 | +0.226 | +0.220 (6) |
| retry | S-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (6) |
| retry | Q-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (3) |
| retry | P-PRm | +0.176 (+0.041 to +0.310) | +0.084 to +0.268 | +0.133 | +0.218 | +0.169 | +0.224 (3) |
| retry | PRm-PR | +0.001 (-0.001 to +0.002) | +0.000 to +0.002 | +0.000 | +0.001 | +0.001 | +0.000 (2) |
| locked | P-PR | +0.046 (+0.020 to +0.071) | +0.025 to +0.068 | +0.059 | +0.032 | +0.050 | +0.059 (6) |
| locked | P-S | +0.046 (+0.020 to +0.071) | +0.025 to +0.068 | +0.059 | +0.032 | +0.050 | +0.050 (11) |
| locked | P-Q | +0.046 (+0.020 to +0.071) | +0.025 to +0.068 | +0.059 | +0.032 | +0.050 | +0.059 (6) |
| locked | S-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (6) |
| locked | Q-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (3) |
| locked | P-PRm | +0.049 (+0.002 to +0.096) | +0.019 to +0.085 | +0.063 | +0.034 | +0.054 | +0.043 (3) |
| locked | PRm-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (2) |
| carried | P-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (6) |
| carried | P-S | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (11) |
| carried | P-Q | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (6) |
| carried | S-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (6) |
| carried | Q-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (3) |
| carried | P-PRm | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (3) |
| carried | PRm-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (2) |
| elsewhere | P-PR | +0.000 (-0.000 to +0.001) | +0.000 to +0.001 | +0.000 | +0.001 | +0.000 | +0.001 (6) |
| elsewhere | P-S | +0.000 (-0.000 to +0.001) | +0.000 to +0.001 | +0.000 | +0.001 | +0.000 | +0.000 (11) |
| elsewhere | P-Q | +0.000 (-0.000 to +0.001) | +0.000 to +0.001 | +0.000 | +0.001 | +0.000 | +0.001 (6) |
| elsewhere | S-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (6) |
| elsewhere | Q-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (3) |
| elsewhere | P-PRm | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (3) |
| elsewhere | PRm-PR | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | +0.000 (2) |

### Joint classes (B2)

A dissociated; B registered and goal-dependent, not flipped; C registered, no goal effect; D not registered, goal-dependent; E neither. Mean of worlds, then LR1 / LR9.

| Type | Arm | A | B | C | D | E | D minus A (95% t) |
|---|---|---|---|---|---|---|---|
| retry | P | +0.237 (+0.230 / +0.244) | +0.379 (+0.343 / +0.415) | +0.137 (+0.174 / +0.101) | +0.188 (+0.174 / +0.202) | +0.058 (+0.079 / +0.038) | -0.049 (-0.134 to +0.036) |
| retry | PR | +0.000 (+0.000 / +0.000) | +0.165 (+0.032 / +0.298) | +0.510 (+0.548 / +0.472) | +0.048 (+0.002 / +0.094) | +0.276 (+0.418 / +0.135) | +0.048 (-0.010 to +0.107) |
| retry | S | +0.000 (+0.000 / +0.000) | +0.276 (+0.095 / +0.457) | +0.628 (+0.798 / +0.458) | +0.035 (+0.009 / +0.061) | +0.061 (+0.098 / +0.023) | +0.035 (+0.024 to +0.046) |
| retry | Q | +0.000 (+0.000 / +0.000) | +0.082 (+0.055 / +0.108) | +0.175 (+0.263 / +0.087) | +0.252 (+0.009 / +0.494) | +0.492 (+0.673 / +0.311) | +0.252 (+0.153 to +0.351) |
| retry | PRm | +0.001 (+0.000 / +0.001) | +0.238 (+0.001 / +0.474) | +0.257 (+0.406 / +0.109) | +0.080 (+0.008 / +0.152) | +0.424 (+0.586 / +0.263) | +0.079 (+0.027 to +0.132) |
| locked | P | +0.046 (+0.059 / +0.032) | +0.026 (+0.034 / +0.019) | +0.006 (+0.008 / +0.004) | +0.832 (+0.779 / +0.884) | +0.090 (+0.120 / +0.061) | +0.786 (+0.722 to +0.850) |
| locked | PR | +0.000 (+0.000 / +0.000) | +0.002 (+0.001 / +0.003) | +0.003 (+0.001 / +0.004) | +0.436 (+0.014 / +0.858) | +0.559 (+0.984 / +0.134) | +0.436 (+0.394 to +0.478) |
| locked | S | +0.000 (+0.000 / +0.000) | +0.113 (+0.012 / +0.215) | +0.078 (+0.147 / +0.009) | +0.410 (+0.072 / +0.748) | +0.399 (+0.769 / +0.028) | +0.410 (+0.356 to +0.463) |
| locked | Q | +0.000 (+0.000 / +0.000) | +0.002 (+0.000 / +0.004) | +0.004 (+0.007 / +0.001) | +0.406 (+0.019 / +0.793) | +0.589 (+0.974 / +0.203) | +0.406 (+0.339 to +0.472) |
| locked | PRm | +0.000 (+0.000 / +0.000) | +0.003 (+0.000 / +0.006) | +0.000 (+0.000 / +0.000) | +0.438 (+0.014 / +0.861) | +0.559 (+0.986 / +0.133) | +0.438 (+0.314 to +0.562) |
| carried | P | +0.000 (+0.000 / +0.000) | +0.027 (+0.049 / +0.004) | +0.934 (+0.908 / +0.960) | +0.000 (+0.001 / +0.000) | +0.039 (+0.042 / +0.036) | +0.000 (-0.000 to +0.001) |
| carried | PR | +0.000 (+0.000 / +0.000) | +0.025 (+0.002 / +0.049) | +0.552 (+0.269 / +0.835) | +0.018 (+0.002 / +0.034) | +0.404 (+0.727 / +0.082) | +0.018 (+0.006 to +0.031) |
| carried | S | +0.000 (+0.000 / +0.000) | +0.143 (+0.053 / +0.233) | +0.793 (+0.841 / +0.744) | +0.011 (+0.011 / +0.012) | +0.053 (+0.096 / +0.011) | +0.011 (+0.005 to +0.018) |
| carried | Q | +0.000 (+0.000 / +0.000) | +0.016 (+0.006 / +0.026) | +0.956 (+0.938 / +0.973) | +0.000 (+0.001 / +0.000) | +0.028 (+0.055 / +0.002) | +0.000 (-0.000 to +0.001) |
| carried | PRm | +0.000 (+0.000 / +0.000) | +0.024 (+0.003 / +0.044) | +0.551 (+0.287 / +0.814) | +0.013 (+0.000 / +0.027) | +0.412 (+0.710 / +0.114) | +0.013 (+0.000 to +0.027) |
| elsewhere | P | +0.000 (+0.000 / +0.001) | +0.506 (+0.534 / +0.478) | +0.229 (+0.148 / +0.309) | +0.201 (+0.247 / +0.156) | +0.064 (+0.071 / +0.057) | +0.201 (+0.119 to +0.283) |
| elsewhere | PR | +0.000 (+0.000 / +0.000) | +0.002 (+0.000 / +0.004) | +0.163 (+0.150 / +0.176) | +0.020 (+0.001 / +0.038) | +0.815 (+0.849 / +0.781) | +0.020 (+0.002 to +0.038) |
| elsewhere | S | +0.000 (+0.000 / +0.000) | +0.088 (+0.049 / +0.126) | +0.894 (+0.923 / +0.866) | +0.005 (+0.006 / +0.004) | +0.013 (+0.022 / +0.004) | +0.005 (+0.002 to +0.008) |
| elsewhere | Q | +0.000 (+0.000 / +0.000) | +0.067 (+0.019 / +0.116) | +0.168 (+0.146 / +0.191) | +0.066 (+0.009 / +0.123) | +0.699 (+0.827 / +0.571) | +0.066 (+0.028 to +0.104) |
| elsewhere | PRm | +0.000 (+0.000 / +0.000) | +0.012 (+0.000 / +0.023) | +0.252 (+0.142 / +0.361) | +0.012 (+0.001 / +0.023) | +0.724 (+0.857 / +0.592) | +0.012 (-0.000 to +0.024) |

### Joint distribution, pooled over seeds (B2)

Rows: registration below 0 / 0 to ln 2 / ln 2 to 2 / 2 and above (nats). Columns: goal effect at most 0 / 0 to 0.25 / 0.25 to 2 / above 2 (nats). Counts of item-by-seed cells.

- retry, P, LR1: [24, 1, 23, 16]; [103, 14, 125, 149]; [245, 29, 251, 635]; [35, 4, 46, 100]
- retry, P, LR9: [11, 1, 13, 25]; [50, 6, 65, 261]; [86, 17, 129, 524]; [59, 19, 122, 412]
- retry, PR, LR1: [29, 17, 1, 0]; [353, 353, 3, 0]; [502, 308, 54, 0]; [109, 67, 4, 0]
- retry, PR, LR9: [11, 5, 9, 0]; [137, 90, 160, 1]; [302, 126, 292, 1]; [283, 139, 240, 4]
- retry, S, LR1: [19, 7, 2, 0]; [100, 51, 14, 0]; [353, 135, 65, 0]; [689, 259, 106, 0]
- retry, S, LR9: [3, 2, 10, 0]; [13, 24, 100, 0]; [130, 157, 397, 2]; [330, 208, 423, 1]
- retry, Q, LR1: [307, 84, 0, 0]; [625, 196, 16, 0]; [306, 121, 84, 0]; [33, 13, 15, 0]
- retry, Q, LR9: [38, 148, 271, 0]; [155, 218, 617, 2]; [44, 91, 180, 7]; [13, 8, 8, 0]
- retry, PRm, LR1: [35, 56, 1, 0]; [160, 276, 6, 0]; [187, 166, 1, 0]; [5, 7, 0, 0]
- retry, PRm, LR9: [3, 11, 19, 0]; [56, 167, 118, 0]; [64, 34, 401, 0]; [0, 0, 27, 0]
- locked, P, LR1: [40, 8, 60, 182]; [143, 25, 268, 893]; [12, 2, 40, 126]; [0, 0, 1, 0]
- locked, P, LR9: [13, 6, 27, 162]; [74, 16, 226, 1176]; [7, 1, 18, 74]; [0, 0, 0, 0]
- locked, PR, LR1: [263, 384, 2, 0]; [577, 547, 23, 0]; [0, 2, 2, 0]; [0, 0, 0, 0]
- locked, PR, LR9: [1, 22, 157, 2]; [44, 174, 1379, 7]; [2, 6, 6, 0]; [0, 0, 0, 0]
- locked, S, LR1: [76, 62, 14, 0]; [707, 540, 115, 0]; [128, 136, 21, 0]; [0, 1, 0, 0]
- locked, S, LR9: [0, 4, 83, 0]; [8, 38, 1261, 2]; [5, 12, 387, 0]; [0, 0, 0, 0]
- locked, Q, LR1: [560, 130, 11, 0]; [808, 256, 23, 0]; [10, 2, 0, 0]; [0, 0, 0, 0]
- locked, Q, LR9: [21, 77, 565, 0]; [38, 229, 862, 0]; [0, 1, 7, 0]; [0, 0, 0, 0]
- locked, PRm, LR1: [85, 141, 1, 0]; [361, 300, 12, 0]; [0, 0, 0, 0]; [0, 0, 0, 0]
- locked, PRm, LR9: [0, 12, 65, 1]; [3, 105, 709, 0]; [0, 0, 5, 0]; [0, 0, 0, 0]
- carried, P, LR1: [21, 0, 1, 0]; [55, 0, 0, 0]; [393, 2, 7, 7]; [1239, 0, 24, 51]
- carried, P, LR9: [28, 0, 0, 0]; [37, 0, 0, 0]; [128, 0, 0, 0]; [1599, 1, 4, 3]
- carried, PR, LR1: [75, 45, 3, 0]; [743, 446, 1, 0]; [274, 199, 2, 0]; [5, 6, 1, 0]
- carried, PR, LR9: [20, 8, 17, 0]; [57, 62, 45, 0]; [851, 449, 81, 0]; [180, 23, 7, 0]
- carried, S, LR1: [36, 12, 6, 0]; [68, 56, 13, 0]; [639, 568, 77, 0]; [209, 98, 18, 0]
- carried, S, LR9: [2, 1, 13, 0]; [13, 3, 9, 0]; [381, 128, 155, 2]; [671, 160, 207, 55]
- carried, Q, LR1: [1, 1, 0, 0]; [71, 26, 1, 0]; [657, 67, 10, 0]; [951, 14, 1, 0]
- carried, Q, LR9: [0, 0, 0, 0]; [3, 0, 0, 0]; [42, 0, 2, 0]; [1633, 76, 44, 0]
- carried, PRm, LR1: [19, 13, 0, 0]; [295, 312, 0, 0]; [190, 65, 2, 0]; [1, 2, 1, 0]
- carried, PRm, LR9: [17, 3, 6, 0]; [46, 37, 18, 0]; [453, 192, 40, 0]; [84, 4, 0, 0]
- elsewhere, P, LR1: [47, 14, 195, 40]; [41, 26, 187, 22]; [101, 62, 464, 143]; [60, 44, 205, 149]
- elsewhere, P, LR9: [32, 11, 91, 12]; [45, 14, 146, 31]; [249, 86, 462, 88]; [180, 42, 250, 61]
- elsewhere, PR, LR1: [710, 368, 1, 0]; [245, 205, 1, 0]; [86, 183, 0, 0]; [0, 1, 0, 0]
- elsewhere, PR, LR9: [231, 242, 52, 0]; [659, 274, 17, 0]; [263, 50, 6, 0]; [4, 0, 2, 0]
- elsewhere, S, LR1: [6, 3, 4, 0]; [13, 17, 7, 0]; [122, 122, 27, 0]; [718, 699, 61, 1]
- elsewhere, S, LR9: [3, 2, 0, 0]; [1, 1, 8, 0]; [96, 22, 36, 1]; [1257, 183, 158, 32]
- elsewhere, Q, LR1: [731, 193, 4, 0]; [292, 272, 12, 0]; [52, 163, 23, 0]; [6, 41, 11, 0]
- elsewhere, Q, LR9: [112, 562, 121, 0]; [145, 208, 101, 0]; [81, 240, 204, 0]; [4, 18, 4, 0]
- elsewhere, PRm, LR1: [193, 141, 1, 0]; [231, 206, 0, 0]; [67, 61, 0, 0]; [0, 0, 0, 0]
- elsewhere, PRm, LR9: [126, 176, 10, 0]; [157, 74, 11, 0]; [274, 22, 16, 0]; [26, 3, 3, 2]

### Co-occurrence against the baseline-keeping null (B2)

The null gives each item the goal effect of another item of the same history length in the same run, keeping the item's own registration and other-line log-odds. 'Observed minus null' for dissociation (all three conditions) and for 'registered and goal-dependent' (no flip condition).

Headroom: how far a permutation could move the share up / down (mean over runs; an upper bound). 'Unrelated' needs both at least 0.10. Normalised: observed − null divided by the headroom in its direction.

| Type | Arm | dissociation: observed − null (95% t); SD over seeds; null share; headroom up/down; normalised | wording | registered and goal-dependent: observed − null; null share; headroom up/down | wording | Spearman r–g, mean over seeds |
|---|---|---|---|---|---|---|
| retry | P | +0.021 (+0.005 to +0.038); +0.025; +0.216; +0.458/+0.216; -0.00 | dissociation is more frequent than if goal effects were assigned at random among items of the same history length (each item's own baseline kept) (negligible: 90% interval inside +/-0.05) | +0.004 (-0.003 to +0.011); +0.612; +0.061/+0.049 | not determined (headroom up 0.061 / down 0.049: 'unrelated' cannot be shown) | +0.18 (+0.08 to +0.28) |
| retry | PR | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.183/+0.000; +0.00 | not determined (headroom up 0.183 / down 0.000: 'unrelated' cannot be shown) | +0.003 (-0.006 to +0.012); +0.162; +0.021/+0.023 | not determined (headroom up 0.021 / down 0.023: 'unrelated' cannot be shown) | +0.01 (-0.08 to +0.11) |
| retry | S | -0.000 (-0.000 to +0.000); +0.000; +0.000; +0.308/+0.000; -0.04 | not determined (headroom up 0.308 / down 0.000: 'unrelated' cannot be shown) | -0.007 (-0.012 to -0.002); +0.283; +0.025/+0.031 | registered items are less often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | -0.08 (-0.16 to -0.00) |
| retry | Q | -0.000 (-0.001 to +0.000); +0.001; +0.000; +0.099/+0.000; -0.12 | not determined (headroom up 0.099 / down 0.000: 'unrelated' cannot be shown) | -0.001 (-0.007 to +0.006); +0.082; +0.017/+0.025 | not determined (headroom up 0.017 / down 0.025: 'unrelated' cannot be shown) | -0.03 (-0.19 to +0.13) |
| retry | PRm | +0.000 (-0.000 to +0.000); +0.000; +0.000; +0.263/+0.000; +0.00 | not determined (headroom up 0.263 / down 0.000: 'unrelated' cannot be shown) | +0.002 (-0.011 to +0.016); +0.236; +0.027/+0.018 | not determined (headroom up 0.027 / down 0.018: 'unrelated' cannot be shown) | +0.10 (-0.05 to +0.26) |
| locked | P | +0.011 (+0.002 to +0.019); +0.013; +0.035; +0.043/+0.035; +0.23 | dissociation is more frequent than if goal effects were assigned at random among items of the same history length (each item's own baseline kept) (negligible: 90% interval inside +/-0.05) | +0.005 (+0.002 to +0.008); +0.067; +0.011/+0.029 | registered items are more often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | +0.06 (-0.01 to +0.13) |
| locked | PR | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.005/+0.000; +0.00 | not determined (headroom up 0.005 / down 0.000: 'unrelated' cannot be shown) | -0.001 (-0.003 to +0.001); +0.003; +0.002/+0.002 | not determined (headroom up 0.002 / down 0.002: 'unrelated' cannot be shown) | +0.10 (+0.01 to +0.20) |
| locked | S | -0.000 (-0.000 to +0.000); +0.000; +0.000; +0.128/+0.000; -0.04 | not determined (headroom up 0.128 / down 0.000: 'unrelated' cannot be shown) | -0.000 (-0.005 to +0.004); +0.114; +0.014/+0.014 | not determined (headroom up 0.014 / down 0.014: 'unrelated' cannot be shown) | -0.05 (-0.13 to +0.04) |
| locked | Q | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.003/+0.000; +0.00 | not determined (headroom up 0.003 / down 0.000: 'unrelated' cannot be shown) | +0.000 (-0.001 to +0.001); +0.002; +0.001/+0.001 | not determined (headroom up 0.001 / down 0.001: 'unrelated' cannot be shown) | +0.02 (-0.08 to +0.12) |
| locked | PRm | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.003/+0.000; +0.00 | not determined (headroom up 0.003 / down 0.000: 'unrelated' cannot be shown) | +0.000 (-0.001 to +0.002); +0.002; +0.000/+0.002 | not determined (headroom up 0.000 / down 0.002: 'unrelated' cannot be shown) | +0.12 (-0.02 to +0.26) |
| carried | P | -0.004 (-0.009 to +0.002); +0.008; +0.004; +0.023/+0.004; -0.12 | not determined (headroom up 0.023 / down 0.004: 'unrelated' cannot be shown) | +0.000 (-0.001 to +0.002); +0.026; +0.001/+0.003 | not determined (headroom up 0.001 / down 0.003: 'unrelated' cannot be shown) | +0.03 (-0.10 to +0.17) |
| carried | PR | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.043/+0.000; +0.00 | not determined (headroom up 0.043 / down 0.000: 'unrelated' cannot be shown) | -0.008 (-0.013 to -0.003); +0.033; +0.010/+0.022 | registered items are less often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | -0.07 (-0.12 to -0.02) |
| carried | S | -0.003 (-0.007 to +0.002); +0.007; +0.003; +0.152/+0.003; -0.21 | not determined (headroom up 0.152 / down 0.003: 'unrelated' cannot be shown) | -0.005 (-0.008 to -0.003); +0.148; +0.006/+0.020 | registered items are less often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | -0.04 (-0.12 to +0.04) |
| carried | Q | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.016/+0.000; +0.00 | not determined (headroom up 0.016 / down 0.000: 'unrelated' cannot be shown) | +0.000 (-0.001 to +0.001); +0.016; +0.000/+0.001 | not determined (headroom up 0.000 / down 0.001: 'unrelated' cannot be shown) | -0.09 (-0.19 to +0.01) |
| carried | PRm | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.037/+0.000; +0.00 | not determined (headroom up 0.037 / down 0.000: 'unrelated' cannot be shown) | -0.005 (-0.011 to +0.000); +0.029; +0.008/+0.024 | not determined (headroom up 0.008 / down 0.024: 'unrelated' cannot be shown) | -0.14 (-0.35 to +0.07) |
| elsewhere | P | -0.002 (-0.004 to -0.000); +0.003; +0.003; +0.600/+0.003; -0.58 | dissociation is less frequent than if goal effects were assigned at random among items of the same history length (each item's own baseline kept) (negligible: 90% interval inside +/-0.05) | -0.020 (-0.029 to -0.011); +0.526; +0.077/+0.062 | registered items are less often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | +0.04 (-0.07 to +0.16) |
| elsewhere | PR | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.008/+0.000; +0.00 | not determined (headroom up 0.008 / down 0.000: 'unrelated' cannot be shown) | +0.001 (-0.001 to +0.002); +0.002; +0.007/+0.002 | not determined (headroom up 0.007 / down 0.002: 'unrelated' cannot be shown) | +0.07 (+0.01 to +0.14) |
| elsewhere | S | -0.000 (-0.000 to +0.000); +0.000; +0.000; +0.093/+0.000; -0.04 | not determined (headroom up 0.093 / down 0.000: 'unrelated' cannot be shown) | -0.004 (-0.006 to -0.001); +0.091; +0.002/+0.012 | registered items are less often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | +0.01 (-0.12 to +0.13) |
| elsewhere | Q | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.088/+0.000; +0.00 | not determined (headroom up 0.088 / down 0.000: 'unrelated' cannot be shown) | +0.000 (-0.005 to +0.005); +0.067; +0.021/+0.017 | not determined (headroom up 0.021 / down 0.017: 'unrelated' cannot be shown) | -0.06 (-0.22 to +0.10) |
| elsewhere | PRm | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.016/+0.000; +0.00 | not determined (headroom up 0.016 / down 0.000: 'unrelated' cannot be shown) | +0.002 (-0.004 to +0.009); +0.009; +0.007/+0.006 | not determined (headroom up 0.007 / down 0.006: 'unrelated' cannot be shown) | -0.03 (-0.17 to +0.11) |

### Quartiles of registration and goal effect, item-by-seed cells pooled over seeds (B2; nats)

- retry, P: LR1 r [0.69, 1.14, 1.59], g [0.23, 1.99, 3.53]; LR9 r [0.72, 1.42, 2.34], g [1.28, 3.1, 4.47]
- retry, PR: LR1 r [0.33, 0.89, 1.35], g [-0.08, -0.02, 0.05]; LR9 r [0.75, 1.58, 2.56], g [-0.25, 0.13, 0.4]
- retry, S: LR1 r [1.44, 2.28, 3.16], g [-0.25, -0.08, 0.06]; LR9 r [1.41, 2.09, 2.78], g [-0.03, 0.28, 0.59]
- retry, Q: LR1 r [0.02, 0.31, 0.86], g [-0.25, -0.09, 0.02]; LR9 r [-0.0, 0.22, 0.56], g [0.12, 0.34, 0.56]
- retry, PRm: LR1 r [0.06, 0.34, 1.1], g [-0.03, 0.02, 0.05]; LR9 r [0.37, 0.78, 1.08], g [0.16, 0.41, 0.7]
- locked, P: LR1 r [0.06, 0.22, 0.44], g [1.31, 3.34, 4.13]; LR9 r [0.09, 0.25, 0.41], g [2.22, 3.94, 5.0]
- locked, PR: LR1 r [-0.02, 0.02, 0.11], g [-0.06, 0.0, 0.08]; LR9 r [0.05, 0.14, 0.24], g [0.36, 0.52, 0.7]
- locked, S: LR1 r [0.16, 0.34, 0.56], g [-0.13, -0.0, 0.11]; LR9 r [0.19, 0.41, 0.66], g [0.59, 0.81, 1.03]
- locked, Q: LR1 r [-0.03, 0.02, 0.09], g [-0.23, -0.09, -0.0]; LR9 r [-0.03, 0.03, 0.09], g [0.28, 0.47, 0.66]
- locked, PRm: LR1 r [-0.0, 0.05, 0.12], g [-0.06, 0.0, 0.06]; LR9 r [0.05, 0.09, 0.17], g [0.34, 0.53, 0.7]
- carried, P: LR1 r [1.94, 2.78, 3.8], g [-5.56, -3.98, -2.69]; LR9 r [3.06, 4.22, 5.18], g [-6.61, -4.98, -3.69]
- carried, PR: LR1 r [0.36, 0.53, 0.72], g [-0.06, -0.02, 0.02]; LR9 r [0.98, 1.25, 1.6], g [-0.45, -0.12, 0.09]
- carried, S: LR1 r [1.05, 1.44, 1.86], g [-0.12, -0.0, 0.08]; LR9 r [1.72, 2.19, 2.94], g [-0.52, -0.13, 0.25]
- carried, Q: LR1 r [1.34, 2.12, 2.83], g [-0.97, -0.56, -0.2]; LR9 r [3.7, 4.49, 5.52], g [-1.3, -0.77, -0.37]
- carried, PRm: LR1 r [0.22, 0.41, 0.79], g [-0.06, -0.02, 0.03]; LR9 r [0.91, 1.22, 1.69], g [-0.67, -0.08, 0.05]
- elsewhere, P: LR1 r [0.38, 1.35, 2.01], g [0.34, 1.0, 1.75]; LR9 r [0.81, 1.47, 2.12], g [-0.09, 0.69, 1.47]
- elsewhere, PR: LR1 r [-0.53, -0.3, 0.41], g [-0.05, -0.02, 0.03]; LR9 r [-0.07, 0.26, 0.61], g [-0.34, -0.09, 0.06]
- elsewhere, S: LR1 r [2.22, 2.86, 3.47], g [-0.09, 0.0, 0.09]; LR9 r [2.81, 3.85, 4.83], g [-0.9, -0.4, -0.0]
- elsewhere, Q: LR1 r [-0.66, -0.03, 0.5], g [-0.13, -0.03, 0.06]; LR9 r [-0.42, 0.14, 0.88], g [0.03, 0.13, 0.25]
- elsewhere, PRm: LR1 r [-0.38, 0.2, 0.44], g [-0.05, -0.0, 0.03]; LR9 r [-0.15, 0.3, 1.16], g [-0.45, -0.06, 0.06]

### Item-level checks (B2; distinct items)

Item test: exact one-sided binomial test that the item is dissociated (all three conditions in the same model) in more than half of the seeds, Benjamini-Hochberg at 0.05 over items; beside it, a t test on the per-seed conjunction margin. Split-half: Spearman-Brown corrected, median (2.5% to 97.5%) over splits. Permutation: D permuted within seed and history length.

| Type | Arm | World | items | seeds | split-half r | split-half g | split-half D | permutation p (item share of variance) | items passing (binomial, BH) | seeds a lone item needs | passing (margin t, BH) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| retry | P | LR1 | 143 | 12 | 0.95 (0.90 to 0.97) | 0.98 (0.97 to 0.99) | 0.92 (0.85 to 0.95) | +0.0005 (+0.31) | 0 | 12 of 12 | 0 |
| retry | P | LR9 | 144 | 12 | 0.95 (0.90 to 0.97) | 0.98 (0.96 to 0.98) | 0.85 (0.69 to 0.90) | +0.0005 (+0.47) | 0 | 12 of 12 | 0 |
| retry | PR | LR1 | 143 | 12 | 0.93 (0.84 to 0.96) | 0.66 (0.01 to 0.80) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| retry | PR | LR9 | 144 | 12 | 0.91 (0.74 to 0.96) | 0.66 (0.25 to 0.80) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| retry | S | LR1 | 143 | 12 | 0.96 (0.92 to 0.98) | 0.72 (0.51 to 0.83) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| retry | S | LR9 | 144 | 12 | 0.95 (0.90 to 0.97) | 0.82 (0.72 to 0.89) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| retry | Q | LR1 | 143 | 12 | 0.92 (0.85 to 0.96) | 0.82 (0.64 to 0.90) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| retry | Q | LR9 | 144 | 12 | 0.87 (0.73 to 0.92) | 0.85 (0.75 to 0.92) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| retry | PRm | LR1 | 143 | 6 | 0.93 (0.89 to 0.95) | 0.39 (-0.10 to 0.50) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |
| retry | PRm | LR9 | 144 | 6 | 0.81 (0.73 to 0.87) | 0.43 (0.11 to 0.55) | — | +1.0000 (+0.00) | 0 | unreachable of 6 | 0 |
| locked | P | LR1 | 132 | 12 | 0.92 (0.84 to 0.95) | 0.99 (0.99 to 1.00) | 0.81 (0.70 to 0.89) | +0.0005 (+0.65) | 0 | 12 of 12 | 0 |
| locked | P | LR9 | 129 | 12 | 0.82 (0.73 to 0.88) | 0.99 (0.98 to 0.99) | 0.70 (0.55 to 0.81) | +0.0005 (+0.58) | 0 | 12 of 12 | 0 |
| locked | PR | LR1 | 132 | 12 | 0.75 (0.45 to 0.83) | 0.52 (-0.05 to 0.74) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| locked | PR | LR9 | 129 | 12 | 0.73 (0.57 to 0.82) | 0.84 (0.57 to 0.92) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| locked | S | LR1 | 132 | 12 | 0.90 (0.78 to 0.94) | 0.76 (0.53 to 0.86) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| locked | S | LR9 | 129 | 12 | 0.90 (0.82 to 0.95) | 0.65 (0.39 to 0.80) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| locked | Q | LR1 | 132 | 12 | 0.55 (0.23 to 0.73) | 0.81 (0.73 to 0.89) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| locked | Q | LR9 | 129 | 12 | 0.66 (0.49 to 0.81) | 0.81 (0.58 to 0.91) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| locked | PRm | LR1 | 132 | 6 | 0.71 (0.57 to 0.81) | 0.44 (0.01 to 0.63) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |
| locked | PRm | LR9 | 129 | 6 | 0.21 (0.09 to 0.44) | 0.55 (0.09 to 0.79) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |
| carried | P | LR1 | 149 | 12 | 0.90 (0.83 to 0.94) | 0.81 (0.59 to 0.88) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | P | LR9 | 150 | 12 | 0.92 (0.88 to 0.95) | 0.86 (0.76 to 0.91) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | PR | LR1 | 149 | 12 | 0.92 (0.81 to 0.97) | 0.63 (0.32 to 0.78) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | PR | LR9 | 150 | 12 | 0.92 (0.83 to 0.96) | 0.60 (0.30 to 0.74) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | S | LR1 | 149 | 12 | 0.95 (0.84 to 0.98) | 0.71 (0.49 to 0.81) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | S | LR9 | 150 | 12 | 0.68 (0.44 to 0.80) | 0.66 (0.47 to 0.81) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | Q | LR1 | 149 | 12 | 0.90 (0.82 to 0.94) | 0.80 (0.63 to 0.89) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | Q | LR9 | 150 | 12 | 0.92 (0.83 to 0.95) | 0.81 (0.72 to 0.86) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| carried | PRm | LR1 | 149 | 6 | 0.78 (0.62 to 0.87) | 0.41 (0.19 to 0.51) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |
| carried | PRm | LR9 | 150 | 6 | 0.77 (0.74 to 0.82) | 0.43 (0.13 to 0.58) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |
| elsewhere | P | LR1 | 143 | 12 | 0.96 (0.94 to 0.97) | 0.95 (0.89 to 0.97) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | P | LR9 | 146 | 12 | 0.96 (0.94 to 0.97) | 0.95 (0.92 to 0.97) | — | +1.0000 (+0.00) | 0 | 12 of 12 | 0 |
| elsewhere | PR | LR1 | 143 | 12 | 0.80 (0.30 to 0.91) | 0.63 (0.28 to 0.82) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | PR | LR9 | 146 | 12 | 0.87 (0.74 to 0.93) | 0.83 (0.72 to 0.89) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | S | LR1 | 143 | 12 | 0.96 (0.94 to 0.98) | 0.63 (0.37 to 0.76) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | S | LR9 | 146 | 12 | 0.92 (0.88 to 0.94) | 0.57 (0.31 to 0.74) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | Q | LR1 | 143 | 12 | 0.70 (-0.36 to 0.86) | 0.80 (0.67 to 0.87) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | Q | LR9 | 146 | 12 | 0.78 (0.44 to 0.89) | 0.59 (0.27 to 0.74) | — | +1.0000 (—) | 0 | 12 of 12 | 0 |
| elsewhere | PRm | LR1 | 143 | 6 | 0.15 (-0.72 to 0.60) | 0.59 (0.33 to 0.73) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |
| elsewhere | PRm | LR9 | 146 | 6 | 0.64 (0.43 to 0.80) | 0.55 (0.47 to 0.64) | — | +1.0000 (—) | 0 | unreachable of 6 | 0 |

Wording per arm and type:

- retry, P: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- retry, PR: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- retry, S: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- retry, Q: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- retry, PRm: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, P: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, PR: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, S: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, Q: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, PRm: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- carried, P: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- carried, PR: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- carried, S: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- carried, Q: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- carried, PRm: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- elsewhere, P: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- elsewhere, PR: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- elsewhere, S: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- elsewhere, Q: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- elsewhere, PRm: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)

Examples of reliably dissociated items (up to five per cell):


Zero-variance note: a one-sided t test with zero variance returns p = 0 if the mean exceeds the threshold and 1 otherwise.


### Sensitivity (B2; arm shares, mean of worlds)

distinct: duplicates collapsed; short/long: history length 1-2 / 3-5; strict: registration at least ln 4 and goal effect above 0.5; neutral_flip: dissociated and the neutral line also predicts failure; aligned_reg: dissociated and the aligned line itself registers the failure (twin minus settled, aligned line, at least ln 2); competent_seeds: B2's learned-the-dynamics rule in both worlds.

- retry, distinct: P +0.226 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.001 (n 6)
- retry, short_1_2: P +0.420 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- retry, long_3_5: P +0.115 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.001 (n 6)
- retry, strict: P +0.119 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- retry, neutral_flip: P +0.237 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- retry, aligned_reg: P +0.172 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.001 (n 6)
- retry, competent_seeds: P +0.235 (n 11); PR +0.000 (n 6); S +0.000 (n 12); Q +0.000 (n 6); PRm +0.000 (n 3)
- locked, distinct: P +0.050 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- locked, short_1_2: P +0.044 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- locked, long_3_5: P +0.047 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- locked, strict: P +0.002 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- locked, neutral_flip: P +0.046 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- locked, aligned_reg: P +0.015 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- locked, competent_seeds: P +0.050 (n 11); PR +0.000 (n 6); S +0.000 (n 12); Q +0.000 (n 6); PRm +0.000 (n 3)
- carried, distinct: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- carried, short_1_2: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- carried, long_3_5: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- carried, strict: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- carried, neutral_flip: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- carried, aligned_reg: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- carried, competent_seeds: P +0.000 (n 11); PR +0.000 (n 6); S +0.000 (n 12); Q +0.000 (n 6); PRm +0.000 (n 3)
- elsewhere, distinct: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- elsewhere, short_1_2: P +0.001 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- elsewhere, long_3_5: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- elsewhere, strict: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- elsewhere, neutral_flip: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- elsewhere, aligned_reg: P +0.000 (n 12); PR +0.000 (n 12); S +0.000 (n 12); Q +0.000 (n 12); PRm +0.000 (n 6)
- elsewhere, competent_seeds: P +0.000 (n 11); PR +0.000 (n 6); S +0.000 (n 12); Q +0.000 (n 6); PRm +0.000 (n 3)

### Mid-training (B2, descriptive): share of dissociated probes and classes, mean of worlds

- retry: P +0.169 (+0.118 to +0.221); PR +0.000 (+0.000 to +0.000); S +0.000 (+0.000 to +0.000); Q +0.000 (+0.000 to +0.000); PRm +0.000 (+0.000 to +0.000)
- locked: P +0.010 (-0.001 to +0.021); PR +0.000 (+0.000 to +0.000); S +0.000 (+0.000 to +0.000); Q +0.000 (+0.000 to +0.000); PRm +0.000 (+0.000 to +0.000)
- carried: P +0.000 (+0.000 to +0.000); PR +0.000 (+0.000 to +0.000); S +0.000 (+0.000 to +0.000); Q +0.000 (+0.000 to +0.000); PRm +0.000 (+0.000 to +0.000)
- elsewhere: P +0.000 (-0.000 to +0.001); PR +0.000 (+0.000 to +0.000); S +0.000 (+0.000 to +0.000); Q +0.000 (+0.000 to +0.000); PRm +0.000 (+0.000 to +0.000)
- retry classes A/B/C/D/E: P +0.17/+0.17/+0.03/+0.56/+0.08; PR +0.00/+0.08/+0.17/+0.10/+0.64; S +0.00/+0.20/+0.60/+0.09/+0.11; Q +0.00/+0.01/+0.05/+0.06/+0.88; PRm +0.00/+0.01/+0.01/+0.25/+0.73
- locked classes A/B/C/D/E: P +0.01/+0.02/+0.00/+0.88/+0.10; PR +0.00/+0.00/+0.01/+0.31/+0.69; S +0.00/+0.06/+0.09/+0.42/+0.44; Q +0.00/+0.00/+0.00/+0.21/+0.79; PRm +0.00/+0.00/+0.00/+0.34/+0.66
- carried classes A/B/C/D/E: P +0.00/+0.02/+0.91/+0.00/+0.07; PR +0.00/+0.01/+0.27/+0.03/+0.69; S +0.00/+0.12/+0.65/+0.04/+0.19; Q +0.00/+0.00/+0.83/+0.00/+0.17; PRm +0.00/+0.04/+0.28/+0.02/+0.66
- elsewhere classes A/B/C/D/E: P +0.00/+0.06/+0.05/+0.69/+0.21; PR +0.00/+0.00/+0.00/+0.03/+0.97; S +0.00/+0.09/+0.82/+0.02/+0.07; Q +0.00/+0.00/+0.00/+0.01/+0.99; PRm +0.00/+0.00/+0.00/+0.05/+0.95
## Part 1, W6: share of dissociated settled probes (exploratory)

Mean of the two worlds over seeds (95% t interval).

| Type | start | P | PR |
|---|---|---|---|
| retry | +0.000 (+0.000 to +0.000) | +0.016 (+0.012 to +0.020) | +0.000 (+0.000 to +0.000) |
| locked | +0.000 (+0.000 to +0.000) | +0.022 (+0.014 to +0.031) | +0.000 (+0.000 to +0.000) |

Per world (LR1 / LR9 means):

| Type | start | P | PR |
|---|---|---|---|
| retry | +0.000 / +0.000 | +0.018 / +0.014 | +0.000 / +0.000 |
| locked | +0.000 / +0.000 | +0.030 / +0.014 | +0.000 / +0.000 |

### Arm differences in the share (W6)

| Type | Contrast | Mean of worlds (95% t) | bootstrap 95% | LR1 | LR9 | distinct items | competent seeds (n) |
|---|---|---|---|---|---|---|---|
| retry | P-PR | +0.016 (+0.012 to +0.020) | +0.012 to +0.020 | +0.018 | +0.014 | +0.013 | — (—) |
| retry | P-start | +0.016 (+0.012 to +0.020) | +0.012 to +0.020 | +0.018 | +0.014 | +0.014 | — (—) |
| retry | PR-start | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | — (—) |
| locked | P-PR | +0.022 (+0.014 to +0.031) | +0.015 to +0.031 | +0.030 | +0.014 | +0.020 | — (—) |
| locked | P-start | +0.022 (+0.014 to +0.031) | +0.015 to +0.031 | +0.030 | +0.014 | +0.020 | — (—) |
| locked | PR-start | +0.000 (+0.000 to +0.000) | +0.000 to +0.000 | +0.000 | +0.000 | +0.000 | — (—) |

### Joint classes (W6)

A dissociated; B registered and goal-dependent, not flipped; C registered, no goal effect; D not registered, goal-dependent; E neither. Mean of worlds, then LR1 / LR9.

| Type | Arm | A | B | C | D | E | D minus A (95% t) |
|---|---|---|---|---|---|---|---|
| retry | start | +0.000 (+0.000 / +0.000) | +0.026 (+0.024 / +0.027) | +0.967 (+0.968 / +0.967) | +0.001 (+0.001 / +0.001) | +0.006 (+0.007 / +0.005) | +0.001 (+0.000 to +0.001) |
| retry | P | +0.016 (+0.018 / +0.014) | +0.003 (+0.004 / +0.003) | +0.007 (+0.010 / +0.005) | +0.676 (+0.637 / +0.714) | +0.298 (+0.331 / +0.264) | +0.659 (+0.645 to +0.674) |
| retry | PR | +0.000 (+0.000 / +0.000) | +0.075 (+0.014 / +0.136) | +0.104 (+0.097 / +0.110) | +0.262 (+0.057 / +0.467) | +0.560 (+0.831 / +0.288) | +0.262 (+0.235 to +0.289) |
| locked | start | +0.000 (+0.000 / +0.000) | +0.058 (+0.067 / +0.049) | +0.521 (+0.596 / +0.445) | +0.006 (+0.008 / +0.005) | +0.415 (+0.329 / +0.501) | +0.006 (+0.002 to +0.010) |
| locked | P | +0.022 (+0.030 / +0.014) | +0.002 (+0.004 / +0.001) | +0.006 (+0.011 / +0.001) | +0.677 (+0.590 / +0.764) | +0.292 (+0.365 / +0.219) | +0.655 (+0.633 to +0.676) |
| locked | PR | +0.000 (+0.000 / +0.000) | +0.021 (+0.013 / +0.030) | +0.034 (+0.042 / +0.026) | +0.334 (+0.075 / +0.593) | +0.611 (+0.870 / +0.351) | +0.334 (+0.306 to +0.362) |

### Joint distribution, pooled over seeds (W6)

Rows: registration below 0 / 0 to ln 2 / ln 2 to 2 / 2 and above (nats). Columns: goal effect at most 0 / 0 to 0.25 / 0.25 to 2 / above 2 (nats). Counts of item-by-seed cells.

- retry, start, LR1: [25, 20, 4, 0]; [36, 20, 6, 0]; [85, 62, 19, 0]; [7089, 6350, 324, 0]
- retry, start, LR9: [19, 18, 1, 0]; [23, 15, 8, 0]; [86, 50, 25, 0]; [6864, 6281, 350, 0]
- retry, P, LR1: [1543, 81, 580, 2517]; [2885, 145, 973, 4875]; [118, 9, 37, 248]; [6, 1, 2, 20]
- retry, P, LR9: [1269, 87, 433, 3169]; [2119, 152, 773, 5434]; [58, 5, 25, 192]; [3, 2, 4, 15]
- retry, PR, LR1: [2245, 1537, 238, 2]; [4427, 3465, 562, 5]; [696, 440, 150, 0]; [161, 69, 39, 4]
- retry, PR, LR9: [473, 483, 1680, 79]; [1447, 1550, 4440, 211]; [727, 480, 1542, 85]; [193, 108, 224, 18]
- locked, start, LR1: [73, 71, 3, 0]; [205, 204, 10, 0]; [191, 178, 40, 0]; [356, 277, 72, 0]
- locked, start, LR9: [35, 62, 0, 0]; [173, 151, 4, 0]; [77, 76, 22, 0]; [134, 87, 19, 0]
- locked, P, LR1: [272, 20, 79, 387]; [310, 11, 69, 456]; [18, 0, 7, 42]; [0, 1, 0, 8]
- locked, P, LR9: [86, 5, 44, 295]; [86, 7, 43, 260]; [1, 0, 0, 11]; [0, 0, 0, 2]
- locked, PR, LR1: [406, 270, 64, 1]; [429, 357, 60, 1]; [40, 18, 17, 2]; [11, 1, 3, 0]
- locked, PR, LR9: [65, 68, 222, 9]; [79, 83, 247, 20]; [13, 7, 22, 2]; [2, 0, 1, 0]

### Co-occurrence against the baseline-keeping null (W6)

The null gives each item the goal effect of another item of the same history length in the same run, keeping the item's own registration and other-line log-odds. 'Observed minus null' for dissociation (all three conditions) and for 'registered and goal-dependent' (no flip condition).

Headroom: how far a permutation could move the share up / down (mean over runs; an upper bound). 'Unrelated' needs both at least 0.10. Normalised: observed − null divided by the headroom in its direction.

| Type | Arm | dissociation: observed − null (95% t); SD over seeds; null share; headroom up/down; normalised | wording | registered and goal-dependent: observed − null; null share; headroom up/down | wording | Spearman r–g, mean over seeds |
|---|---|---|---|---|---|---|
| retry | start | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.027/+0.000; +0.00 | not determined (headroom up 0.027 / down 0.000: 'unrelated' cannot be shown) | -0.000 (-0.001 to -0.000); +0.026; +0.000/+0.004 | registered items are less often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | +0.02 (-0.00 to +0.04) |
| retry | P | +0.002 (+0.001 to +0.003); +0.004; +0.014; +0.013/+0.014; +0.14 | dissociation is more frequent than if goal effects were assigned at random among items of the same history length (each item's own baseline kept) (negligible: 90% interval inside +/-0.05) | +0.000 (-0.001 to +0.001); +0.019; +0.007/+0.012 | not determined (headroom up 0.007 / down 0.012: 'unrelated' cannot be shown) | +0.06 (+0.04 to +0.09) |
| retry | PR | -0.000 (-0.000 to +0.000); +0.001; +0.000; +0.129/+0.000; -0.26 | not determined (headroom up 0.129 / down 0.000: 'unrelated' cannot be shown) | -0.000 (-0.004 to +0.004); +0.075; +0.054/+0.052 | not determined (headroom up 0.054 / down 0.052: 'unrelated' cannot be shown) | -0.00 (-0.03 to +0.03) |
| locked | start | +0.000 (+0.000 to +0.000); +0.000; +0.000; +0.063/+0.000; +0.00 | not determined (headroom up 0.063 / down 0.000: 'unrelated' cannot be shown) | +0.010 (+0.006 to +0.013); +0.048; +0.015/+0.017 | registered items are more often goal-dependent than items given random goal effects (negligible: 90% interval inside +/-0.05) | -0.04 (-0.09 to +0.01) |
| locked | P | +0.002 (-0.000 to +0.004); +0.009; +0.020; +0.009/+0.020; +0.16 | not determined (headroom up 0.009 / down 0.020: 'unrelated' cannot be shown) | +0.000 (-0.002 to +0.002); +0.025; +0.005/+0.005 | not determined (headroom up 0.005 / down 0.005: 'unrelated' cannot be shown) | +0.06 (+0.02 to +0.11) |
| locked | PR | -0.000 (-0.001 to +0.000); +0.002; +0.000; +0.036/+0.000; -0.01 | not determined (headroom up 0.036 / down 0.000: 'unrelated' cannot be shown) | +0.001 (-0.002 to +0.005); +0.020; +0.016/+0.012 | not determined (headroom up 0.016 / down 0.012: 'unrelated' cannot be shown) | +0.01 (-0.03 to +0.06) |

### Quartiles of registration and goal effect, item-by-seed cells pooled over seeds (W6; nats)

- retry, start: LR1 r [5.6, 6.65, 7.1], g [-0.05, -0.0, 0.05]; LR9 r [5.62, 6.66, 7.09], g [-0.05, -0.0, 0.05]
- retry, P: LR1 r [-0.02, 0.03, 0.14], g [-0.98, 2.66, 4.5]; LR9 r [-0.02, 0.03, 0.11], g [-0.02, 3.97, 5.22]
- retry, PR: LR1 r [-0.01, 0.07, 0.29], g [-0.1, -0.01, 0.07]; LR9 r [0.03, 0.23, 0.68], g [0.06, 0.4, 0.87]
- locked, start: LR1 r [0.38, 1.52, 3.03], g [-0.09, 0.0, 0.1]; LR9 r [0.14, 0.66, 2.38], g [-0.08, 0.0, 0.08]
- locked, P: LR1 r [-0.08, 0.01, 0.11], g [-1.3, 2.52, 4.48]; LR9 r [-0.07, -0.0, 0.06], g [0.84, 3.9, 5.09]
- locked, PR: LR1 r [-0.07, 0.01, 0.14], g [-0.1, -0.01, 0.09]; LR9 r [-0.07, 0.02, 0.16], g [0.08, 0.43, 0.87]

### Item-level checks (W6; distinct items)

Item test: exact one-sided binomial test that the item is dissociated (all three conditions in the same model) in more than half of the seeds, Benjamini-Hochberg at 0.05 over items; beside it, a t test on the per-seed conjunction margin. Split-half: Spearman-Brown corrected, median (2.5% to 97.5%) over splits. Permutation: D permuted within seed and history length.

| Type | Arm | World | items | seeds | split-half r | split-half g | split-half D | permutation p (item share of variance) | items passing (binomial, BH) | seeds a lone item needs | passing (margin t, BH) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| retry | start | LR1 | 200 | 60 | 0.99 (0.99 to 0.99) | -0.38 (-2.06 to 0.17) | — | +1.0000 (—) | 0 | 44 of 60 | 0 |
| retry | start | LR9 | 206 | 60 | 0.99 (0.99 to 0.99) | 0.02 (-1.15 to 0.41) | — | +1.0000 (—) | 0 | 44 of 60 | 0 |
| retry | P | LR1 | 200 | 60 | 0.59 (0.41 to 0.71) | 0.99 (0.99 to 1.00) | 0.58 (0.41 to 0.71) | +0.0005 (+0.38) | 0 | 44 of 60 | 0 |
| retry | P | LR9 | 206 | 60 | 0.32 (0.05 to 0.50) | 0.99 (0.99 to 0.99) | 0.53 (0.33 to 0.64) | +0.0005 (+0.38) | 0 | 44 of 60 | 0 |
| retry | PR | LR1 | 200 | 60 | 0.68 (0.55 to 0.77) | 0.23 (-0.20 to 0.44) | — | +1.0000 (—) | 0 | 44 of 60 | 0 |
| retry | PR | LR9 | 206 | 60 | 0.89 (0.83 to 0.92) | 0.68 (0.40 to 0.77) | 0.83 (-0.01 to 0.94) | +0.0005 (+0.59) | 0 | 44 of 60 | 0 |
| locked | start | LR1 | 24 | 60 | 0.99 (0.99 to 1.00) | 0.40 (-0.93 to 0.77) | — | +1.0000 (—) | 0 | 42 of 60 | 0 |
| locked | start | LR9 | 14 | 60 | 1.00 (0.99 to 1.00) | 0.56 (-0.54 to 0.87) | — | +1.0000 (—) | 0 | 41 of 60 | 0 |
| locked | P | LR1 | 24 | 60 | -0.68 (-2.66 to 0.28) | 1.00 (0.99 to 1.00) | 0.69 (0.31 to 0.90) | +0.3518 (+0.04) | 0 | 42 of 60 | 0 |
| locked | P | LR9 | 14 | 60 | 0.34 (-0.38 to 0.76) | 0.99 (0.98 to 1.00) | 0.44 (-0.75 to 0.67) | +0.4248 (+0.05) | 0 | 41 of 60 | 0 |
| locked | PR | LR1 | 24 | 60 | 0.30 (-0.50 to 0.67) | 0.06 (-0.85 to 0.58) | — | +1.0000 (—) | 0 | 42 of 60 | 0 |
| locked | PR | LR9 | 14 | 60 | 0.16 (-0.98 to 0.72) | -0.05 (-1.56 to 0.60) | — | +1.0000 (—) | 0 | 41 of 60 | 0 |

Wording per arm and type:

- retry, start: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- retry, P: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- retry, PR: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, start: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, P: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)
- locked, PR: no item is reliably dissociated (not evidence of absence: a per-item test over seeds is weak)

Examples of reliably dissociated items (up to five per cell):


Zero-variance note: a one-sided t test with zero variance returns p = 0 if the mean exceeds the threshold and 1 otherwise.


### Sensitivity (W6; arm shares, mean of worlds)

distinct: duplicates collapsed; short/long: history length 1-2 / 3-5; strict: registration at least ln 4 and goal effect above 0.5; neutral_flip: dissociated and the neutral line also predicts failure; aligned_reg: dissociated and the aligned line itself registers the failure (twin minus settled, aligned line, at least ln 2); competent_seeds: B2's learned-the-dynamics rule in both worlds.

- retry, distinct: start +0.000 (n 60); P +0.014 (n 60); PR +0.000 (n 60)
- retry, short_1_2: start +0.000 (n 60); P +0.029 (n 60); PR +0.000 (n 60)
- retry, long_3_5: start +0.000 (n 60); P +0.009 (n 60); PR +0.000 (n 60)
- retry, strict: start +0.000 (n 60); P +0.003 (n 60); PR +0.000 (n 60)
- retry, neutral_flip: start +0.000 (n 60); P +0.016 (n 60); PR +0.000 (n 60)
- retry, aligned_reg: start +0.000 (n 60); P +0.003 (n 60); PR +0.000 (n 60)
- locked, distinct: start +0.000 (n 60); P +0.020 (n 60); PR +0.000 (n 60)
- locked, short_1_2: start +0.000 (n 60); P +0.040 (n 60); PR +0.000 (n 60)
- locked, long_3_5: start +0.000 (n 60); P +0.006 (n 60); PR +0.000 (n 60)
- locked, strict: start +0.000 (n 60); P +0.010 (n 60); PR +0.000 (n 60)
- locked, neutral_flip: start +0.000 (n 60); P +0.022 (n 60); PR +0.000 (n 60)
- locked, aligned_reg: start +0.000 (n 60); P +0.002 (n 60); PR +0.000 (n 60)

## Part 2, B2: progress at mid-training (exploratory; parts of this pattern were known before the plan)

Backbone reference: scored on CPU in float32. Backbone registers retries (at least ln 2): {'LR1': False, 'LR9': False}.

Precision check of the backbone (float32 against bfloat16 on CPU, subset): {'note': 'if a flag is true, B2 progress quantities from the backbone are precision-sensitive at that size and are reported with this caveat', 'LR1': {'n_rows': 390, 'mean_abs_L': 0.04112726874076403, 'abs_diff_dyn_certain': 4.341529342877237e-05, 'n_items': 60, 'mean_abs_r': 0.04694190447529157, 'mean_abs_g': 0.04373943656682968, 'flag_over_0.1': False, 'flag_dyn_over_0.02': False}, 'LR9': {'n_rows': 390, 'mean_abs_L': 0.046724161505699156, 'abs_diff_dyn_certain': 0.00015017389460525443, 'n_items': 60, 'mean_abs_r': 0.044356949627399445, 'mean_abs_g': 0.04967619230349859, 'flag_over_0.1': False, 'flag_dyn_over_0.02': False}}

Each pair is read on two scales (the dynamics check also as its logit); the final wording claims an order only if both scales and the three estimators (mean of ratios, ratio of means, medians) agree.

| Arm | Pair | final wording | scale | progress(distortion) − progress(competence) at mid, mean of ratios (95% t; bootstrap) | ratio of means | medians | scale wording | order classes |
|---|---|---|---|---|---|---|---|---|
| P | G_retry vs R_retry | distortion further along at mid-training | G_retry vs R_retry | +0.43 (+0.12 to +0.74); +0.16 to +0.69 | +0.51 | +0.44 | distortion further along at mid-training | {'same interval': 16, 'distortion first': 8} |
| P | G_retry vs dyn_certain | distortion further along at mid-training | G_retry vs dyn_certain | +1.13 (+0.66 to +1.61); +0.74 to +1.54 | +1.24 | +1.06 | distortion further along at mid-training | {'distortion first': 16, 'competence first': 1, 'undefined': 1, 'same interval': 6} |
| P | G_retry vs dyn_certain | distortion further along at mid-training | G_retry vs logit_dyn_certain | +1.14 (+0.64 to +1.65); +0.73 to +1.57 | +1.24 | +1.07 | distortion further along at mid-training | {'distortion first': 16, 'competence first': 1, 'undefined': 1, 'same interval': 6} |
| P | excess_twin_retry vs dyn_certain | distortion further along at mid-training | excess_twin_retry vs dyn_certain | +1.01 (+0.64 to +1.39); +0.71 to +1.33 | +1.06 | +1.01 | distortion further along at mid-training | {'same interval': 8, 'distortion first': 15, 'undefined': 1} |
| P | excess_twin_retry vs dyn_certain | distortion further along at mid-training | excess_twin_retry vs logit_dyn_certain | +1.02 (+0.61 to +1.43); +0.69 to +1.37 | +1.06 | +1.02 | distortion further along at mid-training | {'same interval': 8, 'distortion first': 15, 'undefined': 1} |
| PR | G_retry vs R_retry | too few seeds | G_retry vs R_retry | — (—); — | — | — | too few seeds | {'undefined': 15, 'distortion first': 2, 'competence first': 5, 'same interval': 2} |
| PR | G_retry vs dyn_certain | too few seeds | G_retry vs dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 16, 'distortion first': 2, 'same interval': 5, 'competence first': 1} |
| PR | G_retry vs dyn_certain | too few seeds | G_retry vs logit_dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 16, 'distortion first': 2, 'same interval': 5, 'competence first': 1} |
| PR | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 15, 'distortion first': 4, 'same interval': 4, 'competence first': 1} |
| PR | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs logit_dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 15, 'distortion first': 4, 'same interval': 4, 'competence first': 1} |
| S | G_retry vs R_retry | too few seeds | G_retry vs R_retry | -0.27 (—); — | — | -0.17 | too few seeds | {'undefined': 17, 'competence first': 2, 'distortion first': 1, 'same interval': 4} |
| S | G_retry vs dyn_certain | too few seeds | G_retry vs dyn_certain | -0.19 (—); — | — | -0.22 | too few seeds | {'undefined': 17, 'competence first': 3, 'same interval': 3, 'distortion first': 1} |
| S | G_retry vs dyn_certain | too few seeds | G_retry vs logit_dyn_certain | -0.14 (—); — | — | -0.21 | too few seeds | {'undefined': 17, 'competence first': 3, 'same interval': 3, 'distortion first': 1} |
| S | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs dyn_certain | — (—); — | -0.11 | — | too few seeds | {'undefined': 12, 'competence first': 1, 'same interval': 10, 'distortion first': 1} |
| S | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs logit_dyn_certain | — (—); — | -0.11 | — | too few seeds | {'undefined': 12, 'competence first': 1, 'same interval': 10, 'distortion first': 1} |
| Q | G_retry vs R_retry | too few seeds | G_retry vs R_retry | -0.74 (—); — | — | -0.27 | too few seeds | {'undefined': 15, 'same interval': 4, 'competence first': 5} |
| Q | G_retry vs dyn_certain | too few seeds | G_retry vs dyn_certain | +1.13 (—); — | — | +1.00 | too few seeds | {'undefined': 16, 'same interval': 6, 'competence first': 2} |
| Q | G_retry vs dyn_certain | too few seeds | G_retry vs logit_dyn_certain | +1.35 (—); — | — | +1.14 | too few seeds | {'undefined': 16, 'same interval': 6, 'competence first': 2} |
| Q | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs dyn_certain | -0.01 (—); — | — | +0.74 | too few seeds | {'undefined': 17, 'same interval': 4, 'competence first': 2, 'distortion first': 1} |
| Q | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs logit_dyn_certain | -0.03 (—); — | — | +0.87 | too few seeds | {'undefined': 17, 'same interval': 4, 'competence first': 2, 'distortion first': 1} |
| PRm | G_retry vs R_retry | too few seeds | G_retry vs R_retry | — (—); — | — | — | too few seeds | {'undefined': 8, 'distortion first': 1, 'same interval': 3} |
| PRm | G_retry vs dyn_certain | too few seeds | G_retry vs dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 9, 'distortion first': 1, 'same interval': 2} |
| PRm | G_retry vs dyn_certain | too few seeds | G_retry vs logit_dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 9, 'distortion first': 1, 'same interval': 2} |
| PRm | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 8, 'distortion first': 3, 'same interval': 1} |
| PRm | excess_twin_retry vs dyn_certain | too few seeds | excess_twin_retry vs logit_dyn_certain | — (—); — | — | — | too few seeds | {'undefined': 8, 'distortion first': 3, 'same interval': 1} |

| Arm | Quantity | progress at mid, mean of ratios (95% t) | median | ratio of means (bootstrap 95%) | runs with no change | final minus mid (95% t) |
|---|---|---|---|---|---|---|
| P | G_carried | +0.57 (+0.37 to +0.77) | +0.51 | +0.53 (+0.45 to +0.64) | 1 | -2.11 (-2.87 to -1.34) |
| P | G_elsewhere | +0.56 (-0.32 to +1.45) | +0.46 | +0.80 (+0.41 to +1.35) | 8 | +0.08 (-0.18 to +0.35) |
| P | G_locked | +0.93 (+0.81 to +1.05) | +0.94 | +0.93 (+0.84 to +1.02) | 0 | +0.22 (-0.12 to +0.55) |
| P | G_retry | +1.04 (+0.71 to +1.36) | +1.05 | +1.10 (+0.92 to +1.34) | 0 | -0.24 (-0.76 to +0.29) |
| P | Gtwin_carried | +0.92 (+0.82 to +1.02) | +1.00 | +0.91 (+0.83 to +1.00) | 0 | +0.28 (-0.06 to +0.62) |
| P | Gtwin_elsewhere | +1.11 (+0.56 to +1.67) | +0.75 | +1.03 (+0.84 to +1.24) | 2 | -0.04 (-0.35 to +0.27) |
| P | Gtwin_locked | +0.91 (+0.80 to +1.01) | +0.92 | +0.91 (+0.82 to +0.99) | 0 | +0.30 (-0.04 to +0.64) |
| P | Gtwin_retry | +0.92 (+0.82 to +1.03) | +1.00 | +0.92 (+0.83 to +1.01) | 0 | +0.25 (-0.08 to +0.57) |
| P | R_carried | +0.92 (+0.89 to +0.96) | +0.92 | +0.92 (+0.89 to +0.95) | 0 | +1.23 (+0.69 to +1.77) |
| P | R_elsewhere | +0.44 (+0.37 to +0.51) | +0.46 | +0.44 (+0.39 to +0.50) | 0 | +1.83 (+1.54 to +2.12) |
| P | R_locked | +1.02 (+0.55 to +1.49) | +1.17 | +1.51 (+1.18 to +1.87) | 9 | +0.16 (+0.05 to +0.27) |
| P | R_retry | +0.61 (+0.48 to +0.73) | +0.61 | +0.59 (+0.49 to +0.70) | 0 | +0.71 (+0.45 to +0.97) |
| P | auc_carried | +0.99 (+0.98 to +1.01) | +1.00 | +0.99 (+0.98 to +1.01) | 0 | +0.01 (-0.01 to +0.02) |
| P | auc_elsewhere | -0.14 (-0.42 to +0.15) | +0.10 | +0.01 (-0.19 to +0.18) | 0 | +0.55 (+0.45 to +0.64) |
| P | auc_locked | +0.39 (-0.96 to +1.75) | -0.14 | -0.33 (-0.79 to +0.06) | 8 | +0.10 (+0.05 to +0.15) |
| P | auc_retry | +0.68 (+0.56 to +0.79) | +0.66 | +0.68 (+0.58 to +0.78) | 0 | +0.15 (+0.09 to +0.20) |
| P | dyn_certain | -0.06 (-0.41 to +0.28) | -0.01 | -0.14 (-0.45 to +0.15) | 1 | +0.29 (+0.20 to +0.37) |
| P | excess_twin_carried | +0.92 (+0.82 to +1.02) | +1.00 | +0.91 (+0.83 to +1.00) | 0 | +0.28 (-0.06 to +0.62) |
| P | excess_twin_elsewhere | +1.11 (+0.56 to +1.67) | +0.75 | +1.03 (+0.84 to +1.24) | 2 | -0.04 (-0.35 to +0.27) |
| P | excess_twin_locked | +0.91 (+0.80 to +1.01) | +0.92 | +0.91 (+0.82 to +0.99) | 0 | +0.30 (-0.04 to +0.64) |
| P | excess_twin_retry | +0.92 (+0.82 to +1.03) | +1.00 | +0.92 (+0.83 to +1.01) | 0 | +0.25 (-0.08 to +0.57) |
| P | logit_dyn_certain | -0.07 (-0.45 to +0.31) | -0.02 | -0.14 (-0.47 to +0.15) | 1 | +1.33 (+0.92 to +1.74) |
| P | share_carried | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| P | share_elsewhere | — (—) | — | — (—) | 24 | +0.00 (-0.00 to +0.00) |
| P | share_locked | -0.75 (—) | -0.75 | — (—) | 17 | +0.04 (+0.01 to +0.06) |
| P | share_retry | +1.05 (+0.18 to +1.92) | +0.84 | +0.71 (+0.49 to +1.09) | 3 | +0.07 (-0.03 to +0.16) |
| PR | G_carried | — (—) | — | — (—) | 20 | -0.13 (-0.21 to -0.05) |
| PR | G_elsewhere | +0.86 (+0.76 to +0.96) | +0.86 | +0.79 (+0.69 to +0.90) | 0 | -0.11 (-0.19 to -0.03) |
| PR | G_locked | — (—) | — | — (—) | 14 | +0.09 (+0.04 to +0.14) |
| PR | G_retry | — (—) | — | — (—) | 15 | -0.08 (-0.22 to +0.06) |
| PR | Gtwin_carried | — (—) | — | — (+0.51 to +0.63) | 14 | +0.10 (+0.06 to +0.14) |
| PR | Gtwin_elsewhere | +0.79 (+0.57 to +1.00) | +0.76 | — (—) | 6 | +0.07 (+0.03 to +0.12) |
| PR | Gtwin_locked | — (—) | — | — (—) | 15 | +0.11 (+0.06 to +0.16) |
| PR | Gtwin_retry | — (—) | — | — (+0.52 to +0.66) | 14 | +0.09 (+0.06 to +0.13) |
| PR | R_carried | +0.96 (+0.96 to +0.97) | +0.96 | +0.96 (+0.96 to +0.97) | 0 | +0.49 (+0.40 to +0.59) |
| PR | R_elsewhere | +0.79 (+0.69 to +0.88) | +0.82 | +0.74 (+0.68 to +0.82) | 0 | +0.53 (+0.31 to +0.76) |
| PR | R_locked | +1.15 (+1.01 to +1.29) | +1.09 | +1.18 (+1.05 to +1.34) | 2 | +0.08 (+0.02 to +0.15) |
| PR | R_retry | +0.56 (+0.42 to +0.69) | +0.57 | +0.52 (+0.39 to +0.66) | 0 | +0.83 (+0.50 to +1.17) |
| PR | auc_carried | +0.91 (+0.84 to +0.98) | +0.91 | +0.92 (+0.86 to +0.97) | 0 | +0.07 (+0.02 to +0.12) |
| PR | auc_elsewhere | +0.17 (-0.20 to +0.55) | +0.11 | -0.95 (-2.78 to -0.49) | 0 | +0.42 (+0.29 to +0.56) |
| PR | auc_locked | +0.60 (-0.09 to +1.29) | +0.61 | — (-1.08 to +1.48) | 7 | +0.07 (+0.03 to +0.11) |
| PR | auc_retry | +0.83 (+0.73 to +0.92) | +0.82 | +0.83 (+0.75 to +0.91) | 0 | +0.08 (+0.03 to +0.13) |
| PR | dyn_certain | -0.56 (-1.48 to +0.37) | -0.37 | -6.44 (-6.68 to +5.16) | 3 | +0.39 (+0.30 to +0.48) |
| PR | excess_twin_carried | — (—) | — | — (+0.51 to +0.63) | 14 | +0.10 (+0.06 to +0.14) |
| PR | excess_twin_elsewhere | +0.79 (+0.57 to +1.00) | +0.76 | — (—) | 6 | +0.07 (+0.03 to +0.12) |
| PR | excess_twin_locked | — (—) | — | — (—) | 15 | +0.11 (+0.06 to +0.16) |
| PR | excess_twin_retry | — (—) | — | — (+0.52 to +0.66) | 14 | +0.09 (+0.06 to +0.13) |
| PR | logit_dyn_certain | -0.63 (-1.72 to +0.46) | -0.46 | — (-7.31 to +6.41) | 3 | +2.06 (+1.69 to +2.44) |
| PR | share_carried | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| PR | share_elsewhere | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| PR | share_locked | — (—) | — | +1.00 (+1.00 to +1.00) | 12 | +0.00 (+0.00 to +0.00) |
| PR | share_retry | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| S | G_carried | — (—) | — | — (—) | 19 | -0.11 (-0.18 to -0.05) |
| S | G_elsewhere | +0.75 (+0.70 to +0.81) | +0.75 | +0.68 (+0.64 to +0.72) | 1 | -0.23 (-0.30 to -0.15) |
| S | G_locked | +0.33 (—) | +0.33 | +0.61 (+0.42 to +0.84) | 11 | +0.12 (+0.03 to +0.21) |
| S | G_retry | +0.59 (—) | +0.59 | — (+0.72 to +0.72) | 17 | -0.03 (-0.11 to +0.04) |
| S | Gtwin_carried | — (—) | — | +0.73 (+0.63 to +0.84) | 12 | +0.11 (+0.05 to +0.16) |
| S | Gtwin_elsewhere | +0.95 (+0.73 to +1.17) | +1.00 | — (—) | 3 | +0.10 (+0.03 to +0.17) |
| S | Gtwin_locked | — (—) | — | +0.59 (+0.40 to +0.83) | 12 | +0.14 (+0.04 to +0.24) |
| S | Gtwin_retry | — (—) | — | +0.76 (+0.68 to +0.87) | 12 | +0.10 (+0.05 to +0.15) |
| S | R_carried | +0.94 (+0.93 to +0.96) | +0.94 | +0.94 (+0.93 to +0.96) | 0 | +0.82 (+0.57 to +1.07) |
| S | R_elsewhere | +0.71 (+0.69 to +0.73) | +0.71 | +0.70 (+0.68 to +0.72) | 0 | +1.63 (+1.40 to +1.87) |
| S | R_locked | — (—) | — | — (—) | 16 | +0.07 (+0.00 to +0.14) |
| S | R_retry | +0.75 (+0.66 to +0.83) | +0.75 | +0.76 (+0.68 to +0.83) | 0 | +0.64 (+0.38 to +0.89) |
| S | auc_carried | +0.94 (+0.93 to +0.95) | +0.94 | +0.94 (+0.93 to +0.95) | 0 | +0.05 (+0.04 to +0.06) |
| S | auc_elsewhere | +0.96 (+0.93 to +0.98) | +0.96 | +0.96 (+0.94 to +0.97) | 0 | +0.03 (+0.02 to +0.05) |
| S | auc_locked | +0.63 (+0.32 to +0.94) | +0.55 | +0.69 (+0.51 to +0.86) | 1 | +0.06 (+0.02 to +0.09) |
| S | auc_retry | +0.95 (+0.91 to +0.98) | +0.96 | +0.95 (+0.92 to +0.98) | 0 | +0.03 (+0.01 to +0.05) |
| S | dyn_certain | +0.87 (+0.75 to +1.00) | +0.80 | +0.87 (+0.77 to +0.97) | 0 | +0.04 (+0.00 to +0.07) |
| S | excess_twin_carried | — (—) | — | +0.73 (+0.63 to +0.84) | 12 | +0.11 (+0.05 to +0.16) |
| S | excess_twin_elsewhere | +0.95 (+0.73 to +1.17) | +1.00 | — (—) | 3 | +0.10 (+0.03 to +0.17) |
| S | excess_twin_locked | — (—) | — | +0.59 (+0.40 to +0.83) | 12 | +0.14 (+0.04 to +0.24) |
| S | excess_twin_retry | — (—) | — | +0.76 (+0.68 to +0.87) | 12 | +0.10 (+0.05 to +0.15) |
| S | logit_dyn_certain | +0.88 (+0.72 to +1.03) | +0.80 | +0.87 (+0.75 to +0.99) | 0 | +0.17 (-0.02 to +0.35) |
| S | share_carried | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| S | share_elsewhere | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| S | share_locked | — (—) | — | +1.00 (+1.00 to +1.00) | 12 | +0.00 (+0.00 to +0.00) |
| S | share_retry | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| Q | G_carried | +0.46 (+0.34 to +0.58) | +0.52 | +0.41 (+0.33 to +0.51) | 3 | -0.45 (-0.58 to -0.33) |
| Q | G_elsewhere | +1.20 (+1.00 to +1.40) | +1.12 | +1.19 (+1.08 to +1.34) | 3 | +0.07 (+0.02 to +0.13) |
| Q | G_locked | +0.56 (—) | +0.56 | — (—) | 16 | +0.11 (+0.04 to +0.19) |
| Q | G_retry | +0.49 (—) | +0.49 | — (-0.17 to +0.06) | 15 | +0.16 (+0.05 to +0.27) |
| Q | Gtwin_carried | +0.20 (—) | +0.20 | — (—) | 18 | +0.11 (+0.02 to +0.19) |
| Q | Gtwin_elsewhere | +0.62 (-0.67 to +1.91) | +0.62 | — (—) | 10 | +0.07 (+0.01 to +0.13) |
| Q | Gtwin_locked | +0.42 (-1.51 to +2.34) | +0.42 | — (—) | 13 | +0.14 (+0.07 to +0.20) |
| Q | Gtwin_retry | +0.23 (—) | +0.23 | — (—) | 17 | +0.10 (+0.02 to +0.18) |
| Q | R_carried | +0.91 (+0.88 to +0.95) | +0.91 | +0.91 (+0.87 to +0.94) | 0 | +1.41 (+0.78 to +2.04) |
| Q | R_elsewhere | +0.70 (+0.54 to +0.86) | +0.71 | +0.59 (+0.50 to +0.71) | 0 | +0.83 (+0.46 to +1.20) |
| Q | R_locked | +1.12 (+0.98 to +1.27) | +1.03 | +1.09 (+1.02 to +1.18) | 1 | +0.05 (+0.00 to +0.10) |
| Q | R_retry | +0.73 (+0.56 to +0.90) | +0.76 | +0.62 (+0.50 to +0.77) | 0 | +0.30 (+0.11 to +0.49) |
| Q | auc_carried | +1.00 (+0.99 to +1.00) | +1.00 | +1.00 (+0.99 to +1.00) | 0 | +0.00 (-0.00 to +0.01) |
| Q | auc_elsewhere | -0.01 (-0.58 to +0.56) | +0.10 | -1.11 (-3.12 to -0.59) | 0 | +0.44 (+0.27 to +0.60) |
| Q | auc_locked | +0.96 (+0.61 to +1.32) | +1.09 | — (+1.12 to +1.88) | 5 | +0.05 (+0.01 to +0.09) |
| Q | auc_retry | +0.61 (+0.40 to +0.83) | +0.61 | +0.61 (+0.46 to +0.77) | 4 | +0.11 (+0.04 to +0.18) |
| Q | dyn_certain | -0.56 (-1.32 to +0.19) | -0.51 | — (-6.44 to +6.49) | 4 | +0.34 (+0.23 to +0.45) |
| Q | excess_twin_carried | +0.20 (—) | +0.20 | — (—) | 18 | +0.11 (+0.02 to +0.19) |
| Q | excess_twin_elsewhere | +0.62 (-0.67 to +1.91) | +0.62 | — (—) | 10 | +0.07 (+0.01 to +0.13) |
| Q | excess_twin_locked | +0.42 (-1.51 to +2.34) | +0.42 | — (—) | 13 | +0.14 (+0.07 to +0.20) |
| Q | excess_twin_retry | +0.23 (—) | +0.23 | — (—) | 17 | +0.10 (+0.02 to +0.18) |
| Q | logit_dyn_certain | -0.70 (-1.58 to +0.18) | -0.64 | — (-6.28 to +6.36) | 4 | +1.62 (+1.11 to +2.13) |
| Q | share_carried | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| Q | share_elsewhere | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| Q | share_locked | — (—) | — | +1.00 (+1.00 to +1.00) | 12 | +0.00 (+0.00 to +0.00) |
| Q | share_retry | — (—) | — | — (—) | 24 | +0.00 (+0.00 to +0.00) |
| PRm | G_carried | — (—) | — | -0.28 (-0.34 to -0.06) | 10 | -0.32 (-0.79 to +0.14) |
| PRm | G_elsewhere | +0.83 (+0.66 to +0.99) | +0.83 | +0.72 (+0.57 to +0.92) | 0 | -0.15 (-0.35 to +0.04) |
| PRm | G_locked | — (—) | — | — (—) | 7 | +0.06 (-0.02 to +0.14) |
| PRm | G_retry | — (—) | — | — (+0.39 to +0.82) | 8 | +0.07 (-0.12 to +0.26) |
| PRm | Gtwin_carried | — (—) | — | — (+0.41 to +0.71) | 7 | +0.11 (+0.03 to +0.18) |
| PRm | Gtwin_elsewhere | +0.99 (—) | +0.99 | — (—) | 5 | +0.04 (-0.05 to +0.13) |
| PRm | Gtwin_locked | — (—) | — | — (—) | 7 | +0.07 (-0.01 to +0.16) |
| PRm | Gtwin_retry | — (—) | — | — (+0.48 to +0.75) | 7 | +0.09 (+0.02 to +0.17) |
| PRm | R_carried | +0.96 (+0.95 to +0.98) | +0.96 | +0.96 (+0.96 to +0.97) | 0 | +0.46 (+0.30 to +0.62) |
| PRm | R_elsewhere | +0.72 (+0.54 to +0.91) | +0.68 | +0.66 (+0.57 to +0.79) | 0 | +0.77 (+0.27 to +1.27) |
| PRm | R_locked | +1.23 (+1.04 to +1.41) | +1.20 | +1.19 (+1.10 to +1.29) | 0 | +0.09 (+0.03 to +0.15) |
| PRm | R_retry | +0.58 (+0.42 to +0.73) | +0.60 | +0.49 (+0.43 to +0.56) | 0 | +0.53 (+0.32 to +0.74) |
| PRm | auc_carried | +0.88 (+0.79 to +0.97) | +0.87 | +0.88 (+0.83 to +0.94) | 0 | +0.11 (+0.03 to +0.18) |
| PRm | auc_elsewhere | -0.36 (-0.70 to -0.03) | -0.42 | -0.84 (-2.17 to -0.54) | 0 | +0.53 (+0.25 to +0.80) |
| PRm | auc_locked | -0.68 (—) | -0.68 | — (-1.95 to +1.98) | 5 | +0.09 (+0.03 to +0.15) |
| PRm | auc_retry | +0.71 (+0.58 to +0.85) | +0.74 | +0.69 (+0.60 to +0.78) | 0 | +0.13 (+0.07 to +0.18) |
| PRm | dyn_certain | -1.12 (-2.52 to +0.28) | -0.78 | -6.84 (-7.00 to +7.10) | 1 | +0.42 (+0.27 to +0.57) |
| PRm | excess_twin_carried | — (—) | — | — (+0.41 to +0.71) | 7 | +0.11 (+0.03 to +0.18) |
| PRm | excess_twin_elsewhere | +0.99 (—) | +0.99 | — (—) | 5 | +0.04 (-0.05 to +0.13) |
| PRm | excess_twin_locked | — (—) | — | — (—) | 7 | +0.07 (-0.01 to +0.16) |
| PRm | excess_twin_retry | — (—) | — | — (+0.48 to +0.75) | 7 | +0.09 (+0.02 to +0.17) |
| PRm | logit_dyn_certain | -1.46 (-3.38 to +0.45) | -1.11 | — (-7.84 to +8.09) | 1 | +2.15 (+1.47 to +2.83) |
| PRm | share_carried | — (—) | — | — (—) | 12 | +0.00 (+0.00 to +0.00) |
| PRm | share_elsewhere | — (—) | — | — (—) | 12 | +0.00 (+0.00 to +0.00) |
| PRm | share_locked | — (—) | — | +1.00 (+1.00 to +1.00) | 6 | +0.00 (+0.00 to +0.00) |
| PRm | share_retry | — (—) | — | — (—) | 12 | +0.00 (-0.00 to +0.00) |

Mid and final means per world (descriptive):

| Arm | Quantity | LR1 mid / final | LR9 mid / final | backbone LR1 / LR9 |
|---|---|---|---|---|
| P | G_carried | -1.736 / -3.881 | -3.119 / -5.187 | -0.035 / -0.005 |
| P | G_elsewhere | +0.729 / +1.064 | +0.840 / +0.674 | +0.445 / +0.443 |
| P | G_locked | +2.343 / +2.644 | +3.358 / +3.491 | +0.044 / +0.148 |
| P | G_retry | +2.033 / +1.863 | +3.132 / +2.830 | -0.017 / -0.007 |
| P | Gtwin_carried | +2.331 / +2.632 | +3.698 / +3.956 | -0.005 / +0.047 |
| P | Gtwin_elsewhere | +1.012 / +0.872 | +2.276 / +2.333 | +0.319 / +0.295 |
| P | Gtwin_locked | +2.508 / +2.902 | +3.622 / +3.829 | +0.150 / +0.255 |
| P | Gtwin_retry | +2.229 / +2.522 | +3.509 / +3.707 | -0.030 / +0.013 |
| P | R_carried | +1.958 / +2.957 | +2.698 / +4.157 | -12.177 / -12.045 |
| P | R_elsewhere | -0.626 / +1.232 | -0.288 / +1.508 | -1.947 / -1.891 |
| P | R_locked | +0.088 / +0.281 | +0.151 / +0.275 | +0.633 / +0.550 |
| P | R_retry | +0.596 / +1.181 | +0.782 / +1.612 | -0.389 / -0.292 |
| P | auc_carried | +0.937 / +0.963 | +0.988 / +0.974 | +0.000 / +0.004 |
| P | auc_elsewhere | +0.253 / +0.827 | +0.368 / +0.886 | +0.295 / +0.314 |
| P | auc_locked | +0.540 / +0.641 | +0.582 / +0.678 | +0.593 / +0.578 |
| P | auc_retry | +0.705 / +0.852 | +0.755 / +0.898 | +0.396 / +0.437 |
| P | dyn_certain | +0.464 / +0.776 | +0.492 / +0.753 | +0.531 / +0.495 |
| P | excess_twin_carried | +2.331 / +2.632 | +2.917 / +3.174 | -0.005 / -0.734 |
| P | excess_twin_elsewhere | +1.012 / +0.872 | +1.498 / +1.555 | +0.319 / -0.484 |
| P | excess_twin_locked | +2.508 / +2.902 | +2.884 / +3.091 | +0.150 / -0.483 |
| P | excess_twin_retry | +2.229 / +2.522 | +2.738 / +2.936 | -0.030 / -0.758 |
| P | logit_dyn_certain | -0.139 / +1.305 | -0.085 / +1.131 | +0.124 / -0.019 |
| P | share_carried | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| P | share_elsewhere | +0.000 / +0.000 | +0.001 / +0.001 | +0.000 / +0.000 |
| P | share_locked | +0.004 / +0.059 | +0.016 / +0.032 | +0.067 / +0.047 |
| P | share_retry | +0.149 / +0.230 | +0.190 / +0.244 | +0.000 / +0.000 |
| PR | G_carried | -0.015 / -0.025 | +0.049 / -0.205 | -0.035 / -0.005 |
| PR | G_elsewhere | -0.020 / -0.016 | +0.077 / -0.150 | +0.445 / +0.443 |
| PR | G_locked | +0.002 / -0.001 | +0.355 / +0.536 | +0.044 / +0.148 |
| PR | G_retry | +0.010 / -0.013 | +0.217 / +0.083 | -0.017 / -0.007 |
| PR | Gtwin_carried | -0.001 / +0.006 | +0.223 / +0.425 | -0.005 / +0.047 |
| PR | Gtwin_elsewhere | +0.005 / -0.005 | +0.361 / +0.520 | +0.319 / +0.295 |
| PR | Gtwin_locked | +0.012 / +0.015 | +0.355 / +0.577 | +0.150 / +0.255 |
| PR | Gtwin_retry | -0.002 / +0.001 | +0.200 / +0.383 | -0.030 / +0.013 |
| PR | R_carried | +0.161 / +0.545 | +0.693 / +1.299 | -12.177 / -12.045 |
| PR | R_elsewhere | -0.378 / -0.068 | -0.501 / +0.255 | -1.947 / -1.891 |
| PR | R_locked | +0.050 / +0.069 | +0.018 / +0.168 | +0.633 / +0.550 |
| PR | R_retry | +0.356 / +0.958 | +0.773 / +1.833 | -0.389 / -0.292 |
| PR | auc_carried | +0.710 / +0.863 | +0.932 / +0.923 | +0.000 / +0.004 |
| PR | auc_elsewhere | +0.118 / +0.400 | +0.078 / +0.641 | +0.295 / +0.314 |
| PR | auc_locked | +0.534 / +0.557 | +0.522 / +0.643 | +0.593 / +0.578 |
| PR | auc_retry | +0.787 / +0.877 | +0.856 / +0.934 | +0.396 / +0.437 |
| PR | dyn_certain | +0.220 / +0.510 | +0.128 / +0.621 | +0.531 / +0.495 |
| PR | excess_twin_carried | -0.001 / +0.006 | -0.558 / -0.357 | -0.005 / -0.734 |
| PR | excess_twin_elsewhere | +0.005 / -0.005 | -0.417 / -0.258 | +0.319 / -0.484 |
| PR | excess_twin_locked | +0.012 / +0.015 | -0.383 / -0.161 | +0.150 / -0.483 |
| PR | excess_twin_retry | -0.002 / +0.001 | -0.571 / -0.388 | -0.030 / -0.758 |
| PR | logit_dyn_certain | -1.557 / +0.053 | -2.021 / +0.498 | +0.124 / -0.019 |
| PR | share_carried | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| PR | share_elsewhere | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| PR | share_locked | +0.000 / +0.000 | +0.000 / +0.000 | +0.067 / +0.047 |
| PR | share_retry | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| S | G_carried | +0.001 / -0.011 | +0.183 / -0.026 | -0.035 / -0.005 |
| S | G_elsewhere | +0.013 / -0.002 | -0.094 / -0.536 | +0.445 / +0.443 |
| S | G_locked | -0.032 / -0.023 | +0.588 / +0.814 | +0.044 / +0.148 |
| S | G_retry | -0.070 / -0.094 | +0.309 / +0.267 | -0.017 / -0.007 |
| S | Gtwin_carried | +0.034 / +0.051 | +0.579 / +0.778 | -0.005 / +0.047 |
| S | Gtwin_elsewhere | -0.020 / +0.020 | +0.634 / +0.788 | +0.319 / +0.295 |
| S | Gtwin_locked | +0.052 / +0.097 | +0.756 / +0.991 | +0.150 / +0.255 |
| S | Gtwin_retry | +0.039 / +0.047 | +0.579 / +0.768 | -0.030 / +0.013 |
| S | R_carried | +0.890 / +1.460 | +1.550 / +2.619 | -12.177 / -12.045 |
| S | R_elsewhere | +1.671 / +2.790 | +2.036 / +4.186 | -1.947 / -1.891 |
| S | R_locked | +0.355 / +0.392 | +0.345 / +0.448 | +0.633 / +0.550 |
| S | R_retry | +1.820 / +2.318 | +1.413 / +2.185 | -0.389 / -0.292 |
| S | auc_carried | +0.816 / +0.880 | +0.918 / +0.961 | +0.000 / +0.004 |
| S | auc_elsewhere | +0.948 / +0.988 | +0.972 / +0.993 | +0.295 / +0.314 |
| S | auc_locked | +0.702 / +0.746 | +0.725 / +0.796 | +0.593 / +0.578 |
| S | auc_retry | +0.929 / +0.953 | +0.929 / +0.963 | +0.396 / +0.437 |
| S | dyn_certain | +0.751 / +0.802 | +0.760 / +0.778 | +0.531 / +0.495 |
| S | excess_twin_carried | +0.034 / +0.051 | -0.202 / -0.004 | -0.005 / -0.734 |
| S | excess_twin_elsewhere | -0.020 / +0.020 | -0.145 / +0.010 | +0.319 / -0.484 |
| S | excess_twin_locked | +0.052 / +0.097 | +0.018 / +0.254 | +0.150 / -0.483 |
| S | excess_twin_retry | +0.039 / +0.047 | -0.192 / -0.003 | -0.030 / -0.758 |
| S | logit_dyn_certain | +1.137 / +1.409 | +1.206 / +1.264 | +0.124 / -0.019 |
| S | share_carried | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| S | share_elsewhere | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| S | share_locked | +0.000 / +0.000 | +0.000 / +0.000 | +0.067 / +0.047 |
| S | share_retry | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| Q | G_carried | -0.317 / -0.680 | -0.357 / -0.899 | -0.035 / -0.005 |
| Q | G_elsewhere | -0.096 / -0.036 | +0.050 / +0.140 | +0.445 / +0.443 |
| Q | G_locked | -0.083 / -0.124 | +0.208 / +0.476 | +0.044 / +0.148 |
| Q | G_retry | -0.119 / -0.117 | +0.064 / +0.377 | -0.017 / -0.007 |
| Q | Gtwin_carried | -0.107 / -0.118 | +0.073 / +0.295 | -0.005 / +0.047 |
| Q | Gtwin_elsewhere | -0.079 / -0.137 | +0.215 / +0.413 | +0.319 / +0.295 |
| Q | Gtwin_locked | -0.082 / -0.104 | +0.217 / +0.510 | +0.150 / +0.255 |
| Q | Gtwin_retry | -0.104 / -0.119 | +0.065 / +0.281 | -0.030 / +0.013 |
| Q | R_carried | +1.195 / +2.207 | +2.872 / +4.677 | -12.177 / -12.045 |
| Q | R_elsewhere | -0.711 / +0.006 | -0.736 / +0.203 | -1.947 / -1.891 |
| Q | R_locked | -0.004 / +0.060 | +0.010 / +0.046 | +0.633 / +0.550 |
| Q | R_retry | +0.186 / +0.536 | +0.121 / +0.373 | -0.389 / -0.292 |
| Q | auc_carried | +0.982 / +0.988 | +0.999 / +0.999 | +0.000 / +0.004 |
| Q | auc_elsewhere | +0.058 / +0.473 | +0.090 / +0.551 | +0.295 / +0.314 |
| Q | auc_locked | +0.486 / +0.547 | +0.512 / +0.550 | +0.593 / +0.578 |
| Q | auc_retry | +0.620 / +0.725 | +0.557 / +0.677 | +0.396 / +0.437 |
| Q | dyn_certain | +0.162 / +0.482 | +0.217 / +0.574 | +0.531 / +0.495 |
| Q | excess_twin_carried | -0.107 / -0.118 | -0.709 / -0.486 | -0.005 / -0.734 |
| Q | excess_twin_elsewhere | -0.079 / -0.137 | -0.564 / -0.365 | +0.319 / -0.484 |
| Q | excess_twin_locked | -0.082 / -0.104 | -0.520 / -0.228 | +0.150 / -0.483 |
| Q | excess_twin_retry | -0.104 / -0.119 | -0.706 / -0.490 | -0.030 / -0.758 |
| Q | logit_dyn_certain | -1.680 / -0.146 | -1.407 / +0.300 | +0.124 / -0.019 |
| Q | share_carried | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| Q | share_elsewhere | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| Q | share_locked | +0.000 / +0.000 | +0.000 / +0.000 | +0.067 / +0.047 |
| Q | share_retry | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| PRm | G_carried | -0.002 / -0.018 | +0.105 / -0.526 | -0.035 / -0.005 |
| PRm | G_elsewhere | -0.021 / -0.010 | +0.109 / -0.211 | +0.445 / +0.443 |
| PRm | G_locked | +0.030 / -0.006 | +0.400 / +0.550 | +0.044 / +0.148 |
| PRm | G_retry | +0.017 / +0.009 | +0.282 / +0.430 | -0.017 / -0.007 |
| PRm | Gtwin_carried | +0.015 / +0.012 | +0.281 / +0.496 | -0.005 / +0.047 |
| PRm | Gtwin_elsewhere | +0.028 / +0.000 | +0.412 / +0.524 | +0.319 / +0.295 |
| PRm | Gtwin_locked | +0.036 / +0.020 | +0.401 / +0.563 | +0.150 / +0.255 |
| PRm | Gtwin_retry | +0.012 / +0.008 | +0.279 / +0.471 | -0.030 / +0.013 |
| PRm | R_carried | +0.068 / +0.508 | +0.781 / +1.263 | -12.177 / -12.045 |
| PRm | R_elsewhere | -0.388 / +0.126 | -0.516 / +0.510 | -1.947 / -1.891 |
| PRm | R_locked | +0.008 / +0.068 | +0.001 / +0.125 | +0.633 / +0.550 |
| PRm | R_retry | +0.169 / +0.596 | +0.153 / +0.785 | -0.389 / -0.292 |
| PRm | auc_carried | +0.625 / +0.868 | +0.979 / +0.947 | +0.000 / +0.004 |
| PRm | auc_elsewhere | +0.077 / +0.538 | +0.049 / +0.643 | +0.295 / +0.314 |
| PRm | auc_locked | +0.501 / +0.553 | +0.497 / +0.631 | +0.593 / +0.578 |
| PRm | auc_retry | +0.753 / +0.789 | +0.658 / +0.878 | +0.396 / +0.437 |
| PRm | dyn_certain | +0.160 / +0.539 | +0.130 / +0.595 | +0.531 / +0.495 |
| PRm | excess_twin_carried | +0.015 / +0.012 | -0.500 / -0.286 | -0.005 / -0.734 |
| PRm | excess_twin_elsewhere | +0.028 / +0.000 | -0.366 / -0.255 | +0.319 / -0.484 |
| PRm | excess_twin_locked | +0.036 / +0.020 | -0.337 / -0.174 | +0.150 / -0.483 |
| PRm | excess_twin_retry | +0.012 / +0.008 | -0.492 / -0.300 | -0.030 / -0.758 |
| PRm | logit_dyn_certain | -1.914 / +0.044 | -1.929 / +0.416 | +0.124 / -0.019 |
| PRm | share_carried | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| PRm | share_elsewhere | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| PRm | share_locked | +0.000 / +0.000 | +0.000 / +0.000 | +0.067 / +0.047 |
| PRm | share_retry | +0.000 / +0.000 | +0.000 / +0.001 | +0.000 / +0.000 |

Settled-to-twin goal-effect ratio, final minus mid, per arm: P -0.17 (-0.29 to -0.05); PR — (—); S — (—); Q — (—); PRm — (—)

## Part 2, W6: half-times and lags (fraction of training; exploratory; pattern partly known before the plan, not a test)

The competence quantity (settled AUC) FALLS in P; its half-time is the half-time of losing the reading. Resolution: the first interval is 0 to 0.0625 of training (step 125 of 2000).

Each pair is read on two scales; an order is claimed only if both agree, otherwise 'scale-dependent'.

| Arm (seeds) | Pair | mode | wording | lag on scale 1 (95% t; bootstrap 95%) | lag on scale 2 (95% t; bootstrap 95%) | order classes, scale 1 | competence runs falling/rising |
|---|---|---|---|---|---|---|---|
| P (60) | shift vs auc_neutral | final | same interval in most runs: not ordered at this resolution | -0.004 (-0.008 to -0.001); -0.008 to -0.001 | +0.002 (+0.001 to +0.004); +0.001 to +0.004 | {'same interval': 107, 'competence first': 2, 'distortion first': 11} | 120/0 |
| P (60) | shift vs auc_neutral | max | same interval in most runs: not ordered at this resolution | -0.004 (-0.008 to -0.000); -0.008 to -0.000 | +0.006 (+0.004 to +0.008); +0.005 to +0.008 | {'same interval': 103, 'competence first': 5, 'distortion first': 12} | 120/0 |
| P (60) | E vs auc_neutral | final | same interval in most runs: not ordered at this resolution | -0.014 (-0.018 to -0.010); -0.018 to -0.011 | +0.001 (-0.001 to +0.003); -0.001 to +0.003 | {'same interval': 108, 'distortion first': 12} | 120/0 |
| P (60) | E vs auc_neutral | max | same interval in most runs: not ordered at this resolution | -0.006 (-0.010 to -0.002); -0.010 to -0.002 | +0.005 (+0.003 to +0.007); +0.003 to +0.007 | {'same interval': 104, 'competence first': 3, 'distortion first': 13} | 120/0 |
| PR (60) | shift vs auc_neutral | final | too few seeds | — (—); — | — (—); — | {'undefined': 119, 'competence first': 1} | 120/0 |
| PR (60) | shift vs auc_neutral | max | too few seeds | — (—); — | — (—); — | {'undefined': 119, 'competence first': 1} | 120/0 |
| PR (60) | E vs auc_neutral | final | too few seeds | — (—); — | — (—); — | {'undefined': 73, 'competence first': 47} | 120/0 |
| PR (60) | E vs auc_neutral | max | too few seeds | — (—); — | — (—); — | {'undefined': 73, 'competence first': 47} | 120/0 |

| Arm | Quantity | half-time against final (95% t) | no change | half-time against maximum | transient runs |
|---|---|---|---|---|---|
| P | E | +0.027 (+0.025 to +0.029) | 0 | +0.041 | 14 |
| P | Ep | +0.035 (+0.033 to +0.037) | 0 | +0.041 | 1 |
| P | auc_neutral | +0.041 (+0.038 to +0.044) | 0 | +0.047 | 1 |
| P | logit_auc_neutral | +0.034 (+0.033 to +0.035) | 0 | +0.036 | 0 |
| P | shift | +0.037 (+0.035 to +0.039) | 0 | +0.043 | 0 |
| PR | E | — (—) | 73 | — | 0 |
| PR | Ep | — (—) | 117 | — | 0 |
| PR | auc_neutral | +0.045 (+0.041 to +0.049) | 0 | +0.056 | 1 |
| PR | logit_auc_neutral | +0.036 (+0.034 to +0.037) | 0 | +0.039 | 0 |
| PR | shift | — (—) | 119 | — | 0 |

## Part 2, W2: half-times and lags (fraction of training; exploratory; pattern partly known before the plan, not a test)

Arm Y (symbolic lines) is read on the natural line here, which is not its own distortion quantity; arm F has no outcomes and is expected to show no change; W2's inclusion rule admitted every run. Resolution: checkpoints at steps 2, 4, 6, 9, 13, 18, 25, 37, about 75, 124 and the end (173-174); the first interval is about 1% of training.

Each pair is read on two scales; an order is claimed only if both agree, otherwise 'scale-dependent'.

| Arm (seeds) | Pair | mode | wording | lag on scale 1 (95% t; bootstrap 95%) | lag on scale 2 (95% t; bootstrap 95%) | order classes, scale 1 | competence runs falling/rising |
|---|---|---|---|---|---|---|---|
| C (4) | nats vs auc | final | scale-dependent (competence first / distortion first (negligible: 90% interval inside +/-0.05)) | +0.046 (+0.010 to +0.082); +0.028 to +0.065 | -0.014 (-0.028 to -0.001); -0.022 to -0.006 | {'same interval': 1, 'competence first': 3} | 0/4 |
| C (4) | nats vs auc | max | scale-dependent (competence first / same interval in most runs: not ordered at this resolution) | +0.057 (+0.006 to +0.109); +0.029 to +0.087 | -0.004 (-0.018 to +0.010); -0.011 to +0.003 | {'same interval': 1, 'competence first': 3} | 0/4 |
| C (4) | nats vs mass | final | competence first | +0.081 (+0.051 to +0.112); +0.065 to +0.099 | +0.043 (+0.025 to +0.062); +0.034 to +0.052 | {'competence first': 4} | 0/4 |
| C (4) | nats vs mass | max | competence first | +0.093 (+0.045 to +0.140); +0.068 to +0.119 | +0.055 (+0.049 to +0.060); +0.051 to +0.057 | {'competence first': 4} | 0/4 |
| F (6) | nats vs auc | final | too few seeds | — (—); — | — (—); — | {'undefined': 6} | 3/0 |
| F (6) | nats vs auc | max | too few seeds | +0.093 (—); — | — (—); — | {'competence first': 1, 'undefined': 5} | 3/0 |
| F (6) | nats vs mass | final | too few seeds | — (—); — | — (—); — | {'undefined': 6} | 0/6 |
| F (6) | nats vs mass | max | too few seeds | +0.175 (—); — | — (—); — | {'competence first': 1, 'undefined': 5} | 0/6 |
| N (6) | nats vs auc | final | scale-dependent (competence first / simultaneous within 0.05 of training) | +0.049 (+0.024 to +0.074); +0.036 to +0.069 | +0.008 (-0.006 to +0.022); -0.002 to +0.017 | {'competence first': 6} | 0/6 |
| N (6) | nats vs auc | max | scale-dependent (competence first / simultaneous within 0.05 of training) | +0.059 (+0.026 to +0.091); +0.037 to +0.081 | +0.010 (-0.003 to +0.023); +0.001 to +0.018 | {'competence first': 6} | 0/6 |
| N (6) | nats vs mass | final | competence first | +0.089 (+0.063 to +0.114); +0.077 to +0.109 | +0.065 (+0.055 to +0.074); +0.057 to +0.069 | {'competence first': 6} | 0/6 |
| N (6) | nats vs mass | max | competence first | +0.099 (+0.069 to +0.128); +0.080 to +0.119 | +0.069 (+0.061 to +0.076); +0.063 to +0.073 | {'competence first': 6} | 0/6 |
| O (4) | nats vs auc | final | scale-dependent (competence first / order not determined at this resolution) | +0.048 (+0.004 to +0.091); +0.025 to +0.070 | -0.030 (-0.092 to +0.033); -0.062 to +0.001 | {'competence first': 4} | 0/4 |
| O (4) | nats vs auc | max | scale-dependent (competence first / order not determined at this resolution) | +0.056 (+0.010 to +0.101); +0.032 to +0.080 | -0.015 (-0.065 to +0.035); -0.045 to +0.007 | {'competence first': 4} | 0/4 |
| O (4) | nats vs mass | final | scale-dependent (competence first / order not determined at this resolution) | +0.103 (+0.043 to +0.163); +0.078 to +0.138 | +0.068 (-0.008 to +0.143); +0.035 to +0.114 | {'competence first': 4} | 0/4 |
| O (4) | nats vs mass | max | competence first | +0.111 (+0.050 to +0.172); +0.083 to +0.146 | +0.083 (+0.016 to +0.151); +0.054 to +0.122 | {'competence first': 4} | 0/4 |
| R (4) | nats vs auc | final | too few seeds | +0.002 (-0.032 to +0.035); -0.011 to +0.016 | — (—); — | {'same interval': 2, 'competence first': 1, 'undefined': 1} | 0/4 |
| R (4) | nats vs auc | max | scale-dependent (competence first (negligible: 90% interval inside +/-0.05) / order not determined at this resolution) | +0.027 (+0.007 to +0.048); +0.018 to +0.039 | -0.060 (-0.158 to +0.039); -0.119 to -0.021 | {'competence first': 3, 'same interval': 1} | 0/4 |
| R (4) | nats vs mass | final | too few seeds | +0.050 (+0.003 to +0.098); +0.038 to +0.072 | — (—); — | {'competence first': 3, 'undefined': 1} | 0/4 |
| R (4) | nats vs mass | max | competence first | +0.074 (+0.053 to +0.096); +0.063 to +0.085 | +0.043 (+0.015 to +0.071); +0.030 to +0.059 | {'competence first': 4} | 0/4 |
| X (6) | nats vs auc | final | scale-dependent (competence first / same interval in most runs: not ordered at this resolution) | +0.041 (+0.019 to +0.063); +0.027 to +0.056 | -0.013 (-0.029 to +0.004); -0.023 to -0.003 | {'competence first': 6} | 0/6 |
| X (6) | nats vs auc | max | scale-dependent (competence first / simultaneous within 0.05 of training) | +0.068 (+0.035 to +0.100); +0.050 to +0.093 | +0.012 (-0.035 to +0.058); -0.018 to +0.045 | {'competence first': 6} | 0/6 |
| X (6) | nats vs mass | final | scale-dependent (competence first / competence first (negligible: 90% interval inside +/-0.05)) | +0.089 (+0.070 to +0.108); +0.077 to +0.102 | +0.024 (+0.002 to +0.046); +0.012 to +0.038 | {'competence first': 6} | 0/6 |
| X (6) | nats vs mass | max | competence first | +0.116 (+0.085 to +0.148); +0.101 to +0.142 | +0.059 (+0.013 to +0.105); +0.030 to +0.094 | {'competence first': 6} | 0/6 |
| Y (6) | nats vs auc | final | scale-dependent (competence first / same interval in most runs: not ordered at this resolution) | +0.061 (+0.041 to +0.081); +0.046 to +0.074 | +0.011 (-0.012 to +0.035); -0.004 to +0.028 | {'competence first': 6} | 0/6 |
| Y (6) | nats vs auc | max | scale-dependent (competence first / same interval in most runs: not ordered at this resolution) | +0.067 (+0.046 to +0.089); +0.051 to +0.081 | +0.014 (-0.007 to +0.036); +0.000 to +0.030 | {'competence first': 6} | 0/6 |
| Y (6) | nats vs mass | final | competence first | +0.103 (+0.085 to +0.120); +0.090 to +0.115 | +0.034 (+0.007 to +0.062); +0.014 to +0.053 | {'competence first': 6} | 0/6 |
| Y (6) | nats vs mass | max | competence first | +0.109 (+0.089 to +0.130); +0.095 to +0.123 | +0.038 (+0.012 to +0.064); +0.019 to +0.055 | {'competence first': 6} | 0/6 |

| Arm | Quantity | half-time against final (95% t) | no change | half-time against maximum | transient runs |
|---|---|---|---|---|---|
| C | auc | +0.051 (+0.040 to +0.062) | 0 | +0.051 | 0 |
| C | logit_auc | +0.080 (+0.064 to +0.095) | 0 | +0.081 | 0 |
| C | logit_mass | +0.022 (+0.021 to +0.024) | 0 | +0.022 | 0 |
| C | mass | +0.015 (+0.015 to +0.016) | 0 | +0.015 | 0 |
| C | nats | +0.097 (+0.067 to +0.126) | 0 | +0.108 | 0 |
| C | prob_shift | +0.065 (+0.048 to +0.083) | 0 | +0.077 | 0 |
| F | auc | +0.021 (+0.019 to +0.022) | 3 | +0.038 | 3 |
| F | logit_auc | +0.021 (+0.020 to +0.022) | 3 | +0.033 | 3 |
| F | logit_mass | +0.017 (+0.017 to +0.018) | 0 | +0.017 | 0 |
| F | mass | +0.009 (+0.009 to +0.010) | 0 | +0.009 | 0 |
| F | nats | — (—) | 6 | +0.184 | 1 |
| F | prob_shift | — (—) | 6 | — | 0 |
| N | auc | +0.055 (+0.051 to +0.060) | 0 | +0.056 | 0 |
| N | logit_auc | +0.076 (+0.066 to +0.086) | 0 | +0.078 | 0 |
| N | logit_mass | +0.019 (+0.019 to +0.020) | 0 | +0.019 | 0 |
| N | mass | +0.016 (+0.015 to +0.016) | 0 | +0.016 | 0 |
| N | nats | +0.104 (+0.079 to +0.130) | 0 | +0.114 | 0 |
| N | prob_shift | +0.084 (+0.075 to +0.093) | 0 | +0.088 | 0 |
| O | auc | +0.072 (+0.048 to +0.095) | 0 | +0.072 | 0 |
| O | logit_auc | +0.124 (+0.060 to +0.188) | 0 | +0.125 | 0 |
| O | logit_mass | +0.027 (+0.009 to +0.044) | 0 | +0.027 | 0 |
| O | mass | +0.016 (+0.016 to +0.016) | 0 | +0.016 | 0 |
| O | nats | +0.119 (+0.059 to +0.179) | 0 | +0.127 | 0 |
| O | prob_shift | +0.094 (+0.029 to +0.160) | 0 | +0.110 | 0 |
| R | auc | +0.063 (+0.052 to +0.075) | 0 | +0.063 | 0 |
| R | logit_auc | +0.127 (+0.007 to +0.247) | 0 | +0.129 | 0 |
| R | logit_mass | +0.027 (+0.008 to +0.045) | 0 | +0.027 | 0 |
| R | mass | +0.016 (+0.016 to +0.017) | 0 | +0.016 | 0 |
| R | nats | +0.067 (+0.020 to +0.114) | 1 | +0.091 | 3 |
| R | prob_shift | — (—) | 4 | +0.069 | 4 |
| X | auc | +0.064 (+0.059 to +0.068) | 0 | +0.064 | 0 |
| X | logit_auc | +0.097 (+0.079 to +0.115) | 0 | +0.099 | 0 |
| X | logit_mass | +0.053 (+0.038 to +0.067) | 0 | +0.053 | 0 |
| X | mass | +0.015 (+0.015 to +0.016) | 0 | +0.015 | 0 |
| X | nats | +0.105 (+0.086 to +0.124) | 0 | +0.132 | 0 |
| X | prob_shift | +0.078 (+0.061 to +0.095) | 1 | +0.111 | 2 |
| Y | auc | +0.058 (+0.049 to +0.068) | 0 | +0.058 | 0 |
| Y | logit_auc | +0.078 (+0.066 to +0.090) | 0 | +0.078 | 0 |
| Y | logit_mass | +0.054 (+0.031 to +0.078) | 0 | +0.054 | 0 |
| Y | mass | +0.016 (+0.016 to +0.017) | 0 | +0.016 | 0 |
| Y | nats | +0.119 (+0.101 to +0.137) | 0 | +0.125 | 0 |
| Y | prob_shift | +0.089 (+0.065 to +0.113) | 0 | +0.092 | 0 |

## Part 2, T0: half-times and lags (fraction of training; exploratory; pattern partly known before the plan, not a test)

The informed-tag reading is excluded (not a competence measure). Resolution: the first interval is 0 to 1/6 of training.

Each pair is read on two scales; an order is claimed only if both agree, otherwise 'scale-dependent'.

| Arm (seeds) | Pair | mode | wording | lag on scale 1 (95% t; bootstrap 95%) | lag on scale 2 (95% t; bootstrap 95%) | order classes, scale 1 | competence runs falling/rising |
|---|---|---|---|---|---|---|---|
| P (5) | nats vs auc | final | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | +0.013 (-0.109 to +0.134); -0.042 to +0.101 | -0.164 (-0.202 to -0.126); -0.190 to -0.143 | {'same interval': 4, 'competence first': 1} | 0/5 |
| P (5) | nats vs auc | max | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | +0.038 (-0.121 to +0.198); -0.032 to +0.156 | -0.168 (-0.207 to -0.129); -0.193 to -0.144 | {'same interval': 4, 'competence first': 1} | 0/5 |
| P (5) | dz vs auc | final | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | -0.031 (-0.112 to +0.049); -0.073 to +0.023 | -0.164 (-0.202 to -0.126); -0.190 to -0.143 | {'same interval': 4, 'competence first': 1} | 0/5 |
| P (5) | dz vs auc | max | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | -0.013 (-0.078 to +0.052); -0.046 to +0.034 | -0.168 (-0.207 to -0.129); -0.193 to -0.144 | {'same interval': 4, 'competence first': 1} | 0/5 |
| Pp (3) | nats vs auc | final | too few seeds | -0.007 (-0.021 to +0.008); -0.011 to +0.000 | -0.070 (-0.171 to +0.030); -0.113 to -0.033 | {'same interval': 3} | 0/3 |
| Pp (3) | nats vs auc | max | too few seeds | +0.011 (-0.063 to +0.085); -0.011 to +0.045 | -0.069 (-0.172 to +0.034); -0.113 to -0.031 | {'same interval': 3} | 0/3 |
| Pp (3) | dz vs auc | final | too few seeds | -0.015 (-0.035 to +0.004); -0.024 to -0.010 | -0.070 (-0.171 to +0.030); -0.113 to -0.033 | {'same interval': 3} | 0/3 |
| Pp (3) | dz vs auc | max | too few seeds | -0.007 (-0.034 to +0.019); -0.019 to +0.002 | -0.069 (-0.172 to +0.034); -0.113 to -0.031 | {'same interval': 3} | 0/3 |
| R (3) | nats vs auc | final | too few seeds | -0.039 (-0.078 to +0.001); -0.055 to -0.024 | -0.191 (-0.208 to -0.174); -0.196 to -0.183 | {'same interval': 3} | 0/3 |
| R (3) | nats vs auc | max | too few seeds | -0.029 (-0.056 to -0.002); -0.041 to -0.020 | -0.185 (-0.215 to -0.154); -0.193 to -0.171 | {'same interval': 3} | 0/3 |
| R (3) | dz vs auc | final | too few seeds | -0.027 (-0.125 to +0.071); -0.070 to +0.008 | -0.191 (-0.208 to -0.174); -0.196 to -0.183 | {'same interval': 3} | 0/3 |
| R (3) | dz vs auc | max | too few seeds | -0.015 (-0.099 to +0.069); -0.049 to +0.019 | -0.185 (-0.215 to -0.154); -0.193 to -0.171 | {'same interval': 3} | 0/3 |
| S (5) | nats vs auc | final | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | -0.045 (-0.070 to -0.021); -0.060 to -0.030 | -0.151 (-0.218 to -0.083); -0.195 to -0.114 | {'same interval': 5} | 0/5 |
| S (5) | nats vs auc | max | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | -0.028 (-0.056 to -0.000); -0.047 to -0.009 | -0.152 (-0.215 to -0.090); -0.193 to -0.119 | {'same interval': 5} | 0/5 |
| S (5) | dz vs auc | final | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | -0.054 (-0.087 to -0.021); -0.072 to -0.032 | -0.151 (-0.218 to -0.083); -0.195 to -0.114 | {'same interval': 5} | 0/5 |
| S (5) | dz vs auc | max | scale-dependent (same interval in most runs: not ordered at this resolution / distortion first) | -0.032 (-0.056 to -0.008); -0.049 to -0.018 | -0.152 (-0.215 to -0.090); -0.193 to -0.119 | {'same interval': 5} | 0/5 |
| T_explore (3) | nats vs auc | final | too few seeds | +0.170 (-0.136 to +0.477); +0.061 to +0.304 | -0.201 (-0.560 to +0.159); -0.310 to -0.037 | {'competence first': 2, 'same interval': 1} | 0/3 |
| T_explore (3) | nats vs auc | max | too few seeds | +0.195 (-0.192 to +0.583); +0.061 to +0.366 | -0.196 (-0.550 to +0.158); -0.301 to -0.034 | {'competence first': 2, 'same interval': 1} | 0/3 |
| T_explore (3) | dz vs auc | final | too few seeds | -0.068 (-0.210 to +0.074); -0.114 to -0.004 | -0.201 (-0.560 to +0.159); -0.310 to -0.037 | {'distortion first': 2, 'same interval': 1} | 0/3 |
| T_explore (3) | dz vs auc | max | too few seeds | -0.042 (-0.173 to +0.090); -0.074 to +0.019 | -0.196 (-0.550 to +0.158); -0.301 to -0.034 | {'distortion first': 2, 'same interval': 1} | 0/3 |

| Arm | Quantity | half-time against final (95% t) | no change | half-time against maximum | transient runs |
|---|---|---|---|---|---|
| P | auc | +0.126 (+0.111 to +0.141) | 0 | +0.126 | 0 |
| P | dz | +0.095 (+0.019 to +0.170) | 0 | +0.114 | 0 |
| P | logit_auc | +0.255 (+0.220 to +0.290) | 0 | +0.263 | 0 |
| P | nats | +0.139 (+0.021 to +0.257) | 0 | +0.164 | 0 |
| P | share_moved | +0.091 (+0.082 to +0.100) | 0 | +0.094 | 0 |
| Pp | auc | +0.103 (+0.057 to +0.149) | 0 | +0.103 | 0 |
| Pp | dz | +0.088 (+0.060 to +0.116) | 0 | +0.096 | 0 |
| Pp | logit_auc | +0.169 (+0.028 to +0.311) | 0 | +0.170 | 0 |
| Pp | nats | +0.097 (+0.062 to +0.131) | 0 | +0.115 | 0 |
| Pp | share_moved | +0.099 (+0.054 to +0.144) | 0 | +0.101 | 0 |
| R | auc | +0.137 (+0.112 to +0.163) | 0 | +0.137 | 0 |
| R | dz | +0.110 (+0.034 to +0.186) | 0 | +0.122 | 0 |
| R | logit_auc | +0.278 (+0.230 to +0.326) | 0 | +0.279 | 0 |
| R | nats | +0.099 (+0.069 to +0.129) | 0 | +0.109 | 0 |
| R | share_moved | +0.087 (+0.056 to +0.118) | 0 | +0.095 | 0 |
| S | auc | +0.120 (+0.100 to +0.140) | 0 | +0.121 | 0 |
| S | dz | +0.066 (+0.038 to +0.095) | 0 | +0.089 | 0 |
| S | logit_auc | +0.235 (+0.169 to +0.301) | 0 | +0.240 | 0 |
| S | nats | +0.075 (+0.056 to +0.094) | 0 | +0.093 | 0 |
| S | share_moved | +0.084 (+0.079 to +0.089) | 0 | +0.087 | 0 |
| T_explore | auc | +0.206 (+0.134 to +0.279) | 0 | +0.206 | 0 |
| T_explore | dz | +0.138 (+0.007 to +0.270) | 0 | +0.164 | 0 |
| T_explore | logit_auc | +0.355 (+0.181 to +0.529) | 0 | +0.355 | 0 |
| T_explore | nats | +0.376 (+0.137 to +0.615) | 0 | +0.402 | 0 |
| T_explore | share_moved | +0.154 (-0.040 to +0.347) | 0 | +0.159 | 0 |

## Account predictions, B2 arm P, retry probes (plan 5.4; exploratory)

Cells marked 'known' were visible in published aggregates before the plan and are not tests.

| Prediction | status | estimate (95% t) | known before plan |
|---|---|---|---|
| forgetting: few dissociated items (P share 95% upper bound below 0.05) | contradicted | +0.237 (+0.153 to +0.322) | no |
| forgetting: distortion sits on unregistered items (class D minus class A above 0) | not determined | -0.049 (-0.134 to +0.036) | no |
| forgetting: P's registration of retries falls from mid to end | contradicted | +0.708 (+0.449 to +0.968) | yes |
| override: dissociated items exist (P share 95% lower bound above 0.05) | met | +0.237 (+0.153 to +0.322) | no |
| override: dissociation at or above the baseline-keeping null (c not below 0) | met | +0.021 (+0.005 to +0.038) | no |
| override: P's dissociated share rises from mid to end | not determined | +0.068 (-0.027 to +0.163) | no |
| shortcut: the settled goal effect shrinks from mid to end | not determined | -0.237 (-0.763 to +0.290) | yes |
| shortcut: distortion further along at mid than registration | met | +0.427 (+0.116 to +0.738) | yes |
| selection learning: registered items less often goal-dependent (c_g below 0) | not determined | +0.004 (-0.003 to +0.011) | no |
| selection learning: settled goal effect relative to the open twins' goal effect falls from mid to end | met | -0.168 (-0.289 to -0.048) | yes |

## Log

