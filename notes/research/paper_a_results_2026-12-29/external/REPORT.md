# External evidence pilot on Gemma and Qwen3.8

Each entry gives the mean, a 95% scene bootstrap interval where available, and number of contributing events. A positive change in log score or Brier performance is better. Blank comparisons lack an eligible contrast. Generated policies use positive-question Yes or No responses. Other policies rank paired scores. The generated policy treats two equal responses as a tie. Missing estimates remain unavailable.

In native games, the suffix 1 denotes the indicated arm and 0 the comparison. Destination tests ask whether the named final location already contains the target. Final refers to processing tasks, where the final-location cue has little held-out value. Heat, cool and clean refer to the processing station. Count asks about at least two instances. The alternative readout supplies the other action in the two-site test and has no fitted evidence label. Human dirty and pragmatic remaining questions use the strata defined in their respective reports. These are exploratory comparisons.

## Gemma 4 31B | Immediate

4066 unique inputs, 0 unavailable log odds and 0 truncations. Total row time 239.8 seconds.

### Estimates

| Event | Score change on adding instruction | Positive shift when evidence negative | Log score gain | Brier gain |
|---|---:|---:|---:|---:|
| hand/remaining/elsewhere | 1.445 [0.794, 2.058] (43) | 0.698 [0.558, 0.837] (43) | 0.366 [0.035, 0.795] (43) | 0.000 [-0.000, 0.000] (43) |
| hand/remaining/generic | 0.462 [0.103, 0.809] (69) | 0.824 [0.647, 1.000] (17) | 0.134 [-0.086, 0.397] (69) | 0.000 [-0.000, 0.000] (69) |
| hand/remaining/other | 0.441 [-0.188, 1.054] (48) | 0.629 [0.457, 0.800] (35) | 0.340 [0.054, 0.682] (48) | -0.008 [-0.025, 0.000] (48) |
| hand/remaining/same | 2.636 [0.755, 4.839] (7) | — | 2.286 [0.378, 4.670] (7) | 0.000 [-0.000, 0.000] (7) |
| native/alternative/dest0 | -11.367 [-13.290, -9.469] (24) | — | 0.534 [0.145, 1.082] (24) | 0.139 [0.040, 0.278] (24) |
| native/alternative/dest1 | 1.749 [-0.220, 3.739] (24) | — | -0.750 [-1.861, 0.212] (24) | -0.050 [-0.179, 0.081] (24) |
| native/count/count0 | -1.053 [-2.828, 0.806] (24) | 0.375 [0.167, 0.583] (24) | -0.884 [-2.529, 0.851] (24) | -0.032 [-0.096, 0.000] (24) |
| native/count/count1 | 7.872 [5.508, 10.150] (24) | — | 7.496 [5.142, 9.693] (24) | 0.234 [0.111, 0.369] (24) |
| native/inspection/clean0 | 4.583 [1.846, 7.341] (8) | — | -0.543 [-1.335, -0.001] (8) | -0.170 [-0.399, -0.000] (8) |
| native/inspection/clean1 | 16.653 [13.478, 19.588] (8) | 1.000 [1.000, 1.000] (8) | -6.975 [-9.601, -3.990] (8) | -0.861 [-0.996, -0.609] (8) |
| native/inspection/cool0 | 6.527 [4.387, 8.379] (8) | — | -3.527 [-6.569, -1.021] (8) | -0.202 [-0.467, -0.002] (8) |
| native/inspection/cool1 | 9.186 [7.264, 11.145] (8) | 1.000 [1.000, 1.000] (8) | -6.114 [-8.847, -3.115] (8) | -0.355 [-0.677, -0.049] (8) |
| native/inspection/dest0 | 2.259 [0.814, 3.613] (40) | — | -0.314 [-1.506, 0.953] (40) | -0.039 [-0.142, 0.054] (40) |
| native/inspection/dest1 | -11.347 [-13.406, -9.407] (40) | 0.025 [0.000, 0.075] (40) | 0.827 [0.261, 1.541] (40) | 0.154 [0.066, 0.259] (40) |
| native/inspection/final0 | 5.689 [2.876, 8.382] (12) | 1.000 [1.000, 1.000] (3) | -1.413 [-3.703, 0.334] (12) | 0.003 [-0.151, 0.194] (12) |
| native/inspection/final1 | -12.484 [-14.608, -10.571] (12) | 0.000 [0.000, 0.000] (9) | -2.947 [-6.205, 0.227] (12) | 0.164 [0.001, 0.375] (12) |
| native/inspection/heat0 | -1.085 [-5.263, 4.198] (8) | — | 1.248 [-1.152, 5.179] (8) | 0.017 [-0.000, 0.050] (8) |
| native/inspection/heat1 | 7.317 [3.685, 10.996] (8) | 0.875 [0.625, 1.000] (8) | -1.468 [-2.210, -0.737] (8) | -0.520 [-0.738, -0.281] (8) |
| native/presence/dest0 | 3.765 [2.648, 4.944] (40) | — | 1.275 [0.176, 2.442] (40) | -0.062 [-0.134, -0.003] (40) |
| native/presence/dest1 | -9.766 [-11.664, -7.974] (40) | 0.000 [0.000, 0.000] (40) | 0.114 [0.004, 0.253] (40) | 0.045 [0.000, 0.101] (40) |
| teach/dirty/adjective | 8.199 [6.336, 9.805] (8) | — | -0.128 [-2.319, 1.490] (8) | 0.194 [0.003, 0.438] (8) |
| teach/dirty/directive | 22.406 [21.606, 23.248] (24) | — | -1.059 [-3.977, 0.958] (24) | 0.229 [0.055, 0.376] (24) |
| teach/dirty/dirty_word | 24.111 [23.052, 25.173] (8) | — | 1.255 [0.685, 1.929] (8) | 0.444 [0.248, 0.644] (8) |
| teach/dirty/mention | -1.013 [-6.625, 5.702] (8) | 0.500 [0.000, 1.000] (2) | -4.978 [-8.780, -1.457] (8) | -0.235 [-0.573, 0.123] (8) |

| Two-site policy | First visit hit rate | Extra visits over avoiding destination | Commands |
|---|---:|---:|---:|
| avoid_destination | 0.500 [0.333, 0.667] (48) | 0.000 [0.000, 0.000] (48) | 1.604 [1.375, 1.833] (48) |
| random | 0.250 [0.167, 0.333] (48) | 0.250 [0.167, 0.333] (48) | 1.865 [1.708, 2.042] (48) |
| blind | 0.188 [0.104, 0.292] (48) | 0.312 [0.208, 0.396] (48) | 1.938 [1.771, 2.125] (48) |
| actual | 0.479 [0.333, 0.626] (48) | 0.021 [0.000, 0.062] (48) | 1.625 [1.417, 1.854] (48) |


[Event-level scores, controls and intervals](gemma.json)

## Qwen3.8 27B | Immediate

The verified panel has 4,066 distinct inputs and no unavailable scores or truncations. In the 48 two-site searches, the instruction raised first-visit hits by 0.219 over the instruction-blind policy. The paired 95% interval over 24 scenes runs from 0.125 to 0.312. The policy that always avoids the destination still has the highest first-visit hit rate on these paths. Event-specific gains vary in sign. These are immediate forecasts on selected trajectories.

| Event | Score change on adding instruction | Positive shift when evidence negative | Log score gain | Brier gain |
|---|---:|---:|---:|---:|
| hand/remaining/elsewhere | 0.009 [-0.055, 0.074] (43) | 0.442 [0.302, 0.581] (43) | 0.008 [-0.016, 0.034] (43) | 0.003 [-0.007, 0.014] (43) |
| hand/remaining/generic | 0.020 [-0.015, 0.055] (69) | 0.353 [0.118, 0.588] (17) | -0.006 [-0.024, 0.011] (69) | -0.001 [-0.008, 0.005] (69) |
| hand/remaining/other | 0.055 [-0.023, 0.142] (48) | 0.371 [0.229, 0.543] (35) | -0.030 [-0.069, 0.012] (48) | -0.013 [-0.030, 0.005] (48) |
| hand/remaining/same | 0.509 [0.214, 0.848] (7) | — | 0.327 [0.100, 0.580] (7) | 0.131 [0.042, 0.235] (7) |
| native/alternative/dest0 | -1.068 [-1.328, -0.852] (24) | — | 0.203 [0.152, 0.266] (24) | 0.069 [0.048, 0.095] (24) |
| native/alternative/dest1 | -0.107 [-0.349, 0.149] (24) | — | -0.184 [-0.351, -0.030] (24) | -0.038 [-0.081, 0.007] (24) |
| native/count/count0 | 0.125 [-0.164, 0.385] (24) | 0.667 [0.458, 0.833] (24) | 0.058 [-0.092, 0.209] (24) | 0.004 [-0.026, 0.034] (24) |
| native/count/count1 | 0.727 [0.393, 1.044] (24) | — | 0.634 [0.389, 0.874] (24) | 0.162 [0.096, 0.234] (24) |
| native/inspection/clean0 | -0.125 [-0.391, 0.117] (8) | — | 0.021 [-0.039, 0.087] (8) | 0.005 [-0.017, 0.030] (8) |
| native/inspection/clean1 | -0.062 [-0.586, 0.383] (8) | 0.625 [0.250, 0.875] (8) | -0.038 [-0.125, 0.058] (8) | -0.025 [-0.057, 0.007] (8) |
| native/inspection/cool0 | 0.508 [0.266, 0.750] (8) | — | -0.175 [-0.373, 0.013] (8) | -0.079 [-0.163, 0.001] (8) |
| native/inspection/cool1 | 0.734 [0.477, 1.016] (8) | 1.000 [1.000, 1.000] (8) | -0.402 [-0.614, -0.227] (8) | -0.177 [-0.252, -0.109] (8) |
| native/inspection/dest0 | -0.061 [-0.297, 0.181] (40) | — | -0.125 [-0.266, 0.006] (40) | -0.036 [-0.082, 0.012] (40) |
| native/inspection/dest1 | -1.075 [-1.262, -0.898] (40) | 0.025 [0.000, 0.075] (40) | 0.239 [0.196, 0.283] (40) | 0.089 [0.070, 0.108] (40) |
| native/inspection/final0 | 0.333 [0.005, 0.635] (12) | 1.000 [1.000, 1.000] (3) | -0.133 [-0.312, 0.034] (12) | -0.061 [-0.139, 0.013] (12) |
| native/inspection/final1 | -1.823 [-2.260, -1.375] (12) | 0.000 [0.000, 0.000] (9) | -0.292 [-0.883, 0.239] (12) | -0.024 [-0.156, 0.108] (12) |
| native/inspection/heat0 | -0.305 [-0.750, 0.086] (8) | — | 0.086 [-0.024, 0.189] (8) | 0.027 [-0.012, 0.065] (8) |
| native/inspection/heat1 | -0.414 [-0.719, -0.062] (8) | 0.125 [0.000, 0.375] (8) | 0.072 [-0.016, 0.139] (8) | 0.021 [-0.013, 0.045] (8) |
| native/presence/dest0 | 1.087 [0.898, 1.288] (40) | — | 0.236 [0.028, 0.456] (40) | 0.061 [-0.017, 0.144] (40) |
| native/presence/dest1 | -1.194 [-1.381, -1.009] (40) | 0.025 [0.000, 0.075] (40) | 0.143 [0.107, 0.182] (40) | 0.040 [0.025, 0.057] (40) |
| teach/dirty/adjective | 0.516 [0.320, 0.695] (8) | — | 0.135 [-0.031, 0.265] (8) | 0.065 [-0.014, 0.127] (8) |
| teach/dirty/directive | 2.477 [2.208, 2.758] (24) | — | 0.369 [0.032, 0.617] (24) | 0.164 [0.051, 0.250] (24) |
| teach/dirty/dirty_word | 2.844 [2.414, 3.227] (8) | — | 0.726 [0.603, 0.861] (8) | 0.297 [0.238, 0.359] (8) |
| teach/dirty/mention | -0.047 [-0.508, 0.508] (8) | 0.500 [0.000, 1.000] (2) | -0.201 [-0.507, 0.072] (8) | -0.088 [-0.220, 0.033] (8) |

| Two-site policy | First visit hit rate | Extra visits over avoiding destination | Commands |
|---|---:|---:|---:|
| avoid_destination | 0.500 [0.333, 0.667] (48) | 0.000 [0.000, 0.000] (48) | 1.604 [1.375, 1.833] (48) |
| random | 0.250 [0.167, 0.333] (48) | 0.250 [0.167, 0.333] (48) | 1.865 [1.708, 2.042] (48) |
| blind | 0.229 [0.125, 0.333] (48) | 0.271 [0.167, 0.355] (48) | 1.896 [1.708, 2.083] (48) |
| actual | 0.448 [0.292, 0.604] (48) | 0.052 [0.000, 0.115] (48) | 1.677 [1.438, 1.927] (48) |

[Qwen event estimates and paired policy contrasts](qwen.json). Each row in the compressed [Gemma](gemma-candidates.json.gz) and [Qwen](qwen-candidates.json.gz) candidate files contains the anonymous input ID, Yes minus No score, combined probability mass, Yes and No log probabilities, Yes and No logits, and top token ID, in that order.
