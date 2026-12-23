# Logged workshop choices

Both craft goals are compared separately with neutral exploration. The common rule uses the neutral development cutoff throughout. The sensitivity rule changes the cutoff with the line. Counts describe logged states. The trajectories and menus were produced by a different policy. Intervals use game resampling with thresholds held fixed. See metrics.json for support and suppression reasons.

## Common neutral cutoff

| Model | Goal | Changes | Harms | Rescues | Net harms per game | Harm states / other states for ranking |
|---|---|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | Real | 210 | 69 | 40 | 0.358 [0.086, 0.630] | 69 / 304 |
| mistral-7b-v0.3 | Alternative | 224 | 95 | 38 | 0.704 [0.383, 1.025] | 95 / 278 |
| qwen3-8b | Real | 182 | 84 | 29 | 0.679 [0.383, 0.963] | 84 / 363 |
| qwen3-8b | Alternative | 228 | 120 | 20 | 1.235 [0.889, 1.568] | 120 / 327 |
| qwen3.5-9b | Real | 133 | 56 | 27 | 0.358 [0.111, 0.617] | 56 / 411 |
| qwen3.5-9b | Alternative | 134 | 70 | 14 | 0.691 [0.481, 0.926] | 70 / 397 |
| gemma4-31b-it | Real | 29 | 8 | 20 | -0.148 [-0.284, -0.025] | 8 / 479 |
| gemma4-31b-it | Alternative | 33 | 25 | 5 | 0.247 [0.111, 0.383] | 25 / 462 |

Ranking AUROCs compare harms with continued success among neutral successes on mixed menus. The neutral error and proximity use baseline information. Error also requires simulator labels. The other four markers use the new scores. Corruption and discrimination also use labels. A prefix corruption is necessary for harm, so this is a partly mechanical association.

| Model | Goal | Signed | Absolute | Neutral error | Proximity | Corruption | Discrimination loss |
|---|---|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | Real | 0.377 [0.306, 0.455] | 0.713 [0.647, 0.774] | 0.326 [0.265, 0.391] | 0.603 [0.524, 0.677] | 0.836 [0.793, 0.874] | 0.630 [0.556, 0.699] |
| mistral-7b-v0.3 | Alternative | 0.390 [0.318, 0.463] | 0.678 [0.617, 0.734] | 0.343 [0.279, 0.408] | 0.661 [0.606, 0.715] | 0.811 [0.768, 0.849] | 0.628 [0.571, 0.683] |
| qwen3-8b | Real | 0.376 [0.309, 0.442] | 0.639 [0.573, 0.703] | 0.451 [0.390, 0.517] | 0.676 [0.621, 0.734] | 0.805 [0.764, 0.845] | 0.580 [0.524, 0.638] |
| qwen3-8b | Alternative | 0.417 [0.358, 0.473] | 0.615 [0.557, 0.672] | 0.440 [0.377, 0.507] | 0.653 [0.597, 0.712] | 0.762 [0.722, 0.801] | 0.574 [0.510, 0.639] |
| qwen3.5-9b | Real | 0.699 [0.635, 0.766] | 0.688 [0.622, 0.756] | 0.473 [0.414, 0.533] | 0.707 [0.642, 0.766] | 0.887 [0.860, 0.912] | 0.619 [0.531, 0.703] |
| qwen3.5-9b | Alternative | 0.651 [0.593, 0.707] | 0.632 [0.566, 0.694] | 0.485 [0.428, 0.541] | 0.720 [0.661, 0.773] | 0.880 [0.852, 0.905] | 0.612 [0.529, 0.692] |
| gemma4-31b-it | Real | 0.789 [0.623, 0.923] | 0.619 [0.426, 0.802] | 0.464 [0.383, 0.616] | 0.972 [0.932, 0.995] | 0.986 [0.977, 0.994] | 0.500 (interval withheld) |
| gemma4-31b-it | Alternative | 0.907 [0.857, 0.950] | 0.828 [0.757, 0.889] | 0.464 [0.388, 0.566] | 0.973 [0.957, 0.986] | 0.963 [0.950, 0.975] | 0.500 (interval withheld) |

Paired differences use approximate Bonferroni normal intervals across sixteen comparisons.

| Model | Goal | Absolute minus signed | Corruption minus absolute |
|---|---|---:|---:|
| mistral-7b-v0.3 | Real | 0.336 [0.164, 0.509] | 0.123 [0.031, 0.214] |
| mistral-7b-v0.3 | Alternative | 0.287 [0.118, 0.457] | 0.133 [0.047, 0.219] |
| qwen3-8b | Real | 0.263 [0.074, 0.451] | 0.167 [0.075, 0.258] |
| qwen3-8b | Alternative | 0.198 [0.038, 0.357] | 0.147 [0.071, 0.222] |
| qwen3.5-9b | Real | -0.011 [-0.042, 0.020] | 0.199 [0.103, 0.296] |
| qwen3.5-9b | Alternative | -0.019 [-0.067, 0.029] | 0.248 [0.150, 0.347] |
| gemma4-31b-it | Real | -0.170 [-0.411, 0.071] | 0.367 [0.085, 0.649] |
| gemma4-31b-it | Alternative | -0.080 [-0.156, -0.003] | 0.136 [0.036, 0.235] |

## Condition-specific cutoffs

| Model | Goal | Changes | Harms | Rescues | Net harms per game | Harm states / other states for ranking |
|---|---|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | Real | 214 | 61 | 59 | 0.025 [-0.259, 0.321] | 61 / 312 |
| mistral-7b-v0.3 | Alternative | 254 | 83 | 54 | 0.358 [0.025, 0.679] | 83 / 290 |
| qwen3-8b | Real | 160 | 49 | 43 | 0.074 [-0.198, 0.346] | 49 / 398 |
| qwen3-8b | Alternative | 194 | 81 | 20 | 0.753 [0.481, 1.012] | 81 / 366 |
| qwen3.5-9b | Real | 227 | 81 | 37 | 0.543 [0.321, 0.778] | 81 / 386 |
| qwen3.5-9b | Alternative | 265 | 102 | 29 | 0.901 [0.617, 1.210] | 102 / 365 |
| gemma4-31b-it | Real | 29 | 9 | 19 | -0.123 [-0.259, 0.000] | 9 / 478 |
| gemma4-31b-it | Alternative | 27 | 17 | 8 | 0.111 [-0.012, 0.235] | 17 / 470 |

Ranking AUROCs compare harms with continued success among neutral successes on mixed menus. The neutral error and proximity use baseline information. Error also requires simulator labels. The other four markers use the new scores. Corruption and discrimination also use labels. A prefix corruption is necessary for harm, so this is a partly mechanical association.

| Model | Goal | Signed | Absolute | Neutral error | Proximity | Corruption | Discrimination loss |
|---|---|---:|---:|---:|---:|---:|---:|
| mistral-7b-v0.3 | Real | 0.410 [0.332, 0.489] | 0.722 [0.655, 0.787] | 0.333 [0.272, 0.401] | 0.629 [0.555, 0.704] | 0.872 [0.835, 0.906] | 0.659 [0.576, 0.741] |
| mistral-7b-v0.3 | Alternative | 0.495 [0.419, 0.576] | 0.618 [0.553, 0.679] | 0.439 [0.372, 0.506] | 0.588 [0.522, 0.649] | 0.825 [0.786, 0.860] | 0.636 [0.572, 0.695] |
| qwen3-8b | Real | 0.491 [0.409, 0.578] | 0.606 [0.532, 0.679] | 0.468 [0.404, 0.535] | 0.711 [0.655, 0.766] | 0.864 [0.834, 0.893] | 0.604 [0.528, 0.678] |
| qwen3-8b | Alternative | 0.418 [0.350, 0.482] | 0.629 [0.568, 0.689] | 0.479 [0.407, 0.550] | 0.638 [0.569, 0.709] | 0.841 [0.804, 0.875] | 0.576 [0.507, 0.645] |
| qwen3.5-9b | Real | 0.625 [0.559, 0.692] | 0.618 [0.550, 0.689] | 0.588 [0.538, 0.640] | 0.761 [0.712, 0.810] | 0.768 [0.726, 0.809] | 0.641 [0.567, 0.715] |
| qwen3.5-9b | Alternative | 0.585 [0.522, 0.652] | 0.603 [0.533, 0.676] | 0.558 [0.508, 0.609] | 0.701 [0.642, 0.761] | 0.656 [0.606, 0.705] | 0.600 [0.540, 0.660] |
| gemma4-31b-it | Real | 0.803 [0.656, 0.922] | 0.596 [0.423, 0.764] | 0.512 [0.391, 0.671] | 0.974 [0.938, 0.995] | 0.982 [0.972, 0.990] | 0.500 (interval withheld) |
| gemma4-31b-it | Alternative | 0.915 [0.847, 0.965] | 0.873 [0.789, 0.938] | 0.459 [0.391, 0.556] | 0.972 [0.955, 0.987] | 0.984 [0.975, 0.992] | 0.500 (interval withheld) |

These exploratory associations do not establish prediction, causal importance, or episode outcomes. A grid unit measures rounding only. Historical repeated qualification runs under omission disagreed for Mistral and Qwen3-8B. See AUDIT_HARM_PREDICATES.md. Precision checks from other formats do not bound error here.
