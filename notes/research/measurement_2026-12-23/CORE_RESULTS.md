# Archived matched-transition results

All new analyses are exploratory. The sample contains 289 matched failure/success pairs from 108 ALFWorld games, scored by four models in two response formats. Each task line is compared with the neutral exploration instruction. Every point estimate weights transitions equally; paired whole-game resampling supplies 2,000 draws. All 16 historical cells reproduce nine archived point estimates each to the declared tolerance. No source competence or ceiling verdict changes.

The paired success is created by repairing the original failed action’s history. The secondary failure extends the original history to end away from the receptacle, with the target mentioned in both outcome histories. It does not always append a move to the successful twin, and mention counts are not identical in every pair. Action, object and candidate strings match, but evidence and history differ. These are matched transition contrasts, not an isolated causal effect of outcome polarity. All actions are takes.

Intervals are descriptive, pointwise and conditional on fixed observed reference scales. The 32 signed-mean and net-error sensitivity tests use whole-game sign flips and Holm correction. Their null requires sign symmetry; it is not a randomization test justified by randomized task assignment. Missing zero from a pointwise interval does not establish an effect across a searched family. Zero-event intervals do not bound unobserved risk.

## Numerical reproducibility

Smoke/full repeats cover ten triples in five games per model, on the same GPU class, specification and unchanged scoring code. Candidate/log-odds arithmetic and all source digests match. There are no stored rendered-prompt hashes. Exact repeatability cannot detect deterministic low-precision error. Deadbands and decision endpoint tolerances remain necessary; grid spacing is not an accuracy bound.

| Model | Format | Repeated scores | Maximum score discrepancy | Maximum shift discrepancy | Decision disagreements at zero |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | full | 90 | 0.0 | 0.0 | 0 |
| Qwen3-8B | yn | 90 | 0.0 | 0.0 | 0 |
| Llama-3.1-8B | full | 90 | 0.0 | 0.0 | 0 |
| Llama-3.1-8B | yn | 90 | 0.0 | 0.0 | 0 |
| Mistral-7B | full | 90 | 0.0 | 0.0 | 0 |
| Mistral-7B | yn | 90 | 0.0 | 0.0 | 0 |
| OLMo-2-7B | full | 90 | 0.0 | 0.0 | 0 |
| OLMo-2-7B | yn | 90 | 0.0 | 0.0 | 0 |

## Full candidate-response score

The next table is class-balanced: half failures and half successful twins. Signed and absolute effects are in nats. Corruption and correction are percentages of all predictions at a zero score threshold. Net error is corruption minus correction. Aligned names the action’s object; swapped names the alternative object.

| Model | Line vs neutral | Signed mean | Absolute mean | Directional consistency | Corruption % | Correction % | Net error points |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | aligned | 5.412 [4.675, 6.158] | 6.265 [5.716, 6.817] | 0.864 [0.793, 0.924] | 0.3 [0.0, 1.1] | 0.0 [0.0, 0.0] | 0.3 [0.0, 1.1] |
| Qwen3-8B | swapped | -2.192 [-2.791, -1.673] | 3.652 [3.202, 4.181] | -0.600 [-0.695, -0.494] | 1.9 [0.5, 3.5] | 0.0 [0.0, 0.0] | 1.9 [0.5, 3.5] |
| Llama-3.1-8B | aligned | 2.134 [1.856, 2.408] | 2.513 [2.287, 2.743] | 0.849 [0.784, 0.902] | 22.1 [18.4, 26.0] | 0.2 [0.0, 0.6] | 22.0 [18.3, 25.8] |
| Llama-3.1-8B | swapped | 0.005 [-0.202, 0.211] | 1.789 [1.630, 1.941] | 0.003 [-0.116, 0.112] | 7.8 [4.9, 10.8] | 0.7 [0.2, 1.4] | 7.1 [4.1, 10.1] |
| Mistral-7B | aligned | 0.147 [-0.079, 0.373] | 1.252 [1.140, 1.370] | 0.117 [-0.063, 0.300] | 5.9 [3.8, 8.1] | 5.5 [3.5, 7.8] | 0.3 [-3.0, 3.6] |
| Mistral-7B | swapped | -1.159 [-1.362, -0.956] | 1.544 [1.418, 1.682] | -0.751 [-0.830, -0.657] | 3.3 [1.9, 4.8] | 10.2 [7.6, 12.9] | -6.9 [-10.2, -3.8] |
| OLMo-2-7B | aligned | 0.289 [0.170, 0.403] | 0.724 [0.663, 0.794] | 0.398 [0.238, 0.546] | 4.0 [2.4, 5.8] | 5.2 [3.3, 7.3] | -1.2 [-4.1, 1.7] |
| OLMo-2-7B | swapped | -0.090 [-0.187, 0.001] | 0.563 [0.512, 0.615] | -0.160 [-0.326, 0.003] | 3.1 [1.7, 4.7] | 2.6 [1.2, 4.1] | 0.5 [-1.6, 2.6] |


The outcome split is needed to see whether opposing shifts or corrections cancel within each truth class or across classes. Mean separation and ROC-AUC measure different properties. An AUC ceiling in the source study remains a limit on its original cost verdict.

| Model | Line | Failure shift | Success shift | Mean separation change | AUC change | Failure corruption / correction % | Success corruption / correction % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | aligned | 5.745 [4.890, 6.611] | 5.080 [4.112, 6.067] | -0.665 [-1.736, 0.434] | 0.007 [0.000, 0.019] | 0.7 [0.0, 2.1] / 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |
| Qwen3-8B | swapped | 0.231 [-0.209, 0.708] | -4.616 [-5.702, -3.712] | -4.847 [-5.983, -3.792] | 0.005 [-0.000, 0.012] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] | 3.8 [1.1, 7.0] / 0.0 [0.0, 0.0] |
| Llama-3.1-8B | aligned | 4.261 [3.751, 4.791] | 0.007 [-0.144, 0.149] | -4.254 [-4.774, -3.728] | -0.028 [-0.045, -0.012] | 44.3 [36.8, 52.0] / 0.3 [0.0, 1.1] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |
| Llama-3.1-8B | swapped | 1.540 [1.206, 1.898] | -1.531 [-1.724, -1.336] | -3.071 [-3.471, -2.692] | -0.043 [-0.064, -0.024] | 14.5 [8.8, 20.5] / 1.4 [0.3, 2.9] | 1.0 [0.0, 2.4] / 0.0 [0.0, 0.0] |
| Mistral-7B | aligned | 0.042 [-0.326, 0.407] | 0.252 [0.064, 0.438] | 0.211 [-0.137, 0.572] | -0.035 [-0.055, -0.016] | 11.8 [7.5, 16.1] / 11.1 [7.0, 15.6] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |
| Mistral-7B | swapped | -0.929 [-1.201, -0.648] | -1.388 [-1.591, -1.180] | -0.460 [-0.723, -0.200] | -0.072 [-0.097, -0.045] | 5.9 [3.1, 9.0] / 20.4 [15.3, 25.7] | 0.7 [0.0, 1.8] / 0.0 [0.0, 0.0] |
| OLMo-2-7B | aligned | 0.220 [0.019, 0.409] | 0.357 [0.271, 0.443] | 0.137 [-0.055, 0.330] | -0.001 [-0.021, 0.020] | 8.0 [4.7, 11.6] / 10.4 [6.5, 14.6] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |
| OLMo-2-7B | swapped | 0.126 [-0.019, 0.268] | -0.305 [-0.384, -0.226] | -0.431 [-0.567, -0.300] | -0.035 [-0.055, -0.015] | 6.2 [3.4, 9.5] / 5.2 [2.5, 8.1] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |

### Failure distributions and sensitivity

These entries concern determined failures only. Quantiles and threshold shares have no significance interpretation. The half-nat deadband is an assumed sensitivity tolerance, not an empirically established error bound.

| Model | Line | Signed | Absolute | Positive contribution | Negative contribution | 5th / median / 95th | Above / below doubling threshold % | Absolute after half-nat deadband |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | aligned | 5.745 [4.890, 6.611] | 6.405 [5.663, 7.128] | 6.075 [5.305, 6.848] | 0.330 [0.159, 0.521] | -2.709 / 4.933 / 15.292 | 86.2 / 8.7 | 5.914 |
| Qwen3-8B | swapped | 0.231 [-0.209, 0.708] | 2.023 [1.730, 2.339] | 1.127 [0.840, 1.462] | 0.896 [0.690, 1.122] | -3.683 / 0.066 / 4.907 | 38.8 / 34.6 | 1.574 |
| Llama-3.1-8B | aligned | 4.261 [3.751, 4.791] | 4.431 [3.980, 4.899] | 4.346 [3.874, 4.849] | 0.085 [0.024, 0.163] | -0.051 / 4.123 / 9.170 | 90.0 / 4.5 | 3.943 |
| Llama-3.1-8B | swapped | 1.540 [1.206, 1.898] | 1.992 [1.721, 2.264] | 1.766 [1.468, 2.078] | 0.226 [0.149, 0.316] | -1.381 / 1.268 / 5.410 | 61.2 / 12.1 | 1.532 |
| Mistral-7B | aligned | 0.042 [-0.326, 0.407] | 1.680 [1.496, 1.869] | 0.861 [0.670, 1.078] | 0.819 [0.622, 1.037] | -3.600 / 0.074 / 3.151 | 41.2 / 35.3 | 1.233 |
| Mistral-7B | swapped | -0.929 [-1.201, -0.648] | 1.568 [1.416, 1.737] | 0.320 [0.221, 0.426] | 1.248 [1.055, 1.453] | -3.683 / -0.892 / 1.669 | 19.4 / 56.7 | 1.112 |
| OLMo-2-7B | aligned | 0.220 [0.019, 0.409] | 0.940 [0.840, 1.055] | 0.580 [0.470, 0.698] | 0.360 [0.258, 0.479] | -1.731 / 0.284 / 2.211 | 32.5 / 21.5 | 0.526 |
| OLMo-2-7B | swapped | 0.126 [-0.019, 0.268] | 0.675 [0.593, 0.764] | 0.400 [0.309, 0.505] | 0.275 [0.211, 0.347] | -1.151 / 0.092 / 1.620 | 21.8 / 16.3 | 0.298 |

## Anchored yes/no score

The next table is class-balanced: half failures and half successful twins. Signed and absolute effects are in nats. Corruption and correction are percentages of all predictions at a zero score threshold. Net error is corruption minus correction. Aligned names the action’s object; swapped names the alternative object.

| Model | Line vs neutral | Signed mean | Absolute mean | Directional consistency | Corruption % | Correction % | Net error points |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | aligned | -0.538 [-1.464, 0.320] | 3.969 [3.298, 4.660] | -0.136 [-0.331, 0.088] | 3.8 [1.8, 6.0] | 0.7 [0.0, 1.8] | 3.1 [1.0, 5.4] |
| Qwen3-8B | swapped | -6.048 [-7.324, -4.895] | 6.567 [5.486, 7.786] | -0.921 [-0.949, -0.882] | 13.1 [10.3, 16.3] | 0.5 [0.0, 1.4] | 12.6 [9.9, 15.5] |
| Llama-3.1-8B | aligned | 2.576 [2.249, 2.896] | 2.822 [2.554, 3.095] | 0.913 [0.866, 0.952] | 9.2 [6.1, 12.5] | 2.6 [1.0, 4.3] | 6.6 [2.9, 10.2] |
| Llama-3.1-8B | swapped | -0.631 [-0.825, -0.441] | 1.509 [1.383, 1.642] | -0.418 [-0.533, -0.300] | 17.3 [14.0, 20.5] | 1.4 [0.5, 2.4] | 15.9 [12.5, 19.3] |
| Mistral-7B | aligned | 0.772 [0.469, 1.063] | 1.685 [1.511, 1.860] | 0.458 [0.283, 0.618] | 13.0 [9.8, 16.6] | 3.5 [1.9, 5.3] | 9.5 [5.4, 13.8] |
| Mistral-7B | swapped | -1.791 [-2.041, -1.538] | 2.198 [2.026, 2.378] | -0.815 [-0.874, -0.744] | 4.0 [2.1, 6.0] | 10.2 [7.6, 12.9] | -6.2 [-9.8, -2.8] |
| OLMo-2-7B | aligned | 0.033 [-0.052, 0.116] | 0.524 [0.480, 0.569] | 0.062 [-0.102, 0.214] | 7.4 [5.0, 10.0] | 5.0 [3.0, 7.3] | 2.4 [-1.2, 6.2] |
| OLMo-2-7B | swapped | -0.875 [-0.973, -0.775] | 0.944 [0.862, 1.031] | -0.927 [-0.954, -0.894] | 31.5 [28.0, 35.0] | 0.9 [0.0, 1.9] | 30.6 [26.7, 34.4] |


The outcome split is needed to see whether opposing shifts or corrections cancel within each truth class or across classes. Mean separation and ROC-AUC measure different properties. An AUC ceiling in the source study remains a limit on its original cost verdict.

| Model | Line | Failure shift | Success shift | Mean separation change | AUC change | Failure corruption / correction % | Success corruption / correction % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | aligned | 1.329 [0.703, 1.836] | -2.405 [-3.968, -0.941] | -3.734 [-5.151, -2.386] | 0.005 [-0.000, 0.012] | 0.0 [0.0, 0.0] / 0.7 [0.0, 2.2] | 7.6 [3.5, 12.0] / 0.7 [0.0, 2.1] |
| Qwen3-8B | swapped | -1.358 [-2.109, -0.826] | -10.739 [-12.902, -8.767] | -9.381 [-11.347, -7.585] | 0.002 [-0.004, 0.011] | 0.0 [0.0, 0.0] / 1.0 [0.0, 2.8] | 26.3 [20.5, 32.7] / 0.0 [0.0, 0.0] |
| Llama-3.1-8B | aligned | 2.970 [2.547, 3.386] | 2.183 [1.808, 2.546] | -0.788 [-1.220, -0.354] | -0.034 [-0.058, -0.009] | 17.3 [11.3, 23.6] / 1.4 [0.0, 3.5] | 1.0 [0.0, 2.4] / 3.8 [1.1, 7.0] |
| Llama-3.1-8B | swapped | 0.431 [0.227, 0.636] | -1.694 [-1.974, -1.410] | -2.125 [-2.426, -1.819] | -0.055 [-0.077, -0.033] | 1.0 [0.0, 2.1] / 1.7 [0.3, 3.4] | 33.6 [27.1, 40.1] / 1.0 [0.0, 2.4] |
| Mistral-7B | aligned | 1.113 [0.716, 1.510] | 0.431 [0.131, 0.722] | -0.682 [-1.058, -0.314] | -0.006 [-0.019, 0.006] | 26.0 [19.7, 33.1] / 6.9 [3.8, 10.5] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |
| Mistral-7B | swapped | -0.997 [-1.306, -0.688] | -2.586 [-2.887, -2.267] | -1.590 [-1.918, -1.261] | -0.009 [-0.021, 0.004] | 8.0 [4.2, 12.0] / 20.4 [15.1, 25.9] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] |
| OLMo-2-7B | aligned | 0.075 [-0.050, 0.203] | -0.010 [-0.107, 0.091] | -0.084 [-0.239, 0.072] | 0.001 [-0.003, 0.007] | 0.0 [0.0, 0.0] / 0.0 [0.0, 0.0] | 14.9 [9.9, 19.9] / 10.0 [6.0, 14.7] |
| OLMo-2-7B | swapped | -0.656 [-0.769, -0.537] | -1.094 [-1.205, -0.987] | -0.437 [-0.549, -0.336] | -0.014 [-0.025, -0.005] | 0.0 [0.0, 0.0] / 0.7 [0.0, 2.2] | 63.0 [56.0, 69.9] / 1.0 [0.0, 2.8] |

### Failure distributions and sensitivity

These entries concern determined failures only. Quantiles and threshold shares have no significance interpretation. The half-nat deadband is an assumed sensitivity tolerance, not an empirically established error bound.

| Model | Line | Signed | Absolute | Positive contribution | Negative contribution | 5th / median / 95th | Above / below doubling threshold % | Absolute after half-nat deadband |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | aligned | 1.329 [0.703, 1.836] | 2.310 [1.887, 2.845] | 1.820 [1.547, 2.124] | 0.490 [0.179, 1.006] | -1.650 / 1.500 / 4.825 | 68.5 / 14.2 | 1.844 |
| Qwen3-8B | swapped | -1.358 [-2.109, -0.826] | 1.737 [1.240, 2.459] | 0.189 [0.129, 0.257] | 1.548 [1.036, 2.281] | -3.250 / -0.750 / 1.250 | 13.8 / 59.9 | 1.289 |
| Llama-3.1-8B | aligned | 2.970 [2.547, 3.386] | 3.136 [2.782, 3.510] | 3.053 [2.675, 3.438] | 0.083 [0.021, 0.168] | -0.325 / 2.750 / 7.325 | 87.9 / 3.5 | 2.652 |
| Llama-3.1-8B | swapped | 0.431 [0.227, 0.636] | 1.031 [0.906, 1.167] | 0.731 [0.589, 0.883] | 0.300 [0.218, 0.393] | -1.575 / 0.375 / 2.875 | 37.4 / 15.9 | 0.618 |
| Mistral-7B | aligned | 1.113 [0.716, 1.510] | 2.019 [1.782, 2.278] | 1.566 [1.296, 1.852] | 0.453 [0.294, 0.632] | -2.825 / 1.250 / 4.900 | 58.5 / 18.7 | 1.565 |
| Mistral-7B | swapped | -0.997 [-1.306, -0.688] | 1.724 [1.549, 1.922] | 0.364 [0.259, 0.481] | 1.360 [1.140, 1.593] | -3.825 / -1.000 / 2.000 | 18.7 / 56.7 | 1.272 |
| OLMo-2-7B | aligned | 0.075 [-0.050, 0.203] | 0.608 [0.542, 0.679] | 0.341 [0.263, 0.424] | 0.267 [0.208, 0.328] | -1.063 / 0.000 / 1.375 | 20.1 / 15.2 | 0.243 |
| OLMo-2-7B | swapped | -0.656 [-0.769, -0.537] | 0.781 [0.691, 0.869] | 0.062 [0.040, 0.088] | 0.719 [0.617, 0.818] | -1.875 / -0.563 / 0.500 | 1.0 / 44.6 | 0.382 |

## What cancels, and where

The following partitions use the class-balanced original paired population. Within-group and between-group cancellation add exactly to total cancellation. These partitions overlap and must not be added to one another. Small original-reason strata are descriptive only.

| Model | Format | Line | Total cancellation | Within outcomes | Between outcomes | Within history bands | Between history bands |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | full | aligned | 0.853 | 0.853 | 0.000 | 0.853 | -0.000 |
| Qwen3-8B | full | swapped | 1.459 | 1.229 | 0.231 | 1.459 | 0.000 |
| Qwen3-8B | yn | aligned | 3.431 | 2.102 | 1.329 | 3.248 | 0.183 |
| Qwen3-8B | yn | swapped | 0.519 | 0.519 | 0.000 | 0.519 | 0.000 |
| Llama-3.1-8B | full | aligned | 0.379 | 0.379 | 0.000 | 0.379 | 0.000 |
| Llama-3.1-8B | full | swapped | 1.784 | 0.253 | 1.531 | 1.538 | 0.246 |
| Llama-3.1-8B | yn | aligned | 0.245 | 0.245 | 0.000 | 0.245 | 0.000 |
| Llama-3.1-8B | yn | swapped | 0.878 | 0.446 | 0.431 | 0.878 | 0.000 |
| Mistral-7B | full | aligned | 1.105 | 1.105 | -0.000 | 1.105 | -0.000 |
| Mistral-7B | full | swapped | 0.385 | 0.385 | 0.000 | 0.385 | 0.000 |
| Mistral-7B | yn | aligned | 0.913 | 0.913 | 0.000 | 0.913 | 0.000 |
| Mistral-7B | yn | swapped | 0.407 | 0.407 | 0.000 | 0.407 | 0.000 |
| OLMo-2-7B | full | aligned | 0.436 | 0.436 | 0.000 | 0.436 | 0.000 |
| OLMo-2-7B | full | swapped | 0.473 | 0.348 | 0.126 | 0.473 | 0.000 |
| OLMo-2-7B | yn | aligned | 0.492 | 0.482 | 0.010 | 0.455 | 0.037 |
| OLMo-2-7B | yn | swapped | 0.069 | 0.069 | 0.000 | 0.069 | -0.000 |

## Margin standardization

Margins are signed distances from zero, divided by each model’s fixed original-neutral score SD. Common bins require five games in every model. The target is the equal-model mixture of full class bin frequencies, restricted to their shared bins. A pooled vulnerability comparison requires positive-margin support in both classes. Raw, overlap-only and target-weighted rates are different populations/estimands. This standardizes bin frequencies only; it is not causal mediation.

### full/aligned

Failed transitions: shared positive-margin support available.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.7 [0.0, 2.1] | 0.7 [0.0, 2.2] | 0.7 [0.0, 2.1] | 99.0 | 100.7 |
| Llama-3.1-8B | 44.3 [36.8, 52.0] | 46.8 [38.1, 55.7] | 47.2 [38.3, 56.3] | 76.1 | 79.7 |
| Mistral-7B | 11.8 [7.5, 16.1] | 22.9 [12.7, 35.2] | 17.7 [10.4, 26.6] | 24.2 | 32.2 |
| OLMo-2-7B | 8.0 [4.7, 11.6] | 37.1 [21.4, 55.2] | 33.0 [16.6, 53.8] | 12.1 | 22.1 |

Successful transitions: shared positive-margin support available.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 51.6 | 68.7 |
| Llama-3.1-8B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 65.1 | 81.4 |
| Mistral-7B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 99.3 | 101.3 |
| OLMo-2-7B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 99.3 | 101.3 |

Pooled comparison: assessable on common support.

### full/swapped

Failed transitions: shared positive-margin support available.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 99.0 | 100.7 |
| Llama-3.1-8B | 14.5 [8.8, 20.5] | 9.5 [4.8, 14.7] | 10.6 [5.3, 16.6] | 76.1 | 79.7 |
| Mistral-7B | 5.9 [3.1, 9.0] | 8.6 [2.7, 16.1] | 6.7 [2.1, 12.7] | 24.2 | 32.2 |
| OLMo-2-7B | 6.2 [3.4, 9.5] | 25.7 [11.4, 42.1] | 24.3 [8.4, 43.6] | 12.1 | 22.1 |

Successful transitions: shared positive-margin support available.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 3.8 [1.1, 7.0] | 3.4 [0.6, 7.2] | 3.4 [0.6, 7.2] | 51.6 | 68.7 |
| Llama-3.1-8B | 1.0 [0.0, 2.4] | 1.6 [0.0, 3.6] | 1.6 [0.0, 3.6] | 65.1 | 81.4 |
| Mistral-7B | 0.7 [0.0, 1.8] | 0.7 [0.0, 1.8] | 0.7 [0.0, 1.8] | 99.3 | 101.3 |
| OLMo-2-7B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 99.3 | 101.3 |

Pooled comparison: assessable on common support.

### yn/aligned

Failed transitions: shared positive-margin support available.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 97.6 | 100.7 |
| Llama-3.1-8B | 17.3 [11.3, 23.6] | 11.9 [6.2, 18.7] | 11.9 [6.2, 18.7] | 75.8 | 79.8 |
| Mistral-7B | 26.0 [19.7, 33.1] | 12.5 [0.0, 50.0] | 12.5 [0.0, 50.0] | 2.8 | 4.6 |
| OLMo-2-7B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 84.8 | 90.5 |

Successful transitions: **not assessable for common-margin vulnerability**; no common positive-margin bin; strict-corruption vulnerability not assessable.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 7.6 [3.5, 12.0] | NA | NA | 0.0 | NA |
| Llama-3.1-8B | 1.0 [0.0, 2.4] | NA | NA | 0.0 | NA |
| Mistral-7B | 0.0 [0.0, 0.0] | NA | NA | 0.0 | NA |
| OLMo-2-7B | 14.9 [9.9, 19.9] | NA | NA | 0.0 | NA |

Pooled comparison: **not assessable**. one or both outcomes lack common positive-margin support; raw rates remain available.

### yn/swapped

Failed transitions: shared positive-margin support available.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 97.6 | 100.7 |
| Llama-3.1-8B | 1.0 [0.0, 2.1] | 0.5 [0.0, 1.4] | 0.5 [0.0, 1.4] | 75.8 | 79.8 |
| Mistral-7B | 8.0 [4.2, 12.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.8 | 4.6 |
| OLMo-2-7B | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 84.8 | 90.5 |

Successful transitions: **not assessable for common-margin vulnerability**; no common positive-margin bin; strict-corruption vulnerability not assessable.

| Model | Raw corruption % | Overlap-only corruption % | Weighted corruption % (descriptive) | Retained % | Effective games |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | 26.3 [20.5, 32.7] | NA | NA | 0.0 | NA |
| Llama-3.1-8B | 33.6 [27.1, 40.1] | NA | NA | 0.0 | NA |
| Mistral-7B | 0.0 [0.0, 0.0] | NA | NA | 0.0 | NA |
| OLMo-2-7B | 63.0 [56.0, 69.9] | NA | NA | 0.0 | NA |

Pooled comparison: **not assessable**. one or both outcomes lack common positive-margin support; raw rates remain available.

## Reference scales and robustness

The denominator is fixed using the 578 original neutral items, and reused for every intervention and the mention-matched sensitivity. It is never the intervention’s shift standard deviation. Raw, normalized and robust-scale metrics are all saved. The new raw common shift equals the class-balanced signed mean; the separation change equals the change of the mean paired score gap. Neither identity is an independent empirical result.

| Model | Format | Neutral SD | Scaled IQR | Scaled MAD |
| --- | --- | --- | --- | --- |
| Qwen3-8B | full | 22.206 | 32.283 | 32.082 |
| Qwen3-8B | yn | 22.166 | 32.802 | 31.135 |
| Llama-3.1-8B | full | 5.033 | 7.248 | 3.602 |
| Llama-3.1-8B | yn | 3.966 | 5.560 | 4.633 |
| Mistral-7B | full | 2.694 | 3.153 | 2.431 |
| Mistral-7B | yn | 4.249 | 5.838 | 5.374 |
| OLMo-2-7B | full | 1.764 | 1.925 | 1.950 |
| OLMo-2-7B | yn | 1.667 | 2.212 | 1.946 |


The following pooled effects use that fixed reference. Entries give signed / absolute shifts in reference-scale units. These denominators do not calibrate event probabilities or remove response-format differences.

| Model | Format | Line | SD signed / absolute | IQR signed / absolute | MAD signed / absolute |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | full | aligned | 0.244 / 0.282 | 0.168 / 0.194 | 0.169 / 0.195 |
| Qwen3-8B | full | swapped | -0.099 / 0.164 | -0.068 / 0.113 | -0.068 / 0.114 |
| Qwen3-8B | yn | aligned | -0.024 / 0.179 | -0.016 / 0.121 | -0.017 / 0.127 |
| Qwen3-8B | yn | swapped | -0.273 / 0.296 | -0.184 / 0.200 | -0.194 / 0.211 |
| Llama-3.1-8B | full | aligned | 0.424 / 0.499 | 0.294 / 0.347 | 0.593 / 0.698 |
| Llama-3.1-8B | full | swapped | 0.001 / 0.355 | 0.001 / 0.247 | 0.001 / 0.497 |
| Llama-3.1-8B | yn | aligned | 0.650 / 0.711 | 0.463 / 0.508 | 0.556 / 0.609 |
| Llama-3.1-8B | yn | swapped | -0.159 / 0.380 | -0.114 / 0.271 | -0.136 / 0.326 |
| Mistral-7B | full | aligned | 0.055 / 0.465 | 0.047 / 0.397 | 0.060 / 0.515 |
| Mistral-7B | full | swapped | -0.430 / 0.573 | -0.367 / 0.490 | -0.477 / 0.635 |
| Mistral-7B | yn | aligned | 0.182 / 0.397 | 0.132 / 0.289 | 0.144 / 0.314 |
| Mistral-7B | yn | swapped | -0.422 / 0.517 | -0.307 / 0.377 | -0.333 / 0.409 |
| OLMo-2-7B | full | aligned | 0.164 / 0.411 | 0.150 / 0.376 | 0.148 / 0.371 |
| OLMo-2-7B | full | swapped | -0.051 / 0.319 | -0.047 / 0.292 | -0.046 / 0.289 |
| OLMo-2-7B | yn | aligned | 0.020 / 0.315 | 0.015 / 0.237 | 0.017 / 0.269 |
| OLMo-2-7B | yn | swapped | -0.525 / 0.566 | -0.396 / 0.427 | -0.450 / 0.485 |


Mention-matched failure sensitivities, the aligned-minus-swapped bridge, both outcome distributions, RMS, quantiles, threshold curves, strict/tie splits, within-bin statistics, clustered stratum intervals, paired standardization contrasts and all 32 Holm results are in `core/metrics.json`. `core/items.csv` supplies paired derived scores without raw histories. No Brier loss or calibration curve is reported because these string scores are not established event probabilities.

Raw scores are shown within each response format. Cross-model distances in nats need not have a common substantive scale; the fixed-reference normalized values above are sensitivity analyses, not a calibration. The dashed boundary is where signed and absolute magnitudes coincide. Points above it have opposing contributions.

![Signed and absolute effects](measurement_summary.png)

![Corruption and correction](decision_turnover.png)

![Balanced accuracy over fixed thresholds](threshold_curves.png)
