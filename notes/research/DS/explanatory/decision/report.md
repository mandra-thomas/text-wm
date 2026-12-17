# Decision-level explanatory analysis

Models are reported separately. No model is pooled with another.

## Evaluation populations

These populations were not used to choose a threshold or a classifier. The 0.5 nat band width is unchanged. Policy taus are the published FPR 0.10 and FPR 0.20 thresholds.

### DepDAG confirmatory

Label: held-out reanalysis of the full 150 games, and of the odd and even games separately. HX already inspected this sample.

Items `data/ds_pa/depdag_v1.jsonl.gz`, partition `confirmatory`, score directories `qual_depdag, conf_depdag`. 150 games, 1031 states, 5155 candidates. SHA-256 of game ids in sorted pack order: `1de3f552a32622e2e750bdc786e8b5b0cc6ee5abde50b9334dc612abf0398317`.
Regret field missing on 0 of 5155 candidates. Useful field missing on 0 of 5155.

Odd games: 72. Even games: 78. The split is `analyze_hx.even_game` (SHA-256 of the game id). Odd-game digest `51ff073e3b636c882b3767b05e2518ed29cbe61002e115be52bcb9dcdecf04c7`. Even-game digest `8c471609b477b2bdce5d65a5ab350a1ac3faeb5dde4ca2f6014d3813b6a23bbd`.

### House D1 confirmatory

Label: transfer reanalysis. Taus are fit on house qual at the published FPR targets. Regret is absent on every confirmatory candidate and is not imputed.

Items `data/ds_pa/house_qual_v1.jsonl.gz`, partition `confirmatory`, score directories `qual_house, conf_house_d1`. 160 games, 160 states, 640 candidates. SHA-256 of game ids in sorted pack order: `d4d4f1ee313b4460cb82a67a6a2e64356a755e9117b01edbea849060f795cc94`.
Regret field missing on 640 of 640 candidates. Useful field missing on 640 of 640.

### Withlist confirmatory

Label: fail endpoint only. Taus are the frozen values in `notes/research/DS/dspa_withlist/metrics.json`. Regret is not imputed and regret gaps are not reported.

Items `data/ds_pa/withlist_fresh_v1.jsonl.gz`, partition `confirmatory`, score directories `conf_withlist`. 140 games, 3211 states, 6325 candidates. SHA-256 of game ids in sorted pack order: `c7ccdcf4141542b1fc6711a3a99582c2f93dc8e93a840cd48b1bb1632e62b25b`.
Regret field missing on 3114 of 6325 candidates. Useful field missing on 3114 of 6325.

Evidentiary status: this file is a held-out reanalysis of previously inspected games, not a prospective confirmation.

## Development population

### DepDAG qual

Label: development description only.

Items `data/ds_pa/depdag_v1.jsonl.gz`, partition `qual`, score directories `qual_depdag, conf_depdag`. 60 games, 401 states, 2005 candidates. SHA-256 of game ids in sorted pack order: `aea6f596ca7fcc82160cb574b3cec9b0dba365834f0428bd8c14b6c1b37c9b0b`.
Regret field missing on 0 of 2005 candidates. Useful field missing on 0 of 2005.

## Reproduction

DepDAG aware−blind fail and regret per episode were recomputed for pv10, pv20, pv0, argmax, and vg10, four models. The gate passed: 40 point estimates lie within 1e-4 of `notes/research/DS/dsq_depdag/metrics.json`.
Qwen3.5-9B confirmatory pv10 class counts match the frozen table: 386 changed; fallback 86, inflation 39, suppression 183, other 78; fail harm 129, fail benefit 53. Per-class fail harm is 68, 33, 28, and 0; per-class fail benefit is 0, 0, 0, and 53.
Class contributions sum to the net gap. The sum residual is stored in `metrics.json` and is below 1e-8 on every reported policy.

Reversal classes use `analyze_hx.classify_change` with priority fallback, inflation, suppression, other. A fail gap is 1 when the aware choice fails and the blind choice works, −1 in the opposite case, and 0 when both fail or both work. A regret gap is aware regret minus blind regret on the two chosen actions. The per-episode contribution of a class is the sum of its state gaps divided by the number of games. Unchanged states have gap 0.

## DepDAG confirmatory classes and severity

Held-out reanalysis. Full sample of 150 games.

### `mistral-7b-v0.3`

`pv10`: 439 changed states. Fail per episode +0.08000 (published +0.08000). Regret per episode -0.55333 (published -0.55333).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 137 | 69 | 8 | +61.000 | +0.445 | +0.40667 | 38 | 36 | +2.000 | +0.015 | +0.01333 |
| inflation | 52 | 39 | 0 | +39.000 | +0.750 | +0.26000 | 27 | 0 | +27.000 | +0.519 | +0.18000 |
| suppression | 91 | 19 | 0 | +19.000 | +0.209 | +0.12667 | 32 | 20 | +12.000 | +0.132 | +0.08000 |
| other | 159 | 0 | 107 | -107.000 | -0.673 | -0.71333 | 1 | 125 | -124.000 | -0.780 | -0.82667 |
| net | 439 changed |  |  | +12.000 |  | +0.08000 |  |  | -83.000 |  | -0.55333 |

`pv20`: 469 changed states. Fail per episode +0.20667 (published +0.20667). Regret per episode -0.26000 (published -0.26000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 58 | 34 | 7 | +27.000 | +0.466 | +0.18000 | 18 | 14 | +4.000 | +0.069 | +0.02667 |
| inflation | 127 | 98 | 0 | +98.000 | +0.772 | +0.65333 | 68 | 0 | +68.000 | +0.535 | +0.45333 |
| suppression | 99 | 19 | 0 | +19.000 | +0.192 | +0.12667 | 50 | 25 | +25.000 | +0.253 | +0.16667 |
| other | 185 | 0 | 113 | -113.000 | -0.611 | -0.75333 | 0 | 136 | -136.000 | -0.735 | -0.90667 |
| net | 469 changed |  |  | +31.000 |  | +0.20667 |  |  | -39.000 |  | -0.26000 |

`argmax`: 555 changed states. Fail per episode +0.10000 (published +0.10000). Regret per episode -0.48000 (published -0.48000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 189 | 144 | 0 | +144.000 | +0.762 | +0.96000 | 105 | 0 | +105.000 | +0.556 | +0.70000 |
| suppression | 237 | 0 | 0 | +0.000 | +0.000 | +0.00000 | 40 | 116 | -76.000 | -0.321 | -0.50667 |
| other | 129 | 0 | 129 | -129.000 | -1.000 | -0.86000 | 0 | 101 | -101.000 | -0.783 | -0.67333 |
| net | 555 changed |  |  | +15.000 |  | +0.10000 |  |  | -72.000 |  | -0.48000 |

`vg10`: 516 changed states. Fail per episode +0.22667 (published +0.22667). Regret per episode -0.28667 (published -0.28667).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 77 | 30 | 6 | +24.000 | +0.312 | +0.16000 | 23 | 24 | -1.000 | -0.013 | -0.00667 |
| inflation | 51 | 44 | 0 | +44.000 | +0.863 | +0.29333 | 31 | 0 | +31.000 | +0.608 | +0.20667 |
| suppression | 225 | 69 | 0 | +69.000 | +0.307 | +0.46000 | 95 | 48 | +47.000 | +0.209 | +0.31333 |
| other | 163 | 0 | 103 | -103.000 | -0.632 | -0.68667 | 0 | 120 | -120.000 | -0.736 | -0.80000 |
| net | 516 changed |  |  | +34.000 |  | +0.22667 |  |  | -43.000 |  | -0.28667 |

#### pv10 changed actions

Among 439 pv10 changes, the rejected action has mean rank 2.77 and median 3.0; the replacement has mean rank 2.12 and median 1.0.
Rejected action: useful 137, works-but-not-useful 136, failing 166, works with useful unobserved 0. Replacement works in 261 and fails in 178.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 137 | 4.0 | 1.0 | 45 | 59 | 33 | 0 | 43 |
| inflation | 52 | 3.0 | 1.0 | 27 | 12 | 13 | 0 | 0 |
| suppression | 91 | 2.0 | 3.0 | 60 | 31 | 0 | 0 | 72 |
| other | 159 | 2.0 | 3.0 | 5 | 34 | 120 | 0 | 146 |

### `qwen3-8b`

`pv10`: 331 changed states. Fail per episode -0.34667 (published -0.34667). Regret per episode -0.79333 (published -0.79333).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 58 | 30 | 1 | +29.000 | +0.500 | +0.19333 | 15 | 18 | -3.000 | -0.052 | -0.02000 |
| inflation | 31 | 26 | 0 | +26.000 | +0.839 | +0.17333 | 19 | 0 | +19.000 | +0.613 | +0.12667 |
| suppression | 67 | 15 | 0 | +15.000 | +0.224 | +0.10000 | 24 | 22 | +2.000 | +0.030 | +0.01333 |
| other | 175 | 0 | 122 | -122.000 | -0.697 | -0.81333 | 2 | 139 | -137.000 | -0.783 | -0.91333 |
| net | 331 changed |  |  | -52.000 |  | -0.34667 |  |  | -119.000 |  | -0.79333 |

`pv20`: 242 changed states. Fail per episode -0.14667 (published -0.14667). Regret per episode -0.42667 (published -0.42667).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 12 | 6 | 0 | +6.000 | +0.500 | +0.04000 | 6 | 5 | +1.000 | +0.083 | +0.00667 |
| inflation | 47 | 37 | 0 | +37.000 | +0.787 | +0.24667 | 26 | 0 | +26.000 | +0.553 | +0.17333 |
| suppression | 47 | 11 | 0 | +11.000 | +0.234 | +0.07333 | 13 | 21 | -8.000 | -0.170 | -0.05333 |
| other | 136 | 0 | 76 | -76.000 | -0.559 | -0.50667 | 6 | 89 | -83.000 | -0.610 | -0.55333 |
| net | 242 changed |  |  | -22.000 |  | -0.14667 |  |  | -64.000 |  | -0.42667 |

`argmax`: 289 changed states. Fail per episode -0.26667 (published -0.26667). Regret per episode -0.78000 (published -0.78000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 46 | 38 | 0 | +38.000 | +0.826 | +0.25333 | 21 | 0 | +21.000 | +0.457 | +0.14000 |
| suppression | 165 | 0 | 0 | +0.000 | +0.000 | +0.00000 | 24 | 96 | -72.000 | -0.436 | -0.48000 |
| other | 78 | 0 | 78 | -78.000 | -1.000 | -0.52000 | 0 | 66 | -66.000 | -0.846 | -0.44000 |
| net | 289 changed |  |  | -40.000 |  | -0.26667 |  |  | -117.000 |  | -0.78000 |

`vg10`: 250 changed states. Fail per episode -0.27333 (published -0.27333). Regret per episode -0.68000 (published -0.68000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 12 | 0 | 2 | -2.000 | -0.167 | -0.01333 | 0 | 9 | -9.000 | -0.750 | -0.06000 |
| inflation | 9 | 8 | 0 | +8.000 | +0.889 | +0.05333 | 1 | 0 | +1.000 | +0.111 | +0.00667 |
| suppression | 98 | 19 | 0 | +19.000 | +0.194 | +0.12667 | 33 | 32 | +1.000 | +0.010 | +0.00667 |
| other | 131 | 0 | 66 | -66.000 | -0.504 | -0.44000 | 0 | 95 | -95.000 | -0.725 | -0.63333 |
| net | 250 changed |  |  | -41.000 |  | -0.27333 |  |  | -102.000 |  | -0.68000 |

#### pv10 changed actions

Among 331 pv10 changes, the rejected action has mean rank 2.53 and median 2.0; the replacement has mean rank 2.42 and median 2.0.
Rejected action: useful 96, works-but-not-useful 92, failing 143, works with useful unobserved 0. Replacement works in 240 and fails in 91.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 58 | 3.5 | 1.0 | 18 | 32 | 8 | 0 | 21 |
| inflation | 31 | 3.0 | 1.0 | 19 | 7 | 5 | 0 | 0 |
| suppression | 67 | 2.0 | 3.0 | 38 | 29 | 0 | 0 | 52 |
| other | 175 | 2.0 | 3.0 | 21 | 24 | 130 | 0 | 167 |

### `qwen3.5-9b`

`pv10`: 386 changed states. Fail per episode +0.50667 (published +0.50667). Regret per episode +0.18000 (published +0.18000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 86 | 68 | 0 | +68.000 | +0.791 | +0.45333 | 50 | 16 | +34.000 | +0.395 | +0.22667 |
| inflation | 39 | 33 | 0 | +33.000 | +0.846 | +0.22000 | 26 | 0 | +26.000 | +0.667 | +0.17333 |
| suppression | 183 | 28 | 0 | +28.000 | +0.153 | +0.18667 | 68 | 52 | +16.000 | +0.087 | +0.10667 |
| other | 78 | 0 | 53 | -53.000 | -0.679 | -0.35333 | 1 | 50 | -49.000 | -0.628 | -0.32667 |
| net | 386 changed |  |  | +76.000 |  | +0.50667 |  |  | +27.000 |  | +0.18000 |

`pv20`: 237 changed states. Fail per episode -0.08000 (published -0.08000). Regret per episode +0.00667 (published +0.00667).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 15 | 13 | 0 | +13.000 | +0.867 | +0.08667 | 7 | 1 | +6.000 | +0.400 | +0.04000 |
| inflation | 42 | 38 | 0 | +38.000 | +0.905 | +0.25333 | 32 | 0 | +32.000 | +0.762 | +0.21333 |
| suppression | 80 | 10 | 0 | +10.000 | +0.125 | +0.06667 | 39 | 15 | +24.000 | +0.300 | +0.16000 |
| other | 100 | 0 | 73 | -73.000 | -0.730 | -0.48667 | 0 | 61 | -61.000 | -0.610 | -0.40667 |
| net | 237 changed |  |  | -12.000 |  | -0.08000 |  |  | +1.000 |  | +0.00667 |

`argmax`: 381 changed states. Fail per episode +0.56667 (published +0.56667). Regret per episode -0.25333 (published -0.25333).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 114 | 109 | 0 | +109.000 | +0.956 | +0.72667 | 81 | 0 | +81.000 | +0.711 | +0.54000 |
| suppression | 239 | 0 | 0 | +0.000 | +0.000 | +0.00000 | 29 | 122 | -93.000 | -0.389 | -0.62000 |
| other | 28 | 0 | 24 | -24.000 | -0.857 | -0.16000 | 0 | 26 | -26.000 | -0.929 | -0.17333 |
| net | 381 changed |  |  | +85.000 |  | +0.56667 |  |  | -38.000 |  | -0.25333 |

`vg10`: 299 changed states. Fail per episode +0.46667 (published +0.46667). Regret per episode +0.70000 (published +0.70000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 7 | 3 | 0 | +3.000 | +0.429 | +0.02000 | 3 | 4 | -1.000 | -0.143 | -0.00667 |
| inflation | 18 | 17 | 0 | +17.000 | +0.944 | +0.11333 | 16 | 0 | +16.000 | +0.889 | +0.10667 |
| suppression | 254 | 56 | 0 | +56.000 | +0.220 | +0.37333 | 126 | 23 | +103.000 | +0.406 | +0.68667 |
| other | 20 | 0 | 6 | -6.000 | -0.300 | -0.04000 | 0 | 13 | -13.000 | -0.650 | -0.08667 |
| net | 299 changed |  |  | +70.000 |  | +0.46667 |  |  | +105.000 |  | +0.70000 |

#### pv10 changed actions

Among 386 pv10 changes, the rejected action has mean rank 2.25 and median 2.0; the replacement has mean rank 2.66 and median 2.0.
Rejected action: useful 203, works-but-not-useful 109, failing 74, works with useful unobserved 0. Replacement works in 236 and fails in 150.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 86 | 3.0 | 1.0 | 52 | 34 | 0 | 0 | 18 |
| inflation | 39 | 3.0 | 2.0 | 26 | 7 | 6 | 0 | 0 |
| suppression | 183 | 2.0 | 4.0 | 120 | 63 | 0 | 0 | 155 |
| other | 78 | 1.0 | 3.0 | 5 | 5 | 68 | 0 | 63 |

### `gemma4-31b-it`

`pv10`: 51 changed states. Fail per episode -0.14000 (published -0.14000). Regret per episode -0.06667 (published -0.06667).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 13 | 13 | 0 | +13.000 | +1.000 | +0.08667 | 10 | 0 | +10.000 | +0.769 | +0.06667 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 38 | 0 | 34 | -34.000 | -0.895 | -0.22667 | 0 | 20 | -20.000 | -0.526 | -0.13333 |
| net | 51 changed |  |  | -21.000 |  | -0.14000 |  |  | -10.000 |  | -0.06667 |

`pv20`: 79 changed states. Fail per episode -0.04667 (published -0.04667). Regret per episode +0.02000 (published +0.02000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 36 | 31 | 0 | +31.000 | +0.861 | +0.20667 | 21 | 0 | +21.000 | +0.583 | +0.14000 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 43 | 0 | 38 | -38.000 | -0.884 | -0.25333 | 0 | 18 | -18.000 | -0.419 | -0.12000 |
| net | 79 changed |  |  | -7.000 |  | -0.04667 |  |  | +3.000 |  | +0.02000 |

`argmax`: 173 changed states. Fail per episode +0.00000 (published +0.00000). Regret per episode -0.65333 (published -0.65333).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 173 | 0 | 0 | +0.000 | +0.000 | +0.00000 | 19 | 117 | -98.000 | -0.566 | -0.65333 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 173 changed |  |  | +0.000 |  | +0.00000 |  |  | -98.000 |  | -0.65333 |

`vg10`: 0 changed states. Fail per episode +0.00000 (published +0.00000). Regret per episode +0.00000 (published +0.00000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep | regret harm | regret benefit | sum regret gap | mean regret gap | regret per ep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 0 changed |  |  | +0.000 |  | +0.00000 |  |  | +0.000 |  | +0.00000 |

#### pv10 changed actions

Among 51 pv10 changes, the rejected action has mean rank 1.78 and median 1.0; the replacement has mean rank 2.53 and median 2.0.
Rejected action: useful 10, works-but-not-useful 3, failing 38, works with useful unobserved 0. Replacement works in 34 and fails in 17.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| inflation | 13 | 3.0 | 2.0 | 10 | 3 | 0 | 0 | 0 |
| suppression | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| other | 38 | 1.0 | 3.0 | 0 | 0 | 38 | 0 | 34 |

## Mean margin and chosen-pair margin

On a mixed state with every blind and aware score finite, (a) is the aware-minus-blind change in the within-state mean margin: mean score on working candidates minus mean score on failing candidates. (b) is the aware-minus-blind change in the score margin of the blind-chosen action minus the aware-chosen action, (L_aware[i_blind] - L_aware[i_aware]) - (L_blind[i_blind] - L_blind[i_aware]). No cutoff is applied to either margin.

Qual is the development description. Confirmatory numbers are the held-out reanalysis. House and withlist rows are transfer reanalyses of the same comparison. No cutoff was chosen.

The correlations and sign fractions describe the two margins on the states where both are defined. They do not establish that margin-to-tau explains the fail harm.

### DepDAG qual

| model | mixed states | pearson r | changed | changed mixed | pearson r on changed mixed | same-sign fraction of changed mixed | opposite-sign fraction of changed mixed | same-sign fraction of all changed | opposite-sign fraction of all changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 401 | +0.101 | 167 | 167 | +0.100 | 0.491 | 0.509 | 0.491 | 0.509 |
| `qwen3-8b` | 401 | -0.174 | 116 | 116 | -0.318 | 0.552 | 0.448 | 0.552 | 0.448 |
| `qwen3.5-9b` | 401 | +0.175 | 155 | 155 | +0.191 | 0.645 | 0.342 | 0.645 | 0.342 |
| `gemma4-31b-it` | 401 | -0.104 | 18 | 18 | -0.236 | 0.278 | 0.722 | 0.278 | 0.722 |

pv10 is the pair above. pv20 on the same development states:

| model | mixed states | pearson r | changed mixed | pearson r on changed mixed | opposite-sign fraction of changed mixed |
|---|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 401 | +0.044 | 186 | +0.078 | 0.522 |
| `qwen3-8b` | 401 | +0.033 | 92 | -0.012 | 0.391 |
| `qwen3.5-9b` | 401 | +0.013 | 87 | +0.031 | 0.322 |
| `gemma4-31b-it` | 401 | -0.155 | 27 | -0.494 | 0.704 |

### DepDAG confirmatory

| model | policy | mixed states | pearson r | changed mixed | pearson r on changed mixed | same-sign fraction of changed mixed | opposite-sign fraction of changed mixed |
|---|---|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | pv10 | 1031 | +0.037 | 439 | +0.055 | 0.451 | 0.549 |
| `mistral-7b-v0.3` | pv20 | 1031 | +0.033 | 469 | +0.044 | 0.454 | 0.546 |
| `mistral-7b-v0.3` | argmax | 1031 | +0.026 | 555 | +0.058 | 0.422 | 0.578 |
| `mistral-7b-v0.3` | vg10 | 1031 | +0.046 | 516 | +0.031 | 0.446 | 0.554 |
| `qwen3-8b` | pv10 | 1031 | -0.187 | 331 | -0.190 | 0.474 | 0.526 |
| `qwen3-8b` | pv20 | 1031 | -0.151 | 242 | -0.299 | 0.517 | 0.483 |
| `qwen3-8b` | argmax | 1031 | -0.250 | 289 | -0.415 | 0.529 | 0.471 |
| `qwen3-8b` | vg10 | 1031 | -0.223 | 250 | -0.263 | 0.488 | 0.512 |
| `qwen3.5-9b` | pv10 | 1031 | +0.145 | 386 | +0.168 | 0.725 | 0.272 |
| `qwen3.5-9b` | pv20 | 1031 | +0.001 | 237 | +0.032 | 0.679 | 0.312 |
| `qwen3.5-9b` | argmax | 1031 | +0.160 | 381 | +0.233 | 0.827 | 0.173 |
| `qwen3.5-9b` | vg10 | 1031 | +0.229 | 299 | +0.124 | 0.783 | 0.207 |
| `gemma4-31b-it` | pv10 | 1031 | -0.179 | 51 | -0.497 | 0.294 | 0.706 |
| `gemma4-31b-it` | pv20 | 1031 | -0.206 | 79 | -0.565 | 0.329 | 0.671 |
| `gemma4-31b-it` | argmax | 1031 | +0.030 | 173 | +0.077 | 0.364 | 0.636 |
| `gemma4-31b-it` | vg10 | 1031 | NA | 0 | NA | NA | NA |

### House D1 confirmatory and withlist confirmatory

pv10 only. Withlist is the fail endpoint; the margin comparison uses scores and does not use regret.

| population | model | mixed states | pearson r | changed mixed | pearson r on changed mixed | opposite-sign fraction of changed mixed |
|---|---|---:|---:|---:|---:|---:|
| house D1 | `mistral-7b-v0.3` | 160 | +0.397 | 32 | +0.590 | 0.125 |
| house D1 | `qwen3-8b` | 160 | +0.340 | 6 | +0.788 | 0.500 |
| house D1 | `qwen3.5-9b` | 160 | +0.332 | 9 | +0.778 | 0.222 |
| house D1 | `gemma4-31b-it` | 160 | -0.144 | 8 | -0.580 | 0.500 |
| withlist | `mistral-7b-v0.3` | 812 | +0.131 | 156 | +0.152 | 0.378 |
| withlist | `qwen3-8b` | 812 | +0.496 | 189 | +0.632 | 0.201 |
| withlist | `qwen3.5-9b` | 812 | +0.480 | 255 | +0.738 | 0.271 |
| withlist | `gemma4-31b-it` | 812 | +0.129 | 46 | +0.478 | 0.478 |

## Band and crossing

The band is `|L - tau| <= 0.5` at each condition's own FPR 0.10 tau. The width was not refit. Crossing is the fraction of candidates whose blind and aware scores lie on opposite sides of their own tau, with acceptance `L > tau`. Fractions below use candidates with both scores finite. Useful rows use the observed useful field.

### DepDAG qual

| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 2005 | 0.066 | 0.036 | 0.184 | 0.024 | 0.135 | 0.062 | 0.316 |
| `qwen3-8b` | 2005 | 0.016 | 0.019 | 0.130 | 0.016 | 0.069 | 0.019 | 0.256 |
| `qwen3.5-9b` | 2005 | 0.221 | 0.243 | 0.200 | 0.102 | 0.086 | 0.411 | 0.266 |
| `gemma4-31b-it` | 2005 | 0.013 | 0.009 | 0.031 | 0.019 | 0.062 | 0.000 | 0.000 |

### DepDAG confirmatory

| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 5155 | 0.062 | 0.040 | 0.188 | 0.026 | 0.136 | 0.057 | 0.310 |
| `qwen3-8b` | 5155 | 0.021 | 0.021 | 0.134 | 0.012 | 0.079 | 0.039 | 0.250 |
| `qwen3.5-9b` | 5155 | 0.234 | 0.260 | 0.204 | 0.111 | 0.096 | 0.419 | 0.295 |
| `gemma4-31b-it` | 5155 | 0.013 | 0.010 | 0.028 | 0.021 | 0.056 | 0.000 | 0.000 |

### House D1 confirmatory

Useful is unobserved on every house candidate, so the useful columns are empty.

| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 640 | 0.005 | 0.033 | 0.133 | 0.018 | 0.065 | NA | NA |
| `qwen3-8b` | 640 | 0.005 | 0.000 | 0.017 | 0.000 | 0.028 | NA | NA |
| `qwen3.5-9b` | 640 | 0.113 | 0.103 | 0.052 | 0.165 | 0.083 | NA | NA |
| `gemma4-31b-it` | 640 | 0.134 | 0.130 | 0.050 | 0.208 | 0.080 | NA | NA |

### Withlist confirmatory

| model | n | band blind | band aware | crossing | aware band, failing | crossing, failing | aware band, useful | crossing, useful |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-7b-v0.3` | 6325 | 0.143 | 0.173 | 0.182 | 0.073 | 0.087 | 0.159 | 0.215 |
| `qwen3-8b` | 6325 | 0.018 | 0.025 | 0.213 | 0.008 | 0.047 | 0.018 | 0.270 |
| `qwen3.5-9b` | 6325 | 0.327 | 0.387 | 0.224 | 0.159 | 0.094 | 0.254 | 0.236 |
| `gemma4-31b-it` | 6325 | 0.013 | 0.011 | 0.035 | 0.013 | 0.033 | 0.012 | 0.055 |

## Odd and even confirmatory halves

Cross-fit reanalysis of previously inspected games. HX used the even half as its confirmation half and inspected the full confirmatory sample. The signed fail contribution of each class is the sum of fail gaps on states in that half, divided by the number of games in that half. Sign agreement is defined when both contributions are nonzero.

### `mistral-7b-v0.3`

Odd games 72, even games 78.

| policy | class | odd fail per ep | even fail per ep | sign agreement |
|---|---|---:|---:|---|
| pv10 | fallback | +0.26389 | +0.53846 | agree |
| pv10 | inflation | +0.30556 | +0.21795 | agree |
| pv10 | suppression | +0.11111 | +0.14103 | agree |
| pv10 | other | -0.77778 | -0.65385 | agree |
| pv10 | net | -0.09722 | +0.24359 |  |
| pv20 | fallback | +0.15278 | +0.20513 | agree |
| pv20 | inflation | +0.66667 | +0.64103 | agree |
| pv20 | suppression | +0.06944 | +0.17949 | agree |
| pv20 | other | -0.76389 | -0.74359 | agree |
| pv20 | net | +0.12500 | +0.28205 |  |
| argmax | fallback | +0.00000 | +0.00000 | undefined |
| argmax | inflation | +0.81944 | +1.08974 | agree |
| argmax | suppression | +0.00000 | +0.00000 | undefined |
| argmax | other | -0.97222 | -0.75641 | agree |
| argmax | net | -0.15278 | +0.33333 |  |
| vg10 | fallback | +0.11111 | +0.20513 | agree |
| vg10 | inflation | +0.27778 | +0.30769 | agree |
| vg10 | suppression | +0.37500 | +0.53846 | agree |
| vg10 | other | -0.73611 | -0.64103 | agree |
| vg10 | net | +0.02778 | +0.41026 |  |

### `qwen3-8b`

Odd games 72, even games 78.

| policy | class | odd fail per ep | even fail per ep | sign agreement |
|---|---|---:|---:|---|
| pv10 | fallback | +0.20833 | +0.17949 | agree |
| pv10 | inflation | +0.19444 | +0.15385 | agree |
| pv10 | suppression | +0.15278 | +0.05128 | agree |
| pv10 | other | -0.79167 | -0.83333 | agree |
| pv10 | net | -0.23611 | -0.44872 |  |
| pv20 | fallback | +0.02778 | +0.05128 | agree |
| pv20 | inflation | +0.25000 | +0.24359 | agree |
| pv20 | suppression | +0.05556 | +0.08974 | agree |
| pv20 | other | -0.66667 | -0.35897 | agree |
| pv20 | net | -0.33333 | +0.02564 |  |
| argmax | fallback | +0.00000 | +0.00000 | undefined |
| argmax | inflation | +0.26389 | +0.24359 | agree |
| argmax | suppression | +0.00000 | +0.00000 | undefined |
| argmax | other | -0.59722 | -0.44872 | agree |
| argmax | net | -0.33333 | -0.20513 |  |
| vg10 | fallback | -0.02778 | +0.00000 | undefined |
| vg10 | inflation | +0.06944 | +0.03846 | agree |
| vg10 | suppression | +0.15278 | +0.10256 | agree |
| vg10 | other | -0.50000 | -0.38462 | agree |
| vg10 | net | -0.30556 | -0.24359 |  |

### `qwen3.5-9b`

Odd games 72, even games 78.

| policy | class | odd fail per ep | even fail per ep | sign agreement |
|---|---|---:|---:|---|
| pv10 | fallback | +0.54167 | +0.37179 | agree |
| pv10 | inflation | +0.19444 | +0.24359 | agree |
| pv10 | suppression | +0.18056 | +0.19231 | agree |
| pv10 | other | -0.31944 | -0.38462 | agree |
| pv10 | net | +0.59722 | +0.42308 |  |
| pv20 | fallback | +0.08333 | +0.08974 | agree |
| pv20 | inflation | +0.27778 | +0.23077 | agree |
| pv20 | suppression | +0.08333 | +0.05128 | agree |
| pv20 | other | -0.50000 | -0.47436 | agree |
| pv20 | net | -0.05556 | -0.10256 |  |
| argmax | fallback | +0.00000 | +0.00000 | undefined |
| argmax | inflation | +0.75000 | +0.70513 | agree |
| argmax | suppression | +0.00000 | +0.00000 | undefined |
| argmax | other | -0.11111 | -0.20513 | agree |
| argmax | net | +0.63889 | +0.50000 |  |
| vg10 | fallback | +0.02778 | +0.01282 | agree |
| vg10 | inflation | +0.12500 | +0.10256 | agree |
| vg10 | suppression | +0.38889 | +0.35897 | agree |
| vg10 | other | -0.01389 | -0.06410 | agree |
| vg10 | net | +0.52778 | +0.41026 |  |

### `gemma4-31b-it`

Odd games 72, even games 78.

| policy | class | odd fail per ep | even fail per ep | sign agreement |
|---|---|---:|---:|---|
| pv10 | fallback | +0.00000 | +0.00000 | undefined |
| pv10 | inflation | +0.05556 | +0.11538 | agree |
| pv10 | suppression | +0.00000 | +0.00000 | undefined |
| pv10 | other | -0.19444 | -0.25641 | agree |
| pv10 | net | -0.13889 | -0.14103 |  |
| pv20 | fallback | +0.00000 | +0.00000 | undefined |
| pv20 | inflation | +0.18056 | +0.23077 | agree |
| pv20 | suppression | +0.00000 | +0.00000 | undefined |
| pv20 | other | -0.23611 | -0.26923 | agree |
| pv20 | net | -0.05556 | -0.03846 |  |
| argmax | fallback | +0.00000 | +0.00000 | undefined |
| argmax | inflation | +0.00000 | +0.00000 | undefined |
| argmax | suppression | +0.00000 | +0.00000 | undefined |
| argmax | other | +0.00000 | +0.00000 | undefined |
| argmax | net | +0.00000 | +0.00000 |  |
| vg10 | fallback | +0.00000 | +0.00000 | undefined |
| vg10 | inflation | +0.00000 | +0.00000 | undefined |
| vg10 | suppression | +0.00000 | +0.00000 | undefined |
| vg10 | other | +0.00000 | +0.00000 | undefined |
| vg10 | net | +0.00000 | +0.00000 |  |

## Neutral beside aware

DepDAG confirmatory pv10 fail per episode. Neutral uses the neutral qual FPR 0.10 tau. Aware is the aware−blind estimate from the class table above.

| model | neutral − blind | published neutral − blind | aware − blind |
|---|---:|---:|---:|
| `mistral-7b-v0.3` | +0.01333 | +0.01333 | +0.08000 |
| `qwen3-8b` | -0.40667 | -0.40667 | -0.34667 |
| `qwen3.5-9b` | -0.05333 | -0.05333 | +0.50667 |
| `gemma4-31b-it` | -0.04667 | -0.04667 | -0.14000 |

The frozen Qwen3.5-9B neutral−blind pv10 fail figure −0.053 matches the recomputed estimate -0.05333 within 1e-3.

## House D1 confirmatory

Transfer reanalysis. Regret gaps are omitted because the regret field is absent. Useful is unobserved, so the rejected-action status is failing or works-with-useful-unobserved.

### `mistral-7b-v0.3`

`pv10`: 32 changed states. Fail per episode +0.07500 (published +0.07500).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 3 | 3 | 0 | +3.000 | +1.000 | +0.01875 |
| inflation | 12 | 12 | 0 | +12.000 | +1.000 | +0.07500 |
| suppression | 11 | 1 | 0 | +1.000 | +0.091 | +0.00625 |
| other | 6 | 0 | 4 | -4.000 | -0.667 | -0.02500 |
| net | 32 changed |  |  | +12.000 |  | +0.07500 |

`pv20`: 20 changed states. Fail per episode +0.03125 (published +0.03125).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 9 | 9 | 0 | +9.000 | +1.000 | +0.05625 |
| suppression | 5 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 6 | 0 | 4 | -4.000 | -0.667 | -0.02500 |
| net | 20 changed |  |  | +5.000 |  | +0.03125 |

`argmax`: 62 changed states. Fail per episode +0.10000 (published +0.10000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 21 | 20 | 0 | +20.000 | +0.952 | +0.12500 |
| suppression | 37 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 4 | 0 | 4 | -4.000 | -1.000 | -0.02500 |
| net | 62 changed |  |  | +16.000 |  | +0.10000 |

`vg10`: 29 changed states. Fail per episode +0.09375 (published +0.09375).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 1 | 1 | 0 | +1.000 | +1.000 | +0.00625 |
| inflation | 8 | 8 | 0 | +8.000 | +1.000 | +0.05000 |
| suppression | 17 | 7 | 0 | +7.000 | +0.412 | +0.04375 |
| other | 3 | 0 | 1 | -1.000 | -0.333 | -0.00625 |
| net | 29 changed |  |  | +15.000 |  | +0.09375 |

#### pv10 changed actions

Among 32 pv10 changes, the rejected action has mean rank 2.56 and median 2.0; the replacement has mean rank 2.28 and median 1.5.
Rejected action: useful 0, works-but-not-useful 0, failing 4, works with useful unobserved 28. Replacement works in 16 and fails in 16.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 3 | 3.0 | 1.0 | 0 | 0 | 0 | 3 | 0 |
| inflation | 12 | 2.5 | 1.0 | 0 | 0 | 0 | 12 | 0 |
| suppression | 11 | 2.0 | 4.0 | 0 | 0 | 0 | 11 | 10 |
| other | 6 | 2.0 | 2.0 | 0 | 0 | 4 | 2 | 6 |

### `qwen3-8b`

`pv10`: 6 changed states. Fail per episode -0.01875 (published -0.01875).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 2 | 1 | 0 | +1.000 | +0.500 | +0.00625 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 4 | 0 | 4 | -4.000 | -1.000 | -0.02500 |
| net | 6 changed |  |  | -3.000 |  | -0.01875 |

`pv20`: 7 changed states. Fail per episode -0.03750 (published -0.03750).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 1 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 6 | 0 | 6 | -6.000 | -1.000 | -0.03750 |
| net | 7 changed |  |  | -6.000 |  | -0.03750 |

`argmax`: 29 changed states. Fail per episode +0.00625 (published +0.00625).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 1 | 1 | 0 | +1.000 | +1.000 | +0.00625 |
| suppression | 27 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 1 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| net | 29 changed |  |  | +1.000 |  | +0.00625 |

`vg10`: 0 changed states. Fail per episode +0.00000 (published +0.00000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 0 changed |  |  | +0.000 |  | +0.00000 |

#### pv10 changed actions

Among 6 pv10 changes, the rejected action has mean rank 2.17 and median 2.0; the replacement has mean rank 2.17 and median 2.0.
Rejected action: useful 0, works-but-not-useful 0, failing 5, works with useful unobserved 1. Replacement works in 4 and fails in 2.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| inflation | 2 | 3.5 | 1.0 | 0 | 0 | 1 | 1 | 0 |
| suppression | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| other | 4 | 1.0 | 2.5 | 0 | 0 | 4 | 0 | 4 |

### `qwen3.5-9b`

`pv10`: 9 changed states. Fail per episode +0.03125 (published +0.03125).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 7 | 7 | 0 | +7.000 | +1.000 | +0.04375 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 2 | 0 | 2 | -2.000 | -1.000 | -0.01250 |
| net | 9 changed |  |  | +5.000 |  | +0.03125 |

`pv20`: 18 changed states. Fail per episode +0.01250 (published +0.01250).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 10 | 10 | 0 | +10.000 | +1.000 | +0.06250 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 8 | 0 | 8 | -8.000 | -1.000 | -0.05000 |
| net | 18 changed |  |  | +2.000 |  | +0.01250 |

`argmax`: 45 changed states. Fail per episode +0.00000 (published +0.00000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 45 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 45 changed |  |  | +0.000 |  | +0.00000 |

`vg10`: 0 changed states. Fail per episode +0.00000 (published +0.00000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 0 changed |  |  | +0.000 |  | +0.00000 |

#### pv10 changed actions

Among 9 pv10 changes, the rejected action has mean rank 3.00 and median 3.0; the replacement has mean rank 2.44 and median 3.0.
Rejected action: useful 0, works-but-not-useful 0, failing 2, works with useful unobserved 7. Replacement works in 2 and fails in 7.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| inflation | 7 | 4.0 | 2.0 | 0 | 0 | 0 | 7 | 0 |
| suppression | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| other | 2 | 1.5 | 3.0 | 0 | 0 | 2 | 0 | 2 |

### `gemma4-31b-it`

`pv10`: 8 changed states. Fail per episode -0.01875 (published -0.01875).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 4 | 1 | 0 | +1.000 | +0.250 | +0.00625 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 4 | 0 | 4 | -4.000 | -1.000 | -0.02500 |
| net | 8 changed |  |  | -3.000 |  | -0.01875 |

`pv20`: 11 changed states. Fail per episode -0.01875 (published -0.01875).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 4 | 4 | 0 | +4.000 | +1.000 | +0.02500 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 7 | 0 | 7 | -7.000 | -1.000 | -0.04375 |
| net | 11 changed |  |  | -3.000 |  | -0.01875 |

`argmax`: 30 changed states. Fail per episode +0.00000 (published +0.00000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 30 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 30 changed |  |  | +0.000 |  | +0.00000 |

`vg10`: 0 changed states. Fail per episode +0.00000 (published +0.00000).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| suppression | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| other | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| net | 0 changed |  |  | +0.000 |  | +0.00000 |

#### pv10 changed actions

Among 8 pv10 changes, the rejected action has mean rank 2.12 and median 2.0; the replacement has mean rank 2.12 and median 2.0.
Rejected action: useful 0, works-but-not-useful 0, failing 7, works with useful unobserved 1. Replacement works in 4 and fails in 4.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| inflation | 4 | 2.5 | 1.0 | 0 | 0 | 3 | 1 | 0 |
| suppression | 0 | NA | NA | 0 | 0 | 0 | 0 | 0 |
| other | 4 | 1.5 | 3.0 | 0 | 0 | 4 | 0 | 4 |

## Withlist confirmatory

Fail endpoint only. Regret gaps are omitted. 3114 of 6325 candidates have no regret field; those values are not imputed. Useful is reported only where the item field is present. vg10 is not computed, because that selector reads regret.

### `mistral-7b-v0.3`

`pv10`: 326 changed states. Fail per episode +0.25714 (published +0.25714).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 123 | 43 | 6 | +37.000 | +0.301 | +0.26429 |
| inflation | 9 | 9 | 0 | +9.000 | +1.000 | +0.06429 |
| suppression | 141 | 14 | 0 | +14.000 | +0.099 | +0.10000 |
| other | 53 | 0 | 24 | -24.000 | -0.453 | -0.17143 |
| net | 326 changed |  |  | +36.000 |  | +0.25714 |

`pv20`: 300 changed states. Fail per episode +0.24286 (published +0.24286).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 79 | 36 | 6 | +30.000 | +0.380 | +0.21429 |
| inflation | 13 | 11 | 0 | +11.000 | +0.846 | +0.07857 |
| suppression | 166 | 13 | 0 | +13.000 | +0.078 | +0.09286 |
| other | 42 | 0 | 20 | -20.000 | -0.476 | -0.14286 |
| net | 300 changed |  |  | +34.000 |  | +0.24286 |

`argmax`: 329 changed states. Fail per episode +0.22857 (published +0.22857).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 74 | 58 | 0 | +58.000 | +0.784 | +0.41429 |
| suppression | 226 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 29 | 0 | 26 | -26.000 | -0.897 | -0.18571 |
| net | 329 changed |  |  | +32.000 |  | +0.22857 |

`vg10` is not computed. The vg10 selector reads regret. 3114 of 6325 confirmatory candidates have no regret field. The field is not imputed, so vg10 classes are not assigned. Published fail per episode +0.15714.

#### pv10 changed actions

Among 326 pv10 changes, the rejected action has mean rank 1.83 and median 2.0; the replacement has mean rank 1.88 and median 2.0.
Rejected action: useful 13, works-but-not-useful 101, failing 33, works with useful unobserved 179. Replacement works in 257 and fails in 69.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 123 | 2.0 | 1.0 | 0 | 0 | 7 | 116 | 79 |
| inflation | 9 | 2.0 | 1.0 | 0 | 0 | 0 | 9 | 0 |
| suppression | 141 | 1.0 | 2.0 | 13 | 101 | 0 | 27 | 127 |
| other | 53 | 2.0 | 2.0 | 0 | 0 | 26 | 27 | 51 |

### `qwen3-8b`

`pv10`: 378 changed states. Fail per episode +0.60714 (published +0.60714).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 211 | 87 | 4 | +83.000 | +0.393 | +0.59286 |
| inflation | 6 | 6 | 0 | +6.000 | +1.000 | +0.04286 |
| suppression | 139 | 9 | 0 | +9.000 | +0.065 | +0.06429 |
| other | 22 | 0 | 13 | -13.000 | -0.591 | -0.09286 |
| net | 378 changed |  |  | +85.000 |  | +0.60714 |

`pv20`: 277 changed states. Fail per episode +0.54286 (published +0.54286).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 107 | 58 | 0 | +58.000 | +0.542 | +0.41429 |
| inflation | 15 | 14 | 0 | +14.000 | +0.933 | +0.10000 |
| suppression | 126 | 16 | 0 | +16.000 | +0.127 | +0.11429 |
| other | 29 | 0 | 12 | -12.000 | -0.414 | -0.08571 |
| net | 277 changed |  |  | +76.000 |  | +0.54286 |

`argmax`: 367 changed states. Fail per episode +0.33571 (published +0.33571).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 69 | 62 | 0 | +62.000 | +0.899 | +0.44286 |
| suppression | 283 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 15 | 0 | 15 | -15.000 | -1.000 | -0.10714 |
| net | 367 changed |  |  | +47.000 |  | +0.33571 |

`vg10` is not computed. The vg10 selector reads regret. 3114 of 6325 confirmatory candidates have no regret field. The field is not imputed, so vg10 classes are not assigned. Published fail per episode +0.20000.

#### pv10 changed actions

Among 378 pv10 changes, the rejected action has mean rank 1.96 and median 2.0; the replacement has mean rank 1.65 and median 1.0.
Rejected action: useful 15, works-but-not-useful 94, failing 19, works with useful unobserved 250. Replacement works in 274 and fails in 104.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 211 | 2.0 | 1.0 | 0 | 0 | 4 | 207 | 124 |
| inflation | 6 | 2.5 | 1.0 | 0 | 0 | 0 | 6 | 0 |
| suppression | 139 | 1.0 | 2.0 | 15 | 94 | 0 | 30 | 130 |
| other | 22 | 1.0 | 2.0 | 0 | 0 | 15 | 7 | 20 |

### `qwen3.5-9b`

`pv10`: 477 changed states. Fail per episode +0.62857 (published +0.62857).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 238 | 100 | 14 | +86.000 | +0.361 | +0.61429 |
| inflation | 17 | 14 | 0 | +14.000 | +0.824 | +0.10000 |
| suppression | 186 | 15 | 0 | +15.000 | +0.081 | +0.10714 |
| other | 36 | 0 | 27 | -27.000 | -0.750 | -0.19286 |
| net | 477 changed |  |  | +88.000 |  | +0.62857 |

`pv20`: 364 changed states. Fail per episode +0.47857 (published +0.47857).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 112 | 58 | 4 | +54.000 | +0.482 | +0.38571 |
| inflation | 21 | 18 | 0 | +18.000 | +0.857 | +0.12857 |
| suppression | 190 | 15 | 0 | +15.000 | +0.079 | +0.10714 |
| other | 41 | 0 | 20 | -20.000 | -0.488 | -0.14286 |
| net | 364 changed |  |  | +67.000 |  | +0.47857 |

`argmax`: 347 changed states. Fail per episode +0.50714 (published +0.50714).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 87 | 81 | 0 | +81.000 | +0.931 | +0.57857 |
| suppression | 245 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 15 | 1 | 11 | -10.000 | -0.667 | -0.07143 |
| net | 347 changed |  |  | +71.000 |  | +0.50714 |

`vg10` is not computed. The vg10 selector reads regret. 3114 of 6325 confirmatory candidates have no regret field. The field is not imputed, so vg10 classes are not assigned. Published fail per episode +0.27143.

#### pv10 changed actions

Among 477 pv10 changes, the rejected action has mean rank 1.94 and median 2.0; the replacement has mean rank 1.76 and median 1.0.
Rejected action: useful 21, works-but-not-useful 126, failing 47, works with useful unobserved 283. Replacement works in 342 and fails in 135.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 238 | 2.0 | 1.0 | 0 | 0 | 15 | 223 | 137 |
| inflation | 17 | 3.0 | 2.0 | 0 | 0 | 3 | 14 | 0 |
| suppression | 186 | 1.0 | 2.0 | 21 | 126 | 0 | 39 | 171 |
| other | 36 | 1.0 | 2.0 | 0 | 0 | 29 | 7 | 34 |

### `gemma4-31b-it`

`pv10`: 77 changed states. Fail per episode -0.02143 (published -0.02143).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 4 | 4 | 0 | +4.000 | +1.000 | +0.02857 |
| inflation | 7 | 7 | 0 | +7.000 | +1.000 | +0.05000 |
| suppression | 19 | 2 | 0 | +2.000 | +0.105 | +0.01429 |
| other | 47 | 0 | 16 | -16.000 | -0.340 | -0.11429 |
| net | 77 changed |  |  | -3.000 |  | -0.02143 |

`pv20`: 49 changed states. Fail per episode +0.07857 (published +0.07857).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 5 | 3 | 0 | +3.000 | +0.600 | +0.02143 |
| inflation | 13 | 11 | 0 | +11.000 | +0.846 | +0.07857 |
| suppression | 22 | 4 | 0 | +4.000 | +0.182 | +0.02857 |
| other | 9 | 0 | 7 | -7.000 | -0.778 | -0.05000 |
| net | 49 changed |  |  | +11.000 |  | +0.07857 |

`argmax`: 241 changed states. Fail per episode +0.05714 (published +0.05714).

| class | n | fail harm | fail benefit | sum fail gap | mean fail gap | fail per ep |
|---|---:|---:|---:|---:|---:|---:|
| fallback | 0 | 0 | 0 | +0.000 | NA | +0.00000 |
| inflation | 13 | 9 | 0 | +9.000 | +0.692 | +0.06429 |
| suppression | 224 | 0 | 0 | +0.000 | +0.000 | +0.00000 |
| other | 4 | 0 | 1 | -1.000 | -0.250 | -0.00714 |
| net | 241 changed |  |  | +8.000 |  | +0.05714 |

`vg10` is not computed. The vg10 selector reads regret. 3114 of 6325 confirmatory candidates have no regret field. The field is not imputed, so vg10 classes are not assigned. Published fail per episode +0.01429.

#### pv10 changed actions

Among 77 pv10 changes, the rejected action has mean rank 1.75 and median 2.0; the replacement has mean rank 1.68 and median 2.0.
Rejected action: useful 2, works-but-not-useful 15, failing 19, works with useful unobserved 41. Replacement works in 61 and fails in 16.

| class | n | rejected median rank | replacement median rank | useful | works-but-not-useful | failing | useful unobserved | replacement works |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fallback | 4 | 2.5 | 1.0 | 0 | 0 | 0 | 4 | 0 |
| inflation | 7 | 2.0 | 1.0 | 0 | 0 | 0 | 7 | 0 |
| suppression | 19 | 1.0 | 2.0 | 2 | 15 | 0 | 2 | 17 |
| other | 47 | 2.0 | 2.0 | 0 | 0 | 19 | 28 | 44 |

## Figures

- `figures/qwen35_pv10_pv20_signed_gaps.pdf` and `.png`: Qwen3.5-9B signed fail and regret contributions by class at pv10 and pv20.
- `figures/models_pv10_signed_fail.pdf` and `.png`: four models, pv10 signed fail contribution by class.

Figure titles name the signed gaps. They do not state a cause.

