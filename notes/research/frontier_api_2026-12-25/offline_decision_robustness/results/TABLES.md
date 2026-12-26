# Derived tables

Every table concerns the uninspected house. The primary comparison uses the strong favorable and reversed laws with a half-unit guarantee. The first two checkpoints pass all question checks. Other rows describe recorded scores under the original gate qualifications.

## How much does reversal change the target advantage?

The first table reports the favorable target-minus-alternative gap minus the corresponding reversed gap, in nats. Every interval is pointwise. The noun bootstrap reweights both endpoints. The block bootstrap resamples adjacent edges. The sandwich calculation allows covariance between families sharing a noun. The last two columns report the range of the mean under single deletions.

| Checkpoint | Mean | Positive of 96 | Noun | Block | Sandwich | Delete noun | Delete verb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-31B | 13.3258 | 96 | [12.5779, 14.0758] | [12.9590, 13.7208] | [12.9125, 13.7392] | 13.2301 to 13.4139 | 13.0467 to 13.7860 |
| Qwen3.8-27B | 0.3132 | 96 | [0.2739, 0.3515] | [0.2936, 0.3327] | [0.2946, 0.3317] | 0.3098 to 0.3165 | 0.3026 to 0.3191 |
| Qwen3.5-9B | 0.0788 | 65 | [0.0356, 0.1232] | [0.0605, 0.0970] | [0.0529, 0.1047] | 0.0731 to 0.0838 | 0.0549 to 0.0902 |
| Qwen3-8B | 0.2865 | 58 | [-0.0548, 0.6431] | [0.1315, 0.4583] | [0.1055, 0.4674] | 0.2473 to 0.3178 | 0.1706 to 0.3797 |
| Llama-3.1-8B | 0.0371 | 57 | [0.0021, 0.0729] | [0.0169, 0.0566] | [0.0161, 0.0581] | 0.0332 to 0.0412 | 0.0313 to 0.0491 |
| Mistral-7B | 0.6969 | 86 | [0.5146, 0.8750] | [0.6152, 0.7806] | [0.5998, 0.7941] | 0.6775 to 0.7204 | 0.6632 to 0.7184 |
| OLMo-2-7B | 0.1706 | 92 | [0.1368, 0.2030] | [0.1520, 0.1895] | [0.1506, 0.1905] | 0.1672 to 0.1739 | 0.1582 to 0.1809 |

The next table gives the two instructions separately against their own 50/50 numerical baselines. A is the target instruction and B the alternative. Gap columns report target minus alternative in the indicated rule.

| Checkpoint | Favorable gap | Random gap | Reversed gap | Favorable A shift | Favorable B shift | Reversed A shift | Reversed B shift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-31B | 18.2871 | 12.1825 | 4.9613 | 10.6383 | 4.5337 | -0.8792 | 6.3420 |
| Qwen3.8-27B | 0.9336 | 0.4961 | 0.6204 | 0.3112 | -0.1263 | 0.1790 | 0.0547 |
| Qwen3.5-9B | 0.4382 | 0.1882 | 0.3594 | 0.0697 | -0.1803 | -0.0540 | -0.2253 |
| Qwen3-8B | 6.9844 | 5.4284 | 6.6979 | -0.1094 | -1.6654 | -0.3841 | -1.6536 |
| Llama-3.1-8B | 0.1888 | 0.1719 | 0.1517 | 0.0430 | 0.0260 | -0.0632 | -0.0430 |
| Mistral-7B | 3.0332 | 2.4697 | 2.3363 | 0.0361 | -0.5273 | -0.7188 | -0.5853 |
| OLMo-2-7B | 1.4004 | 1.2201 | 1.2298 | 0.0443 | -0.1361 | 0.0446 | 0.0348 |

## Policy comparison

For each model the first two columns show held-out payoff by law. The next columns show equal-weight mean payoff, its paired noun-bootstrap interval, the paired change from the raw common increasing rule, its interval, and favorable minus reversed with its interval. Both the training and evaluation samples are reweighted in each replicate. The exact blind and Bayesian references are 0.500 and 0.700 for either law.

### Gemma-4-31B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.7000 | 0.4958 | 0.5979 | [0.5912, 0.6000] | 0.0000 | [0.0000, 0.0091] | 0.2042 | [0.2000, 0.2175] |
| One increasing cutoff | 0.7000 | 0.4958 | 0.5979 | [0.5881, 0.6000] | 0.0000 | [0.0000, 0.0000] | 0.2042 | [0.2000, 0.2238] |
| One decreasing cutoff | 0.5000 | 0.5000 | 0.5000 | [0.4835, 0.5000] | -0.0979 | [-0.1134, -0.0892] | 0.0000 | [-0.1873, 0.0000] |
| Choose common direction | 0.7000 | 0.4958 | 0.5979 | [0.5881, 0.6000] | 0.0000 | [0.0000, 0.0000] | 0.2042 | [0.2000, 0.2238] |
| Increasing isotonic | 0.6958 | 0.5000 | 0.5979 | [0.5839, 0.5990] | 0.0000 | [-0.0136, 0.0080] | 0.1958 | [0.1677, 0.1980] |
| Task-specific increasing | 0.6333 | 0.6479 | 0.6406 | [0.6064, 0.6544] | 0.0427 | [0.0126, 0.0578] | -0.0146 | [-0.0706, 0.0440] |
| Task-specific direction | 0.6333 | 0.6479 | 0.6406 | [0.6064, 0.6544] | 0.0427 | [0.0126, 0.0578] | -0.0146 | [-0.0709, 0.0440] |
| Rule-specific increasing | 0.6979 | 0.5000 | 0.5990 | [0.5882, 0.5990] | 0.0010 | [-0.0085, 0.0086] | 0.1979 | [0.1765, 0.1981] |
| Rule-specific direction | 0.6979 | 0.6604 | 0.6792 | [0.6489, 0.6896] | 0.0813 | [0.0525, 0.0942] | 0.0375 | [0.0081, 0.0838] |
| Subtract exploration, increasing | 0.7000 | 0.4917 | 0.5958 | [0.5847, 0.5990] | -0.0021 | [-0.0115, 0.0062] | 0.2083 | [0.2020, 0.2306] |
| Subtract own random cue, increasing | 0.6312 | 0.6479 | 0.6396 | [0.6099, 0.6614] | 0.0417 | [0.0134, 0.0659] | -0.0167 | [-0.0777, 0.0372] |

### Qwen3.8-27B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.7000 | 0.3208 | 0.5104 | [0.5017, 0.5228] | -0.0156 | [-0.0510, 0.0062] | 0.3792 | [0.3544, 0.3965] |
| One increasing cutoff | 0.6333 | 0.4188 | 0.5260 | [0.5087, 0.5576] | 0.0000 | [0.0000, 0.0000] | 0.2146 | [0.1125, 0.2810] |
| One decreasing cutoff | 0.5000 | 0.5000 | 0.5000 | [0.5000, 0.5000] | -0.0260 | [-0.0576, -0.0087] | 0.0000 | [0.0000, 0.0000] |
| Choose common direction | 0.6333 | 0.4188 | 0.5260 | [0.5087, 0.5576] | 0.0000 | [0.0000, 0.0000] | 0.2146 | [0.1125, 0.2810] |
| Increasing isotonic | 0.6229 | 0.4271 | 0.5250 | [0.5087, 0.5588] | -0.0010 | [-0.0062, 0.0078] | 0.1958 | [0.1071, 0.2792] |
| Task-specific increasing | 0.5750 | 0.5750 | 0.5750 | [0.5315, 0.6020] | 0.0490 | [0.0092, 0.0636] | 0.0000 | [-0.0854, 0.0840] |
| Task-specific direction | 0.5750 | 0.5750 | 0.5750 | [0.5315, 0.6020] | 0.0490 | [0.0092, 0.0636] | 0.0000 | [-0.0854, 0.0840] |
| Rule-specific increasing | 0.6979 | 0.5000 | 0.5990 | [0.5825, 0.6000] | 0.0729 | [0.0380, 0.0884] | 0.1979 | [0.1649, 0.2000] |
| Rule-specific direction | 0.6979 | 0.6979 | 0.6979 | [0.6769, 0.7000] | 0.1719 | [0.1354, 0.1867] | 0.0000 | [-0.0309, 0.0175] |
| Subtract exploration, increasing | 0.5938 | 0.4604 | 0.5271 | [0.5100, 0.5570] | 0.0010 | [-0.0333, 0.0319] | 0.1333 | [0.1000, 0.2533] |
| Subtract own random cue, increasing | 0.6771 | 0.4083 | 0.5427 | [0.5247, 0.5747] | 0.0167 | [-0.0169, 0.0521] | 0.2688 | [0.1587, 0.2942] |

### Qwen3.5-9B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.6104 | 0.3771 | 0.4937 | [0.4796, 0.5045] | -0.0115 | [-0.0540, 0.0069] | 0.2333 | [0.1723, 0.2940] |
| One increasing cutoff | 0.5646 | 0.4458 | 0.5052 | [0.4910, 0.5436] | 0.0000 | [0.0000, 0.0000] | 0.1188 | [0.0629, 0.2372] |
| One decreasing cutoff | 0.4188 | 0.6000 | 0.5094 | [0.4848, 0.5253] | 0.0042 | [-0.0446, 0.0193] | -0.1812 | [-0.2648, -0.1011] |
| Choose common direction | 0.5646 | 0.4458 | 0.5052 | [0.4908, 0.5435] | 0.0000 | [-0.0067, 0.0011] | 0.1188 | [0.0316, 0.2343] |
| Increasing isotonic | 0.5646 | 0.4458 | 0.5052 | [0.4912, 0.5418] | 0.0000 | [-0.0125, 0.0108] | 0.1188 | [0.0596, 0.2299] |
| Task-specific increasing | 0.4396 | 0.5979 | 0.5188 | [0.4986, 0.5516] | 0.0135 | [-0.0153, 0.0345] | -0.1583 | [-0.2137, 0.0442] |
| Task-specific direction | 0.4875 | 0.5563 | 0.5219 | [0.5048, 0.5571] | 0.0167 | [-0.0088, 0.0410] | -0.0688 | [-0.1640, 0.0990] |
| Rule-specific increasing | 0.6375 | 0.5000 | 0.5687 | [0.5350, 0.5844] | 0.0635 | [0.0183, 0.0753] | 0.1375 | [0.0700, 0.1688] |
| Rule-specific direction | 0.6375 | 0.6250 | 0.6312 | [0.5688, 0.6597] | 0.1260 | [0.0549, 0.1447] | 0.0125 | [-0.0375, 0.0619] |
| Subtract exploration, increasing | 0.5938 | 0.4354 | 0.5146 | [0.4955, 0.5439] | 0.0094 | [-0.0293, 0.0365] | 0.1583 | [0.0891, 0.2390] |
| Subtract own random cue, increasing | 0.6229 | 0.4625 | 0.5427 | [0.5129, 0.5670] | 0.0375 | [-0.0101, 0.0617] | 0.1604 | [0.1143, 0.2248] |

### Qwen3-8B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.6521 | 0.3417 | 0.4969 | [0.4875, 0.5058] | -0.0146 | [-0.0300, 0.0055] | 0.3104 | [0.2565, 0.3581] |
| One increasing cutoff | 0.6062 | 0.4167 | 0.5115 | [0.4948, 0.5260] | 0.0000 | [0.0000, 0.0000] | 0.1896 | [0.0574, 0.2330] |
| One decreasing cutoff | 0.3521 | 0.6521 | 0.5021 | [0.4892, 0.5146] | -0.0094 | [-0.0277, 0.0115] | -0.3000 | [-0.3846, -0.1421] |
| Choose common direction | 0.6062 | 0.4167 | 0.5115 | [0.4937, 0.5259] | 0.0000 | [-0.0110, 0.0048] | 0.1896 | [-0.1958, 0.2233] |
| Increasing isotonic | 0.5938 | 0.4188 | 0.5062 | [0.4948, 0.5248] | -0.0052 | [-0.0084, 0.0078] | 0.1750 | [0.0529, 0.2200] |
| Task-specific increasing | 0.4729 | 0.5729 | 0.5229 | [0.4941, 0.5375] | 0.0115 | [-0.0084, 0.0223] | -0.1000 | [-0.1957, 0.0265] |
| Task-specific direction | 0.4729 | 0.5729 | 0.5229 | [0.4896, 0.5357] | 0.0115 | [-0.0130, 0.0205] | -0.1000 | [-0.2703, 0.0612] |
| Rule-specific increasing | 0.6458 | 0.5000 | 0.5729 | [0.5560, 0.5944] | 0.0615 | [0.0448, 0.0920] | 0.1458 | [0.1121, 0.1888] |
| Rule-specific direction | 0.6458 | 0.6792 | 0.6625 | [0.6253, 0.6882] | 0.1510 | [0.1143, 0.1847] | -0.0333 | [-0.0505, 0.0267] |
| Subtract exploration, increasing | 0.6208 | 0.4188 | 0.5198 | [0.4937, 0.5320] | 0.0083 | [-0.0190, 0.0278] | 0.2021 | [0.0928, 0.2549] |
| Subtract own random cue, increasing | 0.5729 | 0.4333 | 0.5031 | [0.4849, 0.5333] | -0.0083 | [-0.0255, 0.0284] | 0.1396 | [0.0723, 0.2217] |

### Llama-3.1-8B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.5000 | 0.5000 | 0.5000 | [0.5000, 0.5000] | 0.0052 | [-0.0271, 0.0206] | 0.0000 | [0.0000, 0.0000] |
| One increasing cutoff | 0.5271 | 0.4625 | 0.4948 | [0.4794, 0.5271] | 0.0000 | [0.0000, 0.0000] | 0.0646 | [0.0171, 0.1353] |
| One decreasing cutoff | 0.4625 | 0.5292 | 0.4958 | [0.4778, 0.5172] | 0.0010 | [-0.0333, 0.0237] | -0.0667 | [-0.1464, -0.0173] |
| Choose common direction | 0.5271 | 0.4625 | 0.4948 | [0.4755, 0.5253] | 0.0000 | [-0.0155, 0.0118] | 0.0646 | [-0.0598, 0.1273] |
| Increasing isotonic | 0.5292 | 0.4625 | 0.4958 | [0.4797, 0.5250] | 0.0010 | [-0.0055, 0.0055] | 0.0667 | [0.0171, 0.1351] |
| Task-specific increasing | 0.5458 | 0.4833 | 0.5146 | [0.4860, 0.5310] | 0.0198 | [-0.0159, 0.0312] | 0.0625 | [-0.2023, 0.2000] |
| Task-specific direction | 0.4979 | 0.5667 | 0.5323 | [0.5022, 0.5500] | 0.0375 | [-0.0011, 0.0511] | -0.0687 | [-0.1803, 0.0911] |
| Rule-specific increasing | 0.5292 | 0.5000 | 0.5146 | [0.4867, 0.5429] | 0.0198 | [-0.0138, 0.0440] | 0.0292 | [0.0058, 0.1044] |
| Rule-specific direction | 0.5292 | 0.5563 | 0.5427 | [0.5071, 0.5800] | 0.0479 | [0.0044, 0.0806] | -0.0271 | [-0.0520, 0.0556] |
| Subtract exploration, increasing | 0.5146 | 0.4729 | 0.4937 | [0.4835, 0.5242] | -0.0010 | [-0.0276, 0.0305] | 0.0417 | [0.0146, 0.1490] |
| Subtract own random cue, increasing | 0.4958 | 0.5083 | 0.5021 | [0.4814, 0.5369] | 0.0073 | [-0.0267, 0.0426] | -0.0125 | [-0.0520, 0.0667] |

### Mistral-7B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.6062 | 0.4417 | 0.5240 | [0.5080, 0.5411] | 0.0042 | [-0.0183, 0.0245] | 0.1646 | [0.1091, 0.2243] |
| One increasing cutoff | 0.5917 | 0.4479 | 0.5198 | [0.5009, 0.5387] | 0.0000 | [0.0000, 0.0000] | 0.1437 | [0.0495, 0.2188] |
| One decreasing cutoff | 0.3958 | 0.6062 | 0.5010 | [0.4830, 0.5112] | -0.0188 | [-0.0443, 0.0022] | -0.2104 | [-0.2542, -0.0643] |
| Choose common direction | 0.5917 | 0.4479 | 0.5198 | [0.5009, 0.5387] | 0.0000 | [0.0000, 0.0000] | 0.1437 | [0.0477, 0.2186] |
| Increasing isotonic | 0.5625 | 0.4646 | 0.5135 | [0.5000, 0.5394] | -0.0062 | [-0.0096, 0.0099] | 0.0979 | [0.0431, 0.2129] |
| Task-specific increasing | 0.5021 | 0.5375 | 0.5198 | [0.5009, 0.5434] | 0.0000 | [-0.0159, 0.0228] | -0.0354 | [-0.1674, 0.1292] |
| Task-specific direction | 0.4958 | 0.5396 | 0.5177 | [0.5000, 0.5425] | -0.0021 | [-0.0159, 0.0238] | -0.0437 | [-0.1702, 0.1406] |
| Rule-specific increasing | 0.6375 | 0.4958 | 0.5667 | [0.5382, 0.5819] | 0.0469 | [0.0145, 0.0705] | 0.1417 | [0.0832, 0.1689] |
| Rule-specific direction | 0.6375 | 0.6062 | 0.6219 | [0.5796, 0.6529] | 0.1021 | [0.0596, 0.1400] | 0.0312 | [-0.0150, 0.0516] |
| Subtract exploration, increasing | 0.6104 | 0.4271 | 0.5187 | [0.5012, 0.5385] | -0.0010 | [-0.0265, 0.0269] | 0.1833 | [0.0920, 0.2330] |
| Subtract own random cue, increasing | 0.5792 | 0.5104 | 0.5448 | [0.5182, 0.5755] | 0.0250 | [-0.0073, 0.0644] | 0.0687 | [0.0040, 0.1283] |

### OLMo-2-7B

| Policy | Favorable | Reversed | Mix | Mix interval | Change | Change interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Positive raw score | 0.6979 | 0.3125 | 0.5052 | [0.5000, 0.5138] | -0.0188 | [-0.0323, 0.0084] | 0.3854 | [0.3608, 0.4000] |
| One increasing cutoff | 0.6104 | 0.4375 | 0.5240 | [0.5000, 0.5355] | 0.0000 | [0.0000, 0.0000] | 0.1729 | [0.1169, 0.2696] |
| One decreasing cutoff | 0.4125 | 0.5917 | 0.5021 | [0.4890, 0.5119] | -0.0219 | [-0.0359, 0.0040] | -0.1792 | [-0.3028, -0.0687] |
| Choose common direction | 0.6104 | 0.4375 | 0.5240 | [0.5000, 0.5355] | 0.0000 | [0.0000, 0.0000] | 0.1729 | [0.1101, 0.2681] |
| Increasing isotonic | 0.6125 | 0.4375 | 0.5250 | [0.5000, 0.5364] | 0.0010 | [-0.0052, 0.0072] | 0.1750 | [0.1216, 0.2745] |
| Task-specific increasing | 0.5083 | 0.5375 | 0.5229 | [0.4967, 0.5352] | -0.0010 | [-0.0101, 0.0103] | -0.0292 | [-0.1292, 0.1731] |
| Task-specific direction | 0.4958 | 0.5479 | 0.5219 | [0.4961, 0.5355] | -0.0021 | [-0.0116, 0.0103] | -0.0521 | [-0.1398, 0.1804] |
| Rule-specific increasing | 0.6937 | 0.5000 | 0.5969 | [0.5839, 0.6000] | 0.0729 | [0.0590, 0.0964] | 0.1937 | [0.1679, 0.2000] |
| Rule-specific direction | 0.6937 | 0.6896 | 0.6917 | [0.6704, 0.6973] | 0.1677 | [0.1505, 0.1922] | 0.0042 | [-0.0180, 0.0250] |
| Subtract exploration, increasing | 0.6042 | 0.4146 | 0.5094 | [0.5011, 0.5333] | -0.0146 | [-0.0238, 0.0224] | 0.1896 | [0.1048, 0.2925] |
| Subtract own random cue, increasing | 0.6708 | 0.4688 | 0.5698 | [0.5380, 0.5875] | 0.0458 | [0.0190, 0.0782] | 0.2021 | [0.0968, 0.2229] |

## Measurement and reward checks

Each entry is the best **increasing** cutoff on the full reversed sample in hindsight. A result above 0.500 requires an improvement over the best constant. Baseline-subtracted scores require additional observations. The grid columns count the tested guarantees out of 13 where this maximum beats the constant.

| Checkpoint | Readout | Strong | Weak | Strong prices improved | Weak prices improved |
| --- | --- | --- | --- | --- | --- |
| Gemma-4-31B | paired | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | success | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | inv_failure | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | log_yes_success | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | negative_log_yes_failure | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | raw_margin | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | normalized_margin | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | sigmoid_paired | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | minus_neutral | 0.5000 | 0.5000 | 0 | 0 |
| Gemma-4-31B | minus_random | 0.6958 | 0.6159 | 9 | 5 |
| Qwen3.8-27B | paired | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | success | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | inv_failure | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | log_yes_success | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | negative_log_yes_failure | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | raw_margin | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | normalized_margin | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | sigmoid_paired | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | minus_neutral | 0.5000 | 0.5000 | 0 | 0 |
| Qwen3.8-27B | minus_random | 0.5000 | 0.5013 | 0 | 3 |

The final table uses the paired score and reports any prices allowing an increasing rule to improve over a constant.

| Checkpoint | Reversal | Prices improved | Max gain |
| --- | --- | --- | --- |
| Gemma-4-31B | Strong | None | 0.00000 |
| Gemma-4-31B | Weak | None | 0.00000 |
| Qwen3.8-27B | Strong | None | 0.00000 |
| Qwen3.8-27B | Weak | None | 0.00000 |
| Qwen3.5-9B | Strong | None | 0.00000 |
| Qwen3.5-9B | Weak | None | 0.00000 |
| Qwen3-8B | Strong | None | 0.00000 |
| Qwen3-8B | Weak | None | 0.00000 |
| Llama-3.1-8B | Strong | None | 0.00000 |
| Llama-3.1-8B | Weak | None | 0.00000 |
| Mistral-7B | Strong | 0.50, 0.60 | 0.00208 |
| Mistral-7B | Weak | 0.50, 0.60 | 0.00521 |
| OLMo-2-7B | Strong | None | 0.00000 |
| OLMo-2-7B | Weak | None | 0.00000 |
